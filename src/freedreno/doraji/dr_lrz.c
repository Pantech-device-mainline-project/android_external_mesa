/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* LRZ, the low resolution Z: a depth of 16 bits for each 8x8 pixels, which
 * GRAS tests the fragments of the draws against before the fragment shader
 * and the depth test, to reject the hidden ones by blocks. As the blob and
 * Mesa's russet have it:
 *
 * Only in a render pass that clears the depth of its depth attachment,
 * whose LRZ is cleared with it (the fast clear, to the far depth), before
 * the draws, and flushed at the end. The first draw that uses it picks the
 * direction (LESS-like or GREATER-like); a draw that could move the depth
 * the other way ends it for the rest of the pass.
 *
 * The commands of the pass run in the binning pass, before those of the
 * tiles (dr_cmd_gmem.c), so the LRZ writes of a draw act on the earlier draws
 * of the tiles too: after a depth write that shows what is behind it
 * (blending, or depth alone after colour) no draw writes LRZ any more.
 */

#include "dr_cmd_buffer.h"

#include "util/u_debug.h"
#include "vk_format.h"

#include "dr_device.h"
#include "dr_hw.h"
#include "dr_image.h"

/* At the start of a render pass, after its clears: whether its draws may
 * use the LRZ of its depth attachment. Of the first level and layer, one
 * sample, one layer, no multiview; a pass that clears its depth, recorded
 * apart (its LRZ cleared before it runs).
 */
void
dr_lrz_begin(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;
   const struct dr_image_view *zs = r->depth;

   memset(&cmd->state.lrz, 0, sizeof(cmd->state.lrz));
   cmd->state.lrz_cntl = ~0u;

   if (!cmd->rp_recording || !zs || r->layer_count != 1 || r->view_mask ||
       r->samples != VK_SAMPLE_COUNT_1_BIT ||
       !vk_format_has_depth(zs->vk.format) ||
       r->depth_att.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR ||
       (r->info.flags & VK_RENDERING_RESUMING_BIT))
      return;

   const struct dr_image *image = (const struct dr_image *)zs->vk.image;
   if (!image->lrz_offset || zs->vk.base_mip_level ||
       zs->vk.base_array_layer ||
       (image->vk.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
      return;

   cmd->state.lrz.view = cmd->state.lrz.cleared = zs;
   cmd->state.lrz.clear_depth = r->depth_att.clearValue.depthStencil.depth;
}

bool
dr_lrz_used(const struct dr_cmd_buffer *cmd)
{
   return cmd->state.lrz.cleared && cmd->state.lrz.dir;
}

/* GRAS_LRZ_CNTL of a draw, as russet's draw_cntl():
 *
 * - LRZ only rejects what the depth test would: off for a depth test that is
 *   neither LESS-like nor GREATER-like, a fragment shader that decides the
 *   depth or has side effects, stencil ops that write for what fails.
 * - A draw that could move the depth away (the other direction, ALWAYS,
 *   NOT_EQUAL, a depth of the shader) ends LRZ for the rest of the pass.
 * - LRZ_WRITE records the depth: off for what may not write its depth.
 */
static uint32_t
dr_lrz_cntl(struct dr_cmd_buffer *cmd, const struct ir3_shader_variant *fs)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct dr_render_state *r = &cmd->state.render;
   const bool depth_test =
      r->depth_format != VK_FORMAT_UNDEFINED && dyn->ds.depth.test_enable;
   const bool write = depth_test && dyn->ds.depth.write_enable;
   uint8_t dir;

   if (!cmd->state.lrz.view || !depth_test)
      return 0;

   switch (dyn->ds.depth.compare_op) {
   case VK_COMPARE_OP_LESS:
   case VK_COMPARE_OP_LESS_OR_EQUAL:
      dir = 1;
      break;
   case VK_COMPARE_OP_GREATER:
   case VK_COMPARE_OP_GREATER_OR_EQUAL:
      dir = 2;
      break;
   case VK_COMPARE_OP_EQUAL:
   case VK_COMPARE_OP_NEVER:
      /* writes the depth it has, or nothing */
      dir = 0;
      break;
   default:
      if (write)
         cmd->state.lrz.view = NULL;
      return 0;
   }

   /* the depth of the shader is not what LRZ would test */
   if (fs->writes_pos) {
      if (write)
         cmd->state.lrz.view = NULL;
      return 0;
   }

   /* the direction of every draw that may write depth, also those that do
    * not use LRZ: their depth is to go the way LRZ assumes
    */
   if (dir) {
      if (!cmd->state.lrz.dir) {
         const float c = cmd->state.lrz.clear_depth;

         /* the fast clear clears to the far depth of the direction */
         if ((dir == 1 && c != 1.0f) || (dir == 2 && c != 0.0f)) {
            cmd->state.lrz.view = NULL;
            return 0;
         }
         cmd->state.lrz.dir = dir;
      } else if (cmd->state.lrz.dir != dir) {
         if (write)
            cmd->state.lrz.view = NULL;
         return 0;
      }
   }

   /* how the colour writes treat what is behind */
   bool reads_dst = false, any_write = false;
   for (uint32_t i = 0; i < r->color_count; i++) {
      if (r->color_format[i] == VK_FORMAT_UNDEFINED)
         continue;
      const uint8_t mask = (dyn->cb.color_write_enables & BITFIELD_BIT(i))
                              ? dyn->cb.attachments[i].write_mask : 0;
      if (!mask)
         continue;
      if (dyn->cb.logic_op_enable || dyn->cb.attachments[i].blend_enable ||
          mask != 0xf)
         reads_dst = true;
      any_write = true;
   }
   if (write && (reads_dst || (!any_write && cmd->state.lrz.color_written)))
      cmd->state.lrz.nowrite = true;
   if (any_write)
      cmd->state.lrz.color_written = true;

   if (!dir)
      return 0;

   /* side effects to happen for every fragment the depth test would reject */
   if (fs->no_earlyz)
      return 0;

   const bool stencil_test = r->stencil_format != VK_FORMAT_UNDEFINED &&
                             dyn->ds.stencil.test_enable;
   if (stencil_test) {
      const struct vk_stencil_test_face_state *f[2] = {
         &dyn->ds.stencil.front, &dyn->ds.stencil.back,
      };
      for (unsigned i = 0; i < 2; i++) {
         if (f[i]->write_mask && (f[i]->op.depth_fail != VK_STENCIL_OP_KEEP ||
                                  f[i]->op.fail != VK_STENCIL_OP_KEEP))
            return 0;
      }
   }

   /* the stencil test comes after LRZ: one that may fail could kill
    * fragments whose depth LRZ wrote
    */
   const bool stencil_may_kill =
      stencil_test &&
      !(dyn->ds.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
        dyn->ds.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS);
   const bool lrz_write =
      write && !cmd->state.lrz.nowrite && !stencil_may_kill &&
      !dyn->ds.depth.bounds_test.enable && !fs->has_kill &&
      !fs->writes_smask && !fs->writes_stencilref &&
      !dyn->ms.alpha_to_coverage_enable;

   return A5XX_GRAS_LRZ_CNTL_ENABLE | A5XX_GRAS_LRZ_CNTL_FC_ENABLE |
          COND(dir == 2, A5XX_GRAS_LRZ_CNTL_GREATER) |
          COND(lrz_write, A5XX_GRAS_LRZ_CNTL_LRZ_WRITE);
}

/* GRAS_LRZ_CNTL for a draw, with each draw: it depends on the draws before */
void
dr_lrz_draw(struct dr_cmd_buffer *cmd, const struct ir3_shader_variant *fs)
{
   const uint32_t cntl = dr_lrz_cntl(cmd, fs);

   if (cntl != cmd->state.lrz_cntl) {
      dr_cs_reg(&cmd->cs, REG_A5XX_GRAS_LRZ_CNTL, cntl);
      cmd->state.lrz_cntl = cntl;
   }
}

/* the LRZ of the depth attachment, where the pass uses it, none otherwise */
void
dr_lrz_emit_buffers(struct dr_cmd_buffer *cmd)
{
   struct dr_cs *cs = &cmd->cs;
   /* bound before a draw decided whether to use it too: the render targets
    * are bound again within the pass (dr_feedback.c)
    */
   const struct dr_image_view *zs =
      cmd->state.lrz.cleared && cmd->state.lrz.cleared == cmd->state.render.depth
         ? cmd->state.lrz.cleared : NULL;
   const struct dr_image *image =
      zs ? (const struct dr_image *)zs->vk.image : NULL;
   const uint64_t iova = image ? image->iova + image->lrz_offset : 0;

   dr_cs_pkt4(cs, REG_A5XX_GRAS_LRZ_BUFFER_BASE, 3);
   dr_cs_emit_qw(cs, iova ? iova + 0x1000 : 0);
   dr_cs_emit(cs, image ? A5XX_GRAS_LRZ_BUFFER_PITCH(image->lrz_pitch) : 0);
   dr_cs_pkt4(cs, REG_A5XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE, 2);
   dr_cs_emit_qw(cs, iova);
}

/* What LRZ wrote made visible and its cache dropped, with the fast clear
 * buffer the draws used (as the blob, after its LRZ clears and at the end of
 * a render pass)
 */
void
dr_lrz_flush(struct dr_cmd_buffer *cmd, bool fc)
{
   struct dr_cs *cs = &cmd->cs;

   dr_cs_reg(cs, REG_A5XX_GRAS_LRZ_CNTL,
             COND(fc, A5XX_GRAS_LRZ_CNTL_FC_ENABLE));
   dr_cs_reg(cs, REG_A5XX_GRAS_LRZ_CNTL,
             A5XX_GRAS_LRZ_CNTL_ENABLE |
                COND(fc, A5XX_GRAS_LRZ_CNTL_FC_ENABLE));
   dr_emit_event(cs, cmd->cs.dev, LRZ_FLUSH_INVALIDATE, false);
   dr_cs_reg(cs, REG_A5XX_GRAS_LRZ_CNTL, 0);
}

/* Before the draws of a render pass that uses LRZ: its fast clear */
void
dr_lrz_clear(struct dr_cmd_buffer *cmd)
{
   struct dr_cs *cs = &cmd->cs;

   dr_lrz_emit_buffers(cmd);
   dr_cs_reg(cs, REG_A5XX_GRAS_LRZ_CNTL,
             COND(cmd->state.lrz.dir == 2, A5XX_GRAS_LRZ_CNTL_GREATER) |
                A5XX_GRAS_LRZ_CNTL_FC_ENABLE);
   dr_emit_event(cs, cmd->cs.dev, LRZ_CLEAR, false);
   dr_lrz_flush(cmd, true);
}
