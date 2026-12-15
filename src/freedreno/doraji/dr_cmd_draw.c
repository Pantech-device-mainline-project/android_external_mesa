/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* Rendering and the draws, all of it in system memory (bypass mode): the
 * attachments as fd5_emit_sysmem_prep() of fd5_gmem.c sets them up, the
 * program as fd5_program_emit() has it and the fixed function state from
 * the dynamic state of the command buffer.
 */

#include "util/format/u_format.h"
#include "util/u_debug.h"
#include "vk_format.h"
#include "vk_internal_exts.h"
#include "vk_render_pass.h"

#include "common/freedreno_guardband.h"
#include "fdl/fd5_format_table.h"

#include "dr_a3xx.h"
#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_cmd_buffer.h"
#include "dr_device.h"
#include "dr_hw.h"
#include "dr_image.h"
#include "dr_physical_device.h"
#include "dr_sampler.h"

/*
 * The attachments
 */

/* the colour targets, with the UBWC flags of those that have them, for which
 * RB_RENDER_CNTL is written here: the draws do not, which a secondary command
 * buffer has no views for. In GMEM: where they are in the tile, see
 * dr_cmd_gmem.c.
 */
uint32_t
dr_emit_mrt(struct dr_cmd_buffer *cmd, bool gmem)
{
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;
   uint32_t flag_mrts = 0;

   for (uint32_t i = 0; i < DR_MAX_RTS; i++) {
      const struct dr_image_view *view =
         i < r->color_count ? r->color[i] : NULL;
      enum a5xx_color_fmt format = 0;
      enum a3xx_color_swap swap = WZYX;
      enum a5xx_tile_mode tile_mode = TILE5_LINEAR;
      bool srgb = false, sint = false, uint = false;
      uint32_t pitch = 0, array_pitch = 0, flag_pitch = 0;
      uint64_t iova = 0, flag_iova = 0;

      if (view) {
         const struct dr_image *image =
            container_of(view->vk.image, struct dr_image, vk);
         const uint32_t level = view->vk.base_mip_level;
         const enum pipe_format pformat =
            vk_format_to_pipe_format(r->color_format[i]);

         format = fd5_pipe2color(pformat);
         swap = fd5_pipe2swap(pformat);
         srgb = util_format_is_srgb(pformat);
         sint = util_format_is_pure_sint(pformat);
         uint = util_format_is_pure_uint(pformat);
         tile_mode = fdl_tile_mode(&image->layout[0], level);
         pitch = fdl_pitch(&image->layout[0], level);
         array_pitch = fdl_layer_stride(&image->layout[0], level);
         iova = dr_image_iova(image, level, view->vk.base_array_layer + r->view);
         flag_iova = dr_image_flag_iova(image, 0);
         flag_pitch = image->layout[0].ubwc_width0;

         if (!gmem && (cmd->state.fb.mask & (1u << i))) {
            /* its copy without UBWC, see dr_feedback.c */
            tile_mode = TILE5_LINEAR;
            pitch = cmd->state.fb.pitch[i];
            array_pitch = pitch * view->vk.extent.height;
            iova = cmd->state.fb.iova[i];
            flag_iova = 0;
         } else if (gmem) {
            tile_mode = TILE5_2;
            pitch = r->gmem.bin_w * util_format_get_blocksize(pformat);
            array_pitch = pitch * r->gmem.bin_h;
            iova = r->gmem.color_base[i];
            flag_iova = 0;
         }
      }

      dr_cs_pkt4(cs, REG_A5XX_RB_MRT_BUF_INFO(i), 5);
      dr_cs_emit(cs, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(format) |
                     A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(tile_mode) |
                     A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(swap) |
                     COND(srgb, A5XX_RB_MRT_BUF_INFO_COLOR_SRGB));
      dr_cs_emit(cs, A5XX_RB_MRT_PITCH(pitch));
      dr_cs_emit(cs, A5XX_RB_MRT_ARRAY_PITCH(array_pitch));
      dr_cs_emit_qw(cs, iova);

      dr_cs_reg(cs, REG_A5XX_SP_FS_MRT_REG(i),
                A5XX_SP_FS_MRT_REG_COLOR_FORMAT(format) |
                COND(sint, A5XX_SP_FS_MRT_REG_COLOR_SINT) |
                COND(uint, A5XX_SP_FS_MRT_REG_COLOR_UINT) |
                COND(srgb, A5XX_SP_FS_MRT_REG_COLOR_SRGB));

      /* the layer for their array pitch, as the blob */
      dr_cs_pkt4(cs, REG_A5XX_RB_MRT_FLAG_BUFFER(i), 4);
      dr_cs_emit_qw(cs, flag_iova);
      dr_cs_emit(cs, A5XX_RB_MRT_FLAG_BUFFER_PITCH(flag_iova ? flag_pitch : 0));
      dr_cs_emit(cs, A5XX_RB_MRT_FLAG_BUFFER_ARRAY_PITCH(flag_iova ? array_pitch : 0));
      if (flag_iova)
         flag_mrts |= 1u << i;
   }

   const uint32_t render_cntl = 0x8 | A5XX_RB_RENDER_CNTL_FLAG_MRTS(flag_mrts) |
                                A5XX_RB_RENDER_CNTL_FLAG_MRTS2(flag_mrts);
   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL, render_cntl);
   return render_cntl;
}

void
dr_emit_zs(struct dr_cmd_buffer *cmd, bool gmem)
{
   const struct dr_render_state *r = &cmd->state.render;
   const struct dr_image_view *view = r->depth ? r->depth : r->stencil;
   struct dr_cs *cs = &cmd->cs;
   enum a5xx_depth_format fmt = DEPTH5_NONE;
   uint32_t pitch = 0, array_pitch = 0;
   uint64_t iova = 0;

   /* S8 alone: in the separate stencil buffer, which the hardware uses only
    * of a depth format of 32 bits, of no depth buffer as the depth is never
    * tested nor written without a depth attachment.  Never in GMEM
    * (dr_gmem_cpp()).
    */
   if (view && view->vk.image->format == VK_FORMAT_S8_UINT) {
      const struct dr_image *image =
         container_of(view->vk.image, struct dr_image, vk);
      const uint32_t level = view->vk.base_mip_level;

      dr_cs_pkt4(cs, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
      dr_cs_emit(cs, A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT(DEPTH5_32));
      dr_cs_emit_qw(cs, 0);
      dr_cs_emit(cs, 0);
      dr_cs_emit(cs, 0);
      dr_cs_reg(cs, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO,
                A5XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT(DEPTH5_32));
      dr_cs_pkt4(cs, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE, 3);
      dr_cs_emit_qw(cs, 0);
      dr_cs_emit(cs, 0);
      dr_lrz_emit_buffers(cmd);

      dr_cs_pkt4(cs, REG_A5XX_RB_STENCIL_INFO, 5);
      dr_cs_emit(cs, A5XX_RB_STENCIL_INFO_SEPARATE_STENCIL);
      dr_cs_emit_qw(cs, dr_image_iova(image, level,
                                      view->vk.base_array_layer + r->view));
      dr_cs_emit(cs, A5XX_RB_STENCIL_PITCH(fdl_pitch(&image->layout[0],
                                                    level)));
      dr_cs_emit(cs, A5XX_RB_STENCIL_ARRAY_PITCH(
                        fdl_layer_stride(&image->layout[0], level)));
      return;
   }

   if (view) {
      const struct dr_image *image =
         container_of(view->vk.image, struct dr_image, vk);
      const uint32_t level = view->vk.base_mip_level;

      fmt = fd5_pipe2depth(vk_format_to_pipe_format(image->vk.format));
      pitch = fdl_pitch(&image->layout[0], level);
      array_pitch = fdl_layer_stride(&image->layout[0], level);
      iova = dr_image_iova(image, level, view->vk.base_array_layer + r->view);

      if (gmem) {
         pitch = r->gmem.bin_w * image->layout[0].cpp;
         array_pitch = pitch * r->gmem.bin_h;
         iova = r->gmem.zs_base;
      }
   }

   dr_cs_pkt4(cs, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
   dr_cs_emit(cs, A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT(fmt));
   dr_cs_emit_qw(cs, iova);
   dr_cs_emit(cs, A5XX_RB_DEPTH_BUFFER_PITCH(pitch));
   dr_cs_emit(cs, A5XX_RB_DEPTH_BUFFER_ARRAY_PITCH(array_pitch));

   dr_cs_reg(cs, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO,
             A5XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT(fmt));

   dr_cs_pkt4(cs, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE, 3);
   dr_cs_emit_qw(cs, 0);
   dr_cs_emit(cs, 0);

   dr_lrz_emit_buffers(cmd);

   /* the stencil of Z24S8 is in the depth buffer */
   dr_cs_reg(cs, REG_A5XX_RB_STENCIL_INFO, 0);
}

void
dr_emit_msaa(struct dr_cs *cs, VkSampleCountFlagBits vk_samples)
{
   dr_emit_msaa_lines(cs, vk_samples, false);
}

/* Bresenham lines cover the whole of a pixel, all its samples, as the
 * samples were at its centre: of the rasterizer without MSAA (as Turnip
 * does)
 */
void
dr_emit_msaa_lines(struct dr_cs *cs, VkSampleCountFlagBits vk_samples,
                   bool bresenham)
{
   const enum a3xx_msaa_samples samples = util_logbase2(MAX2(vk_samples, 1));
   const bool one = samples == MSAA_ONE || bresenham;

   dr_cs_pkt4(cs, REG_A5XX_TPL1_TP_RAS_MSAA_CNTL, 2);
   dr_cs_emit(cs, A5XX_TPL1_TP_RAS_MSAA_CNTL_SAMPLES(samples));
   dr_cs_emit(cs, A5XX_TPL1_TP_DEST_MSAA_CNTL_SAMPLES(samples) |
                  COND(one, A5XX_TPL1_TP_DEST_MSAA_CNTL_MSAA_DISABLE));

   dr_cs_pkt4(cs, REG_A5XX_RB_RAS_MSAA_CNTL, 2);
   dr_cs_emit(cs, A5XX_RB_RAS_MSAA_CNTL_SAMPLES(samples));
   dr_cs_emit(cs, A5XX_RB_DEST_MSAA_CNTL_SAMPLES(samples) |
                  COND(one, A5XX_RB_DEST_MSAA_CNTL_MSAA_DISABLE));

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SC_RAS_MSAA_CNTL, 2);
   dr_cs_emit(cs, A5XX_GRAS_SC_RAS_MSAA_CNTL_SAMPLES(samples));
   dr_cs_emit(cs, A5XX_GRAS_SC_DEST_MSAA_CNTL_SAMPLES(samples) |
                  COND(one, A5XX_GRAS_SC_DEST_MSAA_CNTL_MSAA_DISABLE));
}

/* What the draws of the render pass draw to: written again after anything
 * that changed it in between, a blit or a dispatch
 */
void
dr_emit_render_targets(struct dr_cmd_buffer *cmd)
{
   const struct dr_device *dev = cmd->cs.dev;
   const struct dr_render_state *r = &cmd->state.render;
   const uint32_t num_sp_cores = dev->pdev->info->num_sp_cores;
   struct dr_cs *cs = &cmd->cs;
   const uint32_t width = r->area.offset.x + r->area.extent.width;
   const uint32_t height = r->area.offset.y + r->area.extent.height;

   dr_emit_render_mode(cs, BYPASS);
   dr_emit_event(cs, dev, PC_CCU_INVALIDATE_COLOR, false);
   dr_emit_event(cs, dev, PC_CCU_INVALIDATE_DEPTH, false);

   dr_cs_reg(cs, REG_A5XX_PC_POWER_CNTL, num_sp_cores - 1);
   dr_cs_reg(cs, REG_A5XX_VFD_POWER_CNTL, num_sp_cores - 1);

   dr_cs_wfi(cs);
   dr_cs_reg(cs, REG_A5XX_RB_CCU_CNTL,
             A5XX_RB_CCU_CNTL_COLOR_OFFSET(32 * num_sp_cores));
   dr_cs_reg(cs, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_WIDTH(0) |
                                   A5XX_RB_CNTL_HEIGHT(0) |
                                   A5XX_RB_CNTL_BYPASS);

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   dr_cs_emit(cs, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(0) |
                  A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(0));
   dr_cs_emit(cs, A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(width - 1) |
                  A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(height - 1));

   dr_cs_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_1_X(0) | A5XX_RB_RESOLVE_CNTL_1_Y(0));
   dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_2_X(width - 1) |
                  A5XX_RB_RESOLVE_CNTL_2_Y(height - 1));

   dr_cs_reg(cs, REG_A5XX_RB_WINDOW_OFFSET,
             A5XX_RB_WINDOW_OFFSET_X(0) | A5XX_RB_WINDOW_OFFSET_Y(0));

   dr_cs_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   dr_cs_emit(cs, 1);

   dr_emit_zs(cmd, false);
   dr_emit_mrt(cmd, false);
   /* not by the draws: the binning pass runs them with it otherwise */
   dr_cs_reg(cs, REG_A5XX_GRAS_SC_CNTL, 0x8);
   dr_emit_msaa(cs, r->samples);

   cmd->state.dirty |= DR_DIRTY_ALL;
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_render_state *r = &cmd->state.render;

   memset(r, 0, sizeof(*r));
   memset(&cmd->state.fb, 0, sizeof(cmd->state.fb));
   r->active = true;
   r->area = pRenderingInfo->renderArea;
   r->layer_count = pRenderingInfo->layerCount;
   r->samples = VK_SAMPLE_COUNT_1_BIT;

   /* TODO: layered rendering and multiview */
   r->view_mask = pRenderingInfo->viewMask;
   r->view = r->view_mask ? ffs(r->view_mask) - 1 : 0;

   r->color_count = MIN2(pRenderingInfo->colorAttachmentCount, DR_MAX_RTS);
   for (uint32_t i = 0; i < r->color_count; i++) {
      const VkRenderingAttachmentInfo *att =
         &pRenderingInfo->pColorAttachments[i];
      VK_FROM_HANDLE(dr_image_view, view, att->imageView);

      r->color_att[i] = *att;
      r->color_att[i].pNext = NULL;
      if (att->resolveMode != VK_RESOLVE_MODE_NONE && att->resolveImageView)
         r->resolves = true;

      if (!view)
         continue;

      r->color[i] = view;
      r->color_format[i] = view->vk.format;
      r->samples = view->vk.image->samples;
   }

   const VkRenderingAttachmentInfo *ds_att[2] = {
      pRenderingInfo->pDepthAttachment, pRenderingInfo->pStencilAttachment,
   };
   for (uint32_t i = 0; i < 2; i++) {
      if (!ds_att[i])
         continue;
      VkRenderingAttachmentInfo *copy = i ? &r->stencil_att : &r->depth_att;
      *copy = *ds_att[i];
      copy->pNext = NULL;
      if (copy->resolveMode != VK_RESOLVE_MODE_NONE && copy->resolveImageView)
         r->resolves = true;
   }
   r->info = (VkRenderingInfo) {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = pRenderingInfo->flags,
      .renderArea = pRenderingInfo->renderArea,
      .layerCount = pRenderingInfo->layerCount,
      .viewMask = pRenderingInfo->viewMask,
      .colorAttachmentCount = r->color_count,
      .pColorAttachments = r->color_att,
      .pDepthAttachment = ds_att[0] ? &r->depth_att : NULL,
      .pStencilAttachment = ds_att[1] ? &r->stencil_att : NULL,
   };

   if (pRenderingInfo->pDepthAttachment) {
      VK_FROM_HANDLE(dr_image_view, view,
                     pRenderingInfo->pDepthAttachment->imageView);
      if (view) {
         r->depth = view;
         r->depth_format = view->vk.format;
         r->samples = view->vk.image->samples;
      }
   }
   if (pRenderingInfo->pStencilAttachment) {
      VK_FROM_HANDLE(dr_image_view, view,
                     pRenderingInfo->pStencilAttachment->imageView);
      if (view) {
         r->stencil = view;
         r->stencil_format = view->vk.format;
         r->samples = view->vk.image->samples;
      }
   }

   r->no_attachments = !r->depth && !r->stencil;
   for (uint32_t i = 0; i < r->color_count; i++)
      r->no_attachments &= !r->color[i];

   /* what was drawn or copied before is in memory, for the RB to read; what
    * the shaders stored, out of UCHE only if they may have
    */
   dr_emit_flushes(&cmd->cs, cmd->cs.dev,
                   DR_FLUSH_CCU_COLOR | DR_FLUSH_CCU_DEPTH | DR_WAIT_FOR_IDLE |
                   (cmd->state.uche_written ? DR_FLUSH_CACHE : 0));
   cmd->state.uche_written = false;

   /* a primary records the render pass apart, for vkCmdEndRendering() to
    * run it in memory or in GMEM, where what it draws to is bound then: the
    * draws in it write all of their state anew
    */
   dr_cmd_render_begin(cmd);
   if (cmd->rp_recording) {
      cmd->state.dirty = DR_DIRTY_ALL;
      BITSET_COPY(cmd->vk.dynamic_graphics_state.dirty,
                  cmd->vk.dynamic_graphics_state.set);
   } else {
      dr_emit_render_targets(cmd);
   }

   /* no LRZ for the clears */
   memset(&cmd->state.lrz, 0, sizeof(cmd->state.lrz));
   if (!(pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT)) {
      /* some by the resolve engine, see dr_cmd_clear.c */
      VkRenderingInfo info = *pRenderingInfo;
      VkRenderingAttachmentInfo color_atts[DR_MAX_RTS];
      dr_clear_begin(cmd, &info, color_atts);
      dr_meta_clear_rendering(cmd, &info);
      if (cmd->rp_recording) {
         dr_cs_ib_end(&cmd->cs);
         r->clear_ibs =
            util_dynarray_num_elements(&cmd->rp_ibs, struct dr_cs_ib);
         dr_cs_ib_begin(&cmd->cs, &cmd->rp_ibs);
      }
   }
   dr_lrz_begin(cmd);
}

/* What a secondary command buffer within a render pass draws to */
void
dr_cmd_inherit_rendering(struct dr_cmd_buffer *cmd,
                         const VkCommandBufferBeginInfo *info)
{
   const VkCommandBufferInheritanceRenderingInfo *inh =
      vk_get_command_buffer_inheritance_rendering_info(cmd->vk.level, info);
   struct dr_render_state *r = &cmd->state.render;

   if (!inh)
      return;

   memset(r, 0, sizeof(*r));
   r->active = true;
   r->inherited = true;
   r->layer_count = 1;
   r->view_mask = inh->viewMask;
   r->samples = MAX2(inh->rasterizationSamples, VK_SAMPLE_COUNT_1_BIT);
   /* within the render area: the scissors of the draws say where */
   r->area.extent.width = r->area.extent.height = 16384;
   r->color_count = MIN2(inh->colorAttachmentCount, DR_MAX_RTS);
   for (uint32_t i = 0; i < r->color_count; i++)
      r->color_format[i] = inh->pColorAttachmentFormats[i];
   r->depth_format = inh->depthAttachmentFormat;
   r->stencil_format = inh->stencilAttachmentFormat;
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdEndRendering2EXT(VkCommandBuffer commandBuffer,
                       const VkRenderingEndInfoEXT *pRenderingEndInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_cs *cs = &cmd->cs;

   struct dr_render_state *r = &cmd->state.render;

   dr_feedback_end(cmd);
   dr_cmd_render_end(cmd);

   dr_cs_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   dr_cs_emit(cs, 0);

   dr_emit_event(cs, cmd->cs.dev, PC_CCU_FLUSH_COLOR_TS, true);
   dr_emit_event(cs, cmd->cs.dev, PC_CCU_FLUSH_DEPTH_TS, true);

   r->active = false;

   /* by sampling what was drawn, for which it is to be in memory */
   if (r->resolves && !(r->info.flags & VK_RENDERING_SUSPENDING_BIT)) {
      /* the attachments copied: the draws of the resolves begin renderings
       * of their own, over r
       */
      VkRenderingAttachmentInfo color_att[DR_MAX_RTS];
      VkRenderingAttachmentInfo depth_att = r->depth_att;
      VkRenderingAttachmentInfo stencil_att = r->stencil_att;
      VkRenderingInfo info = r->info;
      memcpy(color_att, info.pColorAttachments,
             sizeof(*color_att) * info.colorAttachmentCount);
      info.pColorAttachments = color_att;
      if (info.pDepthAttachment)
         info.pDepthAttachment = &depth_att;
      if (info.pStencilAttachment)
         info.pStencilAttachment = &stencil_att;
      dr_emit_flushes(cs, cmd->cs.dev, DR_FLUSH_CACHE | DR_WAIT_FOR_IDLE);
      dr_meta_resolve_rendering(cmd, &info);
   }
}

/*
 * The program
 */

struct dr_stage {
   const struct dr_shader *shader;
   const struct ir3_shader_variant *v;
   /* units of 4 vec4 */
   uint32_t constoff, constlen;
   /* units of 16 instructions */
   uint32_t instroff, instrlen;
};

enum { DR_VS, DR_FS, DR_STAGES };

static void
dr_setup_stages(struct dr_cmd_buffer *cmd, struct dr_stage *s)
{
   s[DR_VS].shader = cmd->state.shaders[MESA_SHADER_VERTEX];
   s[DR_FS].shader = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if (!s[DR_FS].shader)
      s[DR_FS].shader = cmd->cs.dev->empty_fs;

   for (uint32_t i = 0; i < DR_STAGES; i++) {
      s[i].v = s[i].shader->variant;
      assert(s[i].v->constlen % 4 == 0);
      s[i].constlen = s[i].v->constlen / 4;
      s[i].instrlen = s[i].v->instrlen;
   }

   /* 64 units of instructions to load ahead, the FS first: the rest runs
    * from memory
    */
   if (s[DR_VS].instrlen + s[DR_FS].instrlen > 64) {
      if (s[DR_FS].instrlen < 64) {
         s[DR_VS].instrlen = 0;
      } else if (s[DR_VS].instrlen < 64) {
         s[DR_FS].instrlen = 0;
      } else {
         s[DR_VS].instrlen = 0;
         s[DR_FS].instrlen = 0;
      }
   }

   s[DR_VS].constoff = 0;
   s[DR_FS].constoff = s[DR_VS].constlen;
   s[DR_VS].instroff = 0;
   s[DR_FS].instroff = 64 - s[DR_FS].instrlen;
}

static uint32_t
dr_next_regid(uint32_t reg, uint32_t increment)
{
   return VALIDREG(reg) ? reg + increment : regid(63, 0);
}

static void
dr_set_interp_mode(uint32_t *vinterp, uint32_t loc,
                   enum a5xx_varying_interp_mode mode)
{
   vinterp[loc / 16] |= mode << ((loc % 16) * 2);
}

/* Returns the stride of the outputs of the VS in the VPC */
static uint32_t
dr_emit_program(struct dr_cmd_buffer *cmd, const struct dr_stage *s)
{
   const struct ir3_shader_variant *vs = s[DR_VS].v;
   const struct ir3_shader_variant *fs = s[DR_FS].v;
   struct dr_cs *cs = &cmd->cs;
   const enum a3xx_threadsize fssz =
      fs->info.double_threadsize ? FOUR_QUADS : TWO_QUADS;
   const uint8_t clip_mask = vs->clip_mask, cull_mask = vs->cull_mask;
   const uint8_t clip_cull_mask = clip_mask | cull_mask;

   const uint32_t vertex_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   const uint32_t instance_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);

   uint32_t color_regid[DR_MAX_RTS];
   for (uint32_t i = 0; i < DR_MAX_RTS; i++)
      color_regid[i] = ir3_find_output_regid(fs, FRAG_RESULT_DATA0 + i);

   const uint32_t samp_id_regid =
      ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   const uint32_t samp_mask_regid =
      ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
   const uint32_t face_regid =
      ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   const uint32_t coord_regid =
      ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
   const uint32_t zwcoord_regid = dr_next_regid(coord_regid, 2);
   uint32_t ij_regid[IJ_COUNT];
   for (uint32_t i = 0; i < IJ_COUNT; i++) {
      ij_regid[i] = ir3_find_sysval_regid(
         fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);
   }

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_VS_CONFIG, 5);
   dr_cs_emit(cs, A5XX_HLSQ_VS_CONFIG_CONSTOBJECTOFFSET(s[DR_VS].constoff) |
                  A5XX_HLSQ_VS_CONFIG_SHADEROBJOFFSET(s[DR_VS].instroff) |
                  A5XX_HLSQ_VS_CONFIG_ENABLED);
   dr_cs_emit(cs, A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET(s[DR_FS].constoff) |
                  A5XX_HLSQ_FS_CONFIG_SHADEROBJOFFSET(s[DR_FS].instroff) |
                  A5XX_HLSQ_FS_CONFIG_ENABLED);
   dr_cs_emit(cs, 0); /* HS */
   dr_cs_emit(cs, 0); /* DS */
   dr_cs_emit(cs, 0); /* GS */
   dr_cs_reg(cs, REG_A5XX_HLSQ_CS_CONFIG, 0);

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_VS_CNTL, 5);
   dr_cs_emit(cs, A5XX_HLSQ_VS_CNTL_INSTRLEN(s[DR_VS].instrlen) |
                  COND(vs->has_ssbo, A5XX_HLSQ_VS_CNTL_SSBO_ENABLE));
   dr_cs_emit(cs, A5XX_HLSQ_FS_CNTL_INSTRLEN(s[DR_FS].instrlen) |
                  COND(fs->has_ssbo, A5XX_HLSQ_FS_CNTL_SSBO_ENABLE));
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   dr_cs_pkt4(cs, REG_A5XX_SP_VS_CONFIG, 5);
   dr_cs_emit(cs, A5XX_SP_VS_CONFIG_CONSTOBJECTOFFSET(s[DR_VS].constoff) |
                  A5XX_SP_VS_CONFIG_SHADEROBJOFFSET(s[DR_VS].instroff) |
                  A5XX_SP_VS_CONFIG_ENABLED);
   dr_cs_emit(cs, A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET(s[DR_FS].constoff) |
                  A5XX_SP_FS_CONFIG_SHADEROBJOFFSET(s[DR_FS].instroff) |
                  A5XX_SP_FS_CONFIG_ENABLED);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);
   dr_cs_reg(cs, REG_A5XX_SP_CS_CONFIG, 0);

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_VS_CONSTLEN, 2);
   dr_cs_emit(cs, s[DR_VS].constlen);
   dr_cs_emit(cs, s[DR_VS].instrlen);
   dr_cs_pkt4(cs, REG_A5XX_HLSQ_FS_CONSTLEN, 2);
   dr_cs_emit(cs, s[DR_FS].constlen);
   dr_cs_emit(cs, s[DR_FS].instrlen);
   dr_cs_pkt4(cs, REG_A5XX_HLSQ_HS_CONSTLEN, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);
   dr_cs_pkt4(cs, REG_A5XX_HLSQ_DS_CONSTLEN, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);
   dr_cs_pkt4(cs, REG_A5XX_HLSQ_GS_CONSTLEN, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);
   dr_cs_pkt4(cs, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   dr_cs_reg(cs, REG_A5XX_SP_VS_CTRL_REG0,
             A5XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT(vs->info.max_half_reg + 1) |
             A5XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT(vs->info.max_reg + 1) |
             COND(s[DR_VS].instrlen, A5XX_SP_VS_CTRL_REG0_BUFFER) | 0x2 |
             A5XX_SP_VS_CTRL_REG0_BRANCHSTACK(ir3_shader_branchstack_hw(vs)));

   /* the linkage: a5xx puts the position and the point size last */
   struct ir3_shader_linkage l = { 0 };
   ir3_link_shaders(&l, vs, fs, true);

   const uint32_t pos_regid = ir3_find_output_regid(vs, VARYING_SLOT_POS);
   const uint32_t psize_regid = ir3_find_output_regid(vs, VARYING_SLOT_PSIZ);
   const uint32_t clip0_regid =
      ir3_find_output_regid(vs, VARYING_SLOT_CLIP_DIST0);
   const uint32_t clip1_regid =
      ir3_find_output_regid(vs, VARYING_SLOT_CLIP_DIST1);
   uint32_t varmask[4];
   memcpy(varmask, l.varmask, sizeof(varmask));
   uint8_t clip0_loc = l.clip0_loc, clip1_loc = l.clip1_loc;
   uint8_t psize_loc = ~0;
   const uint8_t pos_loc = l.max_loc;

   if (VALIDREG(pos_regid))
      ir3_link_add(&l, VARYING_SLOT_POS, pos_regid, 0xf, l.max_loc);
   if (VALIDREG(psize_regid)) {
      psize_loc = l.max_loc;
      ir3_link_add(&l, VARYING_SLOT_PSIZ, psize_regid, 0x1, l.max_loc);
   }
   if (clip0_loc == 0xff && VALIDREG(clip0_regid) && (clip_cull_mask & 0xf)) {
      clip0_loc = l.max_loc;
      ir3_link_add(&l, VARYING_SLOT_CLIP_DIST0, clip0_regid,
                   clip_cull_mask & 0xf, l.max_loc);
   }
   if (clip1_loc == 0xff && VALIDREG(clip1_regid) && (clip_cull_mask >> 4)) {
      clip1_loc = l.max_loc;
      ir3_link_add(&l, VARYING_SLOT_CLIP_DIST1, clip1_regid,
                   clip_cull_mask >> 4, l.max_loc);
   }

   dr_cs_pkt4(cs, REG_A5XX_VPC_VAR_DISABLE(0), 4);
   for (uint32_t i = 0; i < 4; i++)
      dr_cs_emit(cs, ~varmask[i]);

   /* no stream output */
   dr_cs_pkt7(cs, CP_CONTEXT_REG_BUNCH, 4);
   dr_cs_emit(cs, REG_A5XX_VPC_SO_MAPPING_WPTR);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, REG_A5XX_VPC_SO_BUF_CNTL);
   dr_cs_emit(cs, 0);

   for (uint32_t i = 0, j = 0; i < 16 && j < l.cnt; i++) {
      uint32_t reg = A5XX_SP_VS_OUT_REG_A_REGID(l.var[j].regid) |
                     A5XX_SP_VS_OUT_REG_A_COMPMASK(l.var[j].compmask);
      j++;
      reg |= A5XX_SP_VS_OUT_REG_B_REGID(l.var[j].regid) |
             A5XX_SP_VS_OUT_REG_B_COMPMASK(l.var[j].compmask);
      j++;
      dr_cs_reg(cs, REG_A5XX_SP_VS_OUT_REG(i), reg);
   }

   for (uint32_t i = 0, j = 0; i < 8 && j < l.cnt; i++, j += 4) {
      dr_cs_reg(cs, REG_A5XX_SP_VS_VPC_DST_REG(i),
                A5XX_SP_VS_VPC_DST_REG_OUTLOC0(l.var[j + 0].loc) |
                A5XX_SP_VS_VPC_DST_REG_OUTLOC1(l.var[j + 1].loc) |
                A5XX_SP_VS_VPC_DST_REG_OUTLOC2(l.var[j + 2].loc) |
                A5XX_SP_VS_VPC_DST_REG_OUTLOC3(l.var[j + 3].loc));
   }

   dr_emit_shader_obj(cs, s[DR_VS].shader, REG_A5XX_SP_VS_OBJ_START);
   if (s[DR_VS].instrlen)
      dr_emit_shader_load(cs, s[DR_VS].shader, SB4_VS_SHADER);

   dr_cs_reg(cs, REG_A5XX_PC_PRIM_VTX_CNTL,
             COND(vs->writes_psize, A5XX_PC_PRIM_VTX_CNTL_PSIZE));
   dr_cs_reg(cs, REG_A5XX_SP_PRIMITIVE_CNTL, A5XX_SP_PRIMITIVE_CNTL_VSOUT(l.cnt));
   dr_cs_reg(cs, REG_A5XX_VPC_CNTL_0,
             A5XX_VPC_CNTL_0_STRIDE_IN_VPC(l.max_loc) |
             COND(fs->total_in > 0, A5XX_VPC_CNTL_0_VARYING) | 0x10000);

   dr_emit_shader_obj(cs, s[DR_FS].shader, REG_A5XX_SP_FS_OBJ_START);

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_CONTROL_0_REG, 5);
   dr_cs_emit(cs, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(fssz) |
                  A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(TWO_QUADS) |
                  0x00000880);
   dr_cs_emit(cs, A5XX_HLSQ_CONTROL_1_REG_PRIMALLOCTHRESHOLD(63));
   dr_cs_emit(cs, A5XX_HLSQ_CONTROL_2_REG_FACEREGID(face_regid) |
                  A5XX_HLSQ_CONTROL_2_REG_SAMPLEID(samp_id_regid) |
                  A5XX_HLSQ_CONTROL_2_REG_SAMPLEMASK(samp_mask_regid) |
                  A5XX_HLSQ_CONTROL_2_REG_CENTERRHW(
                     ij_regid[IJ_PERSP_CENTER_RHW]));
   dr_cs_emit(cs,
              A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL(ij_regid[IJ_PERSP_PIXEL]) |
              A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL(ij_regid[IJ_LINEAR_PIXEL]) |
              A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(
                 ij_regid[IJ_PERSP_CENTROID]) |
              A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_CENTROID(
                 ij_regid[IJ_LINEAR_CENTROID]));
   dr_cs_emit(cs,
              A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID(coord_regid) |
              A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID(zwcoord_regid) |
              A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE(ij_regid[IJ_PERSP_SAMPLE]) |
              A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE(
                 ij_regid[IJ_LINEAR_SAMPLE]));

   dr_cs_reg(cs, REG_A5XX_SP_FS_CTRL_REG0,
             COND(fs->total_in > 0, A5XX_SP_FS_CTRL_REG0_VARYING) | 0x40002 |
             COND(s[DR_FS].instrlen, A5XX_SP_FS_CTRL_REG0_BUFFER) |
             A5XX_SP_FS_CTRL_REG0_THREADSIZE(fssz) |
             A5XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(fs->info.max_half_reg + 1) |
             A5XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(fs->info.max_reg + 1) |
             A5XX_SP_FS_CTRL_REG0_BRANCHSTACK(ir3_shader_branchstack_hw(fs)) |
             COND(fs->need_pixlod, A5XX_SP_FS_CTRL_REG0_PIXLODENABLE));

   dr_cs_reg(cs, REG_A5XX_VPC_GS_SIV_CNTL, 0x0000ffff);
   dr_cs_reg(cs, REG_A5XX_SP_SP_CNTL, 0x00000010);

   /* run for each sample: with the barycentrics at the samples, used or not
    * (the turnip of a5xx)
    */
   const bool persp_sample =
      VALIDREG(ij_regid[IJ_PERSP_SAMPLE]) || fs->sample_shading;

   const bool linear_pixel = VALIDREG(ij_regid[IJ_LINEAR_PIXEL]) ||
                             fs->fragcoord_compmask != 0 || fs->frag_face ||
                             VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW]);

   dr_cs_reg(cs, REG_A5XX_GRAS_CNTL,
             CONDREG(ij_regid[IJ_PERSP_PIXEL], A5XX_GRAS_CNTL_IJ_PERSP_PIXEL) |
             CONDREG(ij_regid[IJ_PERSP_CENTROID],
                     A5XX_GRAS_CNTL_IJ_PERSP_CENTROID) |
             COND(persp_sample, A5XX_GRAS_CNTL_IJ_PERSP_SAMPLE) |
             CONDREG(ij_regid[IJ_LINEAR_CENTROID],
                     A5XX_GRAS_CNTL_IJ_LINEAR_CENTROID) |
             CONDREG(ij_regid[IJ_LINEAR_SAMPLE], A5XX_GRAS_CNTL_IJ_LINEAR_SAMPLE) |
             COND(fs->fragcoord_compmask != 0,
                  A5XX_GRAS_CNTL_COORD_MASK(fs->fragcoord_compmask)) |
             COND(linear_pixel, A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL));

   dr_cs_pkt4(cs, REG_A5XX_RB_RENDER_CONTROL0, 2);
   dr_cs_emit(cs,
              CONDREG(ij_regid[IJ_PERSP_PIXEL],
                      A5XX_RB_RENDER_CONTROL0_IJ_PERSP_PIXEL) |
              CONDREG(ij_regid[IJ_PERSP_CENTROID],
                      A5XX_RB_RENDER_CONTROL0_IJ_PERSP_CENTROID) |
              COND(persp_sample, A5XX_RB_RENDER_CONTROL0_IJ_PERSP_SAMPLE) |
              CONDREG(ij_regid[IJ_LINEAR_CENTROID],
                      A5XX_RB_RENDER_CONTROL0_IJ_LINEAR_CENTROID) |
              CONDREG(ij_regid[IJ_LINEAR_SAMPLE],
                      A5XX_RB_RENDER_CONTROL0_IJ_LINEAR_SAMPLE) |
              COND(fs->fragcoord_compmask != 0,
                   A5XX_RB_RENDER_CONTROL0_COORD_MASK(fs->fragcoord_compmask)) |
              COND(linear_pixel, A5XX_RB_RENDER_CONTROL0_IJ_LINEAR_PIXEL));
   dr_cs_emit(cs,
              CONDREG(samp_mask_regid, A5XX_RB_RENDER_CONTROL1_SAMPLEMASK) |
              COND(fs->frag_face, A5XX_RB_RENDER_CONTROL1_FACENESS) |
              CONDREG(samp_id_regid, A5XX_RB_RENDER_CONTROL1_SAMPLEID) |
              CONDREG(ij_regid[IJ_PERSP_CENTER_RHW],
                      A5XX_RB_RENDER_CONTROL1_CENTERRHW) |
              COND(persp_sample || VALIDREG(ij_regid[IJ_LINEAR_SAMPLE]),
                   A5XX_RB_RENDER_CONTROL1_SAMPLEMODE(3)));

   dr_cs_pkt4(cs, REG_A5XX_SP_FS_OUTPUT_REG(0), 8);
   for (uint32_t i = 0; i < 8; i++) {
      dr_cs_emit(cs, A5XX_SP_FS_OUTPUT_REG_REGID(color_regid[i]) |
                     COND(color_regid[i] & HALF_REG_ID,
                          A5XX_SP_FS_OUTPUT_REG_HALF_PRECISION));
   }

   dr_cs_reg(cs, REG_A5XX_VPC_PACK,
             A5XX_VPC_PACK_NUMNONPOSVAR(pos_loc) |
             A5XX_VPC_PACK_PSIZELOC(psize_loc));

   /* the flat inputs, and the coordinates of the points */
   uint32_t vinterp[8] = { 0 }, vpsrepl[8] = { 0 };
   for (int j = -1; (j = ir3_next_varying(fs, j)) < (int)fs->inputs_count;) {
      const uint32_t compmask = fs->inputs[j].compmask;
      const uint32_t inloc = fs->inputs[j].inloc;
      const gl_varying_slot slot = fs->inputs[j].slot;

      if (slot == VARYING_SLOT_LAYER || slot == VARYING_SLOT_VIEWPORT) {
         if (ir3_find_output(vs, slot) < 0 && (compmask & 0x1))
            dr_set_interp_mode(vinterp, inloc, INTERP_ZERO);
         else
            dr_set_interp_mode(vinterp, inloc, INTERP_FLAT);
      } else if (fs->inputs[j].flat) {
         uint32_t loc = inloc;
         for (uint32_t i = 0; i < 4; i++) {
            if (compmask & (1 << i))
               dr_set_interp_mode(vinterp, loc++, INTERP_FLAT);
         }
      }

      if (slot == VARYING_SLOT_PNTC) {
         /* two bits each: 01 S, 10 T, 11 1 - T; the origin of Vulkan is
          * at the top, as T has it
          */
         const uint32_t mask = 0b1001;
         uint32_t loc = inloc;
         if (compmask & 0x1) {
            vpsrepl[loc / 16] |= ((mask >> 0) & 0x3) << ((loc % 16) * 2);
            loc++;
         }
         if (compmask & 0x2) {
            vpsrepl[loc / 16] |= ((mask >> 2) & 0x3) << ((loc % 16) * 2);
            loc++;
         }
         if (compmask & 0x4)
            dr_set_interp_mode(vinterp, loc++, INTERP_ZERO);
         if (compmask & 0x8)
            dr_set_interp_mode(vinterp, loc++, INTERP_ONE);
      }
   }

   dr_cs_pkt4(cs, REG_A5XX_VPC_VARYING_INTERP_MODE(0), 8);
   for (uint32_t i = 0; i < 8; i++)
      dr_cs_emit(cs, vinterp[i]);
   dr_cs_pkt4(cs, REG_A5XX_VPC_VARYING_PS_REPL_MODE(0), 8);
   for (uint32_t i = 0; i < 8; i++)
      dr_cs_emit(cs, vpsrepl[i]);

   dr_cs_reg(cs, REG_A5XX_GRAS_VS_CL_CNTL,
             A5XX_GRAS_VS_CL_CNTL_CLIP_MASK(clip_mask) |
             A5XX_GRAS_VS_CL_CNTL_CULL_MASK(cull_mask));
   dr_cs_reg(cs, REG_A5XX_VPC_CLIP_CNTL,
             A5XX_VPC_CLIP_CNTL_CLIP_MASK(clip_cull_mask) |
             A5XX_VPC_CLIP_CNTL_CLIP_DIST_03_LOC(clip0_loc) |
             A5XX_VPC_CLIP_CNTL_CLIP_DIST_47_LOC(clip1_loc));
   /* the cull distances too, as the stock driver has them: what is clipped
    * is wrong with 4 cull distances or more otherwise
    */
   dr_cs_reg(cs, REG_A5XX_PC_CLIP_CNTL,
             A5XX_PC_CLIP_CNTL_CLIP_MASK(clip_cull_mask));

   if (s[DR_FS].instrlen)
      dr_emit_shader_load(cs, s[DR_FS].shader, SB4_FS_SHADER);

   dr_cs_pkt4(cs, REG_A5XX_VFD_CONTROL_1, 5);
   dr_cs_emit(cs, A5XX_VFD_CONTROL_1_REGID4VTX(vertex_regid) |
                  A5XX_VFD_CONTROL_1_REGID4INST(instance_regid) | 0xfc0000);
   dr_cs_emit(cs, 0x0000fcfc); /* VFD_CONTROL_2 */
   dr_cs_emit(cs, 0x0000fcfc); /* VFD_CONTROL_3 */
   dr_cs_emit(cs, 0x000000fc); /* VFD_CONTROL_4 */
   dr_cs_emit(cs, 0x00000000); /* VFD_CONTROL_5 */

   return l.max_loc;
}

/*
 * The fixed function state
 */

static void
dr_emit_vertex_input(struct dr_cmd_buffer *cmd,
                     const struct ir3_shader_variant *vs)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   struct dr_cs *cs = &cmd->cs;
   uint32_t j = 0;

   for (uint32_t i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval || !vs->inputs[i].compmask)
         continue;

      const uint32_t loc = vs->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      if (!(vi->attributes_valid & BITFIELD_BIT(loc)))
         continue;

      const struct vk_vertex_attribute_state *attr = &vi->attributes[loc];
      const struct vk_vertex_binding_state *binding =
         &vi->bindings[attr->binding];
      const struct dr_vertex_buffer *vb = &cmd->state.vb[attr->binding];
      const enum pipe_format pfmt = vk_format_to_pipe_format(attr->format);
      const bool instanced =
         binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
      const uint64_t size = vb->size > attr->offset ? vb->size - attr->offset
                                                    : 0;

      dr_cs_pkt4(cs, REG_A5XX_VFD_FETCH(j), 4);
      dr_cs_emit_qw(cs, vb->iova + attr->offset);
      dr_cs_emit(cs, MIN2(size, UINT32_MAX));
      dr_cs_emit(cs, dyn->vi_binding_strides[attr->binding]);

      dr_cs_pkt4(cs, REG_A5XX_VFD_DECODE(j), 2);
      dr_cs_emit(cs, A5XX_VFD_DECODE_INSTR_IDX(j) |
                     A5XX_VFD_DECODE_INSTR_FORMAT(fd5_pipe2vtx(pfmt)) |
                     COND(instanced, A5XX_VFD_DECODE_INSTR_INSTANCED) |
                     A5XX_VFD_DECODE_INSTR_SWAP(fd5_pipe2swap(pfmt)) |
                     A5XX_VFD_DECODE_INSTR_UNK30 |
                     COND(!util_format_is_pure_integer(pfmt),
                          A5XX_VFD_DECODE_INSTR_FLOAT));
      dr_cs_emit(cs, instanced ? MAX2(binding->divisor, 1) : 1);

      dr_cs_reg(cs, REG_A5XX_VFD_DEST_CNTL(j),
                A5XX_VFD_DEST_CNTL_INSTR_WRITEMASK(vs->inputs[i].compmask) |
                A5XX_VFD_DEST_CNTL_INSTR_REGID(vs->inputs[i].regid));
      j++;
   }

   dr_cs_reg(cs, REG_A5XX_VFD_CONTROL_0, A5XX_VFD_CONTROL_0_VTXCNT(j));
}

enum pc_di_primtype
dr_primtype(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return DI_PT_POINTLIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return DI_PT_LINELIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return DI_PT_LINESTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return DI_PT_TRILIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return DI_PT_TRISTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return DI_PT_TRIFAN;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: return DI_PT_LINE_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return DI_PT_LINESTRIP_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      return DI_PT_TRI_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return DI_PT_TRISTRIP_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_META_RECT_LIST_MESA:
      return DI_PT_RECTLIST;
   default:
      UNREACHABLE("no tessellation");
   }
}

static bool
dr_topology_is_points_or_lines(VkPrimitiveTopology topology)
{
   return topology <= VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
          topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
          topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
}

static void
dr_emit_viewport_scissor(struct dr_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const VkViewport *vp = &dyn->vp.viewports[0];
   const VkRect2D *sc = &dyn->vp.scissors[0];
   const VkRect2D *area = &cmd->state.render.area;
   struct dr_cs *cs = &cmd->cs;

   /* the scissor within the render area */
   int32_t minx = MAX2(sc->offset.x, area->offset.x);
   int32_t miny = MAX2(sc->offset.y, area->offset.y);
   int32_t maxx = MIN2((int64_t)sc->offset.x + sc->extent.width,
                       (int64_t)area->offset.x + area->extent.width);
   int32_t maxy = MIN2((int64_t)sc->offset.y + sc->extent.height,
                       (int64_t)area->offset.y + area->extent.height);

   /* an empty one: the top left past the bottom right */
   if (maxx <= minx || maxy <= miny) {
      minx = miny = 1;
      maxx = maxy = 1;
   }

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0, 2);
   dr_cs_emit(cs, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X(minx) |
                  A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y(miny));
   dr_cs_emit(cs, A5XX_GRAS_SC_SCREEN_SCISSOR_BR_0_X(maxx - 1) |
                  A5XX_GRAS_SC_SCREEN_SCISSOR_BR_0_Y(maxy - 1));

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0, 2);
   dr_cs_emit(cs, A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_X(minx) |
                  A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_Y(miny));
   dr_cs_emit(cs, A5XX_GRAS_SC_VIEWPORT_SCISSOR_BR_0_X(maxx - 1) |
                  A5XX_GRAS_SC_VIEWPORT_SCISSOR_BR_0_Y(maxy - 1));

   float zscale = vp->maxDepth - vp->minDepth, zoffset = vp->minDepth;
   if (dyn->vp.depth_clip_negative_one_to_one) {
      zscale *= 0.5f;
      zoffset = (vp->minDepth + vp->maxDepth) * 0.5f;
   }

   const float xoffset = vp->x + vp->width / 2.0f;
   const float xscale = vp->width / 2.0f;
   const float yoffset = vp->y + vp->height / 2.0f;
   const float yscale = vp->height / 2.0f;

   dr_cs_pkt4(cs, REG_A5XX_GRAS_CL_VPORT_XOFFSET_0, 6);
   dr_cs_emit(cs, A5XX_GRAS_CL_VPORT_XOFFSET_0(xoffset));
   dr_cs_emit(cs, A5XX_GRAS_CL_VPORT_XSCALE_0(xscale));
   dr_cs_emit(cs, A5XX_GRAS_CL_VPORT_YOFFSET_0(yoffset));
   dr_cs_emit(cs, A5XX_GRAS_CL_VPORT_YSCALE_0(yscale));
   dr_cs_emit(cs, A5XX_GRAS_CL_VPORT_ZOFFSET_0(zoffset));
   dr_cs_emit(cs, A5XX_GRAS_CL_VPORT_ZSCALE_0(zscale));

   const float zmin = MIN2(vp->minDepth, vp->maxDepth);
   const float zmax = MAX2(vp->minDepth, vp->maxDepth);
   dr_cs_pkt4(cs, REG_A5XX_GRAS_CL_VIEWPORT_ZCLAMP_NEAR_0, 2);
   dr_cs_emit(cs, A5XX_GRAS_CL_VIEWPORT_ZCLAMP_NEAR_0(zmin));
   dr_cs_emit(cs, A5XX_GRAS_CL_VIEWPORT_ZCLAMP_FAR_0(zmax));
   dr_cs_pkt4(cs, REG_A5XX_RB_VIEWPORT_ZCLAMP_NEAR, 2);
   dr_cs_emit(cs, A5XX_RB_VIEWPORT_ZCLAMP_NEAR(zmin));
   dr_cs_emit(cs, A5XX_RB_VIEWPORT_ZCLAMP_FAR(zmax));

   /* the points and the lines are clipped by the guard band, not by the
    * viewport
    */
   const bool guardband =
      dr_topology_is_points_or_lines(dyn->ia.primitive_topology) ||
      dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL;
   const bool depth_clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);

   dr_cs_reg(cs, REG_A5XX_GRAS_CL_CNTL,
             COND(!dyn->vp.depth_clip_negative_one_to_one,
                  A5XX_GRAS_CL_CNTL_ZERO_GB_SCALE_Z) |
             COND(!depth_clip, A5XX_GRAS_CL_CNTL_ZNEAR_CLIP_DISABLE |
                                  A5XX_GRAS_CL_CNTL_ZFAR_CLIP_DISABLE) |
             COND(dyn->rs.depth_clamp_enable,
                  A5XX_GRAS_CL_CNTL_Z_CLAMP_ENABLE) |
             COND(guardband, A5XX_GRAS_CL_CNTL_VP_CLIP_CODE_IGNORE));

   dr_cs_reg(cs, REG_A5XX_GRAS_CL_GUARDBAND_CLIP_ADJ,
             COND(guardband,
                  A5XX_GRAS_CL_GUARDBAND_CLIP_ADJ_HORZ(
                     fd_calc_guardband(xoffset, xscale, false)) |
                  A5XX_GRAS_CL_GUARDBAND_CLIP_ADJ_VERT(
                     fd_calc_guardband(yoffset, yscale, false))));
}

static void
dr_emit_rasterizer(struct dr_cmd_buffer *cmd,
                   const struct ir3_shader_variant *vs, uint32_t max_loc,
                   bool indexed)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct dr_cs *cs = &cmd->cs;
   const enum adreno_pa_su_sc_draw polymode =
      dyn->rs.polygon_mode == VK_POLYGON_MODE_POINT ? PC_DRAW_POINTS :
      dyn->rs.polygon_mode == VK_POLYGON_MODE_LINE  ? PC_DRAW_LINES :
                                                      PC_DRAW_TRIANGLES;

   dr_cs_reg(cs, REG_A5XX_GRAS_SU_CNTL,
             A5XX_GRAS_SU_CNTL_LINEHALFWIDTH(dyn->rs.line.width / 2.0f) |
             COND(dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT,
                  A5XX_GRAS_SU_CNTL_CULL_FRONT) |
             COND(dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT,
                  A5XX_GRAS_SU_CNTL_CULL_BACK) |
             COND(dyn->rs.front_face == VK_FRONT_FACE_CLOCKWISE,
                  A5XX_GRAS_SU_CNTL_FRONT_CW) |
             COND(dyn->rs.depth_bias.enable, A5XX_GRAS_SU_CNTL_POLY_OFFSET) |
             A5XX_GRAS_SU_CNTL_LINE_MODE(
                dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_KHR
                   ? RECTANGULAR : BRESENHAM));

   const bool lines =
      dr_topology_is_points_or_lines(dyn->ia.primitive_topology)
         ? dyn->ia.primitive_topology > VK_PRIMITIVE_TOPOLOGY_POINT_LIST
         : polymode == PC_DRAW_LINES;
   const struct dr_render_state *r = &cmd->state.render;
   dr_emit_msaa_lines(cs,
                      r->no_attachments
                         ? MAX2(dyn->ms.rasterization_samples, 1)
                         : r->samples,
                      lines && dyn->rs.line.mode ==
                                  VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR);

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SU_POINT_MINMAX, 2);
   dr_cs_emit(cs, A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                  A5XX_GRAS_SU_POINT_MINMAX_MAX(vs->writes_psize ? 4092.0f
                                                                 : 1.0f));
   dr_cs_emit(cs, A5XX_GRAS_SU_POINT_SIZE(1.0f));

   /* of D16 the hardware wraps a bias of a depth of more than 1 (2 is
    * none): one of 1 is all of the range, and more, clamped, the same
    * (dEQP-VK.draw.*.depth_clamp.d16_unorm_depth_bias_clamp_input_positive)
    */
   float units = dyn->rs.depth_bias.constant_factor;
   if (cmd->state.render.depth_format == VK_FORMAT_D16_UNORM)
      units = CLAMP(units, -65536.0f, 65536.0f);

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SU_POLY_OFFSET_SCALE, 3);
   dr_cs_emit(cs, A5XX_GRAS_SU_POLY_OFFSET_SCALE(dyn->rs.depth_bias.slope_factor));
   dr_cs_emit(cs, A5XX_GRAS_SU_POLY_OFFSET_OFFSET(units));
   dr_cs_emit(cs, A5XX_GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(dyn->rs.depth_bias.clamp));

   dr_cs_reg(cs, REG_A5XX_PC_RASTER_CNTL,
             A5XX_PC_RASTER_CNTL_POLYMODE_FRONT_PTYPE(polymode) |
             A5XX_PC_RASTER_CNTL_POLYMODE_BACK_PTYPE(polymode) |
             COND(polymode != PC_DRAW_TRIANGLES,
                  A5XX_PC_RASTER_CNTL_POLYMODE_ENABLE));

   dr_cs_reg(cs, REG_A5XX_PC_PRIMITIVE_CNTL,
             COND(dyn->rs.provoking_vertex ==
                     VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT,
                  A5XX_PC_PRIMITIVE_CNTL_PROVOKING_VTX_LAST) |
             A5XX_PC_PRIMITIVE_CNTL_STRIDE_IN_VPC(max_loc) |
             COND(dyn->ia.primitive_restart_enable && indexed,
                  A5XX_PC_PRIMITIVE_CNTL_PRIMITIVE_RESTART));

   /* the restart index of the type of the index buffer */
   if (indexed) {
      dr_cs_reg(cs, REG_A5XX_PC_RESTART_INDEX,
                cmd->state.index_bytes == 4 ? 0xffffffff :
                cmd->state.index_bytes == 2 ? 0xffff : 0xff);
   }
}

static uint32_t
dr_stencil_control(const struct vk_stencil_test_face_state *front,
                   const struct vk_stencil_test_face_state *back)
{
   /* the compare and stencil ops of Vulkan and of the RB are in the same
    * order
    */
   return A5XX_RB_STENCIL_CONTROL_STENCIL_READ |
          A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE |
          A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE_BF |
          A5XX_RB_STENCIL_CONTROL_FUNC(front->op.compare) |
          A5XX_RB_STENCIL_CONTROL_FAIL(front->op.fail) |
          A5XX_RB_STENCIL_CONTROL_ZPASS(front->op.pass) |
          A5XX_RB_STENCIL_CONTROL_ZFAIL(front->op.depth_fail) |
          A5XX_RB_STENCIL_CONTROL_FUNC_BF(back->op.compare) |
          A5XX_RB_STENCIL_CONTROL_FAIL_BF(back->op.fail) |
          A5XX_RB_STENCIL_CONTROL_ZPASS_BF(back->op.pass) |
          A5XX_RB_STENCIL_CONTROL_ZFAIL_BF(back->op.depth_fail);
}

static void
dr_emit_depth_stencil(struct dr_cmd_buffer *cmd,
                      const struct ir3_shader_variant *fs)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;
   const bool depth_test =
      r->depth_format != VK_FORMAT_UNDEFINED && dyn->ds.depth.test_enable;
   const bool stencil_test =
      r->stencil_format != VK_FORMAT_UNDEFINED && dyn->ds.stencil.test_enable;
   /* the tests after the shader, when it decides what is covered */
   const bool late_z = fs->no_earlyz ||
                       (!fs->fs.early_fragment_tests &&
                        (fs->has_kill || fs->writes_pos || fs->writes_smask ||
                         dyn->ms.alpha_to_coverage_enable));
   /* the late mode of its own when the shader reads gl_FragCoord, whose w
    * comes out 0 otherwise (the turnip of a5xx)
    */
   const enum a5xx_ztest_mode z_mode =
      !late_z ? A5XX_EARLY_Z
      : fs->fragcoord_compmask ? A5XX_LATE_Z_FRAGCOORD : A5XX_LATE_Z;

   dr_cs_reg(cs, REG_A5XX_RB_ALPHA_CONTROL, 0);

   dr_cs_reg(cs, REG_A5XX_RB_STENCIL_CONTROL,
             stencil_test ? dr_stencil_control(&dyn->ds.stencil.front,
                                               &dyn->ds.stencil.back)
                          : 0);

   dr_cs_pkt4(cs, REG_A5XX_RB_STENCILREFMASK, 2);
   dr_cs_emit(cs, A5XX_RB_STENCILREFMASK_STENCILWRITEMASK(
                     dyn->ds.stencil.front.write_mask) |
                  A5XX_RB_STENCILREFMASK_STENCILMASK(
                     dyn->ds.stencil.front.compare_mask) |
                  A5XX_RB_STENCILREFMASK_STENCILREF(
                     dyn->ds.stencil.front.reference));
   dr_cs_emit(cs, A5XX_RB_STENCILREFMASK_BF_STENCILWRITEMASK(
                     dyn->ds.stencil.back.write_mask) |
                  A5XX_RB_STENCILREFMASK_BF_STENCILMASK(
                     dyn->ds.stencil.back.compare_mask) |
                  A5XX_RB_STENCILREFMASK_BF_STENCILREF(
                     dyn->ds.stencil.back.reference));

   dr_cs_reg(cs, REG_A5XX_RB_DEPTH_CNTL,
             A5XX_RB_DEPTH_CNTL_ZFUNC(dyn->ds.depth.compare_op) |
             COND(depth_test, A5XX_RB_DEPTH_CNTL_Z_TEST_ENABLE |
                                 A5XX_RB_DEPTH_CNTL_Z_READ_ENABLE) |
             COND(depth_test && dyn->ds.depth.write_enable,
                  A5XX_RB_DEPTH_CNTL_Z_WRITE_ENABLE) |
             COND(dyn->rs.depth_clamp_enable,
                  A5XX_RB_DEPTH_CNTL_Z_CLAMP_ENABLE));

   dr_cs_reg(cs, REG_A5XX_RB_DEPTH_PLANE_CNTL,
             A5XX_RB_DEPTH_PLANE_CNTL_Z_MODE(z_mode));
   dr_cs_reg(cs, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL,
             A5XX_GRAS_SU_DEPTH_PLANE_CNTL_Z_MODE(z_mode));
}

enum adreno_rb_blend_factor
dr_blend_factor(VkBlendFactor factor)
{
   switch (factor) {
   case VK_BLEND_FACTOR_ZERO: return FACTOR_ZERO;
   case VK_BLEND_FACTOR_ONE: return FACTOR_ONE;
   case VK_BLEND_FACTOR_SRC_COLOR: return FACTOR_SRC_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return FACTOR_ONE_MINUS_SRC_COLOR;
   case VK_BLEND_FACTOR_DST_COLOR: return FACTOR_DST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return FACTOR_ONE_MINUS_DST_COLOR;
   case VK_BLEND_FACTOR_SRC_ALPHA: return FACTOR_SRC_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return FACTOR_ONE_MINUS_SRC_ALPHA;
   case VK_BLEND_FACTOR_DST_ALPHA: return FACTOR_DST_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return FACTOR_ONE_MINUS_DST_ALPHA;
   case VK_BLEND_FACTOR_CONSTANT_COLOR: return FACTOR_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR:
      return FACTOR_ONE_MINUS_CONSTANT_COLOR;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA: return FACTOR_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA:
      return FACTOR_ONE_MINUS_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return FACTOR_SRC_ALPHA_SATURATE;
   case VK_BLEND_FACTOR_SRC1_COLOR: return FACTOR_SRC1_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: return FACTOR_ONE_MINUS_SRC1_COLOR;
   case VK_BLEND_FACTOR_SRC1_ALPHA: return FACTOR_SRC1_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return FACTOR_ONE_MINUS_SRC1_ALPHA;
   default: UNREACHABLE("blend factor");
   }
}

enum a3xx_rop_code
dr_rop(VkLogicOp op)
{
   switch (op) {
   case VK_LOGIC_OP_CLEAR: return ROP_CLEAR;
   case VK_LOGIC_OP_AND: return ROP_AND;
   case VK_LOGIC_OP_AND_REVERSE: return ROP_AND_REVERSE;
   case VK_LOGIC_OP_COPY: return ROP_COPY;
   case VK_LOGIC_OP_AND_INVERTED: return ROP_AND_INVERTED;
   case VK_LOGIC_OP_NO_OP: return ROP_NOOP;
   case VK_LOGIC_OP_XOR: return ROP_XOR;
   case VK_LOGIC_OP_OR: return ROP_OR;
   case VK_LOGIC_OP_NOR: return ROP_NOR;
   case VK_LOGIC_OP_EQUIVALENT: return ROP_EQUIV;
   case VK_LOGIC_OP_INVERT: return ROP_INVERT;
   case VK_LOGIC_OP_OR_REVERSE: return ROP_OR_REVERSE;
   case VK_LOGIC_OP_COPY_INVERTED: return ROP_COPY_INVERTED;
   case VK_LOGIC_OP_OR_INVERTED: return ROP_OR_INVERTED;
   case VK_LOGIC_OP_NAND: return ROP_NAND;
   case VK_LOGIC_OP_SET: return ROP_SET;
   default: UNREACHABLE("logic op");
   }
}

/* whether the result of the logic op depends on what is there */
bool
dr_rop_reads_dst(VkLogicOp op)
{
   return op != VK_LOGIC_OP_CLEAR && op != VK_LOGIC_OP_COPY &&
          op != VK_LOGIC_OP_COPY_INVERTED && op != VK_LOGIC_OP_SET;
}

static void
dr_emit_blend(struct dr_cmd_buffer *cmd, const struct ir3_shader_variant *fs)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;
   const bool dual_src = fs->dual_src_blend;
   uint32_t nr = dyn->rs.rasterizer_discard_enable ? 0 : r->color_count;
   uint32_t mrt_blend = 0, mrt_comp = 0;

   if (dual_src && nr)
      nr = MAX2(nr, 2);
   /* the coverage of the alpha of the output of location 0, which needs it
    * out of the shader even without an attachment to draw to
    */
   if (dyn->ms.alpha_to_coverage_enable &&
       !dyn->rs.rasterizer_discard_enable)
      nr = MAX2(nr, 1);

   for (uint32_t i = 0; i < DR_MAX_RTS; i++) {
      const struct vk_color_blend_attachment_state *att =
         &dyn->cb.attachments[i];
      uint32_t control = 0, blend_control = 0;
      /* the output of the FS the attachment takes, see
       * vkCmdSetRenderingAttachmentLocations()
       */
      const uint8_t loc = dyn->cal.color_map[i];

      if (i < r->color_count && r->color_format[i] != VK_FORMAT_UNDEFINED &&
          loc != MESA_VK_ATTACHMENT_UNUSED &&
          VALIDREG(ir3_find_output_regid(fs, FRAG_RESULT_DATA0 + loc))) {
         const enum pipe_format format =
            vk_format_to_pipe_format(r->color_format[i]);
         const bool logic_op = dyn->cb.logic_op_enable &&
                               !util_format_is_float(format) &&
                               !util_format_is_srgb(format);
         const uint32_t write_mask =
            (dyn->cb.color_write_enables & BITFIELD_BIT(i)) ? att->write_mask
                                                           : 0;

         blend_control =
            A5XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR(
               dr_blend_factor(att->src_color_blend_factor)) |
            A5XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE(att->color_blend_op) |
            A5XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR(
               dr_blend_factor(att->dst_color_blend_factor)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR(
               dr_blend_factor(att->src_alpha_blend_factor)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE(att->alpha_blend_op) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR(
               dr_blend_factor(att->dst_alpha_blend_factor));

         control = A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE(write_mask) |
                   A5XX_RB_MRT_CONTROL_ROP_CODE(
                      logic_op ? dr_rop(dyn->cb.logic_op) : ROP_COPY) |
                   COND(logic_op, A5XX_RB_MRT_CONTROL_ROP_ENABLE);

         if (att->blend_enable && !dyn->cb.logic_op_enable &&
             !util_format_is_pure_integer(format)) {
            control |= A5XX_RB_MRT_CONTROL_BLEND |
                       COND(util_format_has_alpha(format),
                            A5XX_RB_MRT_CONTROL_BLEND2);
            mrt_blend |= BITFIELD_BIT(i);
         }
         if (logic_op && dr_rop_reads_dst(dyn->cb.logic_op))
            mrt_blend |= BITFIELD_BIT(i);

         mrt_comp |= 0xf << (i * 4);
      }

      dr_cs_reg(cs, REG_A5XX_RB_MRT_CONTROL(i), control);
      dr_cs_reg(cs, REG_A5XX_RB_MRT_BLEND_CONTROL(i), blend_control);
   }

   if (dual_src)
      mrt_comp |= 0xf << 4;

   dr_cs_reg(cs, REG_A5XX_RB_RENDER_COMPONENTS, mrt_comp);

   dr_cs_reg(cs, REG_A5XX_SP_BLEND_CNTL,
             A5XX_SP_BLEND_CNTL_ENABLE_BLEND(mrt_blend) | A5XX_SP_BLEND_CNTL_UNK8 |
             COND(dual_src, A5XX_SP_BLEND_CNTL_DUAL_COLOR_IN_ENABLE) |
             COND(dyn->ms.alpha_to_coverage_enable,
                  A5XX_SP_BLEND_CNTL_ALPHA_TO_COVERAGE));

   dr_cs_reg(cs, REG_A5XX_RB_BLEND_CNTL,
             A5XX_RB_BLEND_CNTL_ENABLE_BLEND(mrt_blend) |
             COND(dyn->ms.alpha_to_coverage_enable,
                  A5XX_RB_BLEND_CNTL_ALPHA_TO_COVERAGE) |
             COND(dyn->ms.alpha_to_one_enable,
                  A5XX_RB_BLEND_CNTL_ALPHA_TO_ONE) |
             COND(dual_src, A5XX_RB_BLEND_CNTL_DUAL_COLOR_IN_ENABLE) |
             A5XX_RB_BLEND_CNTL_INDEPENDENT_BLEND |
             A5XX_RB_BLEND_CNTL_SAMPLE_MASK(dyn->ms.sample_mask & 0xffff));

   const float *bc = dyn->cb.blend_constants;
   dr_cs_pkt4(cs, REG_A5XX_RB_BLEND_RED, 8);
   for (uint32_t i = 0; i < 4; i++) {
      /* RED, GREEN, BLUE and ALPHA have their fields in the same places */
      dr_cs_emit(cs, A5XX_RB_BLEND_RED_FLOAT(bc[i]) |
                     A5XX_RB_BLEND_RED_UINT(CLAMP(bc[i], 0.f, 1.f) * 0xff) |
                     A5XX_RB_BLEND_RED_SINT(
                        (int32_t)(CLAMP(bc[i], -1.f, 1.f) * 0x7f)));
      dr_cs_emit(cs, A5XX_RB_BLEND_RED_F32(bc[i]));
   }

   const uint32_t posz_regid = ir3_find_output_regid(fs, FRAG_RESULT_DEPTH);
   const uint32_t smask_regid =
      ir3_find_output_regid(fs, FRAG_RESULT_SAMPLE_MASK);

   dr_cs_reg(cs, REG_A5XX_RB_FS_OUTPUT_CNTL,
             A5XX_RB_FS_OUTPUT_CNTL_MRT(nr) |
             COND(dual_src, A5XX_RB_FS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE) |
             COND(fs->writes_pos, A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_Z) |
             COND(VALIDREG(smask_regid),
                  A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK));
   dr_cs_reg(cs, REG_A5XX_SP_FS_OUTPUT_CNTL,
             A5XX_SP_FS_OUTPUT_CNTL_MRT(nr) |
             COND(dual_src, A5XX_SP_FS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE) |
             A5XX_SP_FS_OUTPUT_CNTL_DEPTH_REGID(posz_regid) |
             A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID(smask_regid));
}

/* The vec4s of the driver params the VS reads, 0 for none */
static uint32_t
dr_vs_params_vec4(const struct ir3_shader_variant *vs, uint32_t *offset)
{
   const struct ir3_const_state *const_state = ir3_const_state(vs);

   *offset = const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
   if (!const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4 ||
       *offset >= vs->constlen)
      return 0;
   return MIN2(2, vs->constlen - *offset);
}

/* Whether the view is the one the primary set: of a secondary within a
 * render pass of multiview, which it executes once for each view
 */
static bool
dr_view_of_primary(const struct dr_cmd_buffer *cmd)
{
   return cmd->state.render.inherited && cmd->state.render.view_mask;
}

/* Loads the driver params of params_iova, which the CP wrote to, with the
 * view of the primary
 */
static void
dr_load_vs_params(struct dr_cmd_buffer *cmd, uint32_t offset, uint32_t vec4s,
                  uint64_t params_iova)
{
   struct dr_cs *cs = &cmd->cs;

   if (dr_view_of_primary(cmd)) {
      dr_cs_pkt7(cs, CP_MEM_TO_MEM, 5);
      dr_cs_emit(cs, 0);
      dr_cs_emit_qw(cs, params_iova + IR3_DP_VS(view_index) * 4);
      dr_cs_emit_qw(cs, dr_global_iova(cs->dev, view));
   }

   /* what the CP wrote, past the cache: the line may be there of the params
    * of another draw, or of these for the view before
    */
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   dr_emit_flushes(cs, cs->dev, DR_INVALIDATE_CACHE | DR_WAIT_FOR_IDLE);

   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(offset) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(SB4_VS_SHADER) |
                  CP_LOAD_STATE4_0_NUM_UNIT(vec4s));
   dr_cs_emit_qw(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) | params_iova);
}

/* What the VS reads of the draw */
static void
dr_emit_vs_params(struct dr_cmd_buffer *cmd, const struct ir3_shader_variant *vs,
                  uint32_t draw_id, uint32_t vertex_base, uint32_t first_instance,
                  bool indexed, uint32_t view)
{
   struct dr_cs *cs = &cmd->cs;
   uint32_t offset;
   const uint32_t vec4s = dr_vs_params_vec4(vs, &offset);

   if (!vec4s)
      return;

   uint32_t params[8] = { 0 };
   params[IR3_DP_VS(draw_id)] = draw_id;
   params[IR3_DP_VS(vtxid_base)] = vertex_base;
   params[IR3_DP_VS(instid_base)] = first_instance;
   params[IR3_DP_VS(vtxcnt_max)] = 0;
   params[IR3_DP_VS(is_indexed_draw)] = indexed ? ~0u : 0;
   params[IR3_DP_VS(view_index)] = view;

   if (dr_view_of_primary(cmd)) {
      uint64_t params_iova;
      uint32_t *mem = dr_cmd_alloc(cmd, sizeof(params), 16, &params_iova);
      if (!mem)
         return;
      memcpy(mem, params, sizeof(params));
      dr_load_vs_params(cmd, offset, vec4s, params_iova);
      return;
   }

   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3 + vec4s * 4);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(offset) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(SB4_VS_SHADER) |
                  CP_LOAD_STATE4_0_NUM_UNIT(vec4s));
   dr_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   dr_cs_emit(cs, 0);
   for (uint32_t i = 0; i < vec4s * 4; i++)
      dr_cs_emit(cs, params[i]);
}

/* The draw state group of the baked programs */
#define DR_GROUP_PROGRAM 1

DEBUG_GET_ONCE_BOOL_OPTION(nobake, "DORAJI_NOBAKE", false)

/* The program of the two shaders, baked the first time they draw together,
 * NULL when it is not (more vertex shaders than the fragment shader keeps
 * programs for)
 */
static const struct dr_baked_program *
dr_bake_program(struct dr_cmd_buffer *cmd, const struct dr_stage *s)
{
   struct dr_shader *fs = (struct dr_shader *)s[DR_FS].shader;
   const uint64_t vs = s[DR_VS].shader->serial;

   if (debug_get_option_nobake())
      return NULL;

   const uint32_t count = p_atomic_read(&fs->baked_count);
   for (uint32_t i = 0; i < count; i++) {
      if (fs->baked[i].vs == vs)
         return &fs->baked[i];
   }

   const struct dr_baked_program *baked = NULL;
   simple_mtx_lock(&fs->bake_mutex);
   for (uint32_t i = 0; i < fs->baked_count; i++) {
      if (fs->baked[i].vs == vs)
         baked = &fs->baked[i];
   }
   if (!baked && fs->baked_count < DR_BAKED_PROGRAMS) {
      /* written into memory of the stack: a stream of no chunks, which
       * reserves no more than there is
       */
      uint32_t buf[DR_BAKED_PROGRAM_DW + 64];
      const struct dr_cs saved = cmd->cs;
      cmd->cs = (struct dr_cs) {
         .dev = saved.dev,
         .cur = buf,
         .end = buf + ARRAY_SIZE(buf),
         .status = VK_INCOMPLETE,
      };
      const uint32_t max_loc = dr_emit_program(cmd, s);
      const uint32_t size_dw = cmd->cs.cur - buf;
      cmd->cs = saved;

      if (size_dw <= DR_BAKED_PROGRAM_DW) {
         const uint32_t n = fs->baked_count;
         memcpy((uint8_t *)fs->map + fs->baked_offset +
                   n * DR_BAKED_PROGRAM_DW * 4,
                buf, size_dw * 4);
         fs->baked[n] = (struct dr_baked_program) {
            .vs = vs,
            .size_dw = size_dw,
            .max_loc = max_loc,
         };
         p_atomic_set(&fs->baked_count, n + 1);
         baked = &fs->baked[n];
      }
   }
   simple_mtx_unlock(&fs->bake_mutex);

   return baked;
}

/* The program: what the shaders read and how the stages link, by the draw
 * state group of the baked program (the CP writes it at the next draw), or
 * inline
 */
static uint32_t
dr_emit_program_baked(struct dr_cmd_buffer *cmd, const struct dr_stage *s)
{
   const struct dr_baked_program *baked = dr_bake_program(cmd, s);
   struct dr_cs *cs = &cmd->cs;

   if (baked) {
      const struct dr_shader *fs = s[DR_FS].shader;
      const uint32_t n = baked - fs->baked;

      dr_cs_pkt7(cs, CP_SET_DRAW_STATE, 3);
      dr_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(baked->size_dw) |
                     CP_SET_DRAW_STATE__0_LOAD_IMMED |
                     CP_SET_DRAW_STATE__0_GROUP_ID(DR_GROUP_PROGRAM));
      dr_cs_emit_qw(cs, fs->iova + fs->baked_offset +
                           n * DR_BAKED_PROGRAM_DW * 4);
      return baked->max_loc;
   }

   /* not the program of a group before, at the next draw */
   dr_cs_pkt7(cs, CP_SET_DRAW_STATE, 3);
   dr_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                  CP_SET_DRAW_STATE__0_DISABLE |
                  CP_SET_DRAW_STATE__0_GROUP_ID(DR_GROUP_PROGRAM));
   dr_cs_emit_qw(cs, 0);
   return dr_emit_program(cmd, s);
}

/* The state of a draw, written out when anything of it changed */
static bool
dr_draw_state(struct dr_cmd_buffer *cmd, bool indexed)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct dr_cs *cs = &cmd->cs;

   if (!cmd->state.shaders[MESA_SHADER_VERTEX] || !cmd->state.render.active)
      return false;

   for (unsigned i = 0; i <= MESA_SHADER_FRAGMENT; i++) {
      if (cmd->state.shaders[i] && cmd->state.shaders[i]->variant->writes_memory)
         cmd->state.uche_written = true;
   }
   /* what the vertex shaders store, stored again for each tile in GMEM */
   if (cmd->state.shaders[MESA_SHADER_VERTEX]->variant->writes_memory)
      cmd->state.render.no_gmem = true;

   /* the colour attachments it may read, drawn into copies */
   if (cmd->state.shaders[MESA_SHADER_FRAGMENT] &&
       cmd->state.shaders[MESA_SHADER_FRAGMENT]->reads_input_attachments)
      dr_feedback_begin(cmd);

   dr_lrz_draw(cmd, cmd->state.shaders[MESA_SHADER_FRAGMENT]
                       ? cmd->state.shaders[MESA_SHADER_FRAGMENT]->variant
                       : cmd->cs.dev->empty_fs->variant);

   if (!cmd->state.dirty && BITSET_IS_EMPTY(dyn->dirty) &&
       indexed == cmd->state.indexed)
      return true;

   struct dr_stage s[DR_STAGES];
   dr_setup_stages(cmd, s);

   /* nothing still running reads what is written over */
   dr_cs_wfi(cs);

   /* what the HLSQ had loaded dropped, before what follows loads it: not in
    * the program, which the CP writes at the draw, after those loads
    */
   dr_cs_reg(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 0x020fffff);
   const uint32_t max_loc = dr_emit_program_baked(cmd, s);

   /* the outputs of the FS to the attachments at the locations
    * vkCmdSetRenderingAttachmentLocations() put them: after the program,
    * which has them in order
    */
   if (!vk_color_attachment_location_state_is_identity(&dyn->cal)) {
      dr_cs_pkt4(cs, REG_A5XX_SP_FS_OUTPUT_REG(0), DR_MAX_RTS);
      for (uint32_t i = 0; i < DR_MAX_RTS; i++) {
         const uint8_t loc = dyn->cal.color_map[i];
         const uint32_t out = loc == MESA_VK_ATTACHMENT_UNUSED
            ? regid(63, 0)
            : ir3_find_output_regid(s[DR_FS].v, FRAG_RESULT_DATA0 + loc);
         dr_cs_emit(cs, A5XX_SP_FS_OUTPUT_REG_REGID(out) |
                        COND(out & HALF_REG_ID,
                             A5XX_SP_FS_OUTPUT_REG_HALF_PRECISION));
      }
   }

   dr_emit_viewport_scissor(cmd);
   dr_emit_rasterizer(cmd, s[DR_VS].v, max_loc, indexed);
   dr_emit_depth_stencil(cmd, s[DR_FS].v);
   dr_emit_blend(cmd, s[DR_FS].v);
   dr_emit_vertex_input(cmd, s[DR_VS].v);

   /* the border colours of the samplers of both stages, the VS first */
   const uint32_t vs_samp = s[DR_VS].shader->slots.count[DR_SLOT_SAMP];
   const uint32_t fs_samp = s[DR_FS].shader->slots.count[DR_SLOT_SAMP];
   uint64_t bcolor_iova;
   struct dr_bcolor *bcolor =
      dr_cmd_alloc(cmd, MAX2(vs_samp + fs_samp, 1) * sizeof(struct dr_bcolor),
                   128, &bcolor_iova);
   if (!bcolor)
      return false;
   dr_cs_pkt4(cs, REG_A5XX_TPL1_GFX_BORDER_COLOR_BASE, 2);
   dr_cs_emit_qw(cs, bcolor_iova);

   /* after the program, which drops what was loaded before it */
   dr_emit_shader_state(cmd, s[DR_VS].shader, bcolor, 0);
   dr_emit_shader_state(cmd, s[DR_FS].shader, bcolor + vs_samp, vs_samp);
   dr_cs_reg(cs, REG_A5XX_TPL1_CS_TEX_COUNT, 0);

   cmd->state.dirty = 0;
   cmd->state.indexed = indexed;
   vk_dynamic_graphics_state_clear_dirty(dyn);
   return true;
}

static enum a4xx_index_size
dr_index_size(uint32_t bytes)
{
   return bytes == 4 ? INDEX4_SIZE_32_BIT :
          bytes == 2 ? INDEX4_SIZE_16_BIT : INDEX4_SIZE_8_BIT;
}

/* The views the draws are for: of a render pass of no multiview, the one */
static uint32_t
dr_view_mask(const struct dr_cmd_buffer *cmd)
{
   if (dr_view_of_primary(cmd) || !cmd->state.render.view_mask)
      return 1;
   return cmd->state.render.view_mask;
}

/* The render targets to the layers of the view */
void
dr_cmd_set_view(struct dr_cmd_buffer *cmd, uint32_t view)
{
   struct dr_render_state *r = &cmd->state.render;

   if (!r->view_mask || r->view == view || dr_view_of_primary(cmd))
      return;

   /* what was drawn to the layers before is out of the CCU */
   dr_emit_flushes(&cmd->cs, cmd->cs.dev,
                   DR_FLUSH_CCU_COLOR | DR_FLUSH_CCU_DEPTH | DR_WAIT_FOR_IDLE);
   r->view = view;
   dr_emit_mrt(cmd, false);
   dr_emit_zs(cmd, false);
}

/* The render targets to a layer of a layered rendering, for the draws of
 * vk_meta: a5xx has no gl_Layer from the VS, so a layered draw is one draw
 * a layer with its targets moved to it
 */
void
dr_cmd_set_layer(struct dr_cmd_buffer *cmd, uint32_t layer)
{
   struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;

   if (r->view_mask || r->view == layer)
      return;

   if (cs->dev->pdev->info->chip == 3) {
      dr_a3xx_cmd_set_layer(cmd, layer);
      return;
   }

   /* a secondary knows not the targets: the primary wrote their bases for
    * each layer, see dr_cmd_write_layer_bases()
    */
   if (r->inherited) {
      if (layer >= DR_LAYER_BASES)
         return;
      dr_emit_flushes(cs, cs->dev, DR_FLUSH_CCU_COLOR | DR_FLUSH_CCU_DEPTH |
                                   DR_WAIT_FOR_IDLE);
      r->view = layer;
      const uint64_t bases = dr_global_iova(cs->dev, layer_base) +
                             layer * sizeof(((struct dr_global *)0)->layer_base[0]);
      for (uint32_t i = 0; i <= DR_LAYER_BASE_RTS; i++) {
         dr_cs_pkt7(cs, CP_MEM_TO_REG, 3);
         dr_cs_emit(cs, CP_MEM_TO_REG_0_REG(i < DR_LAYER_BASE_RTS
                                               ? REG_A5XX_RB_MRT_BASE(i)
                                               : REG_A5XX_RB_DEPTH_BUFFER_BASE) |
                        CP_MEM_TO_REG_0_CNT(2));
         dr_cs_emit_qw(cs, bases + i * sizeof(uint64_t));
      }
      return;
   }

   dr_emit_flushes(cs, cs->dev,
                   DR_FLUSH_CCU_COLOR | DR_FLUSH_CCU_DEPTH | DR_WAIT_FOR_IDLE);
   r->view = layer;
   dr_emit_mrt(cmd, false);
   dr_emit_zs(cmd, false);
}

/* The bases of the targets for each layer of the layered rendering, for the
 * secondaries executed in it to move the targets to the layers they clear
 */
void
dr_cmd_write_layer_bases(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;

   if (!r->active || r->view_mask || r->layer_count <= 1)
      return;

   STATIC_ASSERT(DR_LAYER_BASE_RTS == DR_MAX_RTS);
   const uint32_t layers = MIN2(r->layer_count, DR_LAYER_BASES);
   const uint32_t row_dw = (DR_LAYER_BASE_RTS + 1) * 2;
   for (uint32_t l = 0; l < layers; l++) {
      dr_cs_pkt7(cs, CP_MEM_WRITE, 2 + row_dw);
      dr_cs_emit_qw(cs, dr_global_iova(cs->dev, layer_base) +
                           l * row_dw * sizeof(uint32_t));
      for (uint32_t i = 0; i < DR_MAX_RTS; i++) {
         const struct dr_image_view *view =
            i < r->color_count ? r->color[i] : NULL;
         uint64_t iova = 0;
         if (view && (cmd->state.fb.mask & (1u << i))) {
            iova = cmd->state.fb.iova[i] +
                   (uint64_t)l * cmd->state.fb.pitch[i] * view->vk.extent.height;
         } else if (view) {
            const struct dr_image *image =
               container_of(view->vk.image, struct dr_image, vk);
            iova = dr_image_iova(image, view->vk.base_mip_level,
                                 view->vk.base_array_layer + l);
         }
         dr_cs_emit_qw(cs, iova);
      }
      const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
      uint64_t iova = 0;
      if (zs) {
         const struct dr_image *image =
            container_of(zs->vk.image, struct dr_image, vk);
         iova = dr_image_iova(image, zs->vk.base_mip_level,
                              zs->vk.base_array_layer + l);
      }
      dr_cs_emit_qw(cs, iova);
   }
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

static void
dr_draw(struct dr_cmd_buffer *cmd, bool indexed, uint32_t count,
        uint32_t instances, uint32_t first, int32_t vertex_offset,
        uint32_t first_instance, uint32_t draw_id)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct dr_cs *cs = &cmd->cs;

   if (!count || !instances || !dr_draw_state(cmd, indexed))
      return;

   const uint32_t vertex_base = indexed ? vertex_offset : first;
   const enum pc_di_primtype prim = dr_primtype(dyn->ia.primitive_topology);

   u_foreach_bit(view, dr_view_mask(cmd)) {
      dr_cmd_set_view(cmd, view);
      dr_emit_vs_params(cmd, cmd->state.shaders[MESA_SHADER_VERTEX]->variant,
                        draw_id, vertex_base, first_instance, indexed,
                        view);

      dr_cs_pkt4(cs, REG_A5XX_VFD_INDEX_OFFSET, 2);
      dr_cs_emit(cs, vertex_base);
      dr_cs_emit(cs, first_instance);

      if (indexed) {
         const uint32_t bytes = cmd->state.index_bytes;
         const uint64_t offset = (uint64_t)first * bytes;
         const uint32_t max_indices =
            cmd->state.index_size > offset
               ? (cmd->state.index_size - offset) / bytes : 0;
         const enum a4xx_index_size idx_type = dr_index_size(bytes);

         dr_cs_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
         dr_cs_emit(cs, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
                        CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
                        CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(idx_type) |
                        CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY));
         dr_cs_emit(cs, instances);
         dr_cs_emit(cs, count);
         dr_cs_emit(cs, 0);
         dr_cs_emit_qw(cs, cmd->state.index_iova + offset);
         dr_cs_emit(cs, max_indices);
      } else {
         dr_cs_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
         dr_cs_emit(cs, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
                        CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
                        CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY));
         dr_cs_emit(cs, instances);
         dr_cs_emit(cs, count);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
           uint32_t instanceCount, uint32_t firstVertex,
           uint32_t firstInstance)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_draw(cmd, false, vertexCount, instanceCount, firstVertex, 0,
           firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                  uint32_t instanceCount, uint32_t firstIndex,
                  int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_draw(cmd, true, indexCount, instanceCount, firstIndex, vertexOffset,
           firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount, uint32_t firstInstance,
                   uint32_t stride)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   for (uint32_t i = 0; i < drawCount; i++) {
      const VkMultiDrawInfoEXT *draw = (const void *)
         ((const uint8_t *)pVertexInfo + (size_t)i * stride);
      dr_draw(cmd, false, draw->vertexCount, instanceCount, draw->firstVertex,
              0, firstInstance, i);
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount, uint32_t firstInstance,
                          uint32_t stride, const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   for (uint32_t i = 0; i < drawCount; i++) {
      const VkMultiDrawIndexedInfoEXT *draw = (const void *)
         ((const uint8_t *)pIndexInfo + (size_t)i * stride);
      dr_draw(cmd, true, draw->indexCount, instanceCount, draw->firstIndex,
              pVertexOffset ? *pVertexOffset : draw->vertexOffset,
              firstInstance, i);
   }
}

/* The draws of a buffer: the CP reads their counts, the VS reads the first
 * vertex and instance the CP copies into its constants
 */
static void
dr_draw_indirect(struct dr_cmd_buffer *cmd, bool indexed, uint64_t first_iova,
                 uint32_t draw_count, uint32_t stride)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct dr_cs *cs = &cmd->cs;

   if (!draw_count)
      return;

   /* what wrote the buffer is in memory for the CP */
   dr_emit_flushes(cs, cs->dev,
                   DR_FLUSH_CACHE | DR_WAIT_FOR_IDLE | DR_WAIT_FOR_ME);

   if (!dr_draw_state(cmd, indexed))
      return;

   const struct ir3_shader_variant *vs =
      cmd->state.shaders[MESA_SHADER_VERTEX]->variant;
   uint32_t param;
   const uint32_t params_vec4 = dr_vs_params_vec4(vs, &param);
   const enum pc_di_primtype prim = dr_primtype(dyn->ia.primitive_topology);

   u_foreach_bit(view, dr_view_mask(cmd)) {
      dr_cmd_set_view(cmd, view);

      uint64_t iova = first_iova;
      for (uint32_t i = 0; i < draw_count; i++, iova += stride) {
         if (params_vec4) {
            uint64_t params_iova;
            uint32_t *params = dr_cmd_alloc(cmd, 32, 16, &params_iova);
            if (!params)
               return;

            memset(params, 0, 32);
            params[IR3_DP_VS(draw_id)] = i;
            params[IR3_DP_VS(is_indexed_draw)] = indexed ? ~0u : 0;
            params[IR3_DP_VS(view_index)] = view;

            /* the first vertex (or the vertex offset), then the first
             * instance
             */
            const uint64_t first = iova + (indexed ? 3 : 2) * 4;
            dr_cs_pkt7(cs, CP_MEM_TO_MEM, 5);
            dr_cs_emit(cs, 0);
            dr_cs_emit_qw(cs, params_iova + IR3_DP_VS(vtxid_base) * 4);
            dr_cs_emit_qw(cs, first);
            dr_cs_pkt7(cs, CP_MEM_TO_MEM, 5);
            dr_cs_emit(cs, 0);
            dr_cs_emit_qw(cs, params_iova + IR3_DP_VS(instid_base) * 4);
            dr_cs_emit_qw(cs, first + 4);

            dr_load_vs_params(cmd, param, params_vec4, params_iova);
         }

         if (indexed) {
            const enum a4xx_index_size idx_type =
               dr_index_size(cmd->state.index_bytes);

            dr_cs_pkt7(cs, CP_DRAW_INDX_INDIRECT, 6);
            dr_cs_emit(cs, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
                           CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
                           CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(idx_type) |
                           CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY));
            dr_cs_emit_qw(cs, cmd->state.index_iova);
            dr_cs_emit(cs, A5XX_CP_DRAW_INDX_INDIRECT_3_MAX_INDICES(
                              cmd->state.index_size / cmd->state.index_bytes));
            dr_cs_emit_qw(cs, iova);
         } else {
            dr_cs_pkt7(cs, CP_DRAW_INDIRECT, 3);
            dr_cs_emit(cs, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
                           CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
                           CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY));
            dr_cs_emit_qw(cs, iova);
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                   VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);

   dr_draw_indirect(cmd, false, buffer->iova + offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                          VkDeviceSize offset, uint32_t drawCount,
                          uint32_t stride)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);

   dr_draw_indirect(cmd, true, buffer->iova + offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                         uint32_t bindingCount, const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets,
                         const VkDeviceSize *pSizes,
                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(dr_buffer, buffer, pBuffers[i]);
      struct dr_vertex_buffer *vb = &cmd->state.vb[firstBinding + i];

      if (!buffer) {
         vb->iova = 0;
         vb->size = 0;
         continue;
      }

      vb->iova = buffer->iova + pOffsets[i];
      vb->size = vk_buffer_range(&buffer->vk, pOffsets[i],
                                 pSizes ? pSizes[i] : VK_WHOLE_SIZE);
   }

   if (pStrides) {
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount,
                                        pStrides);
   }

   cmd->state.dirty |= DR_DIRTY_VERTEX_BUFFERS;
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdBindIndexBuffer2(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                       VkDeviceSize offset, VkDeviceSize size,
                       VkIndexType indexType)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);

   cmd->state.index_bytes = vk_index_type_to_bytes(indexType);
   if (buffer) {
      cmd->state.index_iova = buffer->iova + offset;
      cmd->state.index_size = vk_buffer_range(&buffer->vk, offset, size);
   } else {
      cmd->state.index_iova = 0;
      cmd->state.index_size = 0;
   }

   /* the restart index is of the type */
   cmd->state.dirty |= DR_DIRTY_VERTEX_BUFFERS;
}
