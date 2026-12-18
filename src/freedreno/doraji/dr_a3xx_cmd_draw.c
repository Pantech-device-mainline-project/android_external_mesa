/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The draws of a3xx, to system memory: the state as gallium has it
 * (fd3_emit.c, fd3_program.c, fd3_gmem.c)
 *
 * TODO: GMEM, queries, secondaries, multiview
 */

#include "dr_a3xx.h"

#include "util/format/u_format.h"
#include "vk_format.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_device.h"
#include "dr_image.h"
#include "vk_render_pass.h"

#define DR_A3XX_MAX_VBS DR_A3XX_MAX_FETCH

/*
 * The render pass
 */

/* The first bit is the snorm of the VFD, the TP and the SP: with it that is
 * (2 * c + 1) / (2^n - 1), as OpenGL had it before 4.2 and as the OpenGL driver
 * leaves it.
 */
void
dr_a3xx_emit_snorm(struct dr_cs *cs)
{
   dr_cs_reg0(cs, REG_A3XX_UNKNOWN_0E43, 0);
   dr_cs_reg0(cs, REG_A3XX_UNKNOWN_0F03, 0);
   dr_cs_reg0(cs, REG_A3XX_UNKNOWN_0EE0, 2);
   dr_cs_reg0(cs, REG_A3XX_UNKNOWN_0C3D, 1);
}

/* What the draws need that they do not write themselves */
void
dr_a3xx_emit_draw_init(struct dr_cs *cs)
{
   dr_a3xx_wfi(cs);
   dr_cs_pkt3(cs, CP_INVALIDATE_STATE, 1);
   dr_cs_emit(cs, 0x7fff);

   dr_cs_reg0(cs, REG_A3XX_PC_VERTEX_REUSE_BLOCK_CNTL, 0xb);
   dr_cs_reg0(cs, REG_A3XX_GRAS_SC_CONTROL,
              A3XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
              A3XX_GRAS_SC_CONTROL_MSAA_SAMPLES(MSAA_ONE) |
              A3XX_GRAS_SC_CONTROL_RASTER_MODE(0));
   dr_cs_reg0(cs, REG_A3XX_RB_ALPHA_REF, 0);
   dr_cs_reg0(cs, REG_A3XX_GRAS_CL_GB_CLIP_ADJ, 0);
   dr_cs_reg0(cs, REG_A3XX_GRAS_TSE_DEBUG_ECO, 1);
   dr_cs_reg0(cs, REG_A3XX_TPL1_TP_VS_TEX_OFFSET, 0);
   dr_a3xx_emit_fs_tex_offset(cs, DR_A3XX_FS_TEX_OFF);
   dr_cs_pkt0(cs, REG_A3XX_VPC_VARY_CYLWRAP_ENABLE_0, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);
   dr_a3xx_emit_snorm(cs);
   dr_cs_reg0(cs, REG_A3XX_HLSQ_PERFCOUNTER0_SELECT, 0);
   dr_cs_pkt0(cs, REG_A3XX_HLSQ_CONST_VSPRESV_RANGE_REG, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   dr_a3xx_emit_flush_all(cs);

   for (uint32_t i = 0; i < 6; i++) {
      dr_cs_pkt0(cs, REG_A3XX_GRAS_CL_USER_PLANE(i), 4);
      for (uint32_t j = 0; j < 4; j++)
         dr_cs_emit(cs, 0);
   }
   dr_cs_reg0(cs, REG_A3XX_PC_VSTREAM_CONTROL, 0);
   dr_a3xx_wfi(cs);
}

enum adreno_rb_depth_format
dr_a3xx_depth_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z16_UNORM:
      return DEPTHX_16;
   case PIPE_FORMAT_Z32_FLOAT:
      return DEPTHX_32;
   default:
      return DEPTHX_24_8;
   }
}

/* With 4 samples the GRAS draws in a grid of 4x4 to a pixel, which the samples
 * are in turned: at (2,6), (10,2), (6,14) and (14,10) of 16. The viewport, the
 * scissors and the width of the lines are in it, the size of the points not.
 */
static uint32_t
dr_a3xx_raster_scale(const struct dr_render_state *r)
{
   return r->samples > VK_SAMPLE_COUNT_1_BIT ? 4 : 1;
}

/* The rows of the part of the targets with samples that is drawn to at once:
 * one row of tiles where the pitch does not fit its register, which is then not
 * used
 */
static uint32_t
dr_a3xx_window_height(const struct dr_render_state *r)
{
   for (uint32_t i = 0; i < r->color_count; i++) {
      if (!r->color[i])
         continue;

      const struct dr_image *image =
         container_of(r->color[i]->vk.image, struct dr_image, vk);
      if (fdl_pitch(&image->layout[dr_image_view_plane(r->color[i])],
                    r->color[i]->vk.base_mip_level) * 4 >
          DR_A3XX_MAX_COLOR_PITCH)
         return 4;
   }

   return DR_A3XX_MS_WINDOW;
}

/* The layers of the attachments a rendering draws to */
static uint32_t
dr_a3xx_render_layers(const struct dr_render_state *r)
{
   return r->view_mask ? util_last_bit(r->view_mask) : MAX2(r->layer_count, 1);
}

/* The colour attachments of 128 bits with samples, see struct dr_image, and
 * the targets of their second halves
 */
static uint32_t
dr_a3xx_split128_targets(const struct dr_render_state *r,
                         uint8_t half[DR_A3XX_MAX_RTS])
{
   if (r->samples == VK_SAMPLE_COUNT_1_BIT) {
      memset(half, DR_A3XX_NO_HALF, DR_A3XX_MAX_RTS);
      return 0;
   }
   return dr_a3xx_half_targets(r->color_format, r->color_count, half);
}

static uint32_t
dr_a3xx_split128(const struct dr_render_state *r)
{
   uint8_t half[DR_A3XX_MAX_RTS];

   return dr_a3xx_split128_targets(r, half);
}

/* The colour attachments with no target for their second halves */
static uint32_t
dr_a3xx_spilled(const struct dr_render_state *r)
{
   uint8_t half[DR_A3XX_MAX_RTS];
   uint32_t mask = 0;

   u_foreach_bit(i, dr_a3xx_split128_targets(r, half)) {
      if (half[i] >= DR_A3XX_MAX_RTS)
         mask |= BITFIELD_BIT(i);
   }
   return mask;
}

/* The colour attachment of a target, *second when it has its second half,
 * *loc the output of the shader it takes; -1 for none
 */
static int
dr_a3xx_target_output(const struct dr_render_state *r, uint32_t t,
                      bool *second, uint32_t *loc)
{
   uint8_t half[DR_A3XX_MAX_RTS];
   const uint32_t split = dr_a3xx_split128_targets(r, half);

   *second = false;
   *loc = t;
   if (r->half_pass) {
      /* those of the attachments with no room */
      if (!(split & BITFIELD_BIT(t)) || half[t] < DR_A3XX_MAX_RTS)
         return -1;
      *second = true;
      *loc = half[t];
      return t;
   }
   u_foreach_bit(i, split) {
      if (half[i] == t) {
         *second = true;
         return i;
      }
   }
   if (t < r->color_count)
      return t;
   return -1;
}

static int
dr_a3xx_target_attachment(const struct dr_render_state *r, uint32_t t,
                          bool *second)
{
   uint32_t loc;

   return dr_a3xx_target_output(r, t, second, &loc);
}

/* The targets the attachments take */
static uint32_t
dr_a3xx_target_count(const struct dr_render_state *r)
{
   uint8_t half[DR_A3XX_MAX_RTS];
   const uint32_t split = dr_a3xx_split128_targets(r, half);
   uint32_t count = r->color_count;

   u_foreach_bit(i, split) {
      if (half[i] < DR_A3XX_MAX_RTS)
         count = MAX2(count, half[i] + 1);
   }
   return count;
}

void
dr_a3xx_emit_render_targets(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;
   const uint32_t scale = dr_a3xx_raster_scale(r);
   const uint32_t wx = r->window[0], wy = r->window[1];
   const uint32_t max_width = scale > 1 ? DR_A3XX_MS_WINDOW : ~0u;
   const uint32_t max_height = scale > 1 ? dr_a3xx_window_height(r) : ~0u;
   const uint32_t width =
      MIN2(r->area.offset.x + r->area.extent.width - wx, max_width);
   const uint32_t height =
      MIN2(r->area.offset.y + r->area.extent.height - wy, max_height);
   struct dr_cs *cs = &cmd->cs;

   dr_cs_reg0(cs, REG_A3XX_RB_FRAME_BUFFER_DIMENSION,
              A3XX_RB_FRAME_BUFFER_DIMENSION_WIDTH(width) |
              A3XX_RB_FRAME_BUFFER_DIMENSION_HEIGHT(height));

   for (uint32_t i = 0; i < DR_A3XX_MAX_RTS; i++) {
      bool second;
      const int a = dr_a3xx_target_attachment(r, i, &second);
      const struct dr_image_view *view = a >= 0 ? r->color[a] : NULL;
      uint32_t buf_info = A3XX_RB_MRT_BUF_INFO_COLOR_FORMAT(RB_R5G6B5_UNORM);
      uint32_t base = 0, output = 0;

      if (view) {
         const struct dr_image *image =
            container_of(view->vk.image, struct dr_image, vk);
         const uint32_t plane = dr_image_view_plane(view);
         const bool halves = (dr_a3xx_split128(r) & BITFIELD_BIT(a)) &&
                             image->halves.iova;
         const struct fdl_layout *layout =
            halves ? &image->halves.layout : &image->layout[plane];
         const uint32_t level = view->vk.base_mip_level;
         const bool msaa = r->samples > VK_SAMPLE_COUNT_1_BIT;
         const enum pipe_format format =
            msaa ? dr_a3xx_ms_output(view->format) : view->format;

         /* the pitch of the tiles is of a row of them, of 4 rows of texels */
         const uint32_t buf_pitch =
            MIN2(fdl_pitch(layout, level) * (layout->tile_mode ? 4 : 1),
                 DR_A3XX_MAX_COLOR_PITCH);

         buf_info =
            A3XX_RB_MRT_BUF_INFO_COLOR_FORMAT(
               msaa ? dr_a3xx_ms_color(format) : dr_a3xx_pipe2color(format)) |
            A3XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(layout->tile_mode) |
            A3XX_RB_MRT_BUF_INFO_COLOR_BUF_PITCH(buf_pitch) |
            A3XX_RB_MRT_BUF_INFO_COLOR_SWAP(dr_a3xx_pipe2swap(format)) |
            COND(util_format_is_srgb(format), A3XX_RB_MRT_BUF_INFO_COLOR_SRGB);
         /* what has samples is in tiles */
         const uint32_t layer = view->vk.base_array_layer + r->view;
         base = halves ? image->halves.iova + second * layout->size +
                            fdl_surface_offset(layout, level, layer)
                       : dr_image_plane_iova(image, plane, level, layer);
         base += wy * fdl_pitch(layout, level) + wx * 4 * layout->cpp;
         output = A3XX_SP_FS_IMAGE_OUTPUT_REG_MRTFORMAT(
            dr_a3xx_fs_output_format(format));
      } else if (i == 1 && r->color_count == 1 && r->color[0]) {
         /* the second colour of the blending is of the format of the first */
         buf_info = A3XX_RB_MRT_BUF_INFO_COLOR_FORMAT(
                       dr_a3xx_pipe2color(r->color[0]->format)) |
                    COND(util_format_is_srgb(r->color[0]->format),
                         A3XX_RB_MRT_BUF_INFO_COLOR_SRGB);
         output = A3XX_SP_FS_IMAGE_OUTPUT_REG_MRTFORMAT(
            dr_a3xx_fs_output_format(r->color[0]->format));
      }

      dr_cs_pkt0(cs, REG_A3XX_RB_MRT_BUF_INFO(i), 2);
      dr_cs_emit(cs, buf_info);
      dr_cs_emit(cs, A3XX_RB_MRT_BUF_BASE_COLOR_BUF_BASE(base));
      dr_cs_reg0(cs, REG_A3XX_SP_FS_IMAGE_OUTPUT_REG(i), output);
   }

   dr_cs_reg0(cs, REG_A3XX_GRAS_SC_CONTROL,
              A3XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
              A3XX_GRAS_SC_CONTROL_MSAA_SAMPLES(
                 r->samples > VK_SAMPLE_COUNT_1_BIT ? MSAA_FOUR : MSAA_ONE) |
              A3XX_GRAS_SC_CONTROL_RASTER_MODE(0));
   dr_cs_reg0(cs, REG_A3XX_RB_WINDOW_OFFSET, 0);
   dr_cs_pkt0(cs, REG_A3XX_GRAS_SC_SCREEN_SCISSOR_TL, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, A3XX_GRAS_SC_SCREEN_SCISSOR_BR_X(width * scale - 1) |
                  A3XX_GRAS_SC_SCREEN_SCISSOR_BR_Y(height * scale - 1));
   dr_cs_reg0(cs, REG_A3XX_RB_MODE_CONTROL,
              A3XX_RB_MODE_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
              A3XX_RB_MODE_CONTROL_GMEM_BYPASS |
              A3XX_RB_MODE_CONTROL_MARB_CACHE_SPLIT_MODE |
              A3XX_RB_MODE_CONTROL_MRT(MAX2(1, dr_a3xx_target_count(r)) - 1));

   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   uint32_t info = 0, pitch = 0;
   if (zs) {
      const struct dr_image *image =
         container_of(zs->vk.image, struct dr_image, vk);
      const uint32_t level = zs->vk.base_mip_level;

      pitch = fdl_pitch(&image->layout[0], level);
      info = A3XX_RB_DEPTH_INFO_DEPTH_FORMAT(
                dr_a3xx_depth_format(image->layout[0].format)) |
             A3XX_RB_DEPTH_INFO_DEPTH_BASE(
                dr_image_iova(image, level,
                              zs->vk.base_array_layer + r->view) +
                wy * pitch + wx * 4 * image->layout[0].cpp);
   }
   dr_cs_pkt0(cs, REG_A3XX_RB_DEPTH_INFO, 2);
   dr_cs_emit(cs, info);
   dr_cs_emit(cs, A3XX_RB_DEPTH_PITCH(pitch));
   dr_cs_pkt0(cs, REG_A3XX_RB_STENCIL_INFO, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   cmd->state.dirty = DR_DIRTY_ALL;
}

/* The draws after it to a layer of the targets */
void
dr_a3xx_cmd_set_layer(struct dr_cmd_buffer *cmd, uint32_t layer)
{
   dr_a3xx_emit_flush_all(&cmd->cs);
   cmd->state.render.view = layer;
   dr_a3xx_emit_render_targets(cmd);
}

/* What the resolves at the end of the rendering need of an attachment */
static void
dr_a3xx_keep_attachment(struct dr_render_state *r,
                        VkRenderingAttachmentInfo *copy,
                        const VkRenderingAttachmentInfo *att)
{
   *copy = *att;
   copy->pNext = NULL;
   if (att->resolveMode != VK_RESOLVE_MODE_NONE && att->resolveImageView)
      r->resolves = true;
}

/* What the rendering drew to the halves, to the images, see struct dr_image:
 * for a barrier within it, after which its draws may read the images
 */
void
dr_a3xx_merge_halves(struct dr_cmd_buffer *cmd)
{
   struct dr_render_state *r = &cmd->state.render;
   bool merged = false;

   u_foreach_bit(i, dr_a3xx_split128(r)) {
      const struct dr_image *image =
         r->color[i] ? container_of(r->color[i]->vk.image, struct dr_image, vk)
                     : NULL;

      if (!image || !image->halves.iova)
         continue;
      dr_a3xx_meta_halves(cmd, r->color[i], dr_a3xx_render_layers(r), true);
      merged = true;
   }

   if (merged) {
      dr_a3xx_emit_draw_init(&cmd->cs);
      dr_a3xx_emit_render_targets(cmd);
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdBeginRendering(VkCommandBuffer commandBuffer,
                          const VkRenderingInfo *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_render_state *r = &cmd->state.render;

   memset(r, 0, sizeof(*r));
   r->active = true;
   r->area = info->renderArea;
   r->layer_count = info->layerCount;
   r->view_mask = info->viewMask;
   r->view = r->view_mask ? ffs(r->view_mask) - 1 : 0;
   r->samples = VK_SAMPLE_COUNT_1_BIT;
   r->no_attachments = true;

   r->color_count = MIN2(info->colorAttachmentCount, DR_A3XX_MAX_RTS);
   for (uint32_t i = 0; i < r->color_count; i++) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      VK_FROM_HANDLE(dr_image_view, view, att->imageView);

      dr_a3xx_keep_attachment(r, &r->color_att[i], att);
      if (!view)
         continue;
      r->color[i] = view;
      r->color_format[i] = view->vk.format;
      r->samples = view->vk.image->samples;
      r->no_attachments = false;
   }

   for (uint32_t i = 0; i < 2; i++) {
      const VkRenderingAttachmentInfo *att =
         i ? info->pStencilAttachment : info->pDepthAttachment;
      VK_FROM_HANDLE(dr_image_view, view, att ? att->imageView : VK_NULL_HANDLE);

      if (att)
         dr_a3xx_keep_attachment(r, i ? &r->stencil_att : &r->depth_att, att);
      if (!view)
         continue;
      if (i) {
         r->stencil = view;
         r->stencil_format = view->vk.format;
      } else {
         r->depth = view;
         r->depth_format = view->vk.format;
      }
      r->samples = view->vk.image->samples;
      r->no_attachments = false;
   }

   r->info = (VkRenderingInfo) {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = info->flags,
      .renderArea = info->renderArea,
      .layerCount = info->layerCount,
      .viewMask = info->viewMask,
      .colorAttachmentCount = r->color_count,
      .pColorAttachments = r->color_att,
      .pDepthAttachment = info->pDepthAttachment ? &r->depth_att : NULL,
      .pStencilAttachment = info->pStencilAttachment ? &r->stencil_att : NULL,
   };

   u_foreach_bit(i, dr_a3xx_split128(r)) {
      struct dr_image *image =
         r->color[i] ? container_of(r->color[i]->vk.image, struct dr_image, vk)
                     : NULL;

      /* all of it: what is outside of the area is put back at the end */
      if (image && image->halves.needed && dr_a3xx_halves_iova(cmd, image))
         dr_a3xx_meta_halves(cmd, r->color[i], dr_a3xx_render_layers(r),
                             false);
   }

   dr_a3xx_emit_draw_init(&cmd->cs);
   dr_a3xx_render_begin(cmd);
   if (cmd->rp_recording)
      cmd->state.dirty = DR_DIRTY_ALL;
   else
      dr_a3xx_emit_render_targets(cmd);

   if (!(info->flags & VK_RENDERING_RESUMING_BIT)) {
      dr_a3xx_pause_query(cmd);
      dr_meta_clear_rendering(cmd, info);
      dr_a3xx_resume_query(cmd);
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdEndRendering2EXT(VkCommandBuffer commandBuffer,
                            const VkRenderingEndInfoEXT *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   struct dr_render_state *r = &cmd->state.render;

   dr_a3xx_render_end(cmd);
   dr_a3xx_emit_flush_all(&cmd->cs);
   r->active = false;

   u_foreach_bit(i, dr_a3xx_split128(r)) {
      const struct dr_image *image =
         r->color[i] ? container_of(r->color[i]->vk.image, struct dr_image, vk)
                     : NULL;

      if (image && image->halves.iova)
         dr_a3xx_meta_halves(cmd, r->color[i], dr_a3xx_render_layers(r), true);
   }

   if (r->resolves && !(r->info.flags & VK_RENDERING_SUSPENDING_BIT)) {
      /* a copy: the draws of the resolves begin renderings of their own */
      const struct dr_render_state of = *r;
      VkRenderingInfo resolve = of.info;

      resolve.pColorAttachments = of.color_att;
      if (resolve.pDepthAttachment)
         resolve.pDepthAttachment = &of.depth_att;
      if (resolve.pStencilAttachment)
         resolve.pStencilAttachment = &of.stencil_att;
      dr_a3xx_pause_query(cmd);
      dr_meta_resolve_rendering(cmd, &resolve);
      dr_a3xx_resume_query(cmd);
   }
}

/*
 * The program
 */

struct dr_a3xx_stage {
   const struct dr_shader *shader;
   const struct ir3_shader_variant *v;
   enum a3xx_instrbuffermode mode;
   /* the instructions loaded ahead */
   uint32_t instrlen;
};

static void
dr_a3xx_setup_stages(const struct dr_cmd_buffer *cmd, struct dr_a3xx_stage *vs,
                     struct dr_a3xx_stage *fs)
{
   vs->shader = cmd->state.shaders[MESA_SHADER_VERTEX];
   fs->shader = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if (!fs->shader)
      fs->shader = vs->shader->clip_fs;
   if (!fs->shader || cmd->rp_bin_pass)
      fs->shader = cmd->cs.dev->empty_fs;

   vs->v = vs->shader->variant;
   fs->v = fs->shader->variant;
   vs->mode = fs->mode = BUFFER;
   vs->instrlen = vs->v->instrlen;
   fs->instrlen = fs->v->instrlen;

   if (vs->instrlen + fs->instrlen <= 128)
      return;

   if (fs->instrlen < 112) {
      vs->mode = CACHE;
      vs->instrlen = 256 - fs->instrlen;
   } else if (vs->instrlen < 112) {
      fs->mode = CACHE;
      fs->instrlen = 256 - vs->instrlen;
   } else {
      vs->mode = fs->mode = CACHE;
      vs->instrlen = fs->instrlen = 192;
   }
}

static void
dr_a3xx_emit_pvtmem(struct dr_cs *cs, const struct dr_shader *shader,
                    uint32_t reg)
{
   dr_cs_pkt0(cs, reg, 3);
   dr_cs_emit(cs, A3XX_SP_FS_PVT_MEM_PARAM_MEMSIZEPERITEM(
                     shader->pvtmem.per_fiber_size) |
                  A3XX_SP_FS_PVT_MEM_PARAM_HWSTACKOFFSET(
                     shader->pvtmem.per_sp_size));
   dr_cs_emit(cs, shader->pvtmem.bo ? shader->pvtmem.bo->iova : 0);
   dr_cs_emit(cs, A3XX_SP_FS_PVT_MEM_SIZE_TOTALPVTMEMSIZE(
                     shader->pvtmem.per_sp_size));
}

/* 16 pixels in a thread, or 8 of them with more registers than the SP has for
 * 16: past it the GPU hangs, or the values are wrong
 */
static enum a3xx_threadsize
dr_a3xx_fs_threadsize(const struct ir3_shader_variant *fs)
{
   const uint32_t regs = fs->info.max_reg + 1 +
                         DIV_ROUND_UP(fs->info.max_half_reg + 1, 2);

   return regs <= IR3_A3XX_MAX_DOUBLE_REGS ? FOUR_QUADS : TWO_QUADS;
}

static void
dr_a3xx_emit_instrs(struct dr_cs *cs, const struct dr_a3xx_stage *s)
{
   if (s->mode == BUFFER) {
      dr_cs_pkt3(cs, CP_LOAD_STATE, 2);
      dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(0) |
                     CP_LOAD_STATE_0_STATE_SRC(SS_INDIRECT) |
                     CP_LOAD_STATE_0_STATE_BLOCK(
                        s->v->type == MESA_SHADER_VERTEX ? SB_VERT_SHADER
                                                         : SB_FRAG_SHADER) |
                     CP_LOAD_STATE_0_NUM_UNIT(s->v->instrlen));
      dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_SHADER) |
                     CP_LOAD_STATE_1_EXT_SRC_ADDR(s->shader->iova));
   }
   dr_cs_reg0(cs, REG_A3XX_VFD_PERFCOUNTER0_SELECT, 0);
}

static void
dr_a3xx_emit_program(struct dr_cmd_buffer *cmd, const struct dr_a3xx_stage *s_vs,
                     const struct dr_a3xx_stage *s_fs)
{
   const struct ir3_shader_variant *vs = s_vs->v, *fs = s_fs->v;
   const struct dr_render_state *r = &cmd->state.render;
   const enum a3xx_threadsize threadsize = dr_a3xx_fs_threadsize(fs);
   const uint32_t constmode = vs->constlen + fs->constlen > 256;
   const uint32_t nr = cmd->rp_bin_pass ? 0 : r->color_count;
   struct dr_cs *cs = &cmd->cs;

   uint32_t pos_regid = ir3_find_output_regid(vs, VARYING_SLOT_POS);
   if (!VALIDREG(pos_regid))
      pos_regid = regid(0, 0);
   const uint32_t psize_regid = ir3_find_output_regid(vs, VARYING_SLOT_PSIZ);
   const uint32_t posz_regid = ir3_find_output_regid(fs, FRAG_RESULT_DEPTH);
   const uint32_t coord_regid =
      ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
   /* not over what else is there, when they are not read */
   const uint32_t zwcoord_regid =
      VALIDREG(coord_regid) && fs->fragcoord_compmask & 0xc ? coord_regid + 2
                                                           : regid(63, 0);

   dr_cs_pkt0(cs, REG_A3XX_HLSQ_CONTROL_0_REG, 6);
   dr_cs_emit(cs, A3XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(threadsize) |
                  A3XX_HLSQ_CONTROL_0_REG_FSSUPERTHREADENABLE |
                  A3XX_HLSQ_CONTROL_0_REG_CONSTMODE(constmode) |
                  A3XX_HLSQ_CONTROL_0_REG_SPSHADERRESTART |
                  A3XX_HLSQ_CONTROL_0_REG_SPCONSTFULLUPDATE);
   dr_cs_emit(cs, A3XX_HLSQ_CONTROL_1_REG_VSTHREADSIZE(TWO_QUADS) |
                  A3XX_HLSQ_CONTROL_1_REG_VSSUPERTHREADENABLE |
                  A3XX_HLSQ_CONTROL_1_REG_FRAGCOORDXYREGID(coord_regid) |
                  A3XX_HLSQ_CONTROL_1_REG_FRAGCOORDZWREGID(zwcoord_regid));
   dr_cs_emit(cs, A3XX_HLSQ_CONTROL_2_REG_PRIMALLOCTHRESHOLD(31) |
                  A3XX_HLSQ_CONTROL_2_REG_FACENESSREGID(
                     ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE)));
   dr_cs_emit(cs, A3XX_HLSQ_CONTROL_3_REG_IJPERSPCENTERREGID(
                     ir3_find_sysval_regid(
                        fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL)) |
                  A3XX_HLSQ_CONTROL_3_REG_IJNONPERSPCENTERREGID(
                     ir3_find_sysval_regid(
                        fs, SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL)) |
                  A3XX_HLSQ_CONTROL_3_REG_IJPERSPCENTROIDREGID(
                     ir3_find_sysval_regid(
                        fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID)) |
                  A3XX_HLSQ_CONTROL_3_REG_IJNONPERSPCENTROIDREGID(
                     ir3_find_sysval_regid(
                        fs, SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID)));
   dr_cs_emit(cs, A3XX_HLSQ_VS_CONTROL_REG_CONSTLENGTH(vs->constlen) |
                  A3XX_HLSQ_VS_CONTROL_REG_CONSTSTARTOFFSET(0) |
                  A3XX_HLSQ_VS_CONTROL_REG_INSTRLENGTH(s_vs->instrlen));
   dr_cs_emit(cs, A3XX_HLSQ_FS_CONTROL_REG_CONSTLENGTH(fs->constlen) |
                  A3XX_HLSQ_FS_CONTROL_REG_CONSTSTARTOFFSET(128) |
                  A3XX_HLSQ_FS_CONTROL_REG_INSTRLENGTH(s_fs->instrlen));

   dr_cs_reg0(cs, REG_A3XX_SP_SP_CTRL_REG,
              A3XX_SP_SP_CTRL_REG_CONSTMODE(constmode) |
              A3XX_SP_SP_CTRL_REG_SLEEPMODE(1) | A3XX_SP_SP_CTRL_REG_L0MODE(0));

   dr_cs_reg0(cs, REG_A3XX_SP_VS_LENGTH_REG,
              A3XX_SP_VS_LENGTH_REG_SHADERLENGTH(vs->instrlen));
   dr_cs_pkt0(cs, REG_A3XX_SP_VS_CTRL_REG0, 3);
   dr_cs_emit(cs, A3XX_SP_VS_CTRL_REG0_THREADMODE(MULTI) |
                  A3XX_SP_VS_CTRL_REG0_INSTRBUFFERMODE(s_vs->mode) |
                  COND(s_vs->mode == CACHE, A3XX_SP_VS_CTRL_REG0_CACHEINVALID) |
                  A3XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT(
                     vs->info.max_half_reg + 1) |
                  A3XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT(vs->info.max_reg + 1) |
                  A3XX_SP_VS_CTRL_REG0_THREADSIZE(TWO_QUADS) |
                  A3XX_SP_VS_CTRL_REG0_SUPERTHREADMODE |
                  A3XX_SP_VS_CTRL_REG0_LENGTH(s_vs->instrlen));
   dr_cs_emit(cs, A3XX_SP_VS_CTRL_REG1_CONSTLENGTH(vs->constlen) |
                  A3XX_SP_VS_CTRL_REG1_INITIALOUTSTANDING(vs->total_in) |
                  A3XX_SP_VS_CTRL_REG1_CONSTMAXID(MAX2(vs->constlen, 1) - 1));
   dr_cs_emit(cs, A3XX_SP_VS_PARAM_REG_POSREGID(pos_regid) |
                  A3XX_SP_VS_PARAM_REG_PSIZEREGID(psize_regid) |
                  A3XX_SP_VS_PARAM_REG_TOTALVSOUTVAR(fs->varying_in));

   struct ir3_shader_linkage l = { 0 };
   ir3_link_shaders(&l, vs, fs, false);

   for (uint32_t i = 0, j = 0; i < 16 && j < l.cnt; i++, j += 2) {
      dr_cs_reg0(cs, REG_A3XX_SP_VS_OUT_REG(i),
                 A3XX_SP_VS_OUT_REG_A_REGID(l.var[j].regid) |
                 A3XX_SP_VS_OUT_REG_A_COMPMASK(l.var[j].compmask) |
                 A3XX_SP_VS_OUT_REG_B_REGID(l.var[j + 1].regid) |
                 A3XX_SP_VS_OUT_REG_B_COMPMASK(l.var[j + 1].compmask));
   }
   for (uint32_t i = 0, j = 0; i < 8 && j < l.cnt; i++, j += 4) {
      dr_cs_reg0(cs, REG_A3XX_SP_VS_VPC_DST_REG(i),
                 A3XX_SP_VS_VPC_DST_REG_OUTLOC0(l.var[j].loc + 8) |
                 A3XX_SP_VS_VPC_DST_REG_OUTLOC1(l.var[j + 1].loc + 8) |
                 A3XX_SP_VS_VPC_DST_REG_OUTLOC2(l.var[j + 2].loc + 8) |
                 A3XX_SP_VS_VPC_DST_REG_OUTLOC3(l.var[j + 3].loc + 8));
   }

   dr_cs_pkt0(cs, REG_A3XX_SP_VS_OBJ_OFFSET_REG, 2);
   dr_cs_emit(cs, A3XX_SP_VS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(0) |
                  A3XX_SP_VS_OBJ_OFFSET_REG_SHADEROBJOFFSET(0));
   dr_cs_emit(cs, s_vs->shader->iova);
   dr_a3xx_emit_pvtmem(cs, s_vs->shader, REG_A3XX_SP_VS_PVT_MEM_PARAM);

   dr_cs_reg0(cs, REG_A3XX_SP_FS_LENGTH_REG,
              A3XX_SP_FS_LENGTH_REG_SHADERLENGTH(fs->instrlen));
   dr_cs_pkt0(cs, REG_A3XX_SP_FS_CTRL_REG0, 2);
   dr_cs_emit(cs, A3XX_SP_FS_CTRL_REG0_THREADMODE(MULTI) |
                  A3XX_SP_FS_CTRL_REG0_INSTRBUFFERMODE(s_fs->mode) |
                  COND(s_fs->mode == CACHE, A3XX_SP_FS_CTRL_REG0_CACHEINVALID) |
                  A3XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(
                     fs->info.max_half_reg + 1) |
                  A3XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(fs->info.max_reg + 1) |
                  A3XX_SP_FS_CTRL_REG0_INOUTREGOVERLAP |
                  A3XX_SP_FS_CTRL_REG0_THREADSIZE(threadsize) |
                  A3XX_SP_FS_CTRL_REG0_SUPERTHREADMODE |
                  COND(fs->need_pixlod, A3XX_SP_FS_CTRL_REG0_PIXLODENABLE) |
                  A3XX_SP_FS_CTRL_REG0_LENGTH(s_fs->instrlen));
   dr_cs_emit(cs, A3XX_SP_FS_CTRL_REG1_CONSTLENGTH(fs->constlen) |
                  A3XX_SP_FS_CTRL_REG1_INITIALOUTSTANDING(fs->sysval_in) |
                  A3XX_SP_FS_CTRL_REG1_CONSTMAXID(MAX2(fs->constlen, 1) - 1) |
                  A3XX_SP_FS_CTRL_REG1_HALFPRECVAROFFSET(63));
   dr_cs_pkt0(cs, REG_A3XX_SP_FS_OBJ_OFFSET_REG, 2);
   dr_cs_emit(cs, A3XX_SP_FS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(
                     MAX2(128, vs->constlen)) |
                  A3XX_SP_FS_OBJ_OFFSET_REG_SHADEROBJOFFSET(
                     (s_fs->mode == BUFFER ? 128 : 256) - s_fs->instrlen));
   dr_cs_emit(cs, s_fs->shader->iova);
   dr_a3xx_emit_pvtmem(cs, s_fs->shader, REG_A3XX_SP_FS_PVT_MEM_PARAM);

   dr_cs_reg0(cs, REG_A3XX_SP_FS_OUTPUT_REG,
              COND(fs->writes_pos, A3XX_SP_FS_OUTPUT_REG_DEPTH_ENABLE) |
              A3XX_SP_FS_OUTPUT_REG_DEPTH_REGID(posz_regid) |
              /* the second colour of the blending is as of another target */
              A3XX_SP_FS_OUTPUT_REG_MRT(
                 MAX2(1, nr ? dr_a3xx_target_count(r) : 0) - 1 +
                 fs->dual_src_blend));
   dr_cs_pkt0(cs, REG_A3XX_SP_FS_MRT_REG(0), DR_A3XX_MAX_RTS);
   for (uint32_t i = 0; i < DR_A3XX_MAX_RTS; i++) {
      bool second;
      uint32_t loc = i;
      const int a = nr ? dr_a3xx_target_output(r, i, &second, &loc) : -1;
      const uint32_t reg = ir3_find_output_regid(fs, FRAG_RESULT_DATA0 + loc);
      enum pipe_format format =
         a >= 0 ? vk_format_to_pipe_format(r->color_format[a])
                : PIPE_FORMAT_NONE;
      if (r->samples > VK_SAMPLE_COUNT_1_BIT)
         format = dr_a3xx_ms_output(format);

      dr_cs_emit(cs, A3XX_SP_FS_MRT_REG_REGID(reg) |
                     COND(reg & HALF_REG_ID,
                          A3XX_SP_FS_MRT_REG_HALF_PRECISION) |
                     COND(format && util_format_is_pure_uint(format),
                          A3XX_SP_FS_MRT_REG_UINT) |
                     COND(format && util_format_is_pure_sint(format),
                          A3XX_SP_FS_MRT_REG_SINT));
   }

   /* two bits of the interpolation and one of the flat shading a component */
   uint32_t vinterp[4] = { 0 }, vpsrepl[4] = { 0 }, flatshade[2] = { 0 };
   for (int j = -1; (j = ir3_next_varying(fs, j)) < (int)fs->inputs_count;) {
      uint32_t loc = fs->inputs[j].inloc;

      if (fs->inputs[j].slot == VARYING_SLOT_PNTC) {
         /* 1 is S, 2 is T, from the top as Vulkan has it */
         u_foreach_bit(c, fs->inputs[j].compmask & 0x3) {
            vpsrepl[loc / 16] |= (c + 1) << ((loc % 16) * 2);
            loc++;
         }
         continue;
      }
      if (!fs->inputs[j].flat)
         continue;
      u_foreach_bit(c, fs->inputs[j].compmask) {
         vinterp[loc / 16] |= FLAT << ((loc % 16) * 2);
         flatshade[loc / 32] |= 1u << (loc % 32);
         loc++;
      }
   }

   dr_cs_pkt0(cs, REG_A3XX_VPC_ATTR, 2);
   dr_cs_emit(cs, A3XX_VPC_ATTR_TOTALATTR(fs->total_in) |
                  A3XX_VPC_ATTR_THRDASSIGN(1) | A3XX_VPC_ATTR_LMSIZE(1) |
                  COND(vs->writes_psize, A3XX_VPC_ATTR_PSIZE));
   dr_cs_emit(cs, A3XX_VPC_PACK_NUMFPNONPOSVAR(fs->total_in) |
                  A3XX_VPC_PACK_NUMNONPOSVSVAR(fs->total_in));
   dr_cs_pkt0(cs, REG_A3XX_VPC_VARYING_INTERP_MODE(0), 4);
   for (uint32_t i = 0; i < 4; i++)
      dr_cs_emit(cs, vinterp[i]);
   dr_cs_pkt0(cs, REG_A3XX_VPC_VARYING_PS_REPL_MODE(0), 4);
   for (uint32_t i = 0; i < 4; i++)
      dr_cs_emit(cs, vpsrepl[i]);
   dr_cs_pkt0(cs, REG_A3XX_SP_FS_FLAT_SHAD_MODE_REG_0, 2);
   dr_cs_emit(cs, flatshade[0]);
   dr_cs_emit(cs, flatshade[1]);

   dr_a3xx_emit_instrs(cs, s_vs);
   dr_a3xx_emit_instrs(cs, s_fs);
}

/*
 * The fixed function state
 */

static void
dr_a3xx_emit_vertex_input(struct dr_cmd_buffer *cmd, const struct dr_shader *shader)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   const struct ir3_shader_variant *vs = shader->variant;
   const uint32_t vertex_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   const uint32_t instance_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);
   const bool sysvals = VALIDREG(vertex_regid) || VALIDREG(instance_regid);
   struct dr_cs *cs = &cmd->cs;
   uint32_t inputs[DR_A3XX_MAX_VBS], count = 0, total_in = 0;
   uint32_t pull[32 * DR_A3XX_PULL_DW] = { 0 };

   cmd->state.max_vertex = ~0u;
   cmd->state.instanced = 0;
   cmd->state.fetch_count = 0;
   cmd->state.fetch_instance = 0;

   for (uint32_t i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval || !vs->inputs[i].compmask ||
          count == ARRAY_SIZE(inputs))
         continue;
      const uint32_t loc = vs->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      if (vi->attributes_valid & BITFIELD_BIT(loc))
         inputs[count++] = i;
   }

   for (uint32_t j = 0; j < count; j++) {
      const uint32_t i = inputs[j];
      const uint32_t loc = vs->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      const struct vk_vertex_attribute_state *attr = &vi->attributes[loc];
      const struct vk_vertex_binding_state *binding =
         &vi->bindings[attr->binding];
      const struct dr_vertex_buffer *vb = &cmd->state.vb[attr->binding];
      const enum pipe_format format = vk_format_to_pipe_format(attr->format);
      const uint32_t size = util_format_get_blocksize(format);
      const bool next = j + 1 < count || sysvals;

      const uint32_t stride = dyn->vi_binding_strides[attr->binding];
      const bool instanced =
         binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
      /* those of the vertices the shader loads, see
       * dr_a3xx_nir_pull_vertices()
       */
      const bool pulled =
         (shader->pull_locs & BITFIELD_BIT(loc)) && !instanced;
      if (pulled) {
         uint32_t *entry =
            &pull[util_bitcount(shader->pull_locs & BITFIELD_MASK(loc)) *
                  DR_A3XX_PULL_DW];
         float scale, scale_a;
         const bool fits = vb->size >= (uint64_t)attr->offset + size;

         entry[0] = vb->iova + attr->offset;
         entry[1] = stride;
         entry[2] = !fits ? 0
                    : stride ? (vb->size - attr->offset - size) / stride + 1
                             : ~0u;
         entry[3] = dr_a3xx_pull_format(format, &scale, &scale_a) |
                    DR_A3XX_PULL_ON;
         entry[4] = size;
         entry[5] = fui(scale);
         entry[6] = fui(scale_a);
      }

      /* Zeroes when not one is in the buffer, and no vertex past the last
       * there
       */
      const bool none = pulled || vb->size < (uint64_t)attr->offset + size;
      if (!none && stride && !instanced) {
         cmd->state.max_vertex =
            MIN2(cmd->state.max_vertex,
                 (vb->size - attr->offset - size) / stride);
      }

      /* the others are the same for all the instances */
      const bool moves = instanced && !none && stride;
      const struct dr_a3xx_fetch fetch = {
         .instr_0 = A3XX_VFD_FETCH_INSTR_0_FETCHSIZE(size - 1) |
                    A3XX_VFD_FETCH_INSTR_0_BUFSTRIDE(none ? 0 : stride) |
                    COND(next, A3XX_VFD_FETCH_INSTR_0_SWITCHNEXT) |
                    A3XX_VFD_FETCH_INSTR_0_INDEXCODE(j) |
                    COND(instanced, A3XX_VFD_FETCH_INSTR_0_INSTANCED) |
                    A3XX_VFD_FETCH_INSTR_0_STEPRATE(
                       MAX2(1, binding->divisor)),
         .iova = none ? dr_global_iova(cs->dev, zero)
                      : vb->iova + attr->offset,
         .stride = moves ? stride : 0,
         .last = moves ? (vb->size - attr->offset - size) / stride : ~0u,
      };
      cmd->state.fetch[j] = fetch;
      cmd->state.instanced += moves;

      dr_cs_pkt0(cs, REG_A3XX_VFD_FETCH(j), 2);
      dr_cs_emit(cs, fetch.instr_0);
      dr_cs_emit(cs, fetch.iova);
      dr_cs_reg0(cs, REG_A3XX_VFD_DECODE_INSTR(j),
                 A3XX_VFD_DECODE_INSTR_CONSTFILL |
                 A3XX_VFD_DECODE_INSTR_WRITEMASK(vs->inputs[i].compmask) |
                 A3XX_VFD_DECODE_INSTR_FORMAT(dr_a3xx_pipe2vtx(format)) |
                 A3XX_VFD_DECODE_INSTR_SWAP(dr_a3xx_pipe2swap(format)) |
                 A3XX_VFD_DECODE_INSTR_REGID(vs->inputs[i].regid) |
                 A3XX_VFD_DECODE_INSTR_SHIFTCNT(size) |
                 A3XX_VFD_DECODE_INSTR_LASTCOMPVALID |
                 COND(util_format_is_pure_integer(format),
                      A3XX_VFD_DECODE_INSTR_INT) |
                 COND(next, A3XX_VFD_DECODE_INSTR_SWITCHNEXT));
      total_in += util_bitcount(vs->inputs[i].compmask);
   }

   cmd->state.fetch_count = count;

   const struct ir3_const_allocation *pull_alloc =
      &ir3_const_state(vs)->allocs.consts[IR3_CONST_ALLOC_TFBO];
   if (shader->pull_locs && pull_alloc->size_vec4 &&
       pull_alloc->offset_vec4 < vs->constlen) {
      dr_a3xx_emit_consts(cs, MESA_SHADER_VERTEX, pull_alloc->offset_vec4,
                          MIN2(pull_alloc->size_vec4,
                               vs->constlen - pull_alloc->offset_vec4) * 4,
                          pull);
   }

   /* the hardware takes no draw without a vertex buffer: a byte of the
    * shader
    */
   if (!count) {
      dr_cs_pkt0(cs, REG_A3XX_VFD_FETCH(0), 2);
      dr_cs_emit(cs, A3XX_VFD_FETCH_INSTR_0_FETCHSIZE(0) |
                     A3XX_VFD_FETCH_INSTR_0_BUFSTRIDE(0) |
                     COND(sysvals, A3XX_VFD_FETCH_INSTR_0_SWITCHNEXT) |
                     A3XX_VFD_FETCH_INSTR_0_INDEXCODE(0) |
                     A3XX_VFD_FETCH_INSTR_0_STEPRATE(1));
      dr_cs_emit(cs, shader->iova);
      dr_cs_reg0(cs, REG_A3XX_VFD_DECODE_INSTR(0),
                 A3XX_VFD_DECODE_INSTR_CONSTFILL |
                 A3XX_VFD_DECODE_INSTR_WRITEMASK(0x1) |
                 A3XX_VFD_DECODE_INSTR_FORMAT(VFMT_8_UNORM) |
                 A3XX_VFD_DECODE_INSTR_SWAP(XYZW) |
                 A3XX_VFD_DECODE_INSTR_REGID(regid(0, 0)) |
                 A3XX_VFD_DECODE_INSTR_SHIFTCNT(1) |
                 A3XX_VFD_DECODE_INSTR_LASTCOMPVALID |
                 COND(sysvals, A3XX_VFD_DECODE_INSTR_SWITCHNEXT));
      count = total_in = 1;
   }

   dr_cs_pkt0(cs, REG_A3XX_VFD_CONTROL_0, 2);
   dr_cs_emit(cs, A3XX_VFD_CONTROL_0_TOTALATTRTOVS(total_in) |
                  A3XX_VFD_CONTROL_0_PACKETSIZE(2) |
                  A3XX_VFD_CONTROL_0_STRMDECINSTRCNT(count) |
                  A3XX_VFD_CONTROL_0_STRMFETCHINSTRCNT(count));
   dr_cs_emit(cs, A3XX_VFD_CONTROL_1_MAXSTORAGE(1) |
                  A3XX_VFD_CONTROL_1_REGID4VTX(vertex_regid) |
                  A3XX_VFD_CONTROL_1_REGID4INST(instance_regid));
   dr_cs_reg0(cs, REG_A3XX_VFD_VS_THREADING_THRESHOLD,
              A3XX_VFD_VS_THREADING_THRESHOLD_REGID_THRESHOLD(15) |
              A3XX_VFD_VS_THREADING_THRESHOLD_REGID_VTXCNT(regid(63, 0)));
}

/* The scale and offset of x, then of y, to the window: the hardware has the
 * centres of the pixels at whole coordinates
 */
static void
dr_a3xx_viewport_xform(const struct dr_cmd_buffer *cmd, float xform[4])
{
   const VkViewport *vp = &cmd->vk.dynamic_graphics_state.vp.viewports[0];
   const struct dr_render_state *r = &cmd->state.render;
   const uint32_t scale = dr_a3xx_raster_scale(r);

   xform[0] = vp->width / 2.0f * scale;
   xform[1] = (vp->x - r->window[0] + vp->width / 2.0f) * scale - 0.5f;
   xform[2] = vp->height / 2.0f * scale;
   xform[3] = (vp->y - r->window[1] + vp->height / 2.0f) * scale - 0.5f;
}

/* What the vertex shader moves the position by, see
 * dr_a3xx_nir_snap_position(): in user clip planes 1 and 2, in the vec4 after
 * the two loaded for each draw on
 */
static void
dr_a3xx_emit_snap(struct dr_cmd_buffer *cmd, const struct ir3_shader_variant *vs)
{
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(vs)->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
   const uint32_t first = IR3_DP_VS(ucp[1].x), last = IR3_DP_VS(ucp[2].w);
   const uint32_t vec4 = alloc->offset_vec4 + 2;

   STATIC_ASSERT(IR3_DP_VS(ucp[1].x) >= 8);
   if (alloc->size_vec4 * 4 <= last || vec4 >= vs->constlen)
      return;

   float xform[4];
   dr_a3xx_viewport_xform(cmd, xform);
   uint32_t values[12] = { 0 };
   for (uint32_t i = 0; i < 4; i++)
      values[first - 8 + i] = fui(xform[i]);
   values[first - 8 + 4] = fui(xform[0] ? 0.03125f / xform[0] : 0.0f);
   values[first - 8 + 5] = fui(xform[2] ? 0.03125f / xform[2] : 0.0f);
   dr_a3xx_emit_consts(&cmd->cs, MESA_SHADER_VERTEX, vec4,
                       MIN2(3, vs->constlen - vec4) * 4, values);
}

static void
dr_a3xx_emit_viewport_scissor(struct dr_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const VkViewport *vp = &dyn->vp.viewports[0];
   const VkRect2D *sc = &dyn->vp.scissors[0];
   const VkRect2D *area = &cmd->state.render.area;
   struct dr_cs *cs = &cmd->cs;

   int32_t minx = MAX2(sc->offset.x, area->offset.x);
   int32_t miny = MAX2(sc->offset.y, area->offset.y);
   int32_t maxx = MIN2((int64_t)sc->offset.x + sc->extent.width,
                       (int64_t)area->offset.x + area->extent.width);
   int32_t maxy = MIN2((int64_t)sc->offset.y + sc->extent.height,
                       (int64_t)area->offset.y + area->extent.height);
   const struct dr_render_state *r = &cmd->state.render;
   const uint32_t scale = dr_a3xx_raster_scale(r);
   if (scale > 1) {
      minx = MAX2(minx - (int32_t)r->window[0], 0);
      miny = MAX2(miny - (int32_t)r->window[1], 0);
      maxx = MIN2(maxx - (int32_t)r->window[0], DR_A3XX_MS_WINDOW);
      maxy = MIN2(maxy - (int32_t)r->window[1], dr_a3xx_window_height(r));
   }
   /* an empty one: the top left past the bottom right */
   if (maxx <= minx || maxy <= miny) {
      minx = miny = 1;
      maxx = maxy = 1;
   }

   dr_cs_pkt0(cs, REG_A3XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   dr_cs_emit(cs, A3XX_GRAS_SC_WINDOW_SCISSOR_TL_X(minx * scale) |
                  A3XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(miny * scale));
   dr_cs_emit(cs, A3XX_GRAS_SC_WINDOW_SCISSOR_BR_X(maxx * scale - 1) |
                  A3XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(maxy * scale - 1));

   float zscale = vp->maxDepth - vp->minDepth, zoffset = vp->minDepth;
   if (dyn->vp.depth_clip_negative_one_to_one) {
      zscale *= 0.5f;
      zoffset = (vp->minDepth + vp->maxDepth) * 0.5f;
   }

   float xform[4];
   dr_a3xx_viewport_xform(cmd, xform);
   dr_a3xx_wfi(cs);
   dr_cs_pkt0(cs, REG_A3XX_GRAS_CL_VPORT_XOFFSET, 6);
   dr_cs_emit(cs, A3XX_GRAS_CL_VPORT_XOFFSET(xform[1]));
   dr_cs_emit(cs, A3XX_GRAS_CL_VPORT_XSCALE(xform[0]));
   dr_cs_emit(cs, A3XX_GRAS_CL_VPORT_YOFFSET(xform[3]));
   dr_cs_emit(cs, A3XX_GRAS_CL_VPORT_YSCALE(xform[2]));
   dr_cs_emit(cs, A3XX_GRAS_CL_VPORT_ZOFFSET(zoffset));
   dr_cs_emit(cs, A3XX_GRAS_CL_VPORT_ZSCALE(zscale));

   /* in units of the depth buffer */
   const double depth_max =
      r->depth_format == VK_FORMAT_D16_UNORM ? 0xffff : 0xffffff;
   dr_cs_pkt0(cs, REG_A3XX_RB_Z_CLAMP_MIN, 2);
   dr_cs_emit(cs, lround(MIN2(vp->minDepth, vp->maxDepth) * depth_max));
   dr_cs_emit(cs, lround(MAX2(vp->minDepth, vp->maxDepth) * depth_max));
}

static void
dr_a3xx_emit_rasterizer(struct dr_cmd_buffer *cmd,
                        const struct ir3_shader_variant *vs,
                        const struct ir3_shader_variant *fs, bool indexed)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const enum adreno_pa_su_sc_draw polymode =
      dyn->rs.polygon_mode == VK_POLYGON_MODE_POINT ? PC_DRAW_POINTS :
      dyn->rs.polygon_mode == VK_POLYGON_MODE_LINE  ? PC_DRAW_LINES :
                                                      PC_DRAW_TRIANGLES;
   const float scale = dr_a3xx_raster_scale(&cmd->state.render);
   struct dr_cs *cs = &cmd->cs;

   dr_cs_reg0(cs, REG_A3XX_GRAS_SU_MODE_CONTROL,
              A3XX_GRAS_SU_MODE_CONTROL_LINEHALFWIDTH(
                 dyn->rs.line.width * scale / 2.0f) |
              COND(dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT,
                   A3XX_GRAS_SU_MODE_CONTROL_CULL_FRONT) |
              COND(dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT,
                   A3XX_GRAS_SU_MODE_CONTROL_CULL_BACK) |
              COND(dyn->rs.front_face == VK_FRONT_FACE_CLOCKWISE,
                   A3XX_GRAS_SU_MODE_CONTROL_FRONT_CW) |
              COND(dyn->rs.depth_bias.enable,
                   A3XX_GRAS_SU_MODE_CONTROL_POLY_OFFSET));
   dr_cs_pkt0(cs, REG_A3XX_GRAS_SU_POINT_MINMAX, 2);
   dr_cs_emit(cs, A3XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                  A3XX_GRAS_SU_POINT_MINMAX_MAX(vs->writes_psize ? 4092.0f
                                                                 : 1.0f));
   dr_cs_emit(cs, A3XX_GRAS_SU_POINT_SIZE(1.0f));
   /* in units of 24 bits whatever the depth buffer is, all of the range at
    * most
    */
   float units = dyn->rs.depth_bias.constant_factor;
   if (cmd->state.render.depth_format == VK_FORMAT_D16_UNORM)
      units *= 256.0f;
   units = CLAMP(units, -16777216.0f, 16777216.0f);

   /* the field is in 64ths of what it is defined as */
   const float slope = dyn->rs.depth_bias.slope_factor * scale / 64.0f;

   dr_cs_pkt0(cs, REG_A3XX_GRAS_SU_POLY_OFFSET_SCALE, 2);
   dr_cs_emit(cs, A3XX_GRAS_SU_POLY_OFFSET_SCALE_VAL(
                     CLAMP(slope, -7.999f, 7.999f)));
   dr_cs_emit(cs, A3XX_GRAS_SU_POLY_OFFSET_OFFSET(
                     units));

   const uint32_t coord = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
#define IJ(sysval, bit)                                                        \
   COND(VALIDREG(ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_##sysval)), \
        A3XX_GRAS_CL_CLIP_CNTL_##bit)
   dr_cs_reg0(cs, REG_A3XX_GRAS_CL_CLIP_CNTL,
              COND(!dyn->vp.depth_clip_negative_one_to_one,
                   A3XX_GRAS_CL_CLIP_CNTL_ZERO_GB_SCALE_Z) |
              COND(!vk_rasterization_state_depth_clip_enable(&dyn->rs),
                   A3XX_GRAS_CL_CLIP_CNTL_CLIP_DISABLE) |
              IJ(PERSP_PIXEL, IJ_PERSP_CENTER) |
              IJ(LINEAR_PIXEL, IJ_NON_PERSP_CENTER) |
              IJ(PERSP_CENTROID, IJ_PERSP_CENTROID) |
              IJ(LINEAR_CENTROID, IJ_NON_PERSP_CENTROID) |
              COND(VALIDREG(coord), A3XX_GRAS_CL_CLIP_CNTL_IJ_PERSP_CENTER) |
              COND(fs->writes_pos, A3XX_GRAS_CL_CLIP_CNTL_ZCLIP_DISABLE) |
              COND(fs->fragcoord_compmask, A3XX_GRAS_CL_CLIP_CNTL_ZCOORD |
                                           A3XX_GRAS_CL_CLIP_CNTL_WCOORD));
#undef IJ

   /* 0 without varyings, at least 2 with */
   uint32_t stride = DIV_ROUND_UP(fs->total_in, 4);
   if (stride)
      stride = MAX2(stride, 2);
   dr_cs_reg0(cs, REG_A3XX_PC_PRIM_VTX_CNTL,
              A3XX_PC_PRIM_VTX_CNTL_STRIDE_IN_VPC(stride) |
              A3XX_PC_PRIM_VTX_CNTL_POLYMODE_FRONT_PTYPE(polymode) |
              A3XX_PC_PRIM_VTX_CNTL_POLYMODE_BACK_PTYPE(polymode) |
              COND(polymode != PC_DRAW_TRIANGLES,
                   A3XX_PC_PRIM_VTX_CNTL_POLYMODE_ENABLE) |
              COND(indexed && dyn->ia.primitive_restart_enable,
                   A3XX_PC_PRIM_VTX_CNTL_PRIMITIVE_RESTART) |
              COND(dyn->rs.provoking_vertex ==
                      VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT,
                   A3XX_PC_PRIM_VTX_CNTL_PROVOKING_VTX_LAST) |
              COND(vs->writes_psize, A3XX_PC_PRIM_VTX_CNTL_PSIZE));
   dr_cs_reg0(cs, REG_A3XX_PC_RESTART_INDEX,
              !indexed || cmd->state.index_bytes == 4 ? 0xffffffff :
              cmd->state.index_bytes == 2 ? 0xffff : 0xff);
}

static enum a3xx_rb_blend_opcode
dr_a3xx_blend_op(VkBlendOp op)
{
   switch (op) {
   case VK_BLEND_OP_SUBTRACT: return BLEND_SRC_MINUS_DST;
   case VK_BLEND_OP_REVERSE_SUBTRACT: return BLEND_DST_MINUS_SRC;
   case VK_BLEND_OP_MIN: return BLEND_MIN_DST_SRC;
   case VK_BLEND_OP_MAX: return BLEND_MAX_DST_SRC;
   default: return BLEND_DST_PLUS_SRC;
   }
}

/* The minimum and the maximum are of the colours times the factors here, and
 * of the colours alone in Vulkan
 */
static enum adreno_rb_blend_factor
dr_a3xx_blend_factor(VkBlendFactor factor, VkBlendOp op)
{
   return op == VK_BLEND_OP_MIN || op == VK_BLEND_OP_MAX
      ? FACTOR_ONE : dr_blend_factor(factor);
}

static bool
dr_a3xx_per_sample(const struct dr_cmd_buffer *cmd)
{
   const struct dr_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   return fs && fs->ms_sample &&
          cmd->state.render.samples > VK_SAMPLE_COUNT_1_BIT;
}

static void
dr_a3xx_emit_blend(struct dr_cmd_buffer *cmd, const struct ir3_shader_variant *fs)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct dr_render_state *r = &cmd->state.render;
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   struct dr_cs *cs = &cmd->cs;
   uint32_t pitch = 0;

   if (zs) {
      const struct dr_image *image =
         container_of(zs->vk.image, struct dr_image, vk);
      pitch = fdl_pitch(&image->layout[0], zs->vk.base_mip_level) /
              image->layout[0].cpp;
   }

   for (uint32_t i = 0; i < DR_A3XX_MAX_RTS; i++) {
      bool second;
      uint32_t loc;
      const int a = dr_a3xx_target_output(r, i, &second, &loc);
      const struct vk_color_blend_attachment_state *att =
         &dyn->cb.attachments[a >= 0 ? a : i];
      uint32_t control = 0, blend_control = 0;

      if (a >= 0 && r->color[a]) {
         const struct dr_image *image =
            container_of(r->color[a]->vk.image, struct dr_image, vk);
         const enum pipe_format format = r->color[a]->format;
         const struct util_format_description *desc =
            util_format_description(format);
         const bool integer = util_format_is_pure_integer(format);
         const bool logic_op = dyn->cb.logic_op_enable &&
                               !util_format_is_float(format) &&
                               !util_format_is_srgb(format);
         /* what the shader does not write would get what is in r0 */
         const bool written =
            VALIDREG(ir3_find_output_regid(fs, FRAG_RESULT_DATA0 + loc));
         uint32_t write_mask =
            written && (dyn->cb.color_write_enables & BITFIELD_BIT(a))
               ? att->write_mask : 0;
         /* two for each channel, see dr_a3xx_ms_output(); z and w the
          * second half's x and y
          */
         if (second)
            write_mask >>= 2;
         if (r->samples > VK_SAMPLE_COUNT_1_BIT &&
             util_format_get_max_channel_size(format) == 32)
            write_mask = (write_mask & 1) * 0x3 | (write_mask >> 1 & 1) * 0xc;

         const struct fdl_layout *layout =
            &image->layout[dr_image_view_plane(r->color[a])];
         pitch = fdl_pitch(layout, r->color[a]->vk.base_mip_level) /
                 layout->cpp;

         control = A3XX_RB_MRT_CONTROL_COMPONENT_ENABLE(write_mask) |
                   A3XX_RB_MRT_CONTROL_ROP_CODE(
                      logic_op ? dr_rop(dyn->cb.logic_op) : ROP_COPY);
         if (att->blend_enable && !dyn->cb.logic_op_enable && !integer) {
            control |= A3XX_RB_MRT_CONTROL_READ_DEST_ENABLE |
                       A3XX_RB_MRT_CONTROL_BLEND |
                       COND(util_format_has_alpha(format),
                            A3XX_RB_MRT_CONTROL_BLEND2);
         }
         if ((logic_op && dr_rop_reads_dst(dyn->cb.logic_op)) ||
             (util_format_get_component_bits(
                 format, UTIL_FORMAT_COLORSPACE_RGB, 0) < 8 &&
              !util_format_colormask_full(desc, write_mask)))
            control |= A3XX_RB_MRT_CONTROL_READ_DEST_ENABLE;

         blend_control =
            A3XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR(
               dr_a3xx_blend_factor(att->src_color_blend_factor,
                                    att->color_blend_op)) |
            A3XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE(
               dr_a3xx_blend_op(att->color_blend_op)) |
            A3XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR(
               dr_a3xx_blend_factor(att->dst_color_blend_factor,
                                    att->color_blend_op)) |
            A3XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR(
               dr_a3xx_blend_factor(att->src_alpha_blend_factor,
                                    att->alpha_blend_op)) |
            A3XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE(
               dr_a3xx_blend_op(att->alpha_blend_op)) |
            A3XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR(
               dr_a3xx_blend_factor(att->dst_alpha_blend_factor,
                                    att->alpha_blend_op)) |
            COND(!util_format_is_float(format),
                 A3XX_RB_MRT_BLEND_CONTROL_CLAMP_ENABLE);
      }

      r->gmem_reason |= control & A3XX_RB_MRT_CONTROL_READ_DEST_ENABLE;
      dr_cs_reg0(cs, REG_A3XX_RB_MRT_CONTROL(i), control);
      dr_cs_reg0(cs, REG_A3XX_RB_MRT_BLEND_CONTROL(i), blend_control);
   }

   /* 4 bits for each pixel of a quad */
   const bool msaa = r->samples > VK_SAMPLE_COUNT_1_BIT;
   const uint32_t samples =
      dr_a3xx_per_sample(cmd) ? BITFIELD_BIT(r->sample) : 0xf;
   dr_cs_reg0(cs, REG_A3XX_RB_MSAA_CONTROL,
              COND(!msaa, A3XX_RB_MSAA_CONTROL_DISABLE) |
              A3XX_RB_MSAA_CONTROL_SAMPLES(msaa ? MSAA_FOUR : MSAA_ONE) |
              A3XX_RB_MSAA_CONTROL_SAMPLE_MASK(
                 msaa ? (dyn->ms.sample_mask & samples) * 0x1111 :
                 dyn->ms.sample_mask & 1 ? 0xffff : 0));
   /* some quads get the x and y of the one before unless the z is asked for
    * too: with samples, or when the shader reads textures
    */
   uint32_t coord_mask = fs->fragcoord_compmask;
   if (coord_mask)
      coord_mask |= 0x4;
   dr_a3xx_emit_render_control(
              cmd,
              COND(fs->frag_face, A3XX_RB_RENDER_CONTROL_FACENESS) |
              A3XX_RB_RENDER_CONTROL_COORD_MASK(coord_mask) |
              COND(dyn->rs.rasterizer_discard_enable,
                   A3XX_RB_RENDER_CONTROL_DISABLE_COLOR_PIPE) |
              COND(fs->dual_src_blend,
                   A3XX_RB_RENDER_CONTROL_DUAL_COLOR_IN_ENABLE) |
              COND(dyn->ms.alpha_to_coverage_enable,
                   A3XX_RB_RENDER_CONTROL_ALPHA_TO_COVERAGE) |
              COND(dyn->ms.alpha_to_one_enable,
                   A3XX_RB_RENDER_CONTROL_ALPHA_TO_ONE),
              pitch);

   const float *bc = dyn->cb.blend_constants;
   dr_cs_pkt0(cs, REG_A3XX_RB_BLEND_RED, 4);
   for (uint32_t i = 0; i < 4; i++) {
      dr_cs_emit(cs, A3XX_RB_BLEND_RED_UINT(CLAMP(bc[i], 0.f, 1.f) * 0xff) |
                     A3XX_RB_BLEND_RED_FLOAT(bc[i]));
   }
}

static void
dr_a3xx_emit_depth_stencil(struct dr_cmd_buffer *cmd,
                           const struct ir3_shader_variant *fs)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct dr_render_state *r = &cmd->state.render;
   const bool depth = r->depth && dyn->ds.depth.test_enable;
   const bool stencil = r->stencil && dyn->ds.stencil.test_enable;
   r->gmem_reason |= depth || stencil;
   const struct vk_stencil_test_face_state *faces[2] = {
      &dyn->ds.stencil.front, &dyn->ds.stencil.back,
   };
   /* An input attachment is read before the same draw writes it */
   const struct vk_render_pass *pass = cmd->vk.render_pass;
   const bool zs_feedback =
      pass && (pass->subpasses[cmd->vk.subpass_idx].pipeline_flags &
               VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT);
   const bool late_z =
      fs->no_earlyz || (!fs->fs.early_fragment_tests &&
                        (fs->writes_pos || fs->has_kill || zs_feedback ||
                         dyn->ms.alpha_to_coverage_enable));
   struct dr_cs *cs = &cmd->cs;

   /* VkCompareOp is in the order of adreno_compare_func */
   /* the draws again for the second halves: where the first ones were */
   const bool z_write = depth && dyn->ds.depth.write_enable;
   dr_cs_reg0(cs, REG_A3XX_RB_DEPTH_CONTROL,
              A3XX_RB_DEPTH_CONTROL_ZFUNC(r->half_pass && z_write
                                             ? VK_COMPARE_OP_EQUAL
                                             : dyn->ds.depth.compare_op) |
              COND(depth, A3XX_RB_DEPTH_CONTROL_Z_TEST_ENABLE |
                          A3XX_RB_DEPTH_CONTROL_Z_READ_ENABLE) |
              COND(z_write && !r->half_pass,
                   A3XX_RB_DEPTH_CONTROL_Z_WRITE_ENABLE) |
              COND(dyn->rs.depth_clamp_enable,
                   A3XX_RB_DEPTH_CONTROL_Z_CLAMP_ENABLE) |
              COND(fs->writes_pos, A3XX_RB_DEPTH_CONTROL_FRAG_WRITES_Z) |
              COND(late_z, A3XX_RB_DEPTH_CONTROL_EARLY_Z_DISABLE));

   /* as is VkStencilOp in that of adreno_stencil_op */
   dr_cs_reg0(cs, REG_A3XX_RB_STENCIL_CONTROL,
              !stencil ? 0 :
              A3XX_RB_STENCIL_CONTROL_STENCIL_READ |
              A3XX_RB_STENCIL_CONTROL_STENCIL_ENABLE |
              A3XX_RB_STENCIL_CONTROL_STENCIL_ENABLE_BF |
              A3XX_RB_STENCIL_CONTROL_FUNC(faces[0]->op.compare) |
              A3XX_RB_STENCIL_CONTROL_FAIL(faces[0]->op.fail) |
              A3XX_RB_STENCIL_CONTROL_ZPASS(faces[0]->op.pass) |
              A3XX_RB_STENCIL_CONTROL_ZFAIL(faces[0]->op.depth_fail) |
              A3XX_RB_STENCIL_CONTROL_FUNC_BF(faces[1]->op.compare) |
              A3XX_RB_STENCIL_CONTROL_FAIL_BF(faces[1]->op.fail) |
              A3XX_RB_STENCIL_CONTROL_ZPASS_BF(faces[1]->op.pass) |
              A3XX_RB_STENCIL_CONTROL_ZFAIL_BF(faces[1]->op.depth_fail));
   dr_cs_pkt0(cs, REG_A3XX_RB_STENCILREFMASK, 2);
   for (uint32_t i = 0; i < 2; i++) {
      dr_cs_emit(cs, !stencil ? 0 :
                 0xff000000 |
                 A3XX_RB_STENCILREFMASK_STENCILREF(faces[i]->reference) |
                 A3XX_RB_STENCILREFMASK_STENCILMASK(faces[i]->compare_mask) |
                 A3XX_RB_STENCILREFMASK_STENCILWRITEMASK(
                    r->half_pass ? 0 : faces[i]->write_mask));
   }
}

/*
 * The draws
 */

static bool
dr_a3xx_draw_state(struct dr_cmd_buffer *cmd, bool indexed)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct dr_cs *cs = &cmd->cs;

   if (!cmd->state.shaders[MESA_SHADER_VERTEX] || !cmd->state.render.active)
      return false;
   if (!cmd->state.dirty && BITSET_IS_EMPTY(dyn->dirty) &&
       indexed == cmd->state.indexed)
      return true;

   /* without attachments it is the pipeline that tells the samples */
   struct dr_render_state *r = &cmd->state.render;
   if (r->no_attachments && dyn->ms.rasterization_samples &&
       r->samples != dyn->ms.rasterization_samples) {
      r->samples = dyn->ms.rasterization_samples;
      dr_a3xx_emit_render_targets(cmd);
   }

   bool copied = false;
   for (uint32_t i = 0; i <= MESA_SHADER_FRAGMENT; i++)
      copied |= dr_a3xx_update_arrays(cmd, cmd->state.shaders[i]);
   if (copied) {
      dr_a3xx_emit_draw_init(cs);
      dr_a3xx_emit_render_targets(cmd);
   }

   struct dr_a3xx_stage vs, fs;
   dr_a3xx_setup_stages(cmd, &vs, &fs);

   if (!cmd->rp_bin_pass) {
      dr_a3xx_emit_blend(cmd, fs.v);
      dr_a3xx_emit_depth_stencil(cmd, fs.v);
   }
   dr_a3xx_emit_rasterizer(cmd, vs.v, fs.v, indexed);
   dr_a3xx_emit_viewport_scissor(cmd);
   dr_a3xx_emit_program(cmd, &vs, &fs);

   dr_cs_pkt3(cs, CP_EVENT_WRITE, 1);
   dr_cs_emit(cs, HLSQ_FLUSH);
   dr_a3xx_emit_shader_consts(cmd, vs.shader);
   dr_a3xx_emit_shader_consts(cmd, fs.shader);
   dr_a3xx_emit_snap(cmd, vs.v);
   dr_a3xx_emit_textures(cmd, vs.shader);
   dr_a3xx_emit_textures(cmd, fs.shader);

   dr_a3xx_emit_vertex_input(cmd, vs.shader);

   cmd->state.dirty = 0;
   cmd->state.indexed = indexed;
   vk_dynamic_graphics_state_clear_dirty(dyn);
   return true;
}

static void
dr_a3xx_emit_vs_params(struct dr_cs *cs, const struct ir3_shader_variant *vs,
                       uint32_t draw_id, uint32_t vertex_base,
                       uint32_t first_instance, bool indexed, uint32_t view)
{
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(vs)->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
   uint32_t params[8] = { 0 };

   if (!alloc->size_vec4 || alloc->offset_vec4 >= vs->constlen)
      return;

   params[IR3_DP_VS(draw_id)] = draw_id;
   params[IR3_DP_VS(vtxid_base)] = vertex_base;
   params[IR3_DP_VS(instid_base)] = first_instance;
   params[IR3_DP_VS(is_indexed_draw)] = indexed ? ~0u : 0;
   params[IR3_DP_VS(view_index)] = view;
   dr_a3xx_emit_consts(cs, MESA_SHADER_VERTEX, alloc->offset_vec4,
                       MIN2(2, vs->constlen - alloc->offset_vec4) * 4, params);
}

/* The instanced attributes from an instance on: those that have none of them in
 * the buffer are zero.  Returns how many instances that is right for.  The GPU
 * hangs in the next draw unless all of the VFD_FETCH are written again.
 */
static uint32_t
dr_a3xx_emit_instanced(struct dr_cmd_buffer *cmd, uint32_t instance)
{
   struct dr_cs *cs = &cmd->cs;
   const bool same = cmd->state.fetch_instance == instance;
   uint32_t left = ~0u;

   if (!cmd->state.instanced)
      return left;

   for (uint32_t j = 0; j < cmd->state.fetch_count; j++) {
      const struct dr_a3xx_fetch *fetch = &cmd->state.fetch[j];
      const bool none = fetch->last < instance;

      if (!none && fetch->stride)
         left = MIN2(left, fetch->last - instance + 1);
      if (same)
         continue;
      dr_cs_pkt0(cs, REG_A3XX_VFD_FETCH(j), 2);
      dr_cs_emit(cs, none ? fetch->instr_0 &
                               ~A3XX_VFD_FETCH_INSTR_0_BUFSTRIDE__MASK
                          : fetch->instr_0);
      dr_cs_emit(cs, none ? dr_global_iova(cs->dev, zero)
                          : fetch->iova + instance * fetch->stride);
   }
   cmd->state.fetch_instance = instance;

   return left;
}

/* The dword of CP_DRAW_INDX that has the kind of the draw, of one instance */
static uint32_t
dr_a3xx_draw_initiator(const struct dr_cmd_buffer *cmd,
                       const struct ir3_shader_variant *vs, bool indexed)
{
   const uint32_t bytes = cmd->state.index_bytes;
   const enum pc_di_index_size size = !indexed ? INDEX_SIZE_IGN :
                                      bytes == 4 ? INDEX_SIZE_32_BIT :
                                      bytes == 2 ? INDEX_SIZE_16_BIT
                                                 : INDEX_SIZE_8_BIT;
   enum pc_di_primtype prim =
      dr_primtype(cmd->vk.dynamic_graphics_state.ia.primitive_topology);
   if (prim == DI_PT_POINTLIST && vs->writes_psize)
      prim = DI_PT_POINTLIST_PSIZE;

   return prim | (indexed ? DI_SRC_SEL_DMA : DI_SRC_SEL_AUTO_INDEX) << 6 |
          IGNORE_VISIBILITY << 9 | (size & 1) << 11 | (size >> 1) << 13 |
          1 << 14;
}

static void
dr_a3xx_draw_view(struct dr_cmd_buffer *cmd, bool indexed, uint32_t count,
                  uint32_t instances, uint32_t first, int32_t vertex_offset,
                  uint32_t first_instance, uint32_t draw_id)
{
   struct dr_cs *cs = &cmd->cs;

   if (!count || !instances || !dr_a3xx_draw_state(cmd, indexed))
      return;

   const struct ir3_shader_variant *vs =
      cmd->state.shaders[MESA_SHADER_VERTEX]->variant;
   const uint32_t vertex_base = indexed ? vertex_offset : first;
   const uint32_t bytes = cmd->state.index_bytes;
   const uint32_t initiator = dr_a3xx_draw_initiator(cmd, vs, indexed);
   /* none of the indices past the buffer */
   const uint32_t in_buffer = indexed ? cmd->state.index_size / bytes : 0;
   first = indexed ? MIN2(first, in_buffer) : first;

   /* the packet has 8 bits for the instances */
   for (uint32_t done = 0, n; done < instances; done += n) {
      n = MIN3(instances - done, DR_A3XX_DRAW_INSTANCES,
               dr_a3xx_emit_instanced(cmd, first_instance + done));

      dr_a3xx_emit_vs_params(cs, vs, draw_id, vertex_base,
                             first_instance + done, indexed,
                             cmd->state.render.view);

      dr_cs_pkt0(cs, REG_A3XX_VFD_INDEX_MIN, 4);
      dr_cs_emit(cs, 0);
      dr_cs_emit(cs, cmd->state.max_vertex);
      dr_cs_emit(cs, first_instance + done);
      dr_cs_emit(cs, vertex_base);

      dr_cs_pkt3(cs, CP_DRAW_INDX, indexed ? 5 : 3);
      dr_cs_emit(cs, 0);
      if (cmd->rp_binning && !cmd->rp_bin_pass && cs->cur < cs->end)
         util_dynarray_append(&cmd->rp_draws, cs->cur);
      dr_cs_emit(cs, initiator | (n - 1) << 24);
      dr_cs_emit(cs, count);
      if (indexed) {
         dr_cs_emit(cs, cmd->state.index_iova + first * bytes);
         dr_cs_emit(cs, MIN2(count, in_buffer - first) * bytes);
      }
   }
}

/* Again, for the binning pass: from the state the first one began with */
static void
dr_a3xx_draw_binned(struct dr_cmd_buffer *cmd, bool indexed, uint32_t count,
                    uint32_t instances, uint32_t first, int32_t vertex_offset,
                    uint32_t first_instance, uint32_t draw_id)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const bool dirty = cmd->state.dirty || !BITSET_IS_EMPTY(dyn->dirty) ||
                      indexed != cmd->state.indexed;
   const uint32_t fetch_instance = cmd->state.fetch_instance;

   dr_a3xx_draw_view(cmd, indexed, count, instances, first, vertex_offset,
                     first_instance, draw_id);
   /* or out of GMEM meanwhile */
   if (!cmd->rp_binning)
      return;

   if (dirty)
      cmd->state.dirty = DR_DIRTY_ALL;
   cmd->state.fetch_instance = fetch_instance;

   struct dr_cs cs = cmd->cs;
   cmd->cs = cmd->bin_cs;
   cmd->rp_bin_pass = true;
   dr_a3xx_draw_view(cmd, indexed, count, instances, first, vertex_offset,
                     first_instance, draw_id);
   cmd->rp_bin_pass = false;
   cmd->bin_cs = cmd->cs;
   cmd->cs = cs;
}

/* What is the same in all the draws of them, the shader writing the rest */
static void
dr_a3xx_init_draw_ibs(struct dr_cmd_buffer *cmd, bool indexed,
                      const struct ir3_shader_variant *vs, char *ibs,
                      uint32_t ib_stride, uint32_t count)
{
   const uint32_t fetch_count =
      cmd->state.instanced ? cmd->state.fetch_count : 0;
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(vs)->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
   const uint32_t params_vec4 =
      !alloc->size_vec4 || alloc->offset_vec4 >= vs->constlen
         ? 0 : MIN2(2, vs->constlen - alloc->offset_vec4);

   for (uint32_t i = 0; i < count; i++) {
      uint32_t *fetch = (uint32_t *)(ibs + i * ib_stride);

      for (uint32_t j = 0; j < fetch_count; j++) {
         fetch[0] = pm4_pkt0_hdr(REG_A3XX_VFD_FETCH(j), 2);
         fetch += 3;
      }

      struct dr_a3xx_draw_ib *ib = (struct dr_a3xx_draw_ib *)fetch;
      *ib = (struct dr_a3xx_draw_ib) {
         .hdr = pm4_pkt3_hdr(CP_NOP, sizeof(*ib) / 4 - 1),
         .index_max = cmd->state.max_vertex,
         .params_hdr = { pm4_pkt3_hdr(CP_NOP, 10) },
         .draw_hdr = pm4_pkt3_hdr(CP_DRAW_INDX, indexed ? 5 : 3),
         .index_iova = CP_TYPE2_PKT,
         .index_bytes = CP_TYPE2_PKT,
      };
      if (params_vec4) {
         ib->params_hdr[0] =
            pm4_pkt3_hdr(CP_LOAD_STATE, 2 + params_vec4 * 4);
         ib->params_hdr[1] =
            CP_LOAD_STATE_0_DST_OFF(alloc->offset_vec4 * 2) |
            CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
            CP_LOAD_STATE_0_STATE_BLOCK(SB_VERT_SHADER) |
            CP_LOAD_STATE_0_NUM_UNIT(params_vec4 * 2);
         ib->params_hdr[2] = CP_LOAD_STATE_1_STATE_TYPE(ST_CONSTANTS);
         if (params_vec4 == 2) {
            ib->params[IR3_DP_VS(is_indexed_draw)] = indexed ? ~0u : 0;
            ib->params[IR3_DP_VS(view_index)] = cmd->state.render.view;
         } else {
            for (uint32_t j = 4; j < 8; j++)
               ib->params[j] = CP_TYPE2_PKT;
         }
      }
   }
}

static void
dr_a3xx_emit_ib(struct dr_cs *cs, uint32_t iova, uint32_t size_dw)
{
   dr_cs_pkt3(cs, CP_INDIRECT_BUFFER_PFD, 2);
   dr_cs_emit(cs, iova);
   dr_cs_emit(cs, size_dw);
   dr_cs_reserve(cs, 1);
   dr_cs_emit(cs, CP_TYPE2_PKT);
}

/* The instances past the first chunks of an indirect draw, which the CP skips
 * unless the shader found some: for each pass, the commands in cmd->rp_ibs,
 * which write the chunks at ibs for what the CP puts in pass_iova, and those
 * chunks.
 */
static void
dr_a3xx_emit_more_draws(struct dr_cmd_buffer *cmd,
                        const struct dr_a3xx_draw_info *info,
                        uint32_t pass_iova, uint32_t ibs, uint32_t ibs_dw)
{
   struct dr_cs *cs = &cmd->cs;
   const uint32_t info_dw = sizeof(*info) / 4;
   const uint32_t body_dw =
      2 + info_dw +
      4 * util_dynarray_num_elements(&cmd->rp_ibs, struct dr_cs_ib) + 2 + 4;

   for (uint32_t i = 0; i < DR_A3XX_DRAW_MORE_PASSES; i++) {
      struct dr_a3xx_draw_info pass = *info;
      pass.done = (DR_A3XX_DRAW_IB_CHUNKS + i * DR_A3XX_DRAW_MORE_CHUNKS) *
                  DR_A3XX_DRAW_INSTANCES;

      /* what is skipped has to be in one chunk */
      dr_cs_reserve(cs, 2 + 5 + body_dw);
      dr_cs_pkt3(cs, CP_WAIT_FOR_ME, 1);
      dr_cs_emit(cs, 0);
      dr_cs_pkt3(cs, CP_COND_EXEC, 4);
      dr_cs_emit(cs, info->more >> 2);
      dr_cs_emit(cs, info->more >> 2);
      dr_cs_emit(cs, 0xffff);
      dr_cs_emit(cs, body_dw);

      ASSERTED const uint32_t *start = cs->cur;
      dr_cs_pkt3(cs, CP_MEM_WRITE, 1 + info_dw);
      dr_cs_emit(cs, pass_iova);
      for (uint32_t j = 0; j < info_dw; j++)
         dr_cs_emit(cs, ((const uint32_t *)&pass)[j]);
      util_dynarray_foreach(&cmd->rp_ibs, struct dr_cs_ib, ib)
         dr_a3xx_emit_ib(cs, ib->iova, ib->size_dw);
      dr_cs_pkt3(cs, CP_WAIT_FOR_ME, 1);
      dr_cs_emit(cs, 0);
      dr_a3xx_emit_ib(cs, ibs, ibs_dw);
      assert(!start || cs->cur - start == body_dw);
   }
}

/* a3xx has no packet for them: a shader writes those of each draw, with the
 * instances in parts. TODO: more than 266240 of them
 */
static void
dr_a3xx_draw_indirect_view(struct dr_cmd_buffer *cmd, bool indexed,
                           uint32_t src, uint32_t draw_count, uint32_t stride)
{
   struct dr_cs *cs = &cmd->cs;
   const uint32_t chunks = DR_A3XX_DRAW_IB_CHUNKS;
   uint64_t iova, more_iova, info_iova;

   if (!draw_count || !cmd->state.shaders[MESA_SHADER_VERTEX] ||
       !cmd->state.render.active)
      return;

   const struct ir3_shader_variant *vs =
      cmd->state.shaders[MESA_SHADER_VERTEX]->variant;

   /* what the vertex input is, before the dispatches */
   dr_a3xx_draw_state(cmd, indexed);
   const uint32_t instanced = cmd->state.instanced;
   const uint32_t fetch_count = instanced ? cmd->state.fetch_count : 0;
   const uint32_t ib_stride =
      fetch_count * 3 * sizeof(uint32_t) + sizeof(struct dr_a3xx_draw_ib);
   const uint32_t parts = dr_a3xx_draw_parts(chunks, instanced);
   const uint32_t more_parts =
      dr_a3xx_draw_parts(DR_A3XX_DRAW_MORE_CHUNKS, instanced);
   uint64_t fetch_iova = 0;

   if (fetch_count) {
      struct dr_a3xx_fetch *fetch =
         dr_cmd_alloc(cmd, fetch_count * sizeof(*fetch), 16, &fetch_iova);
      if (!fetch)
         return;
      memcpy(fetch, cmd->state.fetch, fetch_count * sizeof(*fetch));
   }

   char *ibs = dr_cmd_alloc(cmd, draw_count * parts * ib_stride, 32, &iova);
   char *more_ibs = dr_cmd_alloc(cmd, more_parts * ib_stride, 32, &more_iova);
   /* that of each draw, that of the pass past the first chunks, then whether
    * there are some in each draw
    */
   struct dr_a3xx_draw_info *info = dr_cmd_alloc(
      cmd, (draw_count + 1) * sizeof(*info) + draw_count * sizeof(uint32_t),
      16, &info_iova);
   if (!ibs || !more_ibs || !info)
      return;

   const uint32_t pass_iova = info_iova + draw_count * sizeof(*info);
   struct dr_a3xx_patch_draw args = {
      .chunks = chunks,
      .parts = parts,
      .ib_stride = ib_stride,
      .fetch_iova = fetch_iova,
      .fetch_count = fetch_count,
      .zero_iova = dr_global_iova(cs->dev, zero),
      .initiator = dr_a3xx_draw_initiator(cmd, vs, indexed),
      .index_iova = cmd->state.index_iova,
      .index_size = cmd->state.index_size,
      .index_bytes = cmd->state.index_bytes,
   };

   for (uint32_t i = 0; i < draw_count; i++) {
      info[i] = (struct dr_a3xx_draw_info) {
         .src = src + i * stride,
         .draw_id = i,
         .more = pass_iova + sizeof(*info) + i * sizeof(uint32_t),
      };
      args.info = info_iova + i * sizeof(*info);
      args.ib = iova + i * parts * ib_stride;
      dr_a3xx_meta_patch_draw(cmd, indexed, &args);
   }

   /* out of UCHE before the CP reads them, and the state of the render pass
    * after that of the dispatches
    */
   dr_a3xx_emit_draw_init(cs);
   dr_a3xx_emit_render_targets(cmd);
   dr_a3xx_draw_state(cmd, indexed);

   dr_a3xx_init_draw_ibs(cmd, indexed, vs, ibs, ib_stride,
                         draw_count * parts);
   dr_a3xx_init_draw_ibs(cmd, indexed, vs, more_ibs, ib_stride,
                         more_parts);

   /* the same for the chunks past the first ones, recorded once, apart */
   struct dr_cs main_cs = cmd->cs;
   cmd->cs = cmd->rp_cs;
   util_dynarray_clear(&cmd->rp_ibs);
   dr_cs_ib_begin(cs, &cmd->rp_ibs);
   args.info = pass_iova;
   args.chunks = DR_A3XX_DRAW_MORE_CHUNKS;
   args.parts = more_parts;
   args.ib = more_iova;
   dr_a3xx_emit_flush_all(cs);
   dr_a3xx_meta_patch_draw(cmd, indexed, &args);
   dr_a3xx_emit_draw_init(cs);
   dr_a3xx_emit_render_targets(cmd);
   dr_a3xx_draw_state(cmd, indexed);
   dr_cs_ib_end(cs);
   cmd->rp_cs = cmd->cs;
   cmd->cs = main_cs;

   /* not fetched before it is written */
   dr_cs_pkt3(cs, CP_WAIT_FOR_ME, 1);
   dr_cs_emit(cs, 0);
   for (uint32_t i = 0; i < draw_count; i++) {
      dr_a3xx_emit_ib(cs, iova + i * parts * ib_stride,
                      parts * ib_stride / 4);
      dr_a3xx_emit_more_draws(cmd, &info[i], pass_iova, more_iova,
                              more_parts * ib_stride / 4);
   }

   /* the instanced attributes are of the last of them */
   if (instanced)
      cmd->state.dirty |= DR_DIRTY_VERTEX_BUFFERS;
}

/* The views a draw is for, the one the targets are at first: a3xx has no
 * multiview, so a draw is one draw for each
 */
static uint32_t
dr_a3xx_next_view(struct dr_cmd_buffer *cmd, uint32_t *views)
{
   const uint32_t at = cmd->state.render.view;
   const uint32_t view = *views & BITFIELD_BIT(at) ? at : ffs(*views) - 1;

   *views &= ~BITFIELD_BIT(view);
   return view;
}

/* The rasterizer does not reach all the pixels of a large target with
 * samples: the draws are repeated for each part of it the scissor has. True
 * if there is another one, to which the next draw is then; the first one is
 * left after the last.
 */
static bool
dr_a3xx_next_window(struct dr_cmd_buffer *cmd)
{
   struct dr_render_state *r = &cmd->state.render;
   const VkRect2D *sc = &cmd->vk.dynamic_graphics_state.vp.scissors[0];
   const uint32_t width = r->area.offset.x + r->area.extent.width;
   const uint32_t height = r->area.offset.y + r->area.extent.height;
   uint32_t x = r->window[0], y = r->window[1];

   if (dr_a3xx_raster_scale(r) == 1)
      return false;

   const uint32_t rows = dr_a3xx_window_height(r);
   if (width <= DR_A3XX_MS_WINDOW && height <= rows)
      return false;

   do {
      x += DR_A3XX_MS_WINDOW;
      if (x >= width) {
         x = 0;
         y += rows;
      }
      if (y >= height)
         x = y = 0;
   } while ((x || y) &&
            (sc->offset.x >= (int64_t)x + DR_A3XX_MS_WINDOW ||
             sc->offset.y >= (int64_t)y + rows ||
             (int64_t)sc->offset.x + sc->extent.width <= x ||
             (int64_t)sc->offset.y + sc->extent.height <= y));

   if (x != r->window[0] || y != r->window[1]) {
      r->window[0] = x;
      r->window[1] = y;
      dr_a3xx_emit_flush_all(&cmd->cs);
      dr_a3xx_emit_render_targets(cmd);
   }

   return x || y;
}

/* a3xx runs a fragment shader once for all the samples of a pixel: the draws
 * with one that is to be run for each are repeated, with the mask of one of
 * them.  True if there is another, which the next draw is for then; the first
 * one after the last.
 */
static bool
dr_a3xx_next_sample(struct dr_cmd_buffer *cmd)
{
   struct dr_render_state *r = &cmd->state.render;

   if (!dr_a3xx_per_sample(cmd))
      return false;

   r->sample = (r->sample + 1) % 4;
   cmd->state.dirty |= DR_DIRTY_PROGRAM;
   return r->sample;
}

/* The second halves of the attachments of 128 bits with no target, see
 * dr_a3xx_half_targets(): the draws are repeated for them, to the targets of
 * the attachments, the others not written.  True if that is next; the first
 * draws after.
 */
static bool
dr_a3xx_next_half(struct dr_cmd_buffer *cmd)
{
   struct dr_render_state *r = &cmd->state.render;

   if (!r->half_pass && !dr_a3xx_spilled(r))
      return false;

   r->half_pass = !r->half_pass;
   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_emit_render_targets(cmd);
   cmd->state.dirty = DR_DIRTY_ALL;
   return r->half_pass;
}

static void
dr_a3xx_draw(struct dr_cmd_buffer *cmd, bool indexed, uint32_t count,
             uint32_t instances, uint32_t first, int32_t vertex_offset,
             uint32_t first_instance, uint32_t draw_id)
{
   uint32_t views = cmd->state.render.view_mask;

   cmd->state.render.draws++;
   cmd->state.render.vertices += (uint64_t)count * instances;
   do {
      if (views) {
         const uint32_t view = dr_a3xx_next_view(cmd, &views);
         if (view != cmd->state.render.view)
            dr_a3xx_cmd_set_layer(cmd, view);
      }
      do {
         if (cmd->rp_binning)
            dr_a3xx_draw_binned(cmd, indexed, count, instances, first,
                                vertex_offset, first_instance, draw_id);
         else
            dr_a3xx_draw_view(cmd, indexed, count, instances, first,
                              vertex_offset, first_instance, draw_id);
      } while (dr_a3xx_next_sample(cmd) || dr_a3xx_next_window(cmd) ||
               dr_a3xx_next_half(cmd));
   } while (views);
}

static void
dr_a3xx_draw_indirect(struct dr_cmd_buffer *cmd, bool indexed, uint32_t src,
                      uint32_t draw_count, uint32_t stride)
{
   uint32_t views = cmd->state.render.view_mask;

   dr_a3xx_render_sysmem(cmd);
   do {
      if (views) {
         const uint32_t view = dr_a3xx_next_view(cmd, &views);
         if (view != cmd->state.render.view)
            dr_a3xx_cmd_set_layer(cmd, view);
      }
      do {
         dr_a3xx_draw_indirect_view(cmd, indexed, src, draw_count, stride);
      } while (dr_a3xx_next_sample(cmd) || dr_a3xx_next_window(cmd) ||
               dr_a3xx_next_half(cmd));
   } while (views);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                        VkDeviceSize offset, uint32_t drawCount,
                        uint32_t stride)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);

   dr_a3xx_draw_indirect(cmd, false, buffer->iova + offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                               VkDeviceSize offset, uint32_t drawCount,
                               uint32_t stride)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);

   dr_a3xx_draw_indirect(cmd, true, buffer->iova + offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                uint32_t instanceCount, uint32_t firstVertex,
                uint32_t firstInstance)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_a3xx_draw(cmd, false, vertexCount, instanceCount, firstVertex, 0,
                firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                       uint32_t instanceCount, uint32_t firstIndex,
                       int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_a3xx_draw(cmd, true, indexCount, instanceCount, firstIndex, vertexOffset,
                firstInstance, 0);
}

/* The binding of the buffers, which emits nothing: that of a5xx */
VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer,
                              uint32_t firstBinding, uint32_t bindingCount,
                              const VkBuffer *pBuffers,
                              const VkDeviceSize *pOffsets,
                              const VkDeviceSize *pSizes,
                              const VkDeviceSize *pStrides)
{
   dr_a5xx_CmdBindVertexBuffers2(commandBuffer, firstBinding, bindingCount,
                                 pBuffers, pOffsets, pSizes, pStrides);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdBindIndexBuffer2(VkCommandBuffer commandBuffer, VkBuffer buffer,
                            VkDeviceSize offset, VkDeviceSize size,
                            VkIndexType indexType)
{
   dr_a5xx_CmdBindIndexBuffer2(commandBuffer, buffer, offset, size, indexType);
}
