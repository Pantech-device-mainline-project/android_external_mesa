/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The clears of the load ops by the resolve engine (RB_CLEAR_CNTL
 * FAST_CLEAR, the value in RB_CLEAR_COLOR_DW*, the blit event), as the blob
 * and Gallium clear, in less time than a draw: in memory, a pass of no draws
 * over 1080x1920 with UBWC takes 1.05 ms instead of 1.86 on Adreno 505.
 *
 * Whether the render pass runs in memory or in GMEM is decided at its end
 * (dr_cmd_gmem.c), so:
 * - The colour attachments it clears in memory as a draw would, pixel for
 *   pixel (RGBA8, tiled, the render area of its blocks of 16x4 pixels or up
 *   to the edges: it goes by them, a clear from 100,50 starts at 112,52),
 *   are left out of the draws of the clears, and cleared by it in either.
 * - The draws of the other clears are recorded first, apart; GMEM leaves
 *   them out when it clears all of those attachments itself.
 */

#include "dr_cmd_buffer.h"

#include <math.h>

#include "util/format/u_format.h"
#include "util/u_pack_color.h"
#include "vk_format.h"

#include "fdl/fd5_format_table.h"

#include "dr_device.h"
#include "dr_hw.h"
#include "dr_image.h"

/* the render area of whole blocks of the resolve engine, or to the edges */
static bool
dr_clear_area_ok(const struct dr_render_state *r,
                 const struct dr_image_view *view)
{
   const uint32_t x2 = r->area.offset.x + r->area.extent.width;
   const uint32_t y2 = r->area.offset.y + r->area.extent.height;

   return r->area.offset.x % 16 == 0 && r->area.offset.y % 4 == 0 &&
          (x2 % 16 == 0 || x2 >= view->vk.extent.width) &&
          (y2 % 4 == 0 || y2 >= view->vk.extent.height);
}

/* what the resolve engine clears in memory */
static bool
dr_clear_sysmem_ok(const struct dr_render_state *r,
                   const struct dr_image_view *view, VkFormat format)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);

   return vk_format_to_pipe_format(format) == PIPE_FORMAT_R8G8B8A8_UNORM &&
          image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          fdl_tile_mode(&image->layout[0], view->vk.base_mip_level) !=
             TILE5_LINEAR &&
          r->layer_count == 1 && !r->view_mask && dr_clear_area_ok(r, view);
}

/* At vkCmdBeginRendering(), before the clears are drawn: those left out of
 * the draws, in info (whose colour attachments are copied to color_atts)
 */
void
dr_clear_begin(struct dr_cmd_buffer *cmd, VkRenderingInfo *info,
               VkRenderingAttachmentInfo *color_atts)
{
   struct dr_render_state *r = &cmd->state.render;

   r->fast_clear_color = 0;
   r->clear_ibs = 0;
   r->gmem_clears = false;

   if (!cmd->rp_recording || debug_get_bool_option("DORAJI_NOFASTCLEAR", false))
      return;

   bool gmem = true, any = false;
   memcpy(color_atts, info->pColorAttachments,
          sizeof(*color_atts) * r->color_count);
   info->pColorAttachments = color_atts;

   for (uint32_t i = 0; i < r->color_count; i++) {
      const struct dr_image_view *view = r->color[i];

      if (!view || color_atts[i].loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;
      any = true;

      if (dr_clear_sysmem_ok(r, view, r->color_format[i])) {
         r->fast_clear_color |= 1u << i;
         color_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
         continue;
      }

      const enum pipe_format pformat =
         vk_format_to_pipe_format(r->color_format[i]);
      if (fd5_pipe2color(pformat) == RB5_NONE ||
          util_format_is_compressed(pformat) || !dr_clear_area_ok(r, view))
         gmem = false;
   }

   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   const bool zs_clear =
      (r->depth && r->depth_att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) ||
      (r->stencil && r->stencil_att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   if (zs && zs_clear) {
      any = true;
      switch (zs->vk.image->format) {
      case VK_FORMAT_D16_UNORM:
      case VK_FORMAT_X8_D24_UNORM_PACK32:
      case VK_FORMAT_D24_UNORM_S8_UINT:
         if (!dr_clear_area_ok(r, zs))
            gmem = false;
         break;
      default:
         gmem = false;
      }
   }

   r->gmem_clears = gmem && any;
}

/* the value of a colour clear, in the swap of the target (fd5_clear()) */
static void
dr_clear_color_value(enum pipe_format format, const VkClearColorValue *value,
                     uint32_t dw[4])
{
   union util_color uc = { 0 };

   if (format == PIPE_FORMAT_R8G8B8A8_UNORM) {
      /* each component rounded to the nearest, as the pixels of a draw are
       * (util_pack_color_union() has 0.3 as 76, the hardware 77)
       */
      for (unsigned c = 0; c < 4; c++) {
         float f = value->float32[c];
         f = f > 0.0f ? MIN2(f, 1.0f) : 0.0f; /* 0 for NaN too */
         uc.ui[0] |= (uint32_t)lroundf(f * 255.0f) << (8 * c);
      }
   } else {
      union pipe_color_union color, swapped;
      memcpy(&color, value, sizeof(color));

      switch (fd5_pipe2swap(format)) {
      case WZYX:
         swapped = color;
         break;
      case WXYZ:
         swapped.ui[2] = color.ui[0];
         swapped.ui[1] = color.ui[1];
         swapped.ui[0] = color.ui[2];
         swapped.ui[3] = color.ui[3];
         break;
      case ZYXW:
         swapped.ui[3] = color.ui[0];
         swapped.ui[0] = color.ui[1];
         swapped.ui[1] = color.ui[2];
         swapped.ui[2] = color.ui[3];
         break;
      case XYZW:
      default:
         swapped.ui[3] = color.ui[0];
         swapped.ui[2] = color.ui[1];
         swapped.ui[1] = color.ui[2];
         swapped.ui[0] = color.ui[3];
         break;
      }
      util_pack_color_union(format, &uc, &swapped);
   }

   memcpy(dw, uc.ui, 4 * sizeof(uint32_t));
}

static void
dr_clear_blit(struct dr_cmd_buffer *cmd, enum a5xx_blit_buf buf,
              uint32_t mask, const uint32_t dw[4])
{
   struct dr_cs *cs = &cmd->cs;

   dr_cs_reg(cs, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(buf));
   dr_cs_reg(cs, REG_A5XX_RB_CLEAR_CNTL,
             A5XX_RB_CLEAR_CNTL_FAST_CLEAR | A5XX_RB_CLEAR_CNTL_MASK(mask));
   dr_cs_pkt4(cs, REG_A5XX_RB_CLEAR_COLOR_DW0, 4);
   for (unsigned i = 0; i < 4; i++)
      dr_cs_emit(cs, dw[i]);
   dr_emit_event(cs, cmd->cs.dev, CCU_RESOLVE, true);
}

static void
dr_clear_window(struct dr_cs *cs, uint32_t x1, uint32_t y1, uint32_t x2,
                uint32_t y2)
{
   dr_cs_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_1_X(x1) | A5XX_RB_RESOLVE_CNTL_1_Y(y1));
   dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_2_X(x2) | A5XX_RB_RESOLVE_CNTL_2_Y(y2));
}

/* In memory, before the commands of the pass, the render targets bound */
void
dr_clear_sysmem(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;
   const uint32_t render_cntl = dr_emit_mrt(cmd, false);

   dr_cs_reg(cs, REG_A5XX_RB_RENDER_COMPONENTS, 0xffffffff);
   /* a blit: without the bit of the draws */
   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL, render_cntl & ~0x8u);
   dr_clear_window(cs, r->area.offset.x, r->area.offset.y,
                   r->area.offset.x + r->area.extent.width - 1,
                   r->area.offset.y + r->area.extent.height - 1);

   u_foreach_bit (i, r->fast_clear_color) {
      uint32_t dw[4];
      dr_clear_color_value(vk_format_to_pipe_format(r->color_format[i]),
                           &r->color_att[i].clearValue.color, dw);
      dr_clear_blit(cmd, BLIT_MRT0 + i, 0xf, dw);
   }

   dr_cs_reg(cs, REG_A5XX_RB_CLEAR_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL, render_cntl);
}

/* In GMEM, in each tile before the commands of the pass, the targets bound
 * in GMEM: the rectangle of the tile in the render area
 */
void
dr_clear_gmem(struct dr_cmd_buffer *cmd, uint32_t x1, uint32_t y1,
              uint32_t x2, uint32_t y2)
{
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;

   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL, 0);
   dr_clear_window(cs, x1, y1, x2, y2);

   for (uint32_t i = 0; i < r->color_count; i++) {
      if (!(r->fast_clear_color & (1u << i)) &&
          !(r->gmem_clears && r->color[i] &&
            r->color_att[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))
         continue;

      uint32_t dw[4];
      dr_clear_color_value(vk_format_to_pipe_format(r->color_format[i]),
                           &r->color_att[i].clearValue.color, dw);
      dr_clear_blit(cmd, BLIT_MRT0 + i, 0xf, dw);
   }

   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   if (r->gmem_clears && zs) {
      const bool d = r->depth &&
                     r->depth_att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
      const bool s = r->stencil &&
                     vk_format_has_stencil(zs->vk.image->format) &&
                     r->stencil_att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
      if (d || s) {
         const enum pipe_format pformat =
            vk_format_to_pipe_format(zs->vk.image->format);
         uint32_t dw[4] = {
            util_pack_z_stencil(pformat,
                                r->depth_att.clearValue.depthStencil.depth,
                                r->stencil_att.clearValue.depthStencil.stencil),
         };
         dr_clear_blit(cmd, BLIT_ZS, COND(d, 0x1) | COND(s, 0x2), dw);
      }
   }

   dr_cs_reg(cs, REG_A5XX_RB_CLEAR_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL, 0x8);
}
