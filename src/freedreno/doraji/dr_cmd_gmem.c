/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The render passes of a primary are recorded apart (rp_cs) and run at
 * vkCmdEndRendering(): in system memory, once, or tile by tile in GMEM, as
 * the Gallium driver does (fd5_gmem.c). In GMEM the commands of the render
 * pass run once for each tile: the attachments are loaded into GMEM before,
 * by the resolve engine, and stored after.
 *
 * Without binning each tile runs all the draws, which costs more than GMEM
 * saves once there are many tiles: GMEM for a few tiles only. But for the
 * render passes that clear a depth attachment (the 3D ones), with binning:
 * there the depth tests and writes stay in GMEM, where in memory they read
 * and write the depth buffer for every fragment (a full-screen draw behind
 * others 0.76 ns a pixel in memory, 0.15 in GMEM, on Adreno 505).
 *
 * The binning pass runs the commands of the render pass over the whole
 * framebuffer first, which make the visibility stream of each pipe of tiles:
 * what of each draw each tile sees. The draws use it in the tiles
 * (USE_VISIBILITY), and ignore it elsewhere (CP_SET_VISIBILITY_OVERRIDE).
 */

#include "dr_cmd_buffer.h"

#include "util/format/u_format.h"
#include "util/u_debug.h"
#include "vk_format.h"

#include "fdl/fd5_format_table.h"

#include "dr_bo.h"
#include "dr_device.h"
#include "dr_hw.h"
#include "dr_image.h"
#include "dr_physical_device.h"

DEBUG_GET_ONCE_BOOL_OPTION(sysmem, "DORAJI_SYSMEM", false)
DEBUG_GET_ONCE_BOOL_OPTION(gmem, "DORAJI_GMEM", false)
DEBUG_GET_ONCE_BOOL_OPTION(nobin, "DORAJI_NOBIN", false)

/* the tiles that GMEM is for without binning, unless DORAJI_GMEM */
#define DR_GMEM_MAX_TILES 4

/* the attachments of a tile, a multiple of 4 pages apart, as Gallium */
#define DR_GMEM_ALIGN (4 * 4096)

/* the pipes of the binning pass, and the bytes of the stream of each */
#define DR_VSC_PIPES 16
#define DR_VSC_PIPE_SIZE 0x20000

void
dr_cmd_call_ib(struct dr_cmd_buffer *cmd, uint64_t iova, uint32_t size_dw)
{
   /* within a render pass recorded apart, which is itself called as an IB:
    * among its IBs, as IBs do not nest further
    */
   if (cmd->rp_recording) {
      struct dr_cs *cs = &cmd->cs;
      const struct dr_cs_ib ib = { .iova = iova, .size_dw = size_dw };

      dr_cs_ib_end(cs);
      util_dynarray_append(&cmd->rp_ibs, ib);
      dr_cs_ib_begin(cs, &cmd->rp_ibs);
      return;
   }

   dr_cs_pkt7(&cmd->cs, CP_INDIRECT_BUFFER_PFE, 3);
   dr_cs_emit_qw(&cmd->cs, iova);
   dr_cs_emit(&cmd->cs, size_dw);
}

static void
dr_rp_swap(struct dr_cmd_buffer *cmd)
{
   struct dr_cs cs = cmd->cs;
   cmd->cs = cmd->rp_cs;
   cmd->rp_cs = cs;
}

/* the commands of the render pass, from the IB first on */
static void
dr_rp_replay(struct dr_cmd_buffer *cmd, uint32_t first)
{
   struct dr_cs *cs = &cmd->cs;
   const struct dr_cs_ib *ibs = cmd->rp_ibs.data;
   const uint32_t count =
      util_dynarray_num_elements(&cmd->rp_ibs, struct dr_cs_ib);

   for (uint32_t i = first; i < count; i++) {
      dr_cs_pkt7(cs, CP_INDIRECT_BUFFER_PFE, 3);
      dr_cs_emit_qw(cs, ibs[i].iova);
      dr_cs_emit(cs, ibs[i].size_dw);
   }
}

/* Recorded apart: the render passes of a primary that are whole, of one
 * view (which the draws set as they go, see dr_cmd_set_view())
 */
void
dr_cmd_render_begin(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;

   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || r->view_mask ||
       (r->info.flags & (VK_RENDERING_SUSPENDING_BIT |
                         VK_RENDERING_RESUMING_BIT)))
      return;

   util_dynarray_clear(&cmd->rp_ibs);
   dr_rp_swap(cmd);
   cmd->rp_recording = true;
   dr_cs_ib_begin(&cmd->cs, &cmd->rp_ibs);
}

/* the bytes a texel of an attachment takes in GMEM; 0 for one GMEM does
 * not have
 */
static uint32_t
dr_gmem_cpp(const struct dr_image_view *view, VkFormat format)
{
   if (!view)
      return 0;

   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   if (image->vk.samples != VK_SAMPLE_COUNT_1_BIT || image->plane_count != 1)
      return 0;

   switch (image->vk.format) {
   case VK_FORMAT_D16_UNORM:
      return 2;
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_D32_SFLOAT:
      return 4;
   case VK_FORMAT_S8_UINT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return 0;
   default:
      break;
   }

   const enum pipe_format pformat = vk_format_to_pipe_format(format);
   if (fd5_pipe2color(pformat) == RB5_NONE ||
       util_format_is_compressed(pformat))
      return 0;
   return util_format_get_blocksize(pformat);
}

/* Where the attachments are in tiles of nx x ny of the framebuffer: false
 * when they do not fit (fd_gmem.c layout_gmem())
 */
static bool
dr_gmem_layout(struct dr_cmd_buffer *cmd, const uint32_t *cpp,
               uint32_t zs_cpp, uint32_t width, uint32_t height, uint32_t nx,
               uint32_t ny)
{
   const struct fd_dev_info *info = cmd->cs.dev->pdev->info;
   struct dr_render_state *r = &cmd->state.render;
   const uint32_t bin_w = align(DIV_ROUND_UP(width, nx), info->tile_align_w);
   const uint32_t bin_h = align(DIV_ROUND_UP(height, ny), info->tile_align_h);
   uint32_t total = 0;

   if (bin_w > info->tile_max_w || bin_h > info->tile_max_h)
      return false;

   for (uint32_t i = 0; i < r->color_count; i++) {
      if (!cpp[i])
         continue;
      r->gmem.color_base[i] = align(total, DR_GMEM_ALIGN);
      total = r->gmem.color_base[i] + cpp[i] * bin_w * bin_h;
   }
   if (zs_cpp) {
      r->gmem.zs_base = align(total, DR_GMEM_ALIGN);
      total = r->gmem.zs_base + zs_cpp * bin_w * bin_h;
   }

   r->gmem.bin_w = bin_w;
   r->gmem.bin_h = bin_h;
   return total <= cmd->cs.dev->pdev->gmem_size;
}

/* the tiles of the render area */
static void
dr_gmem_tiles(const struct dr_render_state *r, uint32_t *tx0, uint32_t *ty0,
              uint32_t *tx1, uint32_t *ty1)
{
   *tx0 = r->area.offset.x / r->gmem.bin_w;
   *ty0 = r->area.offset.y / r->gmem.bin_h;
   *tx1 = DIV_ROUND_UP(r->area.offset.x + r->area.extent.width, r->gmem.bin_w);
   *ty1 = DIV_ROUND_UP(r->area.offset.y + r->area.extent.height,
                       r->gmem.bin_h);
}

/* Binning: the tiles of the framebuffer, and how many of them across and
 * down each pipe groups, as Gallium has them (fd_gmem.c)
 */
struct dr_vsc {
   uint32_t nx, ny;   /* tiles */
   uint32_t tpx, tpy; /* tiles a pipe */
};

static struct dr_vsc
dr_vsc_layout(const struct dr_render_state *r)
{
   struct dr_vsc v = {
      .nx = DIV_ROUND_UP(r->area.offset.x + r->area.extent.width,
                         r->gmem.bin_w),
      .ny = DIV_ROUND_UP(r->area.offset.y + r->area.extent.height,
                         r->gmem.bin_h),
      .tpx = 1,
      .tpy = 1,
   };

   while (DIV_ROUND_UP(v.ny, v.tpy) > DR_VSC_PIPES)
      v.tpy += 2;
   while (DIV_ROUND_UP(v.ny, v.tpy) * DIV_ROUND_UP(v.nx, v.tpx) > DR_VSC_PIPES)
      v.tpx += 1;

   return v;
}

/* Whether the render pass in GMEM bins first: for more than two tiles, in
 * pipes the hardware takes, with the streams made
 */
static bool
dr_use_binning(struct dr_cmd_buffer *cmd)
{
   struct dr_device *dev = cmd->cs.dev;
   const struct dr_render_state *r = &cmd->state.render;
   const struct dr_vsc v = dr_vsc_layout(r);

   if (r->no_binning || v.nx * v.ny <= 2 || v.tpx * v.tpy > 32 ||
       v.tpx > 15 || v.tpy > 15)
      return false;

   if (p_atomic_read(&dev->vsc_bo))
      return true;

   simple_mtx_lock(&dev->vsc_mutex);
   if (!dev->vsc_bo && !dev->vsc_failed) {
      /* the streams, then the size of each */
      struct dr_bo *bo;
      if (dr_bo_create(dev, DR_VSC_PIPES * DR_VSC_PIPE_SIZE + 4096, "vsc",
                       &bo) == VK_SUCCESS)
         p_atomic_set(&dev->vsc_bo, bo);
      else
         dev->vsc_failed = true;
   }
   const bool binning = dev->vsc_bo != NULL;
   simple_mtx_unlock(&dev->vsc_mutex);

   return binning;
}

/* whether the render pass clears the depth of its depth attachment */
static bool
dr_clears_depth(const struct dr_render_state *r)
{
   return r->depth && vk_format_has_depth(r->depth->vk.format) &&
          r->depth_att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
}

/* Whether the render pass runs in GMEM, with r->gmem laid out if so: one
 * sample, one layer, no views, attachments of the formats GMEM has, none
 * that may be read as an input attachment (from memory) meanwhile.
 */
static bool
dr_use_gmem(struct dr_cmd_buffer *cmd)
{
   struct dr_render_state *r = &cmd->state.render;
   const struct fd_dev_info *info = cmd->cs.dev->pdev->info;

   if (debug_get_option_sysmem() || r->no_gmem || r->layer_count != 1 ||
       r->view_mask || r->samples != VK_SAMPLE_COUNT_1_BIT || r->resolves)
      return false;

   uint32_t cpp[DR_MAX_RTS] = { 0 }, zs_cpp = 0;
   for (uint32_t i = 0; i < r->color_count; i++) {
      if (!r->color[i])
         continue;
      cpp[i] = dr_gmem_cpp(r->color[i], r->color_format[i]);
      if (!cpp[i] || (r->color[i]->vk.image->usage &
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
         return false;
   }
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   if (zs) {
      zs_cpp = dr_gmem_cpp(zs, zs->vk.format);
      if (!zs_cpp || (zs->vk.image->usage &
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
         return false;
   }

   /* the framebuffer from 0,0 to the end of the render area: first tiles
    * as wide and high as they may be, then more of them until the
    * attachments fit (fd_gmem.c calc_nbins())
    */
   const uint32_t width = r->area.offset.x + r->area.extent.width;
   const uint32_t height = r->area.offset.y + r->area.extent.height;
   uint32_t nx = 1, ny = 1;

   while (align(DIV_ROUND_UP(width, nx), info->tile_align_w) > info->tile_max_w)
      nx++;
   while (align(DIV_ROUND_UP(height, ny), info->tile_align_h) > info->tile_max_h)
      ny++;
   while (!dr_gmem_layout(cmd, cpp, zs_cpp, width, height, nx, ny)) {
      if (nx > 64 || ny > 64)
         return false;
      if (ny > nx)
         nx++;
      else
         ny++;
   }

   uint32_t tx0, ty0, tx1, ty1;
   dr_gmem_tiles(r, &tx0, &ty0, &tx1, &ty1);
   r->binning = false;
   if ((tx1 - tx0) * (ty1 - ty0) > DR_GMEM_MAX_TILES &&
       !debug_get_option_gmem()) {
      if (debug_get_option_nobin() || !dr_clears_depth(r) ||
          !dr_use_binning(cmd))
         return false;
      r->binning = true;
   } else {
      r->binning = !debug_get_option_nobin() && dr_use_binning(cmd);
   }

   return true;
}

static uint32_t
dr_ccu_cntl_gmem(const struct dr_device *dev)
{
   const struct fd_dev_info *info = dev->pdev->info;
   const uint32_t cores = info->num_sp_cores;
   const uint32_t gpu = fd_dev_gpu_id(&dev->pdev->dev_id);
   const enum a5xx_ccu_cache_size size =
      gpu == 505 || gpu == 506 || gpu == 510 ? CCU_CACHE_SIZE_FULL
                                             : CCU_CACHE_SIZE_QUARTER;

   return A5XX_RB_CCU_CNTL_DEPTH_CACHE_SIZE(size) |
          A5XX_RB_CCU_CNTL_DEPTH_OFFSET(1024 - 16 * cores) |
          A5XX_RB_CCU_CNTL_COLOR_CACHE_SIZE(size) |
          A5XX_RB_CCU_CNTL_COLOR_OFFSET(1024 - 8 * cores);
}

/* An attachment of the tile between memory and GMEM, by the resolve engine:
 * buf as bound (the colour targets, the depth buffer in GMEM for a store),
 * base where it is in GMEM.
 */
static void
dr_gmem_blit(struct dr_cmd_buffer *cmd, const struct dr_image_view *view,
             uint32_t cpp, uint32_t base, enum a5xx_blit_buf buf, bool store)
{
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   const struct fdl_layout *layout = &image->layout[0];
   const uint32_t level = view->vk.base_mip_level;
   const uint64_t iova =
      dr_image_iova(image, level, view->vk.base_array_layer);
   const uint64_t flag_iova = dr_image_flag_iova(image, 0);
   const uint32_t tile_mode = fdl_tile_mode(layout, level);
   const uint32_t pitch = r->gmem.bin_w * cpp;

   if (!store) {
      /* the depth buffer in memory bound as it is: tiled the way the RB
       * writes it, which a colour target of the same bits is not
       */
      if (buf == BLIT_ZS)
         dr_emit_zs(cmd, false);

      dr_cs_pkt4(cs, REG_A5XX_RB_BLIT_FLAG_DST, 4);
      dr_cs_emit_qw(cs, 0);
      dr_cs_emit(cs, 0);
      dr_cs_emit(cs, 0);

      dr_cs_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_3, 5);
      dr_cs_emit(cs, 0);
      dr_cs_emit_qw(cs, base);
      dr_cs_emit(cs, A5XX_RB_BLIT_DST_PITCH(pitch));
      dr_cs_emit(cs, A5XX_RB_BLIT_DST_ARRAY_PITCH(pitch * r->gmem.bin_h));
   } else {
      /* into UBWC: the flags with the texels, as the blob (0xf) */
      dr_cs_pkt4(cs, REG_A5XX_RB_BLIT_FLAG_DST, 4);
      dr_cs_emit_qw(cs, flag_iova);
      dr_cs_emit(cs, A5XX_RB_BLIT_FLAG_DST_PITCH(flag_iova ? layout->ubwc_width0 : 0));
      dr_cs_emit(cs, A5XX_RB_BLIT_FLAG_DST_ARRAY_PITCH(
                        flag_iova ? fdl_layer_stride(layout, level) : 0));

      dr_cs_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_3, 5);
      dr_cs_emit(cs, flag_iova ? 0xf
                               : 0x4 | COND(tile_mode,
                                            A5XX_RB_RESOLVE_CNTL_3_TILED));
      dr_cs_emit_qw(cs, iova);
      dr_cs_emit(cs, A5XX_RB_BLIT_DST_PITCH(fdl_pitch(layout, level)));
      dr_cs_emit(cs, A5XX_RB_BLIT_DST_ARRAY_PITCH(fdl_layer_stride(layout, level)));

      dr_cs_reg(cs, REG_A5XX_RB_CLEAR_CNTL, 0);
   }

   dr_cs_reg(cs, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(buf));
   dr_emit_event(cs, cmd->cs.dev, CCU_RESOLVE, true);
}

/* Whether the render area is all of the view: the stores write blocks of
 * the tile, past a render area that is not. What is stored is loaded
 * first then, for what is around the render area.
 */
static bool
dr_whole_area(const struct dr_render_state *r, const struct dr_image_view *view)
{
   return r->area.offset.x == 0 && r->area.offset.y == 0 &&
          r->area.extent.width == view->vk.extent.width &&
          r->area.extent.height == view->vk.extent.height;
}

static bool
dr_zs_stores(const struct dr_render_state *r);

/* whether the depth/stencil attachment is to be loaded, or stored: what of
 * a packed format the render pass does not have (no depth or no stencil
 * attachment) is kept as it is
 */
static bool
dr_zs_loads(const struct dr_render_state *r, const struct dr_image_view *zs)
{
   const bool has_s = vk_format_has_stencil(zs->vk.image->format);
   const bool has_d = vk_format_has_depth(zs->vk.image->format);

   if (dr_zs_stores(r) && !dr_whole_area(r, zs))
      return true;

   if (has_d && (!r->depth || r->depth_att.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
                 r->depth_att.loadOp == VK_ATTACHMENT_LOAD_OP_NONE_KHR))
      return true;
   if (has_s && (!r->stencil ||
                 r->stencil_att.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
                 r->stencil_att.loadOp == VK_ATTACHMENT_LOAD_OP_NONE_KHR))
      return true;
   return false;
}

static bool
dr_zs_stores(const struct dr_render_state *r)
{
   return (r->depth && r->depth_att.storeOp == VK_ATTACHMENT_STORE_OP_STORE) ||
          (r->stencil && r->stencil_att.storeOp == VK_ATTACHMENT_STORE_OP_STORE);
}

/* the binning pass, see above: as fd5_gmem.c */
static void
dr_binning_pass(struct dr_cmd_buffer *cmd)
{
   struct dr_device *dev = cmd->cs.dev;
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;
   const struct dr_vsc v = dr_vsc_layout(r);
   const uint64_t vsc_iova = dev->vsc_bo->iova;
   const uint64_t vsc_sizes = vsc_iova + DR_VSC_PIPES * DR_VSC_PIPE_SIZE;
   const uint32_t fb_w = r->area.offset.x + r->area.extent.width;
   const uint32_t fb_h = r->area.offset.y + r->area.extent.height;

   dr_emit_render_mode(cs, BINNING);

   dr_cs_reg(cs, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_WIDTH(r->gmem.bin_w) |
                                   A5XX_RB_CNTL_HEIGHT(r->gmem.bin_h));

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   dr_cs_emit(cs, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(0) |
                  A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(0));
   dr_cs_emit(cs, A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(fb_w - 1) |
                  A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(fb_h - 1));

   dr_cs_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_1_X(0) | A5XX_RB_RESOLVE_CNTL_1_Y(0));
   dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_2_X(fb_w - 1) |
                  A5XX_RB_RESOLVE_CNTL_2_Y(fb_h - 1));

   dr_cs_pkt4(cs, REG_A5XX_VSC_BIN_SIZE, 3);
   dr_cs_emit(cs, A5XX_VSC_BIN_SIZE_WIDTH(r->gmem.bin_w) |
                  A5XX_VSC_BIN_SIZE_HEIGHT(r->gmem.bin_h));
   dr_cs_emit_qw(cs, vsc_sizes); /* VSC_SIZE_ADDRESS */

   dr_cs_pkt4(cs, REG_A5XX_UNKNOWN_0BC5, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   const uint32_t px = DIV_ROUND_UP(v.nx, v.tpx);
   dr_cs_pkt4(cs, REG_A5XX_VSC_PIPE_CONFIG_REG(0), DR_VSC_PIPES);
   for (uint32_t i = 0; i < DR_VSC_PIPES; i++) {
      const uint32_t x = (i % px) * v.tpx, y = (i / px) * v.tpy;

      if (y >= v.ny) {
         dr_cs_emit(cs, 0);
         continue;
      }
      dr_cs_emit(cs, A5XX_VSC_PIPE_CONFIG_REG_X(x) |
                     A5XX_VSC_PIPE_CONFIG_REG_Y(y) |
                     A5XX_VSC_PIPE_CONFIG_REG_W(MIN2(v.tpx, v.nx - x)) |
                     A5XX_VSC_PIPE_CONFIG_REG_H(MIN2(v.tpy, v.ny - y)));
   }

   dr_cs_pkt4(cs, REG_A5XX_VSC_PIPE_DATA_ADDRESS_LO(0), 2 * DR_VSC_PIPES);
   for (uint32_t i = 0; i < DR_VSC_PIPES; i++)
      dr_cs_emit_qw(cs, vsc_iova + i * DR_VSC_PIPE_SIZE);

   dr_cs_pkt4(cs, REG_A5XX_VSC_PIPE_DATA_LENGTH_REG(0), DR_VSC_PIPES);
   for (uint32_t i = 0; i < DR_VSC_PIPES; i++)
      dr_cs_emit(cs, DR_VSC_PIPE_SIZE - 32);

   dr_emit_msaa(cs, VK_SAMPLE_COUNT_1_BIT);

   /* as fd5_emit_render_cntl(): the draws write neither */
   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL,
             0x8 | A5XX_RB_RENDER_CNTL_BINNING_PASS |
                A5XX_RB_RENDER_CNTL_DISABLE_COLOR_PIPE);
   dr_cs_reg(cs, REG_A5XX_GRAS_SC_CNTL, 0x8 | A5XX_GRAS_SC_CNTL_BINNING_PASS);

   dr_cs_reg(cs, REG_A5XX_VPC_MODE_CNTL, A5XX_VPC_MODE_CNTL_BINNING_PASS);
   dr_emit_event(cs, dev, VSC_BINNING_START, false);

   dr_cs_reg(cs, REG_A5XX_RB_WINDOW_OFFSET, 0);
   dr_cs_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   dr_cs_emit(cs, 1);

   dr_rp_replay(cmd, r->gmem_clears ? r->clear_ibs : 0);

   dr_emit_event(cs, dev, VSC_BINNING_END, false);
   dr_emit_event(cs, dev, CACHE_FLUSH_TS, true);
   dr_cs_wfi(cs);

   dr_cs_reg(cs, REG_A5XX_VPC_MODE_CNTL, 0);

   /* out of the binning pass, for the loads of the tiles before the
    * commands set these again: they hang in them otherwise
    */
   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL, 0x8);
   dr_cs_reg(cs, REG_A5XX_GRAS_SC_CNTL, 0x8);

   /* the tiles test the LRZ the binning pass wrote */
   if (dr_lrz_used(cmd))
      dr_lrz_flush(cmd, true);
}

static void
dr_render_gmem(struct dr_cmd_buffer *cmd)
{
   struct dr_device *dev = cmd->cs.dev;
   const struct dr_render_state *r = &cmd->state.render;
   struct dr_cs *cs = &cmd->cs;
   const uint32_t num_sp_cores = dev->pdev->info->num_sp_cores;
   const uint32_t bin_w = r->gmem.bin_w, bin_h = r->gmem.bin_h;
   const uint32_t fb_w = r->area.offset.x + r->area.extent.width;
   const uint32_t fb_h = r->area.offset.y + r->area.extent.height;
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   const uint32_t zs_cpp = zs ? dr_gmem_cpp(zs, zs->vk.format) : 0;
   const bool zs_load = zs && dr_zs_loads(r, zs);
   const bool zs_store = zs && dr_zs_stores(r);

   dr_emit_render_mode(cs, BYPASS);
   dr_emit_event(cs, dev, PC_CCU_INVALIDATE_COLOR, false);
   dr_emit_event(cs, dev, PC_CCU_INVALIDATE_DEPTH, false);

   dr_cs_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   dr_cs_emit(cs, 0);

   dr_cs_reg(cs, REG_A5XX_PC_POWER_CNTL, num_sp_cores - 1);
   dr_cs_reg(cs, REG_A5XX_VFD_POWER_CNTL, num_sp_cores - 1);

   dr_cs_wfi(cs);
   dr_cs_reg(cs, REG_A5XX_RB_CCU_CNTL, dr_ccu_cntl_gmem(dev));

   /* the LRZ the binning pass and the tiles test, cleared before them */
   if (dr_lrz_used(cmd))
      dr_lrz_clear(cmd);

   /* what the commands draw to, in GMEM, for the binning pass too */
   dr_emit_zs(cmd, true);
   dr_emit_mrt(cmd, true);

   const struct dr_vsc vsc = dr_vsc_layout(r);
   const uint64_t vsc_iova = r->binning ? dev->vsc_bo->iova : 0;
   const uint64_t vsc_sizes = vsc_iova + DR_VSC_PIPES * DR_VSC_PIPE_SIZE;
   if (r->binning)
      dr_binning_pass(cmd);

   dr_emit_render_mode(cs, GMEM);

   uint32_t tx0, ty0, tx1, ty1;
   dr_gmem_tiles(r, &tx0, &ty0, &tx1, &ty1);

   for (uint32_t ty = ty0; ty < ty1; ty++) {
      for (uint32_t tx = tx0; tx < tx1; tx++) {
         const uint32_t x1 = tx * bin_w, y1 = ty * bin_h;
         const uint32_t x2 = MIN2(x1 + bin_w, fb_w) - 1;
         const uint32_t y2 = MIN2(y1 + bin_h, fb_h) - 1;

         dr_cs_pkt4(cs, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
         dr_cs_emit(cs, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(x1) |
                        A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(y1));
         dr_cs_emit(cs, A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(x2) |
                        A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(y2));

         dr_cs_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
         dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_1_X(x1) |
                        A5XX_RB_RESOLVE_CNTL_1_Y(y1));
         dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_2_X(x2) |
                        A5XX_RB_RESOLVE_CNTL_2_Y(y2));

         if (r->binning) {
            /* the pipe of the tile, and which of its tiles it is */
            const uint32_t px = DIV_ROUND_UP(vsc.nx, vsc.tpx);
            const uint32_t p = (ty / vsc.tpy) * px + tx / vsc.tpx;
            const uint32_t pw =
               MIN2(vsc.tpx, vsc.nx - (tx / vsc.tpx) * vsc.tpx);
            const uint32_t ph =
               MIN2(vsc.tpy, vsc.ny - (ty / vsc.tpy) * vsc.tpy);
            const uint32_t n = (ty % vsc.tpy) * pw + tx % vsc.tpx;

            dr_cs_pkt7(cs, CP_WAIT_FOR_ME, 0);
            dr_cs_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
            dr_cs_emit(cs, 0);
            dr_cs_pkt7(cs, CP_SET_BIN_DATA5, 5);
            dr_cs_emit(cs, CP_SET_BIN_DATA5_0_VSC_SIZE(pw * ph) |
                           CP_SET_BIN_DATA5_0_VSC_N(n));
            dr_cs_emit_qw(cs, vsc_iova + p * DR_VSC_PIPE_SIZE);
            dr_cs_emit_qw(cs, vsc_sizes + p * 4);
         } else {
            dr_cs_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
            dr_cs_emit(cs, 1);
         }

         dr_cs_reg(cs, REG_A5XX_RB_WINDOW_OFFSET,
                   A5XX_RB_WINDOW_OFFSET_X(x1) | A5XX_RB_WINDOW_OFFSET_Y(y1));

         /* the loads: the targets in memory bound */
         dr_emit_mrt(cmd, false);
         dr_cs_reg(cs, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_WIDTH(bin_w) |
                                         A5XX_RB_CNTL_HEIGHT(bin_h) |
                                         A5XX_RB_CNTL_BYPASS);
         dr_emit_msaa(cs, VK_SAMPLE_COUNT_1_BIT);

         for (uint32_t i = 0; i < r->color_count; i++) {
            if (r->color[i] &&
                (r->color_att[i].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
                 r->color_att[i].loadOp == VK_ATTACHMENT_LOAD_OP_NONE_KHR ||
                 (r->color_att[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
                  !dr_whole_area(r, r->color[i])))) {
               dr_gmem_blit(cmd, r->color[i],
                            dr_gmem_cpp(r->color[i], r->color_format[i]),
                            r->gmem.color_base[i], BLIT_MRT0 + i, false);
            }
         }
         if (zs_load)
            dr_gmem_blit(cmd, zs, zs_cpp, r->gmem.zs_base, BLIT_ZS, false);

         /* the commands of the render pass, to the tile in GMEM */
         dr_cs_reg(cs, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_WIDTH(bin_w) |
                                         A5XX_RB_CNTL_HEIGHT(bin_h));
         dr_emit_zs(cmd, true);
         dr_emit_mrt(cmd, true);
         dr_cs_reg(cs, REG_A5XX_GRAS_SC_CNTL, 0x8);
         dr_emit_msaa(cs, VK_SAMPLE_COUNT_1_BIT);

         /* the clears in GMEM, of the tile in the render area */
         if (r->fast_clear_color || r->gmem_clears)
            dr_clear_gmem(cmd, MAX2(x1, (uint32_t)r->area.offset.x),
                          MAX2(y1, (uint32_t)r->area.offset.y),
                          MIN2(x2, r->area.offset.x + r->area.extent.width - 1),
                          MIN2(y2, r->area.offset.y + r->area.extent.height - 1));
         /* the stores are of the whole tile */
         dr_cs_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
         dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_1_X(x1) | A5XX_RB_RESOLVE_CNTL_1_Y(y1));
         dr_cs_emit(cs, A5XX_RB_RESOLVE_CNTL_2_X(x2) | A5XX_RB_RESOLVE_CNTL_2_Y(y2));

         dr_rp_replay(cmd, r->gmem_clears ? r->clear_ibs : 0);

         /* the stores, of the whole tile: what of it is around the render
          * area was loaded (see dr_whole_area())
          */
         if (zs_store)
            dr_gmem_blit(cmd, zs, zs_cpp, r->gmem.zs_base, BLIT_ZS, true);
         for (uint32_t i = 0; i < r->color_count; i++) {
            if (r->color[i] &&
                r->color_att[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
               dr_gmem_blit(cmd, r->color[i],
                            dr_gmem_cpp(r->color[i], r->color_format[i]),
                            r->gmem.color_base[i], BLIT_MRT0 + i, true);
            }
         }
      }
   }

   dr_cs_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   dr_cs_emit(cs, 0);
   if (dr_lrz_used(cmd))
      dr_lrz_flush(cmd, true);
   /* the stores out of the caches before these change */
   dr_emit_flushes(cs, dev, DR_FLUSH_CCU_COLOR | DR_FLUSH_CCU_DEPTH |
                               DR_FLUSH_CACHE | DR_WAIT_FOR_IDLE);
   dr_emit_render_mode(cs, BYPASS);

   /* as after a render pass in memory: the state of the draws written again
    * (dr_emit_render_targets() sets the rest for the next render pass)
    */
   dr_cs_wfi(cs);
   dr_cs_reg(cs, REG_A5XX_RB_CCU_CNTL,
             A5XX_RB_CCU_CNTL_COLOR_OFFSET(32 * num_sp_cores));
   dr_cs_reg(cs, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);
   dr_cs_reg(cs, REG_A5XX_RB_WINDOW_OFFSET, 0);
   dr_cs_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   dr_cs_emit(cs, 1);
   cmd->state.dirty |= DR_DIRTY_ALL;
}

/* The render pass recorded apart, in memory or in GMEM */
void
dr_cmd_render_end(struct dr_cmd_buffer *cmd)
{
   if (!cmd->rp_recording)
      return;

   dr_cs_ib_end(&cmd->cs);
   dr_rp_swap(cmd);
   cmd->rp_recording = false;

   if (dr_use_gmem(cmd)) {
      dr_render_gmem(cmd);
      return;
   }

   dr_emit_render_targets(cmd);
   if (dr_lrz_used(cmd))
      dr_lrz_clear(cmd);
   if (cmd->state.render.fast_clear_color)
      dr_clear_sysmem(cmd);
   dr_rp_replay(cmd, 0);
   if (dr_lrz_used(cmd))
      dr_lrz_flush(cmd, true);
}
