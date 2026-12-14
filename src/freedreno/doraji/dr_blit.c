/*
 * Copyright © 2017 Rob Clark <robclark@freedesktop.org>
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 *
 * The transfer commands, by the 2D engine as the gallium driver
 * (fd5_blitter.c) has it: copies of texels as they are, with no shaders
 * and no draw state.
 */

#include "util/format/u_format.h"
#include "vk_format.h"

#include "dr_buffer.h"
#include "dr_cmd_buffer.h"
#include "dr_device.h"
#include "dr_formats.h"
#include "dr_hw.h"
#include "dr_image.h"
#include "dr_physical_device.h"

/* the largest coordinate of the blits */
#define DR_2D_MAX 0x4000

/* What the 2D engine reads or writes: a level and a layer of an image, or
 * rows of a buffer
 */
struct dr_2d_surf {
   enum pipe_format format;
   uint64_t iova; /* a multiple of 64 */
   uint32_t pitch; /* bytes, a multiple of 64 */
   uint32_t array_pitch;
   uint32_t width, height;
   enum a5xx_tile_mode tile_mode;
   /* UBWC: the flags, which the texels follow, if not 0 */
   uint64_t flag_iova;
   uint32_t flag_pitch;
};

static enum adreno_2d_ifmt
dr_2d_ifmt(enum a5xx_color_fmt fmt)
{
   switch (fmt) {
   case RB5_R32_UINT:
   case RB5_R32_SINT:
   case RB5_R32G32_UINT:
   case RB5_R32G32_SINT:
   case RB5_R32G32B32A32_UINT:
   case RB5_R32G32B32A32_SINT:
      return R2D_INT32;

   case RB5_R16_UINT:
   case RB5_R16_SINT:
   case RB5_R16G16_UINT:
   case RB5_R16G16_SINT:
   case RB5_R16G16B16A16_UINT:
   case RB5_R16G16B16A16_SINT:
   case RB5_R10G10B10A2_UINT:
      return R2D_INT16;

   case RB5_R8_UINT:
   case RB5_R8_SINT:
   case RB5_R8G8_UINT:
   case RB5_R8G8_SINT:
   case RB5_R8G8B8A8_UINT:
   case RB5_R8G8B8A8_SINT:
      return R2D_INT8;

   case RB5_R16_UNORM:
   case RB5_R16_SNORM:
   case RB5_R16G16_UNORM:
   case RB5_R16G16_SNORM:
   case RB5_R16G16B16A16_UNORM:
   case RB5_R16G16B16A16_SNORM:
   case RB5_R32_FLOAT:
   case RB5_R32G32_FLOAT:
   case RB5_R32G32B32A32_FLOAT:
      return R2D_FLOAT32;

   case RB5_R16_FLOAT:
   case RB5_R16G16_FLOAT:
   case RB5_R16G16B16A16_FLOAT:
   case RB5_R11G11B10_FLOAT:
      return R2D_FLOAT16;

   default:
      return R2D_UNORM8;
   }
}

/* the registers of the 2D engine the draws have too, for what is copied to
 * dst_format
 */
static void
dr_2d_setup(struct dr_cmd_buffer *cmd, enum pipe_format dst_format)
{
   struct dr_cs *cs = &cmd->cs;
   const struct dr_device *dev = cmd->cs.dev;
   const uint32_t hbb = dev->pdev->highest_bank_bit - 13;
   const uint32_t blit_cntl =
      A5XX_RB_2D_BLIT_CNTL_ROP(ROP_COPY) |
      A5XX_RB_2D_BLIT_CNTL_IFMT(dr_2d_ifmt(fd5_pipe2color(dst_format))) |
      A5XX_RB_2D_BLIT_CNTL_UNK31;

   dr_cs_reg(cs, REG_A5XX_RB_RENDER_CNTL, 0x8);
   dr_cs_reg(cs, REG_A5XX_RB_2D_BLIT_CNTL, blit_cntl);
   dr_cs_reg(cs, REG_A5XX_GRAS_2D_BLIT_CNTL, blit_cntl);
   dr_cs_reg(cs, REG_A5XX_UNKNOWN_2184, 0x9);
   dr_cs_reg(cs, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);
   dr_cs_reg(cs, REG_A5XX_RB_MODE_CNTL, A5XX_RB_MODE_CNTL_HIGHESTBANKBIT(hbb));
   dr_cs_reg(cs, REG_A5XX_SP_MODE_CNTL,
             A5XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE | 0x8);
   dr_cs_reg(cs, REG_A5XX_TPL1_MODE_CNTL,
             0x244 | A5XX_TPL1_MODE_CNTL_HIGHESTBANKBIT(hbb));
   dr_cs_reg(cs, REG_A5XX_HLSQ_MODE_CNTL, 0x2);
   dr_cs_reg(cs, REG_A5XX_GRAS_CL_CNTL, 0x181);

   cmd->state.dirty |= DR_DIRTY_ALL;
}

static void
dr_2d_end(struct dr_cmd_buffer *cmd)
{
   dr_emit_mode_cntl(&cmd->cs, cmd->cs.dev);
}

/* A rectangle of w x h texels of dst at (dx, dy), from one of sw x sh of src
 * at (sx, sy)
 */
static void
dr_2d_blit_scaled(struct dr_cmd_buffer *cmd, const struct dr_2d_surf *dst,
                  uint32_t dx, uint32_t dy, uint32_t w, uint32_t h,
                  const struct dr_2d_surf *src, uint32_t sx, uint32_t sy,
                  uint32_t sw, uint32_t sh)
{
   struct dr_cs *cs = &cmd->cs;
   const enum a5xx_color_fmt sfmt = fd5_pipe2color(src->format);
   const enum a5xx_color_fmt dfmt = fd5_pipe2color(dst->format);
   enum a3xx_color_swap sswap = fd5_pipe2swap(src->format);
   enum a3xx_color_swap dswap = fd5_pipe2swap(dst->format);
   bool ssrgb = util_format_is_srgb(src->format);
   bool dsrgb = util_format_is_srgb(dst->format);

   if (!w || !h)
      return;

   /* the swaps are not of tiled surfaces: those are of the same order */
   if (src->tile_mode || dst->tile_mode)
      sswap = dswap = WZYX;
   if (ssrgb == dsrgb)
      ssrgb = dsrgb = false;

   dr_cs_pkt7(cs, CP_SET_RENDER_MODE, 1);
   dr_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(BLIT2D));

   const uint32_t src_info = A5XX_RB_2D_SRC_INFO_COLOR_FORMAT(sfmt) |
                             A5XX_RB_2D_SRC_INFO_TILE_MODE(src->tile_mode) |
                             A5XX_RB_2D_SRC_INFO_COLOR_SWAP(sswap) |
                             COND(src->flag_iova, A5XX_RB_2D_SRC_INFO_FLAGS) |
                             COND(ssrgb, A5XX_RB_2D_SRC_INFO_SRGB);
   dr_cs_pkt4(cs, REG_A5XX_RB_2D_SRC_INFO, 9);
   dr_cs_emit(cs, src_info);
   dr_cs_emit_qw(cs, src->iova);
   dr_cs_emit(cs, A5XX_RB_2D_SRC_SIZE_PITCH(src->pitch) |
                     A5XX_RB_2D_SRC_SIZE_ARRAY_PITCH(src->array_pitch));
   for (unsigned i = 0; i < 5; i++)
      dr_cs_emit(cs, 0);
   dr_cs_reg(cs, REG_A5XX_GRAS_2D_SRC_INFO, src_info);

   const uint32_t dst_info = A5XX_RB_2D_DST_INFO_COLOR_FORMAT(dfmt) |
                             A5XX_RB_2D_DST_INFO_TILE_MODE(dst->tile_mode) |
                             A5XX_RB_2D_DST_INFO_COLOR_SWAP(dswap) |
                             COND(dst->flag_iova, A5XX_RB_2D_DST_INFO_FLAGS) |
                             COND(dsrgb, A5XX_RB_2D_DST_INFO_SRGB);
   dr_cs_pkt4(cs, REG_A5XX_RB_2D_DST_INFO, 9);
   dr_cs_emit(cs, dst_info);
   dr_cs_emit_qw(cs, dst->iova);
   dr_cs_emit(cs, A5XX_RB_2D_DST_SIZE_PITCH(dst->pitch) |
                     A5XX_RB_2D_DST_SIZE_ARRAY_PITCH(dst->array_pitch));
   for (unsigned i = 0; i < 5; i++)
      dr_cs_emit(cs, 0);
   dr_cs_reg(cs, REG_A5XX_GRAS_2D_DST_INFO, dst_info);

   /* UBWC */
   dr_cs_pkt4(cs, REG_A5XX_RB_2D_SRC_FLAGS, 6);
   dr_cs_emit_qw(cs, src->flag_iova);
   dr_cs_emit(cs, A5XX_RB_2D_SRC_FLAGS_PITCH(src->flag_pitch));
   dr_cs_emit_qw(cs, dst->flag_iova);
   dr_cs_emit(cs, A5XX_RB_2D_DST_FLAGS_PITCH(dst->flag_pitch));

   /* the texture units find the texels of UBWC from its flags */
   dr_cs_pkt4(cs, REG_A5XX_TPL1_A2D_SRC_TEXTURE_INFO, 5);
   dr_cs_emit(cs, src_info);
   dr_cs_emit(cs, A5XX_TPL1_A2D_SRC_TEXTURE_SIZE_WIDTH(src->width) |
                     A5XX_TPL1_A2D_SRC_TEXTURE_SIZE_HEIGHT(src->height));
   dr_cs_emit_qw(cs, src->flag_iova ? src->flag_iova : src->iova);
   dr_cs_emit(cs, A5XX_TPL1_A2D_SRC_TEXTURE_PITCH_PITCH(src->pitch));

   enum adreno_2d_output_ifmt_type ifmt_type = OUTPUT_IFMT_2D_FLOAT;
   if (util_format_is_pure_uint(dst->format))
      ifmt_type = OUTPUT_IFMT_2D_UINT;
   else if (util_format_is_pure_sint(dst->format))
      ifmt_type = OUTPUT_IFMT_2D_SINT;

   dr_cs_reg(cs, REG_A5XX_SP_A2D_OUTPUT_INFO,
             COND(util_format_is_float16(src->format) ||
                     src->format == PIPE_FORMAT_R11G11B10_FLOAT,
                  A5XX_SP_A2D_OUTPUT_INFO_HALF_PRECISION) |
             A5XX_SP_A2D_OUTPUT_INFO_IFMT_TYPE(ifmt_type) |
             A5XX_SP_A2D_OUTPUT_INFO_COLOR_FORMAT(dfmt) |
             COND(dsrgb, A5XX_SP_A2D_OUTPUT_INFO_SRGB));

   dr_cs_pkt7(cs, CP_BLIT, 5);
   dr_cs_emit(cs, CP_BLIT_0_OP(BLIT_OP_SCALE));
   dr_cs_emit(cs, CP_BLIT_1_SRC_X1(sx) | CP_BLIT_1_SRC_Y1(sy));
   dr_cs_emit(cs, CP_BLIT_2_SRC_X2(sx + sw - 1) | CP_BLIT_2_SRC_Y2(sy + sh - 1));
   dr_cs_emit(cs, CP_BLIT_3_DST_X1(dx) | CP_BLIT_3_DST_Y1(dy));
   dr_cs_emit(cs, CP_BLIT_4_DST_X2(dx + w - 1) | CP_BLIT_4_DST_Y2(dy + h - 1));

   dr_cs_pkt7(cs, CP_SET_RENDER_MODE, 1);
   dr_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(END2D));
}

/* A rectangle of w x h texels, from (sx, sy) of src to (dx, dy) of dst */
static void
dr_2d_blit(struct dr_cmd_buffer *cmd, const struct dr_2d_surf *dst,
           uint32_t dx, uint32_t dy, const struct dr_2d_surf *src,
           uint32_t sx, uint32_t sy, uint32_t w, uint32_t h)
{
   dr_2d_blit_scaled(cmd, dst, dx, dy, w, h, src, sx, sy, w, h);
}

static void
dr_2d_rop(struct dr_cmd_buffer *cmd, enum pipe_format dst_format,
          enum a3xx_rop_code rop)
{
   const uint32_t blit_cntl =
      A5XX_RB_2D_BLIT_CNTL_ROP(rop) |
      A5XX_RB_2D_BLIT_CNTL_IFMT(dr_2d_ifmt(fd5_pipe2color(dst_format))) |
      A5XX_RB_2D_BLIT_CNTL_UNK31;

   dr_cs_reg(&cmd->cs, REG_A5XX_RB_2D_BLIT_CNTL, blit_cntl);
   dr_cs_reg(&cmd->cs, REG_A5XX_GRAS_2D_BLIT_CNTL, blit_cntl);
}

/* All of dst, a texel of the bits of texel each, combined by rop with those
 * it has: a texel stretched over it
 */
static void
dr_2d_fill(struct dr_cmd_buffer *cmd, const struct dr_2d_surf *dst,
           const void *texel, enum a3xx_rop_code rop)
{
   const uint32_t cpp = util_format_get_blocksize(dst->format);
   uint64_t iova;
   void *map = dr_cmd_alloc(cmd, 64, 64, &iova);
   if (!map)
      return;
   memset(map, 0, 64);
   memcpy(map, texel, cpp);

   const struct dr_2d_surf src = {
      .format = dst->format,
      .iova = iova,
      .pitch = 64,
      .array_pitch = 64,
      .width = 1,
      .height = 1,
      .tile_mode = TILE5_LINEAR,
   };

   dr_2d_rop(cmd, dst->format, rop);
   dr_2d_blit_scaled(cmd, dst, 0, 0, dst->width, dst->height, &src, 0, 0, 1,
                     1);
   if (rop != ROP_COPY) {
      dr_emit_flushes(&cmd->cs, cmd->cs.dev,
                      DR_FLUSH_CCU_COLOR | DR_WAIT_FOR_IDLE);
      dr_2d_rop(cmd, dst->format, ROP_COPY);
   }
}


/* bytes from src_va to dst_va, a line of at most 16K at a time, each from
 * the 64 bytes before it
 */
static void
dr_2d_copy_bytes(struct dr_cmd_buffer *cmd, uint64_t dst_va, uint64_t src_va,
                 uint64_t size)
{
   while (size) {
      const uint32_t sx = src_va & 63, dx = dst_va & 63;
      const uint32_t w = MIN2(size, DR_2D_MAX - 64);
      const uint32_t pitch = align(w + MAX2(sx, dx), 64);
      const struct dr_2d_surf src = {
         .format = PIPE_FORMAT_R8_UNORM,
         .iova = src_va & ~63ull,
         .pitch = pitch,
         /* as the blob has it for buffers, against overfetch */
         .array_pitch = 128,
         .width = sx + w,
         .height = 1,
      };
      struct dr_2d_surf dst = src;
      dst.iova = dst_va & ~63ull;
      dst.width = dx + w;

      dr_2d_blit(cmd, &dst, dx, 0, &src, sx, 0, w, 1);
      dr_cs_wfi(&cmd->cs);

      src_va += w;
      dst_va += w;
      size -= w;
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                  const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(dr_buffer, dst, pCopyBufferInfo->dstBuffer);

   dr_2d_setup(cmd, PIPE_FORMAT_R8_UNORM);
   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkBufferCopy2 *r = &pCopyBufferInfo->pRegions[i];
      dr_2d_copy_bytes(cmd, dst->iova + r->dstOffset, src->iova + r->srcOffset,
                       r->size);
   }
   dr_2d_end(cmd);
}

/* CP_MEM_WRITE, of at most this many dwords at a time */
#define DR_MEM_WRITE_DWORDS 1024

static void
dr_mem_write(struct dr_cs *cs, uint64_t va, const uint32_t *data,
             uint32_t dwords)
{
   while (dwords) {
      const uint32_t n = MIN2(dwords, DR_MEM_WRITE_DWORDS);

      dr_cs_pkt7(cs, CP_MEM_WRITE, 2 + n);
      dr_cs_emit_qw(cs, va);
      for (uint32_t i = 0; i < n; i++)
         dr_cs_emit(cs, data[i]);

      va += n * 4;
      data += n;
      dwords -= n;
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                   VkDeviceSize dstOffset, VkDeviceSize dataSize,
                   const void *pData)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, dst, dstBuffer);

   dr_mem_write(&cmd->cs, dst->iova + dstOffset, pData, dataSize / 4);
}

/* The first dwords written by the CP, then copied over what follows, twice
 * as much each time
 */
VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                 VkDeviceSize dstOffset, VkDeviceSize fillSize, uint32_t data)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, dst, dstBuffer);
   struct dr_cs *cs = &cmd->cs;
   const struct dr_device *dev = cmd->cs.dev;

   const uint64_t size = vk_buffer_range(&dst->vk, dstOffset, fillSize) & ~3ull;
   const uint64_t va = dst->iova + dstOffset;

   uint32_t words[DR_MEM_WRITE_DWORDS];
   const uint64_t first = MIN2(size, sizeof(words));
   for (unsigned i = 0; i < first / 4; i++)
      words[i] = data;
   dr_mem_write(cs, va, words, first / 4);

   if (first == size)
      return;

   dr_2d_setup(cmd, PIPE_FORMAT_R8_UNORM);
   for (uint64_t done = first; done < size;) {
      /* what was written, out of the CCU and read afresh */
      dr_emit_flushes(cs, dev, DR_FLUSH_CCU_COLOR | DR_INVALIDATE_CACHE |
                                  DR_WAIT_FOR_IDLE);

      const uint64_t n = MIN2(done, size - done);
      dr_2d_copy_bytes(cmd, va + done, va, n);
      done += n;
   }
   dr_2d_end(cmd);
}

/* the format of the same bits a texel as format, which the 2D engine
 * copies as they are
 */
static enum pipe_format
dr_copy_format(enum pipe_format format)
{
   switch (util_format_get_blocksize(format)) {
   case 1:
      return PIPE_FORMAT_R8_UINT;
   case 2:
      return PIPE_FORMAT_R16_UINT;
   case 4:
      return PIPE_FORMAT_R32_UINT;
   case 8:
      return PIPE_FORMAT_R32G32_UINT;
   case 16:
      return PIPE_FORMAT_R32G32B32A32_UINT;
   default:
      return PIPE_FORMAT_NONE;
   }
}

/* a level and a layer of a plane of an image, in blocks */
static struct dr_2d_surf
dr_image_plane_surf(const struct dr_image *image, uint32_t plane,
                    enum pipe_format format, uint32_t level, uint32_t layer)
{
   const struct fdl_layout *layout = &image->layout[plane];

   return (struct dr_2d_surf) {
      .format = format,
      .iova = dr_image_plane_iova(image, plane, level, layer),
      .pitch = fdl_pitch(layout, level),
      .array_pitch = fdl_layer_stride(layout, level),
      .width = util_format_get_nblocksx(layout->format,
                                        u_minify(layout->width0, level)),
      .height = util_format_get_nblocksy(layout->format,
                                         u_minify(layout->height0, level)),
      .tile_mode = fdl_tile_mode(layout, level),
      .flag_iova = dr_image_flag_iova(image, plane),
      .flag_pitch = layout->ubwc_width0,
   };
}

static struct dr_2d_surf
dr_image_surf(const struct dr_image *image, enum pipe_format format,
              uint32_t level, uint32_t layer)
{
   return dr_image_plane_surf(image, 0, format, level, layer);
}

/* The layers and levels of range of image, each filled by rop with texel,
 * in format: those of the formats that cannot be drawn to
 */
static void
dr_fill_image(struct dr_cmd_buffer *cmd, const struct dr_image *image,
              uint32_t plane, const VkImageSubresourceRange *range,
              enum pipe_format format,
              const void *texel, enum a3xx_rop_code rop)
{
   const uint32_t levels = vk_image_subresource_level_count(&image->vk, range);

   for (uint32_t l = 0; l < levels; l++) {
      const uint32_t level = range->baseMipLevel + l;
      uint32_t first = range->baseArrayLayer;
      uint32_t count = vk_image_subresource_layer_count(&image->vk, range);
      if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
         first = 0;
         count = u_minify(image->vk.extent.depth, level);
      }
      for (uint32_t a = 0; a < count; a++) {
         struct dr_2d_surf dst =
            dr_image_plane_surf(image, plane, format, level, first + a);
         dr_2d_fill(cmd, &dst, texel, rop);
      }
   }
}

/* The format the samples of a pixel of plane are filled as, one texel of
 * them all side by side (see fdl5_layout_image()), into texel: value, of
 * cpp bytes, as many times as there are samples
 */
static enum pipe_format
dr_fill_samples_format(const struct dr_image *image, uint32_t plane,
                       const void *value, uint32_t cpp, uint32_t texel[4])
{
   const uint32_t samples = image->layout[plane].nr_samples;

   memset(texel, 0, 4 * sizeof(*texel));
   for (uint32_t s = 0; s < samples; s++)
      memcpy((uint8_t *)texel + s * cpp, value, cpp);

   switch (cpp * samples) {
   case 1:
      return PIPE_FORMAT_R8_UINT;
   case 2:
      return PIPE_FORMAT_R16_UINT;
   case 4:
      return PIPE_FORMAT_R32_UINT;
   case 8:
      return PIPE_FORMAT_R32G32_UINT;
   default:
      return PIPE_FORMAT_R32G32B32A32_UINT;
   }
}

/* What vkCmdClearDepthStencilImage() clears without a draw: the images of
 * the formats it cannot draw to (S8, and Z32F_S8X24 of a plane an aspect),
 * filled; false for the others
 */
bool
dr_clear_depth_stencil_fill(struct dr_cmd_buffer *cmd, struct dr_image *image,
                            const VkClearDepthStencilValue *value,
                            uint32_t range_count,
                            const VkImageSubresourceRange *ranges)
{
   const enum pipe_format format = image->layout[0].format;

   if (format != PIPE_FORMAT_S8_UINT &&
       image->vk.format != VK_FORMAT_D32_SFLOAT_S8_UINT)
      return false;

   const uint32_t depth = fui(value->depth);
   const uint8_t stencil = value->stencil;

   const uint32_t s_plane =
      dr_image_aspect_plane(image, VK_IMAGE_ASPECT_STENCIL_BIT);
   uint32_t depth_texel[4], stencil_texel[4];
   const enum pipe_format depth_format =
      dr_fill_samples_format(image, 0, &depth, 4, depth_texel);
   const enum pipe_format stencil_format =
      dr_fill_samples_format(image, s_plane, &stencil, 1, stencil_texel);

   dr_2d_setup(cmd, stencil_format);
   for (uint32_t i = 0; i < range_count; i++) {
      const VkImageSubresourceRange *r = &ranges[i];
      const VkImageAspectFlags aspects =
         vk_image_expand_aspect_mask(&image->vk, r->aspectMask);

      if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         dr_2d_setup(cmd, depth_format);
         dr_fill_image(cmd, image, 0, r, depth_format, depth_texel, ROP_COPY);
      }
      if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
         dr_2d_setup(cmd, stencil_format);
         dr_fill_image(cmd, image, s_plane, r, stencil_format, stencil_texel,
                       ROP_COPY);
      }
   }
   dr_2d_end(cmd);
   return true;
}

/* What vkCmdClearColorImage() clears without a draw: the images of the
 * formats it cannot draw to (as E5B9G9R9), of a texel of 1, 2, 4, 8 or 16
 * bytes, filled; false for the others
 */
bool
dr_clear_color_fill(struct dr_cmd_buffer *cmd, struct dr_image *image,
                    VkFormat vk_format, const VkClearColorValue *value,
                    uint32_t range_count,
                    const VkImageSubresourceRange *ranges)
{
   const enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const enum pipe_format copy = dr_copy_format(format);

   if (dr_format_color_supported(format) || image->plane_count != 1 ||
       image->layout[0].ubwc || util_format_is_compressed(format) ||
       copy == PIPE_FORMAT_NONE)
      return false;

   uint32_t texel[4] = { 0 };
   if (util_format_is_pure_uint(format))
      util_format_pack_rgba(format, texel, value->uint32, 1);
   else if (util_format_is_pure_sint(format))
      util_format_pack_rgba(format, texel, value->int32, 1);
   else
      util_format_pack_rgba(format, texel, value->float32, 1);

   dr_2d_setup(cmd, copy);
   for (uint32_t i = 0; i < range_count; i++)
      dr_fill_image(cmd, image, 0, &ranges[i], copy, texel, ROP_COPY);
   dr_2d_end(cmd);
   return true;
}

/* The view of a colour attachment of UBWC to its copy without at iova, or
 * back (dr_feedback.c): as its own format, see dr_aspect_copy_format()
 */
void
dr_blit_feedback(struct dr_cmd_buffer *cmd, const struct dr_image_view *view,
                 uint64_t iova, uint32_t pitch, bool back)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   const enum pipe_format format =
      util_format_linear(vk_format_to_pipe_format(view->vk.format));
   const uint32_t w = view->vk.extent.width, h = view->vk.extent.height;
   const struct dr_2d_surf img = dr_image_surf(image, format,
                                               view->vk.base_mip_level,
                                               view->vk.base_array_layer);
   const struct dr_2d_surf copy = {
      .format = format,
      .iova = iova,
      .pitch = pitch,
      .array_pitch = pitch * h,
      .width = w,
      .height = h,
      .tile_mode = TILE5_LINEAR,
   };

   dr_2d_setup(cmd, format);
   if (back)
      dr_2d_blit(cmd, &img, 0, 0, &copy, 0, 0, w, h);
   else
      dr_2d_blit(cmd, &copy, 0, 0, &img, 0, 0, w, h);
   dr_2d_end(cmd);
}

/* the first layer and the layers of a copy of an image: of a 3D one, its
 * slices
 */
static void
dr_copy_layers(const struct dr_image *image,
               const VkImageSubresourceLayers *sub, int32_t z, uint32_t depth,
               uint32_t *first, uint32_t *count)
{
   if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
      *first = z;
      *count = depth;
   } else {
      *first = sub->baseArrayLayer;
      *count = vk_image_subresource_layer_count(&image->vk, sub);
   }
}

/* what of the aspects of image the 2D engine copies, as the format it
 * gives; PIPE_FORMAT_NONE for what it does not
 */
static enum pipe_format
dr_aspect_copy_format(const struct dr_image *image, VkImageAspectFlags aspects,
                      bool to_buffer)
{
   enum pipe_format format =
      image->layout[dr_image_aspect_plane(image, aspects)].format;

   /* the depth of Z24S8 is copied with its stencil, which a buffer may
    * have as anything, but which is not to be written into an image
    */
   if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
       aspects != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) &&
       !(to_buffer && aspects == VK_IMAGE_ASPECT_DEPTH_BIT))
      return PIPE_FORMAT_NONE;

   /* UBWC compresses by the format: as its own, which keeps all the bits
    * of those it is for, see dr_image_ubwc()
    */
   if (image->layout[dr_image_aspect_plane(image, aspects)].ubwc)
      return util_format_linear(format);

   return dr_copy_format(format);
}

static void
dr_copy_buffer_image(struct dr_cmd_buffer *cmd, struct dr_buffer *buffer,
                     struct dr_image *image, const VkBufferImageCopy2 *r,
                     bool to_buffer)
{
   const VkImageSubresourceLayers *sub = &r->imageSubresource;
   enum pipe_format format =
      dr_aspect_copy_format(image, sub->aspectMask, to_buffer);
   /* the format of the buffer, if not that of the image */
   enum pipe_format buf_format = format;

   /* the stencil of Z24S8, in the alpha of its texels, alone into A8 */
   if (to_buffer && image->layout[0].format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
       sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT) {
      format = PIPE_FORMAT_R8G8B8A8_UNORM;
      buf_format = PIPE_FORMAT_A8_UNORM;
   }

   /* one aspect of Z24S8 into it, the other kept */
   if (!to_buffer && image->layout[0].format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
       format == PIPE_FORMAT_NONE) {
      const VkCopyBufferToImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = dr_buffer_to_handle(buffer),
         .dstImage = dr_image_to_handle(image),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = r,
      };
      dr_meta_copy_buffer_to_image(cmd, &info);
      return;
   }

   if (format == PIPE_FORMAT_NONE) {
      mesa_logw("doraji: copies of the aspects 0x%x of %s not there yet",
                sub->aspectMask, util_format_name(image->layout[0].format));
      return;
   }

   const uint32_t plane = dr_image_aspect_plane(image, sub->aspectMask);
   const enum pipe_format image_format = image->layout[plane].format;
   const uint32_t bw = util_format_get_blockwidth(image_format);
   const uint32_t bh = util_format_get_blockheight(image_format);
   const uint32_t cpp = util_format_get_blocksize(buf_format);
   const uint32_t row_length =
      r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
   const uint32_t image_height =
      r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   const uint32_t pitch = DIV_ROUND_UP(row_length, bw) * cpp;
   const uint64_t layer_size = (uint64_t)DIV_ROUND_UP(image_height, bh) * pitch;
   const uint32_t x = r->imageOffset.x / bw, y = r->imageOffset.y / bh;
   const uint32_t w = DIV_ROUND_UP(r->imageExtent.width, bw);
   const uint32_t h = DIV_ROUND_UP(r->imageExtent.height, bh);

   uint32_t first, layers;
   dr_copy_layers(image, sub, r->imageOffset.z, r->imageExtent.depth, &first,
                  &layers);

   dr_2d_setup(cmd, to_buffer ? buf_format : format);
   for (uint32_t l = 0; l < layers; l++) {
      const struct dr_2d_surf surf =
         dr_image_plane_surf(image, plane, format, sub->mipLevel, first + l);
      const uint64_t va = buffer->iova + r->bufferOffset + layer_size * l;

      if (!(va & 63) && !(pitch & 63)) {
         const struct dr_2d_surf buf = {
            .format = buf_format,
            .iova = va,
            .pitch = pitch,
            .width = w,
            .height = h,
         };
         if (to_buffer)
            dr_2d_blit(cmd, &buf, 0, 0, &surf, x, y, w, h);
         else
            dr_2d_blit(cmd, &surf, x, y, &buf, 0, 0, w, h);
         continue;
      }

      /* row by row, each from the 64 bytes before it */
      for (uint32_t row = 0; row < h; row++) {
         const uint64_t row_va = va + (uint64_t)row * pitch;
         const uint32_t bx = (row_va & 63) / cpp;
         const struct dr_2d_surf buf = {
            .format = buf_format,
            .iova = row_va & ~63ull,
            .pitch = align((bx + w) * cpp, 64),
            .array_pitch = 128,
            .width = bx + w,
            .height = 1,
         };
         if (to_buffer)
            dr_2d_blit(cmd, &buf, bx, 0, &surf, x, y + row, w, 1);
         else
            dr_2d_blit(cmd, &surf, x, y + row, &buf, bx, 0, w, 1);
      }
   }
   dr_2d_end(cmd);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, src, pInfo->srcBuffer);
   VK_FROM_HANDLE(dr_image, dst, pInfo->dstImage);

   for (uint32_t i = 0; i < pInfo->regionCount; i++)
      dr_copy_buffer_image(cmd, src, dst, &pInfo->pRegions[i], false);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(dr_buffer, dst, pInfo->dstBuffer);

   for (uint32_t i = 0; i < pInfo->regionCount; i++)
      dr_copy_buffer_image(cmd, dst, src, &pInfo->pRegions[i], true);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdCopyImage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(dr_image, dst, pInfo->dstImage);

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkImageCopy2 *r = &pInfo->pRegions[i];

      /* the depth and the stencil of Z32F_S8X24, planes apart, one by one */
      if (src->plane_count > 1 &&
          r->srcSubresource.aspectMask ==
             (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
         VkImageCopy2 one[2] = { *r, *r };
         one[0].srcSubresource.aspectMask = one[0].dstSubresource.aspectMask =
            VK_IMAGE_ASPECT_DEPTH_BIT;
         one[1].srcSubresource.aspectMask = one[1].dstSubresource.aspectMask =
            VK_IMAGE_ASPECT_STENCIL_BIT;
         VkCopyImageInfo2 info = *pInfo;
         info.regionCount = 2;
         info.pRegions = one;
         dr_a5xx_CmdCopyImage2(commandBuffer, &info);
         continue;
      }

      enum pipe_format format =
         dr_aspect_copy_format(src, r->srcSubresource.aspectMask, false);

      /* into UBWC: as the format of the destination, see
       * dr_aspect_copy_format()
       */
      if (dst->layout[dr_image_aspect_plane(dst, r->dstSubresource.aspectMask)].ubwc &&
          !src->layout[dr_image_aspect_plane(src, r->srcSubresource.aspectMask)].ubwc)
         format = dr_aspect_copy_format(dst, r->dstSubresource.aspectMask, false);

      /* one aspect of Z24S8 to another, the other kept */
      if (format == PIPE_FORMAT_NONE &&
          src->layout[0].format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
          dst->layout[0].format == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
         const VkCopyImageInfo2 info = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
            .srcImage = pInfo->srcImage,
            .srcImageLayout = pInfo->srcImageLayout,
            .dstImage = pInfo->dstImage,
            .dstImageLayout = pInfo->dstImageLayout,
            .regionCount = 1,
            .pRegions = r,
         };
         dr_meta_copy_image(cmd, &info);
         continue;
      }

      /* the planes of Y'CbCr each as an image of its own */
      const uint32_t sp = dr_image_aspect_plane(src, r->srcSubresource.aspectMask);
      const uint32_t dp = dr_image_aspect_plane(dst, r->dstSubresource.aspectMask);
      const enum pipe_format sfmt = src->layout[sp].format;
      const enum pipe_format dfmt = dst->layout[dp].format;

      if (format == PIPE_FORMAT_NONE ||
          util_format_get_blocksize(format) != util_format_get_blocksize(dfmt)) {
         mesa_logw("doraji: copies of %s to %s not there yet",
                   util_format_name(sfmt), util_format_name(dfmt));
         continue;
      }

      /* the samples of a pixel side by side, see fdl5_layout_image(): as a
       * texel of them all, which the tiling is of
       */
      const uint32_t samples = src->layout[sp].nr_samples;
      if (samples > 1) {
         const uint32_t bytes = util_format_get_blocksize(format) * samples;
         format = bytes == 2    ? PIPE_FORMAT_R16_UINT
                  : bytes == 4  ? PIPE_FORMAT_R32_UINT
                  : bytes == 8  ? PIPE_FORMAT_R32G32_UINT
                  : bytes == 16 ? PIPE_FORMAT_R32G32B32A32_UINT
                                : PIPE_FORMAT_NONE;
         if (format == PIPE_FORMAT_NONE) {
            const VkCopyImageInfo2 info = {
               .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
               .srcImage = pInfo->srcImage,
               .srcImageLayout = pInfo->srcImageLayout,
               .dstImage = pInfo->dstImage,
               .dstImageLayout = pInfo->dstImageLayout,
               .regionCount = 1,
               .pRegions = r,
            };
            dr_meta_copy_image(cmd, &info);
            continue;
         }
      }

      /* in the blocks of the source, which the destination has as many of */
      const uint32_t sbw = util_format_get_blockwidth(sfmt);
      const uint32_t sbh = util_format_get_blockheight(sfmt);
      const uint32_t dbw = util_format_get_blockwidth(dfmt);
      const uint32_t dbh = util_format_get_blockheight(dfmt);
      const uint32_t w = DIV_ROUND_UP(r->extent.width, sbw);
      const uint32_t h = DIV_ROUND_UP(r->extent.height, sbh);

      uint32_t src_first, dst_first, layers;
      dr_copy_layers(src, &r->srcSubresource, r->srcOffset.z, r->extent.depth,
                     &src_first, &layers);
      dr_copy_layers(dst, &r->dstSubresource, r->dstOffset.z, r->extent.depth,
                     &dst_first, &layers);

      dr_2d_setup(cmd, format);
      for (uint32_t l = 0; l < layers; l++) {
         const struct dr_2d_surf s =
            dr_image_plane_surf(src, sp, format, r->srcSubresource.mipLevel,
                                src_first + l);
         const struct dr_2d_surf d =
            dr_image_plane_surf(dst, dp, format, r->dstSubresource.mipLevel,
                                dst_first + l);

         dr_2d_blit(cmd, &d, r->dstOffset.x / dbw, r->dstOffset.y / dbh, &s,
                    r->srcOffset.x / sbw, r->srcOffset.y / sbh, w, h);
      }
      dr_2d_end(cmd);
   }
}

/* What the 2D engine converts: it selects components, it does not encode
 * them anew (see ok_format_pair() of fd5_blitter.c)
 */
static bool
dr_2d_format_pair(enum pipe_format src, enum pipe_format dst)
{
   if (src == dst)
      return true;

   const struct util_format_description *sd = util_format_description(src);
   const struct util_format_description *dd = util_format_description(dst);

   if (sd->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       dd->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       sd->colorspace != dd->colorspace)
      return false;

   if (util_format_has_alpha(dst) && !util_format_has_alpha(src))
      return false;

   for (unsigned i = 0; i < 4; i++) {
      const struct util_format_channel_description *sc = &sd->channel[i];
      const struct util_format_channel_description *dc = &dd->channel[i];

      if (!sc->size || !dc->size)
         continue;

      if (sc->size != dc->size || sc->type != dc->type ||
          sc->normalized != dc->normalized ||
          sc->pure_integer != dc->pure_integer ||
          sd->swizzle[i] != dd->swizzle[i])
         return false;
   }

   return true;
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdBlitImage2(VkCommandBuffer commandBuffer,
                 const VkBlitImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(dr_image, dst, pInfo->dstImage);
   enum pipe_format sformat = src->layout[0].format;
   enum pipe_format dformat = dst->layout[0].format;

   /* the 2D engine would turn -128 into -127: the bits of snorm as unorm */
   if (sformat == dformat && util_format_is_snorm(sformat))
      sformat = dformat = util_format_snorm_to_unorm(sformat);

   if (util_format_is_depth_or_stencil(sformat))
      sformat = dformat = dr_copy_format(sformat);

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkImageBlit2 *r = &pInfo->pRegions[i];
      const int32_t sx0 = r->srcOffsets[0].x, sx1 = r->srcOffsets[1].x;
      const int32_t sy0 = r->srcOffsets[0].y, sy1 = r->srcOffsets[1].y;
      const int32_t dx0 = r->dstOffsets[0].x, dx1 = r->dstOffsets[1].x;
      const int32_t dy0 = r->dstOffsets[0].y, dy1 = r->dstOffsets[1].y;
      const int32_t sz0 = r->srcOffsets[0].z, sz1 = r->srcOffsets[1].z;
      const int32_t dz0 = r->dstOffsets[0].z, dz1 = r->dstOffsets[1].z;

      /* the scaled, the mirrored and the converted by drawing */
      if (sx1 - sx0 != dx1 - dx0 || sy1 - sy0 != dy1 - dy0 ||
          sz1 - sz0 != dz1 - dz0 || sx1 < sx0 || sy1 < sy0 || sz1 < sz0 ||
          !dr_2d_format_pair(sformat, dformat) ||
          src->layout[0].nr_samples > 1) {
         VkBlitImageInfo2 one = *pInfo;
         one.regionCount = 1;
         one.pRegions = r;
         dr_meta_blit_image(cmd, &one);
         continue;
      }

      uint32_t src_first, dst_first, layers;
      dr_copy_layers(src, &r->srcSubresource, sz0, sz1 - sz0, &src_first,
                     &layers);
      dr_copy_layers(dst, &r->dstSubresource, dz0, dz1 - dz0, &dst_first,
                     &layers);

      /* of a format to itself, the same bits, which a copy keeps: the 2D
       * engine gets some formats wrong (all of R10G10B10A2 white), and UBWC
       * compresses by the format, so not for it
       */
      enum pipe_format sf = sformat, df = dformat;
      if (sf == df && !src->layout[0].ubwc && !dst->layout[0].ubwc &&
          dr_copy_format(sf) != PIPE_FORMAT_NONE)
         sf = df = dr_copy_format(sf);

      dr_2d_setup(cmd, df);
      for (uint32_t l = 0; l < layers; l++) {
         const struct dr_2d_surf s =
            dr_image_surf(src, sf, r->srcSubresource.mipLevel, src_first + l);
         const struct dr_2d_surf d =
            dr_image_surf(dst, df, r->dstSubresource.mipLevel, dst_first + l);

         dr_2d_blit(cmd, &d, dx0, dy0, &s, sx0, sy0, sx1 - sx0, sy1 - sy0);
      }
      dr_2d_end(cmd);
   }
}
