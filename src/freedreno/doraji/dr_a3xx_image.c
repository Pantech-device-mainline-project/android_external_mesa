/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The images of a3xx, their views and samplers: as gallium has them
 * (fd3_resource.c, fd3_texture.c)
 */

#include "dr_a3xx.h"

#include "drm-uapi/drm_fourcc.h"
#include "util/format/u_format.h"
#include "util/u_debug.h"
#include "vk_format.h"

#include "dr_buffer.h"
#include "dr_descriptor_set.h"
#include "dr_device.h"
#include "dr_image.h"
#include "dr_sampler.h"

DEBUG_GET_ONCE_BOOL_OPTION(linear, "DORAJI_LINEAR", false)

/* In tiles of 4x4 texels, one after the other in rows of the pitch: those the
 * RB has a format for, as gallium.  The depth buffers always are.
 */
static enum a3xx_tile_mode
dr_a3xx_tile_mode(const struct dr_image *image, enum pipe_format format)
{
   /* and what has samples: the shaders know it, see lower_tex_ms() */
   if (util_format_is_depth_or_stencil(format) ||
       image->vk.samples > VK_SAMPLE_COUNT_1_BIT)
      return TILE_4X4;

   if (image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.external_handle_types || image->row_pitch[0] ||
       image->modifier != DRM_FORMAT_MOD_INVALID || debug_get_option_linear())
      return LINEAR;

   /* the shaders store to the images at addresses */
   if (image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT)
      return LINEAR;

   return dr_a3xx_pipe2color(format) != RB_NONE ? TILE_4X4 : LINEAR;
}

/* Whether the samples of an image do not fit a texture 4 times as wide, see
 * dr_a3xx_wide_ms_descriptor(): the pitch has 18 bits
 */
static bool
dr_a3xx_wide_ms(const struct fdl_layout *layout)
{
   return layout->nr_samples > 1 &&
          (layout->width0 * layout->nr_samples > 8192 ||
           fdl_pitch(layout, 0) * 4 > 0x3ffff);
}

/* The slices of a level one after the other, the levels after them */
void
dr_a3xx_image_plane_layout(struct dr_image *image, uint32_t plane,
                           enum pipe_format format)
{
   const struct vk_image *vk = &image->vk;
   struct fdl_layout *layout = &image->layout[plane];
   const bool is_3d = vk->image_type == VK_IMAGE_TYPE_3D;
   const bool cube = vk->create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   /* the layers of an array are in units of it, those of a cube not */
   const bool zs = util_format_is_depth_or_stencil(format);
   const uint32_t alignment =
      is_3d || zs || (vk->array_layers > 1 && !cube) ? 4096 : 1;

   *layout = (struct fdl_layout) {
      .width0 = vk_format_get_plane_width(vk->format, plane, vk->extent.width),
      .height0 =
         vk_format_get_plane_height(vk->format, plane, vk->extent.height),
      .depth0 = vk->extent.depth,
      .mip_levels = vk->mip_levels,
      .nr_samples = vk->samples,
      .tile_mode = dr_a3xx_tile_mode(image, format),
      .cpp = util_format_get_blocksize(format) * vk->samples,
      .format = format,
      .base_align = 4096,
   };
   layout->cpp_shift = ffs(layout->cpp) - 1;

   /* 32 texels */
   fdl_set_pitchalign(layout, fdl_cpp_shift(layout) + 5);
   if (image->row_pitch[plane])
      layout->pitch0 = image->row_pitch[plane];

   /* the rows of tiles of it are to be layers, in units of 4K */
   const bool wide_ms = dr_a3xx_wide_ms(layout);
   if (wide_ms)
      fdl_set_pitchalign(layout, MAX2(fdl_cpp_shift(layout) + 5, 10));

   for (uint32_t level = 0; level < layout->mip_levels; level++) {
      uint32_t rows =
         util_format_get_nblocksy(format, u_minify(layout->height0, level));
      if (zs || wide_ms)
         rows = align(rows, DR_A3XX_WIDE_MS_ROWS);
      else if (layout->tile_mode)
         rows = align(rows, 4);
      const uint32_t size = align(rows * fdl_pitch(layout, level), alignment);
      struct fdl_slice *slice = &layout->slices[level];

      /* The layers of an array are of one size at all the levels. The slices
       * of 3D stop shrinking where the sizer of the hardware goes wrong.
       */
      slice->offset = layout->size;
      if (level == 0 || alignment == 1 ||
          (is_3d && (level == 1 || slice[-1].size0 > 0xf000)))
         slice->size0 = size;
      else
         slice->size0 = slice[-1].size0;

      layout->size += (uint64_t)slice->size0 *
                      u_minify(layout->depth0, level) * vk->array_layers;
   }

   if (plane == 0 && vk->samples > VK_SAMPLE_COUNT_1_BIT &&
       util_format_get_blocksize(format) == 16) {
      struct dr_image halves = *image;

      halves.row_pitch[0] = 0;
      dr_a3xx_image_plane_layout(&halves, 0, PIPE_FORMAT_R32G32_UINT);
      image->halves.needed = true;
      image->halves.layout = halves.layout[0];
   }
}

/* A view of what dr_a3xx_wide_ms() is for: a 2D array, of which a layer is a
 * row of tiles of the image, put in rows of DR_A3XX_WIDE_MS_WIDTH texels, the
 * samples being texels.
 */
static void
dr_a3xx_wide_ms_descriptor(const struct dr_image_view *view,
                           const struct fdl_layout *layout, uint32_t *d)
{
   const uint32_t tile_row = fdl_pitch(layout, 0) * 4;
   const uint32_t layers =
      layout->slices[0].size0 / tile_row * view->vk.layer_count;
   const uint32_t texel = layout->cpp / layout->nr_samples;

   d[1] = A3XX_TEX_CONST_1_WIDTH(DR_A3XX_WIDE_MS_WIDTH) |
          A3XX_TEX_CONST_1_HEIGHT(DR_A3XX_WIDE_MS_HEIGHT) |
          (d[1] & A3XX_TEX_CONST_1_PITCHALIGN__MASK);
   d[2] = A3XX_TEX_CONST_2_PITCH(DR_A3XX_WIDE_MS_WIDTH * 4 * texel);
   /* TODO: the layers of an array past the 2048 rows of tiles there is room
    * for
    */
   d[3] = A3XX_TEX_CONST_3_DEPTH(MIN2(layers, 2048) - 1) |
          A3XX_TEX_CONST_3_LAYERSZ1(tile_row);
}

/* What a face of a cube takes where the hardware reads it: the next one is
 * right after it
 */
static uint32_t
dr_a3xx_face_size(const struct fdl_layout *layout, uint32_t level)
{
   return fdl_pitch(layout, level) *
          align(util_format_get_nblocksy(layout->format,
                                         u_minify(layout->height0, level)),
                layout->tile_mode ? 4 : 1);
}

/* Whether a view is of layers that are not where the hardware takes those of
 * an array to be: those of a cube, unless they are in units of 4K and of one
 * level.  Or those of a cube with depth, which are in units of 4K for the RB.
 */
static bool
dr_a3xx_needs_array(const struct dr_image_view *view,
                    const struct dr_image *image)
{
   const struct fdl_layout *layout = &image->layout[0];

   if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE) {
      for (uint32_t i = 0; i < view->vk.level_count; i++) {
         const uint32_t level = view->vk.base_mip_level + i;
         if (layout->slices[level].size0 != dr_a3xx_face_size(layout, level))
            return true;
      }
      return false;
   }

   return (image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
          (view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ||
           view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) &&
          view->vk.layer_count > 1 &&
          (view->vk.level_count > 1 ||
           layout->slices[view->vk.base_mip_level].size0 % 4096);
}

/* Where a level is in the copy of such a view, and how far its layers are from
 * each other.  Of an array: the levels of a layer one after the other, all the
 * layers being of the same size.  Of a cube: its faces, level after level.
 */
uint32_t
dr_a3xx_array_offset(const struct dr_image_view *view, uint32_t level)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   const struct fdl_layout *layout = &image->layout[0];
   const bool cube = view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE;
   uint32_t offset = 0;

   for (uint32_t i = 0; i < level; i++) {
      const uint32_t l = view->vk.base_mip_level + i;
      offset += cube ? dr_a3xx_face_size(layout, l) * view->vk.layer_count
                     : layout->slices[l].size0;
   }

   return offset;
}

uint32_t
dr_a3xx_array_slice(const struct dr_image_view *view, uint32_t level)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);

   if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE)
      return dr_a3xx_face_size(&image->layout[0],
                               view->vk.base_mip_level + level);
   return align(dr_a3xx_array_offset(view, view->vk.level_count), 4096);
}

uint32_t
dr_a3xx_array_size(const struct dr_image_view *view)
{
   if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE)
      return dr_a3xx_array_offset(view, view->vk.level_count);
   return dr_a3xx_array_slice(view, 0) * view->vk.layer_count;
}

static void
dr_a3xx_view_descriptor(const struct dr_image_view *view,
                        const struct dr_image *image, uint32_t plane,
                        enum pipe_format format, uint32_t *d)
{
   const struct fdl_layout *layout = &image->layout[plane];
   const uint32_t level = view->vk.base_mip_level;
   const bool zs = util_format_is_depth_or_stencil(format);
   /* the pitch of the tiles is of a row of them, of 4 rows of texels */
   const uint32_t tile_shift = layout->tile_mode ? 2 : 0;
   const uint32_t level_count = view->vk.level_count;
   enum a3xx_tex_type type = A3XX_TEX_2D;

   uint32_t width = u_minify(layout->width0, level);
   uint32_t height = u_minify(layout->height0, level);
   /* the blocks as the texels of a view of another format */
   if (!util_format_is_compressed(format)) {
      width = util_format_get_nblocksx(layout->format, width);
      height = util_format_get_nblocksy(layout->format, height);
   }
   const uint32_t ms_size = (layout->width0 - 1) |
                            (layout->height0 - 1)
                               << DR_A3XX_MS_SIZE_HEIGHT_SHIFT |
                            COND(dr_a3xx_wide_ms(layout), DR_A3XX_MS_SIZE_WIDE);
   if (layout->nr_samples > 1) {
      /* The fetches from large ones of other sizes are off by a texel at
       * times. The shaders check the size. At least a whole tile, they
       * turn the rows and the columns of the tiles around.
       */
      width = util_next_power_of_two(MAX2(width, 4) * layout->nr_samples);
      height = util_next_power_of_two(MAX2(height, 4));
   }

   unsigned char swiz[4];
   vk_component_mapping_to_pipe_swizzle(view->vk.swizzle, swiz);
   if (zs) {
      /* (value, 0, 0, 1), the stencil being the last byte of Z24S8 */
      const bool stencil = view->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT;

      for (uint32_t c = 0; c < 4; c++) {
         if (swiz[c] == PIPE_SWIZZLE_W)
            swiz[c] = PIPE_SWIZZLE_1;
         else if (swiz[c] == PIPE_SWIZZLE_Y || swiz[c] == PIPE_SWIZZLE_Z)
            swiz[c] = PIPE_SWIZZLE_0;
         else if (swiz[c] == PIPE_SWIZZLE_X && stencil)
            swiz[c] = PIPE_SWIZZLE_W;
      }
      if (stencil)
         format = PIPE_FORMAT_R8G8B8A8_UINT;
   }

   memset(d, 0, DR_VIEW_DESC_DWORDS * sizeof(*d));

   switch (view->vk.view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
      type = A3XX_TEX_1D;
      break;
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      type = A3XX_TEX_1D;
      FALLTHROUGH;
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      d[3] = A3XX_TEX_CONST_3_DEPTH(view->vk.layer_count - 1) |
             A3XX_TEX_CONST_3_LAYERSZ1(
                view->array.needed
                   ? dr_a3xx_array_slice(view, 0)
                   : layout->slices[level].size0);
      break;
   case VK_IMAGE_VIEW_TYPE_CUBE:
      type = A3XX_TEX_CUBE;
      break;
   case VK_IMAGE_VIEW_TYPE_3D:
      type = A3XX_TEX_3D;
      d[3] = A3XX_TEX_CONST_3_DEPTH(u_minify(layout->depth0, level)) |
             A3XX_TEX_CONST_3_LAYERSZ1(layout->slices[level].size0) |
             A3XX_TEX_CONST_3_LAYERSZ2(
                layout->slices[layout->mip_levels - 1].size0);
      break;
   default:
      break;
   }

   d[0] = A3XX_TEX_CONST_0_TILE_MODE(layout->tile_mode) |
          COND(util_format_is_srgb(format), A3XX_TEX_CONST_0_SRGB) |
          dr_a3xx_tex_swiz(zs ? PIPE_FORMAT_R8G8B8A8_UNORM : format, swiz[0],
                           swiz[1], swiz[2], swiz[3]) |
          A3XX_TEX_CONST_0_MIPLVLS(level_count - 1) |
          A3XX_TEX_CONST_0_FMT(dr_a3xx_pipe2tex(format)) |
          COND(util_format_is_pure_integer(format),
               A3XX_TEX_CONST_0_NOCONVERT) |
          A3XX_TEX_CONST_0_TYPE(type);
   d[1] = A3XX_TEX_CONST_1_WIDTH(width) | A3XX_TEX_CONST_1_HEIGHT(height) |
          A3XX_TEX_CONST_1_PITCHALIGN(layout->pitchalign - 4 + tile_shift);
   if (dr_a3xx_wide_ms(layout))
      dr_a3xx_wide_ms_descriptor(view, layout, d);
   else
      d[2] = A3XX_TEX_CONST_2_PITCH(fdl_pitch(layout, level) << tile_shift);

   for (uint32_t i = 0; i < level_count; i++) {
      d[DR_A3XX_TEX_CONST_DWORDS + i] = dr_image_plane_iova(
         image, plane, level + i,
         type == A3XX_TEX_3D ? 0 : view->vk.base_array_layer);
   }
   if (layout->nr_samples > 1)
      d[DR_A3XX_VIEW_MS_SIZE] = ms_size;
}

/* What the constants have of a storage image */
void
dr_a3xx_image_storage_desc(uint32_t *d, const struct dr_image_view *view,
                           const struct dr_image *image)
{
   const uint32_t plane = dr_image_view_plane(view);
   const struct fdl_layout *layout = &image->layout[plane];
   const uint32_t level = view->vk.base_mip_level;
   const bool is_3d = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;

   d[DR_A3XX_IMAGE_IOVA] = dr_image_plane_iova(
      image, plane, level, is_3d ? 0 : view->vk.base_array_layer);
   d[DR_A3XX_IMAGE_PITCH] = fdl_pitch(layout, level);
   d[DR_A3XX_IMAGE_SLICE] = fdl_layer_stride(layout, level);
   d[DR_A3XX_IMAGE_WIDTH] =
      util_format_get_nblocksx(layout->format, u_minify(layout->width0, level));
   d[DR_A3XX_IMAGE_HEIGHT] = util_format_get_nblocksy(
      layout->format, u_minify(layout->height0, level));
   d[DR_A3XX_IMAGE_DEPTH] =
      is_3d ? u_minify(layout->depth0, level) : view->vk.layer_count;
}

void
dr_a3xx_buffer_storage_desc(uint32_t *d, const struct dr_buffer_view *view)
{
   const struct dr_buffer *buffer =
      container_of(view->vk.buffer, struct dr_buffer, vk);

   d[DR_A3XX_IMAGE_IOVA] = buffer->iova + view->vk.offset;
   d[DR_A3XX_IMAGE_WIDTH] = view->vk.elements;
   d[DR_A3XX_IMAGE_HEIGHT] = 1;
   d[DR_A3XX_IMAGE_DEPTH] = 1;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a3xx_CreateImageView(VkDevice _device,
                        const VkImageViewCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkImageView *pView)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_image, image, pCreateInfo->image);

   struct dr_image_view *view =
      vk_image_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   view->array.needed = dr_a3xx_needs_array(view, image);

   const VkImageAspectFlags planes = view->vk.aspects &
                                     (VK_IMAGE_ASPECT_PLANE_0_BIT |
                                      VK_IMAGE_ASPECT_PLANE_1_BIT |
                                      VK_IMAGE_ASPECT_PLANE_2_BIT);
   if (util_bitcount(planes) > 1) {
      /* all the planes of Y'CbCr, as the formats of their own */
      view->plane_count = image->plane_count;
      for (uint32_t p = 0; p < image->plane_count; p++) {
         const enum pipe_format format = vk_format_to_pipe_format(
            vk_format_get_plane_format(view->vk.format, p));
         if (p == 0)
            view->format = format;
         dr_a3xx_view_descriptor(view, image, p, format, view->descriptor[p]);
      }
   } else {
      view->format = vk_format_to_pipe_format(view->vk.format);
      view->plane_count = 1;
      dr_a3xx_view_descriptor(view, image,
                              dr_image_aspect_plane(image, view->vk.aspects),
                              view->format, view->descriptor[0]);
   }

   /* The hardware has an alpha of 1 for the border of these. A copy as RGBA8,
    * of all the image, the layout of which is that of an image of it.
    */
   if ((view->format == PIPE_FORMAT_ETC2_RGB8A1 ||
        view->format == PIPE_FORMAT_ETC2_SRGB8A1) &&
       view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
       view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
       !view->array.needed) {
      view->decoded = vk_zalloc2(&dev->vk.alloc, pAllocator,
                                 sizeof(*view->decoded), 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!view->decoded) {
         vk_image_view_destroy(&dev->vk, pAllocator, &view->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      const enum pipe_format format =
         view->format == PIPE_FORMAT_ETC2_SRGB8A1 ? PIPE_FORMAT_R8G8B8A8_SRGB
                                                  : PIPE_FORMAT_R8G8B8A8_UNORM;
      struct dr_image copy = *image;
      copy.vk.usage |= VK_IMAGE_USAGE_STORAGE_BIT; /* linear */
      copy.row_pitch[0] = 0;
      copy.iova = 0;
      copy.plane_offset[0] = 0;
      dr_a3xx_image_plane_layout(&copy, 0, format);
      dr_a3xx_view_descriptor(view, &copy, 0, format,
                              view->decoded->descriptor);
      view->decoded->layout = copy.layout[0];
   }

   *pView = dr_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a3xx_CreateBufferView(VkDevice _device,
                         const VkBufferViewCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkBufferView *pView)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_buffer, buffer, pCreateInfo->buffer);

   struct dr_buffer_view *view =
      vk_buffer_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const enum pipe_format format = vk_format_to_pipe_format(view->vk.format);
   uint32_t *d = view->descriptor;

   const uint32_t texels = MAX2(view->vk.elements, 1);
   const uint32_t pitch =
      DR_A3XX_TEXEL_BUFFER_WIDTH * util_format_get_blocksize(format);

   /* A texture of rows, as its width has not the room for 65536 texels. How
    * many the last one has is in the place of the layers, see lower_tex_buf().
    */
   memset(d, 0, sizeof(view->descriptor));
   d[0] = COND(util_format_is_srgb(format), A3XX_TEX_CONST_0_SRGB) |
          dr_a3xx_tex_swiz(format, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y,
                           PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W) |
          A3XX_TEX_CONST_0_FMT(dr_a3xx_pipe2tex(format)) |
          COND(util_format_is_pure_integer(format),
               A3XX_TEX_CONST_0_NOCONVERT) |
          A3XX_TEX_CONST_0_TYPE(A3XX_TEX_2D);
   d[1] = A3XX_TEX_CONST_1_WIDTH(DR_A3XX_TEXEL_BUFFER_WIDTH) |
          A3XX_TEX_CONST_1_HEIGHT(
             DIV_ROUND_UP(texels, DR_A3XX_TEXEL_BUFFER_WIDTH)) |
          A3XX_TEX_CONST_1_PITCHALIGN(1);
   d[2] = A3XX_TEX_CONST_2_PITCH(pitch);
   d[3] = A3XX_TEX_CONST_3_DEPTH((texels - 1) % DR_A3XX_TEXEL_BUFFER_WIDTH);
   d[DR_A3XX_TEX_CONST_DWORDS] = buffer->iova + view->vk.offset;

   *pView = dr_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

static enum a3xx_tex_clamp
dr_a3xx_tex_clamp(VkSamplerAddressMode mode)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return A3XX_TEX_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return A3XX_TEX_MIRROR_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return A3XX_TEX_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return A3XX_TEX_CLAMP_TO_BORDER;
   default:
      /* of the power of two sizes alone: not reported */
      return A3XX_TEX_MIRROR_CLAMP;
   }
}

static enum a3xx_tex_filter
dr_a3xx_tex_filter(VkFilter filter, bool aniso)
{
   if (filter == VK_FILTER_LINEAR)
      return aniso ? A3XX_TEX_ANISO : A3XX_TEX_LINEAR;
   return A3XX_TEX_NEAREST;
}

/* The ends of the levels in 4.6 fixed point.  What is above zero stays there,
 * it tells the minification from the magnification: for the hardware from two
 * of the smallest steps on.
 */
static float
dr_a3xx_tex_lod(float lod)
{
   return lod > 0.0f ? CLAMP(lod, 2.0f / 64.0f, 1023.0f / 64.0f) : 0.0f;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a3xx_CreateSampler(VkDevice _device, const VkSamplerCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkSampler *pSampler)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   struct dr_sampler *sampler =
      vk_sampler_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_sampler_state state;
   vk_sampler_state_init(&state, pCreateInfo);

   const uint32_t aniso =
      state.anisotropy_enable && state.max_anisotropy > 1
         ? util_last_bit(MIN2((unsigned)state.max_anisotropy >> 1, 8)) : 0;
   /* 4.6 fixed point */
   const float max_lod = 1023.0f / 64.0f;
   struct dr_sampler_desc *desc = &sampler->desc;

   memset(desc, 0, sizeof(*desc));
   desc->samp[0] =
      /* a border of 1.0 is a bit more than that in the formats of 16 bits */
      COND(state.address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
              state.address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
              state.address_mode_w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
           A3XX_TEX_SAMP_0_CLAMPENABLE) |
      COND(state.unnormalized_coordinates, A3XX_TEX_SAMP_0_UNNORM_COORDS) |
      COND(state.flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT,
           A3XX_TEX_SAMP_0_CUBEMAPSEAMLESSFILTOFF) |
      COND(state.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR,
           A3XX_TEX_SAMP_0_MIPFILTER_LINEAR) |
      A3XX_TEX_SAMP_0_XY_MAG(dr_a3xx_tex_filter(state.mag_filter, aniso)) |
      A3XX_TEX_SAMP_0_XY_MIN(dr_a3xx_tex_filter(state.min_filter, aniso)) |
      A3XX_TEX_SAMP_0_ANISO(aniso) |
      A3XX_TEX_SAMP_0_WRAP_S(dr_a3xx_tex_clamp(state.address_mode_u)) |
      A3XX_TEX_SAMP_0_WRAP_T(dr_a3xx_tex_clamp(state.address_mode_v)) |
      A3XX_TEX_SAMP_0_WRAP_R(dr_a3xx_tex_clamp(state.address_mode_w)) |
      /* VkCompareOp is in the order of adreno_compare_func */
      COND(state.compare_enable,
           A3XX_TEX_SAMP_0_COMPARE_FUNC(state.compare_op));
   desc->samp[1] =
      A3XX_TEX_SAMP_1_LOD_BIAS(CLAMP(state.mip_lod_bias, -16.0f, max_lod)) |
      A3XX_TEX_SAMP_1_MIN_LOD(dr_a3xx_tex_lod(state.min_lod)) |
      A3XX_TEX_SAMP_1_MAX_LOD(dr_a3xx_tex_lod(state.max_lod));

   /* put in the order of the texture at the draw */
   desc->bcolor_formatless =
      state.address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
      state.address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
      state.address_mode_w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
   desc->bcolor_int = vk_border_color_is_int(state.border_color);
   desc->bcolor_value = state.border_color_value;

   *pSampler = dr_sampler_to_handle(sampler);
   return VK_SUCCESS;
}
