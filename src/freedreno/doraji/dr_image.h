/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_IMAGE_H
#define DR_IMAGE_H

#include "dr_common.h"

#include "vk_buffer_view.h"
#include "vk_image.h"

#include "fdl/freedreno_layout.h"

/* the dwords of a texture descriptor of a5xx */
#define DR_TEX_CONST_DWORDS 12

/* what a view has for the descriptors: that of a5xx, or of a3xx the texture
 * and the addresses of its levels
 */
#define DR_VIEW_DESC_DWORDS 18

/* the planes of the formats of Y'CbCr, one after the other in memory */
#define DR_MAX_PLANES 3

struct dr_image {
   struct vk_image vk;

   uint32_t plane_count;
   struct fdl_layout layout[DR_MAX_PLANES];
   uint64_t plane_offset[DR_MAX_PLANES];

   /* the bytes of all the planes */
   uint64_t size;

   /* the address of the GPU it is bound at */
   uint64_t iova;

   /* of a buffer of the window system: the layout it was given, linear of
    * these pitches or UBWC (DRM_FORMAT_MOD_INVALID when ours)
    */
   uint64_t modifier;
   uint32_t row_pitch[DR_MAX_PLANES];

   /* the LRZ of a depth attachment of one sample, after the planes (0 for
    * none): its fast clear buffer, then 4K on LRZ, see dr_lrz.c
    */
   uint64_t lrz_offset;
   uint32_t lrz_pitch;

   /* a3xx: of 128 bits with samples, which the RB does not take, the two
    * halves of R32G32 the renderings draw to, x and y then z and w, each of
    * the layout: from and to the image at their beginning and their end, see
    * dr_a3xx_meta_halves(); made when first drawn to
    */
   struct {
      bool needed;
      struct fdl_layout layout;
      struct dr_bo *bo;
      uint64_t iova;
   } halves;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE)

struct dr_image_view {
   struct vk_image_view vk;

   /* the format of the aspects the view has */
   enum pipe_format format;

   /* of each plane it has: those of Y'CbCr, sampled together */
   uint32_t plane_count;
   uint32_t descriptor[DR_MAX_PLANES][DR_VIEW_DESC_DWORDS];

   /* a3xx: the copy the descriptor is of, where the view is an array of a cube
    * it does not read, see dr_a3xx_update_arrays(); made when first used
    */
   struct {
      bool needed;
      struct dr_bo *bo;
      uint64_t iova;
   } array;

   /* a3xx: the RGBA8 copy of an ETC2 view with alpha of 1 bit, which the
    * samplers with a border of another alpha read, see
    * dr_a3xx_update_arrays(); NULL for the other views
    */
   struct dr_a3xx_decoded *decoded;
};

struct dr_a3xx_decoded {
   struct fdl_layout layout;
   /* of the copy at 0 */
   uint32_t descriptor[DR_VIEW_DESC_DWORDS];
   struct dr_bo *bo;
   uint64_t iova;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

struct dr_buffer_view {
   struct vk_buffer_view vk;

   uint32_t descriptor[DR_VIEW_DESC_DWORDS];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)

/* the plane of the aspect of a copy or of a view: the stencil of
 * Z32F_S8X24 is a plane of its own, see dr_image_plane_format()
 */
static inline uint32_t
dr_image_aspect_plane(const struct dr_image *image, VkImageAspectFlags aspects)
{
   switch (aspects) {
   case VK_IMAGE_ASPECT_STENCIL_BIT:
      return image->plane_count > 1 ? 1 : 0;
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
      return 1;
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
      return 2;
   default:
      return 0;
   }
}

static inline uint64_t
dr_image_plane_iova(const struct dr_image *image, uint32_t plane,
                    uint32_t level, uint32_t layer)
{
   return image->iova + image->plane_offset[plane] +
          fdl_surface_offset(&image->layout[plane], level, layer);
}

/* the UBWC flags of a plane, which its texels follow, see
 * fdl5_layout_image(); 0 when it has none
 */
static inline uint64_t
dr_image_flag_iova(const struct dr_image *image, uint32_t plane)
{
   const struct fdl_layout *layout = &image->layout[plane];

   if (!layout->ubwc)
      return 0;
   return image->iova + image->plane_offset[plane] +
          fdl_ubwc_offset(layout, 0, 0);
}

static inline uint64_t
dr_image_iova(const struct dr_image *image, uint32_t level, uint32_t layer)
{
   return dr_image_plane_iova(image, 0, level, layer);
}

/* the plane a view of one aspect is of */
static inline uint32_t
dr_image_view_plane(const struct dr_image_view *view)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);

   return dr_image_aspect_plane(image, view->vk.aspects);
}

#if DETECT_OS_ANDROID
struct AHardwareBuffer;
VkResult dr_image_ahb_layout(struct dr_device *dev, struct dr_image *image,
                             struct AHardwareBuffer *ahb);
#endif

#endif /* DR_IMAGE_H */
