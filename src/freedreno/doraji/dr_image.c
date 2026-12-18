/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_image.h"

#include "drm-uapi/drm_fourcc.h"
#include "util/detect_os.h"
#include "util/format/u_format.h"
#include "util/u_debug.h"
#include "vk_format.h"
#if DETECT_OS_ANDROID
#include "vk_android.h"
#include <vulkan/vulkan_android.h>
#endif

#include "fdl/freedreno_lrz_layout.h"

#include "dr_a3xx.h"
#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_device.h"
#include "dr_formats.h"
#include "dr_memory.h"
#include "dr_physical_device.h"

/* the images begin on a page, as gallium has them */
#define DR_IMAGE_ALIGN 4096

static enum a3xx_msaa_samples
dr_msaa_samples(uint32_t samples)
{
   switch (samples) {
   case 2:
      return MSAA_TWO;
   case 4:
      return MSAA_FOUR;
   default:
      return MSAA_ONE;
   }
}

/* what the 2D engine copies tiled: no compressed formats, no 10-bit ones,
 * none it swaps the components of
 */
static bool
dr_format_tileable(enum pipe_format format)
{
   if (util_format_is_compressed(format))
      return false;

   const struct util_format_description *desc = util_format_description(format);
   for (unsigned i = 0; i < desc->nr_channels; i++) {
      if (desc->channel[i].size == 10)
         return false;
   }

   return fd5_pipe2color(format) != RB5_NONE && fd5_pipe2swap(format) == WZYX;
}

DEBUG_GET_ONCE_BOOL_OPTION(noubwc, "DORAJI_NOUBWC", false)
DEBUG_GET_ONCE_BOOL_OPTION(nolrz, "DORAJI_NOLRZ", false)
DEBUG_GET_ONCE_BOOL_OPTION(linear, "DORAJI_LINEAR", false)

/* UBWC, see fdl5_layout_image(): colour targets of a level and a layer of
 * 32 bits a texel which only the GPU renders, samples and copies. They are
 * copied as their own format, which keeps all of their bits: not snorm
 * (-128 reads as -127) nor float (denormals).
 */
static bool
dr_image_ubwc(const struct dr_image *image, enum pipe_format format)
{
   const struct vk_image *vk = &image->vk;

   return vk->tiling == VK_IMAGE_TILING_OPTIMAL &&
          vk->image_type == VK_IMAGE_TYPE_2D && vk->mip_levels == 1 &&
          vk->array_layers == 1 && vk->samples == VK_SAMPLE_COUNT_1_BIT &&
          vk_format_get_plane_count(vk->format) == 1 &&
          !util_format_is_depth_or_stencil(format) &&
          util_format_get_blocksize(format) == 4 &&
          dr_format_tileable(format) && dr_format_color_supported(format) &&
          !util_format_is_snorm(format) && !util_format_is_float(format) &&
          (vk->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
          /* the input attachments: see dr_feedback.c */
          !(vk->usage & (VK_IMAGE_USAGE_STORAGE_BIT |
                         VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT)) &&
          !(vk->create_flags & (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                VK_IMAGE_CREATE_ALIAS_BIT)) &&
          !vk->external_handle_types && !debug_get_option_noubwc();
}

/* The planes of an image: those of Y'CbCr, and Z32F_S8X24 as the depth and
 * the stencil apart, as the hardware has them (RB_STENCIL_INFO
 * SEPARATE_STENCIL), and as each aspect is copied and sampled
 */
static uint32_t
dr_image_plane_count(VkFormat format)
{
   if (format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      return 2;
   return vk_format_get_plane_count(format);
}

static VkFormat
dr_image_plane_format(VkFormat format, uint32_t plane)
{
   if (format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      return plane ? VK_FORMAT_S8_UINT : VK_FORMAT_D32_SFLOAT;
   return vk_format_get_plane_format(format, plane);
}

static void
dr_image_plane_layout(const struct dr_physical_device *pdev,
                      struct dr_image *image, uint32_t plane)
{
   const VkFormat vk_format = dr_image_plane_format(image->vk.format, plane);
   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const bool zs = util_format_is_depth_or_stencil(format);
   uint32_t tile_mode = TILE5_LINEAR;

   if (pdev->info->chip == 3) {
      dr_a3xx_image_plane_layout(image, plane, format);
      return;
   }

   if (image->vk.tiling == VK_IMAGE_TILING_OPTIMAL) {
      /* the depth and stencil buffers are tiled: the small parts write
       * them tiled whatever they are told.  The colour images tiled but
       * those the shaders store to or read as another format, and those
       * of others: these the small parts read and write linear only.
       */
      const bool linear_only =
         pdev->info->props.small_a5xx &&
         ((image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
          (image->vk.create_flags & (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                     VK_IMAGE_CREATE_ALIAS_BIT)) ||
          image->vk.external_handle_types);
      if (zs)
         tile_mode = TILE5_3;
      else if (dr_format_tileable(format) && !linear_only &&
               !debug_get_option_linear())
         tile_mode = TILE5_3;
   }

   /* tiled at every level, as small as it is */
   bool ubwc = dr_image_ubwc(image, format);

   /* the buffers of others: their layout is the modifier's.  The dma-bufs
    * without one, linear, which is all the others can take.
    */
   if (image->modifier != DRM_FORMAT_MOD_INVALID) {
      ubwc = image->modifier == DRM_FORMAT_MOD_QCOM_COMPRESSED;
      tile_mode = TILE5_LINEAR;
   } else if (image->vk.external_handle_types &
              VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
      tile_mode = TILE5_LINEAR;
   }

   if (ubwc)
      tile_mode = TILE5_3;

   struct fdl_image_params params = {
      .format = format,
      .nr_samples = image->vk.samples,
      .width0 = vk_format_get_plane_width(image->vk.format, plane,
                                          image->vk.extent.width),
      .height0 = vk_format_get_plane_height(image->vk.format, plane,
                                            image->vk.extent.height),
      .depth0 = image->vk.extent.depth,
      .mip_levels = image->vk.mip_levels,
      .array_size = image->vk.array_layers,
      .tile_mode = tile_mode,
      .is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D,
      .is_mutable = image->vk.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
      /* the depth buffers have no tile mode of their own: tiled at every
       * level
       */
      .tile_all = (zs && tile_mode) || ubwc,
      .ubwc = ubwc,
   };

   struct fdl_layout *layout = &image->layout[plane];
   fdl5_layout_image(layout, &params);
   layout->base_align = DR_IMAGE_ALIGN;

   /* the pitch the buffer was given, of one linear level, see
    * dr_image_explicit()
    */
   if (image->row_pitch[plane] && !ubwc) {
      const uint32_t nblocksy = util_format_get_nblocksy(
         format, align(layout->height0, 32));
      layout->pitchalign = 6;
      layout->pitch0 = image->row_pitch[plane];
      layout->slices[0].size0 = image->row_pitch[plane] * nblocksy;
      layout->size = layout->slices[0].size0;
      layout->layer_size = align64(layout->size, 4096);
   }
}

/* the planes one after the other, each on its page */
static void
dr_image_layout(const struct dr_physical_device *pdev, struct dr_image *image)
{
   image->plane_count = dr_image_plane_count(image->vk.format);
   image->size = 0;

   for (uint32_t p = 0; p < image->plane_count; p++) {
      dr_image_plane_layout(pdev, image, p);
      image->plane_offset[p] = image->size;
      image->size += align64(image->layout[p].size, DR_IMAGE_ALIGN);
   }

   /* LRZ, for the first level and layer, which a render pass uses */
   image->lrz_offset = 0;
   if (pdev->info->chip == 5 && vk_format_has_depth(image->vk.format) &&
       image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
       (image->vk.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
       !debug_get_option_nolrz()) {
      struct fdl_lrz_layout l;

      fdl5_lrz_layout_init(&l, image->vk.extent.width,
                           image->vk.extent.height, 1);
      image->lrz_offset = image->size;
      image->lrz_pitch = l.lrz_pitch;
      image->size += align64(l.lrz_total_size, DR_IMAGE_ALIGN);
   }
}

#if DETECT_OS_ANDROID
/* the layout of a buffer of gralloc: linear, the planes of Y'CbCr where it
 * has them, or UBWC of one plane as the a5xx drivers lay it out (gallium
 * imports it the same)
 */
static VkResult
dr_image_gralloc_layout(struct dr_device *dev, struct dr_image *image,
                        const VkImageDrmFormatModifierExplicitCreateInfoEXT eci,
                        const VkSubresourceLayout *planes)
{
   const uint32_t plane_count = dr_image_plane_count(image->vk.format);

   if (eci.drmFormatModifierPlaneCount != plane_count || planes[0].offset ||
       image->vk.mip_levels != 1 || image->vk.array_layers != 1)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   switch (eci.drmFormatModifier) {
   case DRM_FORMAT_MOD_LINEAR:
      /* what the texture units and the RB take */
      for (uint32_t p = 0; p < plane_count; p++) {
         if (planes[p].rowPitch % 64 || planes[p].offset % 64)
            return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
         image->row_pitch[p] = planes[p].rowPitch;
      }
      break;
   case DRM_FORMAT_MOD_QCOM_COMPRESSED:
      if (plane_count != 1 ||
          util_format_get_blocksize(
             vk_format_to_pipe_format(image->vk.format)) != 4)
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      break;
   default:
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   image->modifier = eci.drmFormatModifier;
   dr_image_layout(dev->pdev, image);

   for (uint32_t p = 1; p < plane_count; p++)
      image->plane_offset[p] = planes[p].offset;

   if (eci.drmFormatModifier == DRM_FORMAT_MOD_QCOM_COMPRESSED &&
       fdl_pitch(&image->layout[0], 0) != planes[0].rowPitch)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   return VK_SUCCESS;
}

static VkResult
dr_image_anb_layout(struct dr_device *dev, struct dr_image *image,
                    const VkImageCreateInfo *info)
{
   VkImageDrmFormatModifierExplicitCreateInfoEXT eci;
   VkSubresourceLayout planes[DR_MAX_PLANES];

   VkResult result =
      vk_android_get_anb_layout(info, &eci, planes, DR_MAX_PLANES);
   if (result != VK_SUCCESS)
      return result;

   return dr_image_gralloc_layout(dev, image, eci, planes);
}

/* an image of an AHB, laid out as the buffer of the memory bound to it is */
VkResult
dr_image_ahb_layout(struct dr_device *dev, struct dr_image *image,
                    struct AHardwareBuffer *ahb)
{
   VkImageDrmFormatModifierExplicitCreateInfoEXT eci;
   VkSubresourceLayout planes[DR_MAX_PLANES];

   VkResult result =
      vk_android_get_ahb_layout(ahb, &eci, planes, DR_MAX_PLANES);
   if (result != VK_SUCCESS)
      return result;

   return dr_image_gralloc_layout(dev, image, eci, planes);
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VkResult result = VK_SUCCESS;

   struct dr_image *image =
      vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   image->modifier = DRM_FORMAT_MOD_INVALID;
   memset(image->row_pitch, 0, sizeof(image->row_pitch));

#if DETECT_OS_ANDROID
   if (vk_image_is_android_native_buffer(&image->vk)) {
      result = dr_image_anb_layout(dev, image, pCreateInfo);
      if (result == VK_SUCCESS)
         result = vk_android_import_anb(&dev->vk, pCreateInfo, pAllocator,
                                        &image->vk);
   } else if (vk_image_is_android_native_buffer_alias(&image->vk) ||
              vk_image_is_android_hardware_buffer(&image->vk)) {
      /* laid out when bound to the buffer, see dr_BindImageMemory2(), or
       * when the memory of the AHB is, see dr_AllocateMemory()
       */
      result = vk_android_init_deferred_image(&dev->vk, &image->vk,
                                              pCreateInfo, pAllocator);
   } else
#endif
   {
      dr_image_layout(dev->pdev, image);
   }

   if (result != VK_SUCCESS) {
      vk_image_destroy(&dev->vk, pAllocator, &image->vk);
      return result;
   }

   *pImage = dr_image_to_handle(image);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyImage(VkDevice _device, VkImage _image,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_image, image, _image);

   if (!image)
      return;

   if (image->halves.bo)
      dr_bo_destroy(dev, image->halves.bo);
   vk_image_destroy(&dev->vk, pAllocator, &image->vk);
}

static void
dr_image_memory_requirements(const struct dr_image *image,
                             VkMemoryRequirements2 *reqs)
{
   reqs->memoryRequirements = (VkMemoryRequirements) {
      .size = image->size,
      .alignment = DR_IMAGE_ALIGN,
      .memoryTypeBits = 0x1,
   };

   vk_foreach_struct(stype, ext, reqs->pNext) {
      switch (stype) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *req = (void *)ext;
         req->prefersDedicatedAllocation = false;
         req->requiresDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(stype);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_GetImageMemoryRequirements2(VkDevice _device,
                               const VkImageMemoryRequirementsInfo2 *pInfo,
                               VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(dr_image, image, pInfo->image);

   dr_image_memory_requirements(image, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
dr_GetDeviceImageMemoryRequirements(VkDevice _device,
                                    const VkDeviceImageMemoryRequirements *pInfo,
                                    VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   struct dr_image image;

   vk_image_init(&dev->vk, &image.vk, pInfo->pCreateInfo);
   image.modifier = DRM_FORMAT_MOD_INVALID;
   memset(image.row_pitch, 0, sizeof(image.row_pitch));
   dr_image_layout(dev->pdev, &image);
   dr_image_memory_requirements(&image, pMemoryRequirements);
   vk_image_finish(&image.vk);
}

VKAPI_ATTR void VKAPI_CALL
dr_GetImageSparseMemoryRequirements2(
   VkDevice device, const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

VKAPI_ATTR void VKAPI_CALL
dr_GetDeviceImageSparseMemoryRequirements(
   VkDevice device, const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_BindImageMemory2(VkDevice _device, uint32_t bindInfoCount,
                    const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(dr_image, image, pBindInfos[i].image);
      VkDeviceMemory memory = pBindInfos[i].memory;
      VkDeviceSize offset = pBindInfos[i].memoryOffset;

#if DETECT_OS_ANDROID
      /* an image of a swapchain of the loader: the buffer comes now */
      const VkNativeBufferANDROID *anb =
         vk_find_struct_const(pBindInfos[i].pNext, NATIVE_BUFFER_ANDROID);
      if (anb && image->vk.android_deferred_create_info) {
         VkImageCreateInfo *info = image->vk.android_deferred_create_info;
         VkNativeBufferANDROID local_anb = *anb;
         local_anb.pNext = info->pNext;
         info->pNext = &local_anb;
         image->vk.external_handle_types =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

         VkResult result = dr_image_anb_layout(dev, image, info);
         info->pNext = local_anb.pNext;
         if (result == VK_SUCCESS)
            result = vk_android_import_anb_memory(&dev->vk, &image->vk, anb,
                                                  &dev->vk.alloc);
         if (result != VK_SUCCESS)
            return result;

         memory = image->vk.anb_memory;
         offset = 0;
      }
#endif

      VK_FROM_HANDLE(dr_device_memory, mem, memory);
      image->iova = mem->bo->iova + offset;

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status && status->pResult)
         *status->pResult = VK_SUCCESS;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_GetImageSubresourceLayout2(VkDevice _device, VkImage _image,
                              const VkImageSubresource2 *pSubresource,
                              VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(dr_image, image, _image);
   const VkImageSubresource *sub = &pSubresource->imageSubresource;
   const uint32_t plane = dr_image_aspect_plane(image, sub->aspectMask);
   const struct fdl_layout *layout = &image->layout[plane];
   const struct fdl_slice *slice = &layout->slices[sub->mipLevel];

   pLayout->subresourceLayout = (VkSubresourceLayout) {
      .offset = image->plane_offset[plane] +
                fdl_surface_offset(layout, sub->mipLevel, sub->arrayLayer),
      .rowPitch = fdl_pitch(layout, sub->mipLevel),
      .arrayPitch = fdl_layer_stride(layout, sub->mipLevel),
      .depthPitch = slice->size0,
      .size = (uint64_t)slice->size0 *
              u_minify(layout->depth0, sub->mipLevel),
   };

   vk_foreach_struct(stype, ext, pLayout->pNext) {
      vk_debug_ignored_stype(stype);
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_GetDeviceImageSubresourceLayout(VkDevice _device,
                                   const VkDeviceImageSubresourceInfo *pInfo,
                                   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   struct dr_image image = { 0 };

   vk_image_init(&dev->vk, &image.vk, pInfo->pCreateInfo);
   image.modifier = DRM_FORMAT_MOD_INVALID;
   memset(image.row_pitch, 0, sizeof(image.row_pitch));
   dr_image_layout(dev->pdev, &image);
   dr_GetImageSubresourceLayout2(_device, dr_image_to_handle(&image),
                                 pInfo->pSubresource, pLayout);
   vk_image_finish(&image.vk);
}

/* the format a view reads the aspects it has as */
static enum pipe_format
dr_view_format(VkFormat vk_format, VkImageAspectFlags aspects)
{
   if (aspects == VK_IMAGE_ASPECT_STENCIL_BIT) {
      /* the stencil of Z24S8 in the w of RGBA8, which the swap puts in x */
      if (vk_format == VK_FORMAT_D24_UNORM_S8_UINT)
         return PIPE_FORMAT_X24S8_UINT;
      return PIPE_FORMAT_S8_UINT;
   }

   if (aspects == VK_IMAGE_ASPECT_DEPTH_BIT)
      vk_format = vk_format_get_aspect_format(vk_format, aspects);

   return vk_format_to_pipe_format(vk_format);
}

/* the texture of a plane of the image of a view, as format */
static void
dr_image_view_descriptor(const struct dr_image_view *view,
                         const struct dr_image *image, uint32_t plane,
                         enum pipe_format format, uint32_t *d)
{
   const struct fdl_layout *layout = &image->layout[plane];
   const uint32_t level = view->vk.base_mip_level;
   const uint32_t layers = view->vk.layer_count;
   enum a5xx_tex_type type;
   uint32_t depth = layers;

   switch (view->vk.view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      type = A5XX_TEX_1D;
      break;
   case VK_IMAGE_VIEW_TYPE_CUBE:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      type = A5XX_TEX_CUBE;
      depth = layers / 6;
      break;
   case VK_IMAGE_VIEW_TYPE_3D:
      type = A5XX_TEX_3D;
      depth = u_minify(layout->depth0, level);
      break;
   default:
      type = A5XX_TEX_2D;
      break;
   }

   unsigned char swiz[4];
   vk_component_mapping_to_pipe_swizzle(view->vk.swizzle, swiz);

   /* depth and stencil read as (value, 0, 0, 1) */
   if (util_format_is_depth_or_stencil(format)) {
      for (unsigned c = 0; c < 4; c++) {
         if (swiz[c] == PIPE_SWIZZLE_W)
            swiz[c] = PIPE_SWIZZLE_1;
         else if (swiz[c] == PIPE_SWIZZLE_Y || swiz[c] == PIPE_SWIZZLE_Z)
            swiz[c] = PIPE_SWIZZLE_0;
      }
   }

   /* the border colour is put in before the swizzle, in the channels as
    * the texture has them: of the 16-bit formats with alpha first, the
    * channels are reversed when fetched, so alpha stays last
    */
   const struct util_format_description *desc = util_format_description(format);
   const bool rev = !util_format_is_depth_or_stencil(format) &&
                    desc->block.bits == 16 && desc->nr_channels == 4 &&
                    desc->swizzle[3] == PIPE_SWIZZLE_X;
   uint32_t tex_swiz;
   if (util_format_is_depth_or_stencil(format)) {
      tex_swiz = fd5_tex_swiz(PIPE_FORMAT_R8G8B8A8_UNORM, swiz[0], swiz[1],
                              swiz[2], swiz[3]);
   } else if (rev) {
      unsigned char fswiz[4], rswiz[4];
      for (unsigned c = 0; c < 4; c++)
         fswiz[c] = desc->swizzle[c] <= PIPE_SWIZZLE_W ? 3 - desc->swizzle[c]
                                                       : desc->swizzle[c];
      util_format_compose_swizzles(fswiz, swiz, rswiz);
      tex_swiz = fd5_tex_swiz(PIPE_FORMAT_R8G8B8A8_UNORM, rswiz[0], rswiz[1],
                              rswiz[2], rswiz[3]);
   } else {
      tex_swiz = fd5_tex_swiz(format, swiz[0], swiz[1], swiz[2], swiz[3]);
   }

   uint32_t width = u_minify(layout->width0, level);
   uint32_t height = u_minify(layout->height0, level);

   /* a view of another format of a compressed image has its blocks as
    * texels
    */
   if (!util_format_is_compressed(format)) {
      width = util_format_get_nblocksx(layout->format, width);
      height = util_format_get_nblocksy(layout->format, height);
   }

   const uint64_t iova =
      dr_image_plane_iova(image, plane, level, view->vk.base_array_layer);

   memset(d, 0, DR_TEX_CONST_DWORDS * sizeof(*d));

   d[0] = A5XX_TEX_CONST_0_TILE_MODE(fdl_tile_mode(layout, level)) |
          A5XX_TEX_CONST_0_FMT(fd5_pipe2tex(format)) |
          A5XX_TEX_CONST_0_SAMPLES(dr_msaa_samples(layout->nr_samples)) |
          A5XX_TEX_CONST_0_MIPLVLS(view->vk.level_count - 1) | tex_swiz |
          COND(format == PIPE_FORMAT_X24S8_UINT || rev,
               A5XX_TEX_CONST_0_SWAP(XYZW)) |
          COND(util_format_is_srgb(format), A5XX_TEX_CONST_0_SRGB);
   d[1] = A5XX_TEX_CONST_1_WIDTH(width) | A5XX_TEX_CONST_1_HEIGHT(height);
   d[2] = A5XX_TEX_CONST_2_PITCHALIGN(layout->pitchalign - 6) |
          A5XX_TEX_CONST_2_PITCH(fdl_pitch(layout, level)) |
          A5XX_TEX_CONST_2_TYPE(type);

   if (type == A5XX_TEX_3D) {
      /* the size the slices of the smaller levels stop shrinking at, see
       * fdl5_layout_image(); none when they never stop
       */
      const uint32_t last = layout->mip_levels - 1;
      const bool stops = last >= 2 && layout->slices[last - 1].size0 <= 0xf000;

      d[3] = A5XX_TEX_CONST_3_MIN_LAYERSZ(stops ? layout->slices[last].size0 : 0) |
             A5XX_TEX_CONST_3_ARRAY_PITCH(layout->slices[level].size0);
   } else {
      d[3] = A5XX_TEX_CONST_3_ARRAY_PITCH(layout->layer_size);
   }
   if (layout->tile_all)
      d[3] |= A5XX_TEX_CONST_3_TILE_ALL;

   /* UBWC: from the flags, which the texels follow */
   const uint64_t flag_iova = dr_image_flag_iova(image, plane);
   if (flag_iova)
      d[3] |= A5XX_TEX_CONST_3_FLAG;

   d[4] = (uint32_t)(flag_iova ? flag_iova : iova);
   d[5] = (uint32_t)((flag_iova ? flag_iova : iova) >> 32) |
          A5XX_TEX_CONST_5_DEPTH(depth);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateImageView(VkDevice _device, const VkImageViewCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator, VkImageView *pView)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_image, image, pCreateInfo->image);

   struct dr_image_view *view =
      vk_image_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* of the format of the view, not of its aspects: the stencil alone of
    * Z24S8 is still in 32-bit texels
    */
   view->format = dr_view_format(view->vk.format, view->vk.aspects);

   const VkImageAspectFlags planes = view->vk.aspects &
                                     (VK_IMAGE_ASPECT_PLANE_0_BIT |
                                      VK_IMAGE_ASPECT_PLANE_1_BIT |
                                      VK_IMAGE_ASPECT_PLANE_2_BIT);
   if (util_bitcount(planes) > 1) {
      /* all the planes of Y'CbCr, as the formats of their own */
      view->plane_count = image->plane_count;
      for (uint32_t p = 0; p < image->plane_count; p++) {
         const VkFormat format =
            vk_format_get_plane_format(view->vk.format, p);
         if (p == 0)
            view->format = vk_format_to_pipe_format(format);
         dr_image_view_descriptor(view, image, p,
                                  vk_format_to_pipe_format(format),
                                  view->descriptor[p]);
      }
   } else {
      /* one plane, as the format of the view */
      view->plane_count = 1;
      dr_image_view_descriptor(view, image,
                               dr_image_aspect_plane(image, view->vk.aspects),
                               view->format, view->descriptor[0]);
   }

   *pView = dr_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyImageView(VkDevice _device, VkImageView _view,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_image_view, view, _view);

   if (!view)
      return;

   if (view->array.bo)
      dr_bo_destroy(dev, view->array.bo);
   if (view->decoded) {
      if (view->decoded->bo)
         dr_bo_destroy(dev, view->decoded->bo);
      vk_free2(&dev->vk.alloc, pAllocator, view->decoded);
   }
   vk_image_view_destroy(&dev->vk, pAllocator, &view->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateBufferView(VkDevice _device, const VkBufferViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator, VkBufferView *pView)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_buffer, buffer, pCreateInfo->buffer);

   struct dr_buffer_view *view =
      vk_buffer_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   enum pipe_format format = vk_format_to_pipe_format(view->vk.format);
   const uint64_t iova = buffer->iova + view->vk.offset;
   const uint32_t elements = view->vk.elements;
   uint32_t *d = view->descriptor;

   memset(d, 0, DR_TEX_CONST_DWORDS * sizeof(*d));

   /* the texels in the width, what does not fit there in the height */
   d[0] = A5XX_TEX_CONST_0_FMT(fd5_pipe2tex(format)) |
          fd5_tex_swiz(format, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z,
                       PIPE_SWIZZLE_W) |
          COND(util_format_is_srgb(format), A5XX_TEX_CONST_0_SRGB);
   d[1] = A5XX_TEX_CONST_1_WIDTH(elements & 0x7fff) |
          A5XX_TEX_CONST_1_HEIGHT(elements >> 15);
   d[2] = A5XX_TEX_CONST_2_BUFFER | A5XX_TEX_CONST_2_TYPE(A5XX_TEX_BUFFER);
   d[4] = (uint32_t)iova;
   d[5] = (uint32_t)(iova >> 32);

   *pView = dr_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyBufferView(VkDevice _device, VkBufferView _view,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_buffer_view, view, _view);

   if (!view)
      return;

   vk_buffer_view_destroy(&dev->vk, pAllocator, &view->vk);
}
