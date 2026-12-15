/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_formats.h"

#include "vk_enum_defines.h"
#include "vk_format.h"
#include "vk_android.h"

#include "dr_a3xx.h"
#include "dr_physical_device.h"

bool
dr_format_vertex_supported(enum pipe_format format)
{
   return fd5_pipe2vtx(format) != VFMT5_NONE;
}

bool
dr_format_texture_supported(enum pipe_format format)
{
   /* the scaled formats are for the vertices: a texture of them would come
    * as the integers they are
    */
   if (util_format_is_scaled(format))
      return false;

   return fd5_pipe2tex(format) != TFMT5_NONE;
}

bool
dr_format_color_supported(enum pipe_format format)
{
   if (util_format_is_depth_or_stencil(format))
      return false;

   /* the sRGB formats of one or two components hang Adreno 505 or come out
    * wrong when drawn to
    */
   if (util_format_is_srgb(format) &&
       util_format_get_nr_components(format) < 3)
      return false;

   return fd5_pipe2color(format) != RB5_NONE &&
          fd5_pipe2tex(format) != TFMT5_NONE;
}

bool
dr_format_depth_supported(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z32_FLOAT:
   /* in the separate stencil buffer, without depth (dr_emit_zs()) */
   case PIPE_FORMAT_S8_UINT:
      return true;
   default:
      /* TODO: the separate stencil of Z32_S8X24 */
      return false;
   }
}

/* The formats of Y'CbCr of several planes, each a texture of R8 or R8G8:
 * sampled through a conversion, and copied plane by plane
 */
static bool
dr_format_ycbcr_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
   case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
      return true;
   default:
      return false;
   }
}

static void
dr_get_format_features(const struct dr_physical_device *pdev,
                       VkFormat vk_format, VkFormatFeatureFlags2 *linear,
                       VkFormatFeatureFlags2 *optimal,
                       VkFormatFeatureFlags2 *buffer)
{
   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const struct util_format_description *desc = util_format_description(format);

   *linear = *optimal = *buffer = 0;

   if (dr_format_ycbcr_supported(vk_format)) {
      *optimal = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
                 VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
                 VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;
      *linear = *optimal;
      return;
   }

   if (pdev->info->chip == 3) {
      dr_a3xx_get_format_features(format, linear, optimal, buffer);
      return;
   }

   if (format == PIPE_FORMAT_NONE || !desc)
      return;

   const bool vertex = dr_format_vertex_supported(format);
   const bool texture = dr_format_texture_supported(format);
   const bool color = dr_format_color_supported(format);
   const bool depth = dr_format_depth_supported(format);
   const bool npot = !util_is_power_of_two_or_zero(desc->block.bits);
   const bool zs = vk_format_is_depth_or_stencil(vk_format);

   /* what the shaders store to through the SSBO state: not the sRGB
    * formats, which the stores do not encode
    */
   /* nor those the stores write wrong: the packed ones of 16 bits, the
    * shared exponent, alpha alone, and 10:10:10:2 the other way round
    */
   const bool bad_store =
      (desc->block.bits == 16 && !desc->is_array) ||
      format == PIPE_FORMAT_R9G9B9E5_FLOAT ||
      format == PIPE_FORMAT_A8_UNORM ||
      format == PIPE_FORMAT_B10G10R10A2_UNORM ||
      format == PIPE_FORMAT_B10G10R10A2_UINT;
   const bool storage = texture && !zs && !npot && !bad_store &&
                        !util_format_is_compressed(format) &&
                        !util_format_is_srgb(format);
   const bool atomic = format == PIPE_FORMAT_R32_UINT ||
                       format == PIPE_FORMAT_R32_SINT;

   if (vertex)
      *buffer |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
   if (texture && !zs && !util_format_is_compressed(format))
      *buffer |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
   if (storage)
      *buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   if (storage && atomic)
      *buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;

   /* the 3-component formats of 24 and 48 bits are for the buffers alone:
    * neither drawn to nor copied as images
    */
   if (texture && !npot) {
      *optimal |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                  VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                  VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
                  VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;

      /* not the integers, nor the 32-bit floats the filters of a5xx do
       * not take
       */
      if (!vk_format_is_int(vk_format) &&
          !(util_format_is_float(format) &&
            util_format_get_max_channel_size(format) > 16) &&
          !(zs && !vk_format_has_depth(vk_format)))
         *optimal |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                     VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT;

      if (vk_format_has_depth(vk_format))
         *optimal |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
   }

   if (storage)
      *optimal |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   if (storage && atomic)
      *optimal |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;

   if (color && !npot) {
      *optimal |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                  VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      if (!vk_format_is_int(vk_format))
         *optimal |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   }

   /* a linear image is everything a tiled one is but a depth attachment,
    * which is never linear
    */
   *linear = *optimal;

   if (depth)
      *optimal |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;

   /* nothing compressed is linear */
   if (util_format_is_compressed(format))
      *linear = 0;
}

VKAPI_ATTR void VKAPI_CALL
dr_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                      VkFormat format,
                                      VkFormatProperties2 *pFormatProperties)
{
   VK_FROM_HANDLE(dr_physical_device, pdev, physicalDevice);
   VkFormatFeatureFlags2 linear, optimal, buffer;

   dr_get_format_features(pdev, format, &linear, &optimal, &buffer);

   pFormatProperties->formatProperties = (VkFormatProperties) {
      .linearTilingFeatures = vk_format_features2_to_features(linear),
      .optimalTilingFeatures = vk_format_features2_to_features(optimal),
      .bufferFeatures = vk_format_features2_to_features(buffer),
   };

   vk_foreach_struct(stype, ext, pFormatProperties->pNext) {
      switch (stype) {
      case VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3: {
         VkFormatProperties3 *props3 = (void *)ext;
         props3->linearTilingFeatures = linear;
         props3->optimalTilingFeatures = optimal;
         props3->bufferFeatures = buffer;
         break;
      }
      default:
         vk_debug_ignored_stype(stype);
         break;
      }
   }
}

/* the memory shared as the dma-bufs of its BOs, an opaque fd being one too */
VkExternalMemoryProperties
dr_external_memory_properties(VkExternalMemoryHandleTypeFlagBits type)
{
   const VkExternalMemoryHandleTypeFlags types =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

   if (!(type & types))
      return (VkExternalMemoryProperties) {
         .compatibleHandleTypes = type,
      };

   return (VkExternalMemoryProperties) {
      .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                                VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
      .exportFromImportedHandleTypes = types,
      .compatibleHandleTypes = types,
   };
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *info,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VK_FROM_HANDLE(dr_physical_device, pdev, physicalDevice);
   const struct vk_properties *limits = &pdev->vk.properties;
   VkImageFormatProperties *props =
      &pImageFormatProperties->imageFormatProperties;
   VkFormatFeatureFlags2 linear, optimal, buffer, features;

   *props = (VkImageFormatProperties) { 0 };

   dr_get_format_features(pdev, info->format, &linear, &optimal, &buffer);

   switch (info->tiling) {
   case VK_IMAGE_TILING_LINEAR:
      features = linear;
      break;
   case VK_IMAGE_TILING_OPTIMAL:
      features = optimal;
      break;
   default:
      /* TODO: VK_EXT_image_drm_format_modifier */
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   if (!features)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* of extended usage, what one of the formats of its views supports,
    * which the features of those formats tell, as Turnip has it; but the
    * compressed images, whose views of blocks the shaders do not store to
    */
   const VkImageUsageFlags usage =
      (info->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) &&
            !vk_format_is_compressed(info->format)
         ? 0
         : info->usage;
   if (((usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
        !(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT)) ||
       ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
        !(features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT)) ||
       ((usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
        !(features & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)) ||
       ((usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
        !(features & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT)) ||
       ((usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
        !(features & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT)) ||
       ((usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
        !(features & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)) ||
       /* the input attachments are read as textures, of attachments */
       ((usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
        !(features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                      VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* the planes of Y'CbCr: one 2D level of one layer, as the specification
    * allows, all in one allocation
    */
   const bool ycbcr = dr_format_ycbcr_supported(info->format);
   if (ycbcr && (info->type != VK_IMAGE_TYPE_2D ||
                 (info->flags & (VK_IMAGE_CREATE_DISJOINT_BIT |
                                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT))))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   VkExtent3D max_extent;
   uint32_t max_layers = limits->maxImageArrayLayers;

   switch (info->type) {
   case VK_IMAGE_TYPE_1D:
      max_extent = (VkExtent3D) { limits->maxImageDimension1D, 1, 1 };
      break;
   case VK_IMAGE_TYPE_2D:
      max_extent = (VkExtent3D) {
         limits->maxImageDimension2D, limits->maxImageDimension2D, 1,
      };
      break;
   case VK_IMAGE_TYPE_3D:
      max_extent = (VkExtent3D) {
         limits->maxImageDimension3D, limits->maxImageDimension3D,
         limits->maxImageDimension3D,
      };
      max_layers = 1;
      break;
   default:
      UNREACHABLE("bad image type");
   }

   uint32_t max_mips = util_logbase2(MAX3(max_extent.width, max_extent.height,
                                          max_extent.depth)) + 1;
   VkSampleCountFlags samples = VK_SAMPLE_COUNT_1_BIT;

   if (info->tiling == VK_IMAGE_TILING_LINEAR || ycbcr) {
      /* one 2D level of one layer, as the specification allows */
      if (info->type != VK_IMAGE_TYPE_2D)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      max_mips = 1;
      max_layers = 1;
   } else if (info->type == VK_IMAGE_TYPE_2D &&
              !(info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
              (features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                           VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))) {
      samples = limits->framebufferColorSampleCounts;

      /* The RB of a3xx hangs with more than a sample in the integers, the
       * SNORM and the floats of 32 bits
       */
      const enum pipe_format pformat = vk_format_to_pipe_format(info->format);
      if (pdev->info->chip == 3 &&
          (features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) &&
          (util_format_is_pure_integer(pformat) ||
           util_format_is_snorm(pformat) ||
           (util_format_is_float(pformat) &&
            util_format_get_max_channel_size(pformat) > 16)))
         samples = VK_SAMPLE_COUNT_1_BIT;
   }

   const VkPhysicalDeviceExternalImageFormatInfo *external =
      vk_find_struct_const(info->pNext,
                           PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   VkExternalMemoryProperties external_props = { 0 };

#if DETECT_OS_ANDROID
   if (external && external->handleType ==
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      VkResult result = vk_android_get_ahb_image_properties(
         physicalDevice, info, pImageFormatProperties);
      if (result != VK_SUCCESS)
         return result;

      /* of one level of one layer as gralloc lays them out, see
       * dr_image_ahb_layout()
       */
      if (ycbcr || vk_format_is_depth_or_stencil(info->format))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      max_mips = 1;
      max_layers = 1;
      samples = VK_SAMPLE_COUNT_1_BIT;
      external_props = (VkExternalMemoryProperties) {
         .externalMemoryFeatures =
            VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT |
            VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
            VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
         .exportFromImportedHandleTypes =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
         .compatibleHandleTypes =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
      };
   } else
#endif
   if (external && external->handleType) {
      external_props = dr_external_memory_properties(external->handleType);
      if (!external_props.externalMemoryFeatures)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;

      /* a dma-buf has the layout of its modifier: a linear one, one level
       * of one layer and one sample
       */
      if (external->handleType ==
          VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
         if (info->type != VK_IMAGE_TYPE_2D ||
             vk_format_is_depth_or_stencil(info->format) || ycbcr)
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
         max_mips = 1;
         max_layers = 1;
         samples = VK_SAMPLE_COUNT_1_BIT;
      }
   }

   *props = (VkImageFormatProperties) {
      .maxExtent = max_extent,
      .maxMipLevels = max_mips,
      .maxArrayLayers = max_layers,
      .sampleCounts = samples,
      /* the GPU sees all of the one heap */
      .maxResourceSize = UINT32_MAX,
   };

   vk_foreach_struct(stype, ext, pImageFormatProperties->pNext) {
      switch (stype) {
      case VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES: {
         VkExternalImageFormatProperties *e = (void *)ext;
         e->externalMemoryProperties = external_props;
         break;
      }
      case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES: {
         VkSamplerYcbcrConversionImageFormatProperties *ycbcr_props =
            (void *)ext;
         /* a texture a plane */
         ycbcr_props->combinedImageSamplerDescriptorCount =
            vk_format_get_plane_count(info->format);
         break;
      }
      default:
         vk_debug_ignored_stype(stype);
         break;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount,
   VkSparseImageFormatProperties2 *pProperties)
{
   /* no sparse images */
   *pPropertyCount = 0;
}
