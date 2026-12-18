/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_descriptor_set.h"

#include "util/mesa-blake3.h"
#include "util/format/u_format.h"
#include "vk_descriptor_update_template.h"
#include "vk_descriptors.h"
#include "vk_format.h"

#include "dr_a3xx.h"
#include "dr_buffer.h"
#include "dr_device.h"
#include "dr_formats.h"
#include "dr_physical_device.h"

static bool
dr_device_is_a3xx(const struct vk_device *vk)
{
   return container_of(vk, struct dr_device, vk)->pdev->info->chip == 3;
}

static uint32_t
dr_descriptor_stride(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return sizeof(struct dr_sampler_desc);
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return sizeof(struct dr_combined_desc);
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return sizeof(struct dr_image_desc);
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return sizeof(struct dr_buffer_desc);
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      /* the bytes of the block: an element each */
      return 1;
   default:
      return 0;
   }
}

/* the most planes of the formats the immutable samplers of a binding
 * convert from Y'CbCr, 1 for none
 */
static uint32_t
dr_binding_ycbcr_planes(const VkDescriptorSetLayoutBinding *b)
{
   uint32_t planes = 1;

   for (uint32_t s = 0; s < b->descriptorCount; s++) {
      VK_FROM_HANDLE(vk_sampler, sampler, b->pImmutableSamplers[s]);
      if (sampler->ycbcr_conversion) {
         const VkFormat format = sampler->ycbcr_conversion->state.format;
         planes = MAX2(planes, vk_format_get_plane_count(format));
      }
   }

   return planes;
}

static void
dr_descriptor_set_layout_destroy(struct vk_device *vk_dev,
                                 struct vk_descriptor_set_layout *vk_layout)
{
   vk_descriptor_set_layout_destroy(vk_dev, vk_layout);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateDescriptorSetLayout(VkDevice _device,
                             const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   uint32_t binding_count = 0, sampler_count = 0, ycbcr_count = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      binding_count = MAX2(binding_count, b->binding + 1);
      if ((b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
           b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
          b->pImmutableSamplers) {
         sampler_count += b->descriptorCount;
         if (b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             dr_binding_ycbcr_planes(b) > 1)
            ycbcr_count += b->descriptorCount;
      }
   }

   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL_SIZE(&ma, struct dr_descriptor_set_layout, layout,
                           sizeof(struct dr_descriptor_set_layout) +
                              binding_count *
                                 sizeof(struct dr_descriptor_set_binding_layout));
   VK_MULTIALLOC_DECL(&ma, struct dr_sampler_desc, samplers, sampler_count);
   VK_MULTIALLOC_DECL(&ma, struct vk_ycbcr_conversion_state, ycbcr,
                      ycbcr_count);

   if (!vk_descriptor_set_layout_multizalloc(&dev->vk, &ma, pCreateInfo))
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   layout->vk.destroy = dr_descriptor_set_layout_destroy;
   layout->binding_count = binding_count;

   struct vk_sorted_bindings *sorted = NULL;
   VkResult result =
      vk_create_sorted_bindings(&dev->vk, pCreateInfo, NULL, &sorted);
   if (result != VK_SUCCESS) {
      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
      return vk_error(dev, result);
   }

   struct mesa_blake3 blake3;
   _mesa_blake3_init(&blake3);
   _mesa_blake3_update(&blake3, &pCreateInfo->flags, sizeof(pCreateInfo->flags));

   uint32_t offset = 0, dynamic = 0;
   for (uint32_t i = 0; i < sorted->count; i++) {
      const VkDescriptorSetLayoutBinding *b = &sorted->bindings[i];
      struct dr_descriptor_set_binding_layout *bl = &layout->binding[b->binding];

      bl->type = b->descriptorType;
      bl->array_size = b->descriptorCount;
      bl->stride = dr_descriptor_stride(b->descriptorType);
      bl->planes = 1;
      if (b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
          b->pImmutableSamplers) {
         bl->planes = dr_binding_ycbcr_planes(b);
         bl->stride = dr_combined_plane_offset(bl->planes);
      }
      /* the blocks are copied out as uniform buffers, of whole vec4s */
      offset = align(offset, b->descriptorType ==
                                VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ? 16 : 8);
      bl->offset = offset;
      offset += bl->stride * bl->array_size;

      if (vk_descriptor_type_is_dynamic(b->descriptorType)) {
         bl->dynamic_index = dynamic;
         dynamic += b->descriptorCount;
      }

      _mesa_blake3_update(&blake3, &b->binding, sizeof(b->binding));
      _mesa_blake3_update(&blake3, &b->descriptorType, sizeof(b->descriptorType));
      _mesa_blake3_update(&blake3, &b->descriptorCount, sizeof(b->descriptorCount));

      if ((b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
           b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
          b->pImmutableSamplers) {
         bl->immutable_samplers = samplers;
         for (uint32_t s = 0; s < b->descriptorCount; s++) {
            VK_FROM_HANDLE(dr_sampler, sampler, b->pImmutableSamplers[s]);
            samplers[s] = sampler->desc;
         }
         _mesa_blake3_update(&blake3, samplers,
                             b->descriptorCount * sizeof(*samplers));
         samplers += b->descriptorCount;

         if (bl->planes > 1) {
            bl->ycbcr = ycbcr;
            for (uint32_t s = 0; s < b->descriptorCount; s++) {
               VK_FROM_HANDLE(vk_sampler, sampler, b->pImmutableSamplers[s]);
               if (sampler->ycbcr_conversion)
                  ycbcr[s] = sampler->ycbcr_conversion->state;
            }
            _mesa_blake3_update(&blake3, ycbcr,
                                b->descriptorCount * sizeof(*ycbcr));
            ycbcr += b->descriptorCount;
         }
      }
   }

   layout->size = offset;
   layout->vk.dynamic_descriptor_count = dynamic;
   _mesa_blake3_final(&blake3, layout->vk.blake3);

   vk_destroy_sorted_bindings(&dev->vk, NULL, sorted);

   *pSetLayout = dr_descriptor_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_GetDescriptorSetLayoutSupport(
   VkDevice _device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   VkDescriptorSetLayoutSupport *pSupport)
{
   /* the sets are in the memory of the CPU: any of them */
   pSupport->supported = true;

   vk_foreach_struct(stype, ext, pSupport->pNext) {
      vk_debug_ignored_stype(stype);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateDescriptorPool(VkDevice _device,
                        const VkDescriptorPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   struct dr_descriptor_pool *pool =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);

   *pDescriptorPool = dr_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static void
dr_descriptor_set_destroy(struct dr_device *dev,
                          struct dr_descriptor_set *set)
{
   list_del(&set->link);
   vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
   vk_object_free(&dev->vk, NULL, set);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_ResetDescriptorPool(VkDevice _device, VkDescriptorPool descriptorPool,
                       VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_descriptor_pool, pool, descriptorPool);

   list_for_each_entry_safe(struct dr_descriptor_set, set, &pool->sets, link)
      dr_descriptor_set_destroy(dev, set);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyDescriptorPool(VkDevice _device, VkDescriptorPool descriptorPool,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_descriptor_pool, pool, descriptorPool);

   if (!pool)
      return;

   dr_ResetDescriptorPool(_device, descriptorPool, 0);
   vk_object_free(&dev->vk, pAllocator, pool);
}

/* The immutable samplers of a set, which no write changes */
void
dr_descriptor_set_init_samplers(struct dr_descriptor_set *set)
{
   const struct dr_descriptor_set_layout *layout = set->layout;

   for (uint32_t b = 0; b < layout->binding_count; b++) {
      const struct dr_descriptor_set_binding_layout *bl = &layout->binding[b];

      if (!bl->immutable_samplers)
         continue;

      for (uint32_t e = 0; e < bl->array_size; e++) {
         void *desc = dr_descriptor_ptr(set, b, e);
         if (bl->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            ((struct dr_combined_desc *)desc)->sampler =
               bl->immutable_samplers[e];
         else
            *(struct dr_sampler_desc *)desc = bl->immutable_samplers[e];
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_AllocateDescriptorSets(VkDevice _device,
                          const VkDescriptorSetAllocateInfo *pAllocateInfo,
                          VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_descriptor_pool, pool, pAllocateInfo->descriptorPool);
   uint32_t i;

   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(dr_descriptor_set_layout, layout,
                     pAllocateInfo->pSetLayouts[i]);

      /* the descriptors after the set, in the same allocation */
      struct dr_descriptor_set *set =
         vk_object_zalloc(&dev->vk, NULL, sizeof(*set) + layout->size,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set)
         break;

      set->layout = layout;
      vk_descriptor_set_layout_ref(&layout->vk);
      set->map = set + 1;
      list_addtail(&set->link, &pool->sets);

      dr_descriptor_set_init_samplers(set);

      pDescriptorSets[i] = dr_descriptor_set_to_handle(set);
   }

   if (i < pAllocateInfo->descriptorSetCount) {
      dr_FreeDescriptorSets(_device, pAllocateInfo->descriptorPool, i,
                            pDescriptorSets);
      for (uint32_t j = 0; j < pAllocateInfo->descriptorSetCount; j++)
         pDescriptorSets[j] = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_FreeDescriptorSets(VkDevice _device, VkDescriptorPool descriptorPool,
                      uint32_t count, const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(dr_descriptor_set, set, pDescriptorSets[i]);
      if (set)
         dr_descriptor_set_destroy(dev, set);
   }

   return VK_SUCCESS;
}

static uint32_t
dr_minify_depth(const struct dr_image *image, uint32_t level)
{
   return u_minify(image->layout[0].depth0, level);
}

void
dr_image_view_storage_desc(struct dr_image_desc *desc,
                           const struct dr_image_view *view,
                           const struct dr_image *image)
{
   if (dr_device_is_a3xx(view->vk.base.device)) {
      memset(desc, 0, sizeof(*desc));
      dr_a3xx_image_storage_desc(desc->view, view, image);
      return;
   }

   const struct fdl_layout *layout = &image->layout[0];
   const uint32_t level = view->vk.base_mip_level;
   const enum pipe_format format = view->format;
   uint32_t width = u_minify(layout->width0, level);
   uint32_t height = u_minify(layout->height0, level);
   uint32_t pitch = fdl_pitch(layout, level);
   uint32_t array_pitch = layout->layer_size;
   uint32_t depth = view->vk.layer_count;
   enum a5xx_tex_type type;

   switch (view->vk.view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      type = A5XX_TEX_1D;
      break;
   case VK_IMAGE_VIEW_TYPE_3D:
      type = A5XX_TEX_3D;
      array_pitch = layout->slices[level].size0;
      depth = dr_minify_depth(image, level);
      break;
   default:
      /* the cubes as arrays of 2D */
      type = A5XX_TEX_2D;
      break;
   }

   const uint64_t base = dr_image_iova(image, level, view->vk.base_array_layer);

   memset(desc, 0, sizeof(*desc));

   /* for the loads, a texture of the image as it is */
   desc->tex[0] = A5XX_TEX_CONST_0_TILE_MODE(fdl_tile_mode(layout, level)) |
                  A5XX_TEX_CONST_0_FMT(fd5_pipe2tex(format)) |
                  fd5_tex_swiz(format, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y,
                               PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W) |
                  COND(util_format_is_srgb(format), A5XX_TEX_CONST_0_SRGB);
   desc->tex[1] = A5XX_TEX_CONST_1_WIDTH(width) | A5XX_TEX_CONST_1_HEIGHT(height);
   desc->tex[2] = A5XX_TEX_CONST_2_TYPE(type) |
                  A5XX_TEX_CONST_2_PITCHALIGN(layout->pitchalign - 6) |
                  A5XX_TEX_CONST_2_PITCH(pitch);
   desc->tex[3] = A5XX_TEX_CONST_3_ARRAY_PITCH(array_pitch);
   desc->tex[4] = (uint32_t)base;
   desc->tex[5] = (uint32_t)(base >> 32) | A5XX_TEX_CONST_5_DEPTH(depth);

   /* the blob has the 1D arrays as 2D images of the layers as rows */
   if (type == A5XX_TEX_1D && depth > 1) {
      height = depth;
      pitch = array_pitch;
   }

   desc->ssbo0[1] = A5XX_SSBO_0_1_PITCH(pitch);
   desc->ssbo0[2] = A5XX_SSBO_0_2_ARRAY_PITCH(array_pitch);
   desc->ssbo0[3] = A5XX_SSBO_0_3_CPP(util_format_get_blocksize(format));
   desc->ssbo1[0] = A5XX_SSBO_1_0_FMT(fd5_pipe2tex(format)) |
                    A5XX_SSBO_1_0_SWAP(fd5_pipe2swap(format)) |
                    A5XX_SSBO_1_0_WIDTH(width);
   desc->ssbo1[1] = A5XX_SSBO_1_1_HEIGHT(height) | A5XX_SSBO_1_1_DEPTH(depth);
   desc->base = base;
}

void
dr_buffer_view_storage_desc(struct dr_image_desc *desc,
                            enum pipe_format format, uint64_t va,
                            uint32_t elements)
{
   memset(desc, 0, sizeof(*desc));

   /* the elements: 15 bits in the width of a texture, the rest in the
    * height; 16 bits in that of the SSBO state
    */
   desc->tex[0] = A5XX_TEX_CONST_0_FMT(fd5_pipe2tex(format)) |
                  fd5_tex_swiz(format, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y,
                               PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W) |
                  COND(util_format_is_srgb(format), A5XX_TEX_CONST_0_SRGB);
   desc->tex[1] = A5XX_TEX_CONST_1_WIDTH(elements & 0x7fff) |
                  A5XX_TEX_CONST_1_HEIGHT(elements >> 15);
   desc->tex[2] = A5XX_TEX_CONST_2_BUFFER | A5XX_TEX_CONST_2_TYPE(A5XX_TEX_BUFFER);
   desc->tex[4] = (uint32_t)va;
   desc->tex[5] = (uint32_t)(va >> 32);

   desc->ssbo0[3] = A5XX_SSBO_0_3_CPP(util_format_get_blocksize(format));
   desc->ssbo1[0] = A5XX_SSBO_1_0_FMT(fd5_pipe2tex(format)) |
                    A5XX_SSBO_1_0_SWAP(fd5_pipe2swap(format)) |
                    A5XX_SSBO_1_0_WIDTH(elements & 0xffff);
   desc->ssbo1[1] = A5XX_SSBO_1_1_HEIGHT(elements >> 16);
   desc->base = va;
}

static void
dr_write_image(struct dr_image_desc *desc, VkDescriptorType type,
               const VkDescriptorImageInfo *info)
{
   VK_FROM_HANDLE(dr_image_view, view, info->imageView);

   if (!view) {
      memset(desc, 0, sizeof(*desc));
      return;
   }

   if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
      struct dr_image *image =
         container_of(view->vk.image, struct dr_image, vk);
      dr_image_view_storage_desc(desc, view, image);
   } else {
      memset(desc, 0, sizeof(*desc));
      memcpy(desc->view, view->descriptor[0], sizeof(desc->view));
      desc->format = vk_format_to_pipe_format(view->vk.view_format);
      if (view->array.needed || view->decoded)
         desc->base = (uintptr_t)view;
   }
}

void
dr_write_descriptor(struct dr_descriptor_set *set, uint32_t binding,
                    uint32_t element, VkDescriptorType type,
                    const VkDescriptorImageInfo *image_info,
                    const VkDescriptorBufferInfo *buffer_info,
                    const VkBufferView *buffer_view)
{
   const struct dr_descriptor_set_binding_layout *bl =
      &set->layout->binding[binding];
   void *desc = dr_descriptor_ptr(set, binding, element);

   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      if (!bl->immutable_samplers) {
         VK_FROM_HANDLE(dr_sampler, sampler, image_info->sampler);
         *(struct dr_sampler_desc *)desc = sampler->desc;
      }
      break;

   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
      struct dr_combined_desc *c = desc;
      dr_write_image(&c->image, type, image_info);
      for (uint32_t p = 1; p < bl->planes; p++) {
         VK_FROM_HANDLE(dr_image_view, view, image_info->imageView);
         struct dr_image_desc *plane =
            (void *)((char *)desc + dr_combined_plane_offset(p));

         memset(plane, 0, sizeof(*plane));
         if (view && p < view->plane_count)
            memcpy(plane->view, view->descriptor[p], sizeof(plane->view));
      }
      if (!bl->immutable_samplers) {
         VK_FROM_HANDLE(dr_sampler, sampler, image_info->sampler);
         c->sampler = sampler->desc;
      }
      break;
   }

   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      dr_write_image(desc, type, image_info);
      break;

   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
      VK_FROM_HANDLE(dr_buffer_view, view, *buffer_view);
      struct dr_image_desc *d = desc;

      if (!view) {
         memset(d, 0, sizeof(*d));
      } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER &&
                 dr_device_is_a3xx(view->vk.base.device)) {
         memset(d, 0, sizeof(*d));
         dr_a3xx_buffer_storage_desc(d->view, view);
      } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
         dr_buffer_view_storage_desc(d,
                                     vk_format_to_pipe_format(view->vk.format),
                                     container_of(view->vk.buffer, struct dr_buffer, vk)->iova +
                                        view->vk.offset,
                                     view->vk.elements);
      } else {
         memset(d, 0, sizeof(*d));
         memcpy(d->view, view->descriptor, sizeof(d->view));
      }
      break;
   }

   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      VK_FROM_HANDLE(dr_buffer, buffer, buffer_info->buffer);
      struct dr_buffer_desc *d = desc;

      if (!buffer) {
         memset(d, 0, sizeof(*d));
         break;
      }
      d->va = buffer->iova + buffer_info->offset;
      d->size = vk_buffer_range(&buffer->vk, buffer_info->offset,
                                buffer_info->range);
      break;
   }

   default:
      break;
   }
}

void
dr_descriptor_set_write(struct dr_descriptor_set *set,
                        const VkWriteDescriptorSet *write)
{
   if (write->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      const VkWriteDescriptorSetInlineUniformBlock *block =
         vk_find_struct_const(write->pNext,
                              WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
      memcpy(dr_descriptor_ptr(set, write->dstBinding, write->dstArrayElement),
             block->pData, block->dataSize);
      return;
   }

   for (uint32_t i = 0; i < write->descriptorCount; i++) {
      dr_write_descriptor(set, write->dstBinding, write->dstArrayElement + i,
                          write->descriptorType,
                          write->pImageInfo ? &write->pImageInfo[i] : NULL,
                          write->pBufferInfo ? &write->pBufferInfo[i] : NULL,
                          write->pTexelBufferView
                             ? &write->pTexelBufferView[i]
                             : NULL);
   }
}

void
dr_descriptor_set_write_template(struct dr_descriptor_set *set,
                                 const struct vk_descriptor_update_template *templ,
                                 const void *pData)
{
   for (uint32_t e = 0; e < templ->entry_count; e++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[e];

      if (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         memcpy(dr_descriptor_ptr(set, entry->binding, entry->array_element),
                (const char *)pData + entry->offset, entry->array_count);
         continue;
      }

      for (uint32_t i = 0; i < entry->array_count; i++) {
         const void *data =
            (const char *)pData + entry->offset + i * entry->stride;

         dr_write_descriptor(set, entry->binding, entry->array_element + i,
                             entry->type, data, data, data);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_UpdateDescriptorSets(VkDevice _device, uint32_t descriptorWriteCount,
                        const VkWriteDescriptorSet *pDescriptorWrites,
                        uint32_t descriptorCopyCount,
                        const VkCopyDescriptorSet *pDescriptorCopies)
{
   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      VK_FROM_HANDLE(dr_descriptor_set, set, pDescriptorWrites[w].dstSet);
      dr_descriptor_set_write(set, &pDescriptorWrites[w]);
   }

   for (uint32_t c = 0; c < descriptorCopyCount; c++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[c];
      VK_FROM_HANDLE(dr_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(dr_descriptor_set, dst, copy->dstSet);
      const uint32_t stride = dst->layout->binding[copy->dstBinding].stride;

      for (uint32_t i = 0; i < copy->descriptorCount; i++) {
         memcpy(dr_descriptor_ptr(dst, copy->dstBinding, copy->dstArrayElement + i),
                dr_descriptor_ptr(src, copy->srcBinding, copy->srcArrayElement + i),
                stride);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_UpdateDescriptorSetWithTemplate(VkDevice _device,
                                   VkDescriptorSet descriptorSet,
                                   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                   const void *pData)
{
   VK_FROM_HANDLE(dr_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);

   dr_descriptor_set_write_template(set, templ, pData);
}
