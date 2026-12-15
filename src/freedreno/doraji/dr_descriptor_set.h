/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_DESCRIPTOR_SET_H
#define DR_DESCRIPTOR_SET_H

#include "dr_common.h"

#include "vk_descriptor_set_layout.h"

#include "dr_image.h"
#include "dr_sampler.h"

/* a5xx has no bindless: the descriptors are in the memory of the CPU, which
 * writes what the shaders use into the state of each draw, see
 * dr_cmd_descriptors.c.  What each kind is there:
 */

/* the state of an image, as a texture and as an image the shaders store to
 * (the SSBO state of a5xx)
 */
struct dr_image_desc {
   union {
      struct {
         uint32_t tex[DR_TEX_CONST_DWORDS];
         uint32_t ssbo0[4];
         uint32_t ssbo1[2];
      };
      /* as the view has it */
      uint32_t view[DR_VIEW_DESC_DWORDS];
   };
   /* the format of a sampled view (enum pipe_format), for the border colour
    * of the samplers without format (dr_emit_textures())
    */
   uint32_t format;
   uint64_t base;
};

struct dr_combined_desc {
   struct dr_image_desc image;
   struct dr_sampler_desc sampler;
   /* then those of the other planes of Y'CbCr, for a sampler that converts
    * from it (dr_descriptor_set_binding_layout::planes)
    */
};

/* where the texture of a plane of a combined image sampler is */
static inline uint32_t
dr_combined_plane_offset(uint32_t plane)
{
   return plane ? sizeof(struct dr_combined_desc) +
                     (plane - 1) * sizeof(struct dr_image_desc)
                : offsetof(struct dr_combined_desc, image);
}

struct dr_buffer_desc {
   uint64_t va;
   uint32_t size;
   uint32_t pad;
};

struct dr_descriptor_set_binding_layout {
   VkDescriptorType type;
   uint32_t array_size;

   /* where the descriptors are in a set, and the bytes of each */
   uint32_t offset;
   uint32_t stride;

   /* of the dynamic buffers: the first of the dynamic offsets of the set */
   uint32_t dynamic_index;

   /* the samplers of VkDescriptorSetLayoutBinding::pImmutableSamplers */
   struct dr_sampler_desc *immutable_samplers;

   /* the conversions from Y'CbCr of those, NULL for none: the planes of
    * each of its images, read as a texture each
    */
   struct vk_ycbcr_conversion_state *ycbcr;
   uint32_t planes;
};

struct dr_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;

   /* the bytes of a set */
   uint32_t size;

   uint32_t binding_count;
   struct dr_descriptor_set_binding_layout binding[0];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_descriptor_set_layout, vk.base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

static inline struct dr_descriptor_set_layout *
dr_descriptor_set_layout(struct vk_descriptor_set_layout *layout)
{
   return container_of(layout, struct dr_descriptor_set_layout, vk);
}

struct dr_descriptor_pool {
   struct vk_object_base base;

   /* the sets allocated from it, which a reset frees */
   struct list_head sets;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

struct dr_descriptor_set {
   struct vk_object_base base;

   struct dr_descriptor_set_layout *layout;
   struct list_head link;

   /* layout->size bytes */
   void *map;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static inline void *
dr_descriptor_ptr(const struct dr_descriptor_set *set, uint32_t binding,
                  uint32_t element)
{
   const struct dr_descriptor_set_binding_layout *bl =
      &set->layout->binding[binding];

   return (char *)set->map + bl->offset + element * bl->stride;
}

/* the state of a storage image of an image view or of a buffer view */
void dr_image_view_storage_desc(struct dr_image_desc *desc,
                                const struct dr_image_view *view,
                                const struct dr_image *image);
void dr_buffer_view_storage_desc(struct dr_image_desc *desc,
                                 enum pipe_format format, uint64_t va,
                                 uint32_t elements);

struct vk_descriptor_update_template;

void dr_write_descriptor(struct dr_descriptor_set *set, uint32_t binding,
                         uint32_t element, VkDescriptorType type,
                         const VkDescriptorImageInfo *image_info,
                         const VkDescriptorBufferInfo *buffer_info,
                         const VkBufferView *buffer_view);
void dr_descriptor_set_init_samplers(struct dr_descriptor_set *set);

void dr_descriptor_set_write(struct dr_descriptor_set *set,
                             const VkWriteDescriptorSet *write);
void dr_descriptor_set_write_template(
   struct dr_descriptor_set *set,
   const struct vk_descriptor_update_template *templ, const void *pData);

#endif /* DR_DESCRIPTOR_SET_H */
