/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* a5xx has no bindless: each shader numbers the descriptors it uses, which
 * the command buffer writes into the slots of its state at each draw (see
 * dr_cmd_dispatch.c).  The buffers come out as an index and an offset
 * (nir_address_format_32bit_index_offset), the textures, samplers and images
 * as indices.
 */

#include "dr_shader.h"

#include "nir.h"
#include "nir_builder.h"

#include "dr_descriptor_set.h"

struct lower_state {
   const struct vk_shader_compile_info *info;
   struct dr_slot_map *map;

   /* the first slot of each binding numbered, by kind */
   struct {
      uint8_t set;
      uint16_t binding;
      uint8_t kind;
      uint8_t plane;
      uint8_t first;
   } bindings[64];
   unsigned binding_count;

   bool failed;
};

static const struct dr_descriptor_set_binding_layout *
binding_layout(const struct lower_state *s, unsigned set, unsigned binding)
{
   assert(set < s->info->set_layout_count && s->info->set_layouts[set]);
   const struct dr_descriptor_set_layout *layout =
      dr_descriptor_set_layout(s->info->set_layouts[set]);
   assert(binding < layout->binding_count);
   return &layout->binding[binding];
}

static unsigned
max_slots(enum dr_slot_kind kind)
{
   switch (kind) {
   case DR_SLOT_TEX: return DR_MAX_TEX;
   case DR_SLOT_SAMP: return DR_MAX_SAMP;
   case DR_SLOT_UBO: return DR_MAX_UBOS;
   case DR_SLOT_SSBO: return DR_MAX_SSBOS;
   default: return DR_MAX_IMAGES;
   }
}

/* The first slot of the elements of a binding, which get consecutive ones;
 * of a plane of Y'CbCr of their textures
 */
static unsigned
binding_plane_slot(struct lower_state *s, unsigned set, unsigned binding,
                   enum dr_slot_kind kind, unsigned plane)
{
   for (unsigned i = 0; i < s->binding_count; i++) {
      if (s->bindings[i].set == set && s->bindings[i].binding == binding &&
          s->bindings[i].kind == kind && s->bindings[i].plane == plane)
         return s->bindings[i].first;
   }

   const struct dr_descriptor_set_binding_layout *bl =
      binding_layout(s, set, binding);
   struct dr_slot *slots = (struct dr_slot *)dr_slots(s->map, kind);
   unsigned first = s->map->count[kind];

   /* an inline uniform block is one slot, of array_size bytes */
   const unsigned count =
      bl->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ? 1 : bl->array_size;
   if (first + count > max_slots(kind) ||
       s->binding_count == ARRAY_SIZE(s->bindings)) {
      s->failed = true;
      return 0;
   }

   /* the sampler of a combined image sampler is after its image, the
    * other planes after them
    */
   uint32_t offset = bl->offset;
   if (kind == DR_SLOT_SAMP &&
       bl->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      offset += offsetof(struct dr_combined_desc, sampler);
   else if (plane)
      offset += dr_combined_plane_offset(plane);

   const bool dynamic = vk_descriptor_type_is_dynamic(bl->type);

   /* an inline uniform block: one buffer, of the bytes of the binding */
   if (bl->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      slots[first] = (struct dr_slot) {
         .set = set,
         .offset = offset,
         .inline_size = bl->array_size,
      };
      s->map->count[kind]++;
      goto added;
   }

   for (unsigned i = 0; i < bl->array_size; i++) {
      slots[first + i] = (struct dr_slot) {
         .set = set,
         .dynamic = dynamic,
         .dynamic_index = dynamic ? bl->dynamic_index + i : 0,
         .offset = offset + i * bl->stride,
      };
   }
   s->map->count[kind] += bl->array_size;

added:
   s->bindings[s->binding_count].set = set;
   s->bindings[s->binding_count].binding = binding;
   s->bindings[s->binding_count].kind = kind;
   s->bindings[s->binding_count].plane = plane;
   s->bindings[s->binding_count].first = first;
   s->binding_count++;

   return first;
}

static unsigned
binding_slot(struct lower_state *s, unsigned set, unsigned binding,
             enum dr_slot_kind kind)
{
   return binding_plane_slot(s, set, binding, kind, 0);
}

/* The slot of a texture (of a plane), a sampler or an image variable
 * dereference
 */
static nir_def *
deref_plane_slot(nir_builder *b, struct lower_state *s, nir_deref_instr *deref,
                 enum dr_slot_kind kind, unsigned plane)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);
   unsigned first = binding_plane_slot(s, var->data.descriptor_set,
                                       var->data.binding, kind, plane);

   if (deref->deref_type == nir_deref_type_var)
      return nir_imm_int(b, first);

   assert(deref->deref_type == nir_deref_type_array);
   if (nir_src_is_const(deref->arr.index))
      return nir_imm_int(b, first + nir_src_as_uint(deref->arr.index));
   return nir_iadd_imm(b, deref->arr.index.ssa, first);
}

static nir_def *
deref_slot(nir_builder *b, struct lower_state *s, nir_deref_instr *deref,
           enum dr_slot_kind kind)
{
   return deref_plane_slot(b, s, deref, kind, 0);
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, struct lower_state *s)
{
   int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);

   if (tex_idx < 0 && samp_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   /* the input attachment index nir_lower_input_attachments() gives, in
    * texture_index and texture_offset (the element of an array): the
    * descriptor is the deref, an element of the array already
    */
   if (tex->input_attachment_index && tex_idx >= 0) {
      const int off_idx =
         nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
      if (off_idx >= 0)
         nir_tex_instr_remove_src(tex, off_idx);
      tex->input_attachment_index = false;
      tex->texture_index = 0;
      tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   }

   /* the plane of Y'CbCr nir_vk_lower_ycbcr_tex() reads */
   unsigned plane = 0;
   int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   if (plane_idx >= 0) {
      plane = nir_src_as_uint(tex->src[plane_idx].src);
      nir_tex_instr_remove_src(tex, plane_idx);
      tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   }

   if (tex->op == nir_texop_query_levels)
      s->map->query_levels = true;

   if (tex_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_idx].src);
      nir_def *slot = deref_plane_slot(b, s, deref, DR_SLOT_TEX, plane);

      if (nir_scalar_is_const(nir_get_scalar(slot, 0))) {
         tex->texture_index = nir_scalar_as_uint(nir_get_scalar(slot, 0));
         nir_tex_instr_remove_src(tex, tex_idx);
      } else {
         nir_src_rewrite(&tex->src[tex_idx].src, slot);
         tex->src[tex_idx].src_type = nir_tex_src_texture_offset;
         tex->texture_index = 0;
      }
   }

   const int tex_off_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (samp_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[samp_idx].src);
      nir_def *slot = deref_slot(b, s, deref, DR_SLOT_SAMP);

      if (nir_scalar_is_const(nir_get_scalar(slot, 0))) {
         tex->sampler_index = nir_scalar_as_uint(nir_get_scalar(slot, 0));
         nir_tex_instr_remove_src(tex, samp_idx);

         uint8_t *t = &s->map->samp_tex[tex->sampler_index];
         const uint8_t used = tex_off_idx < 0 ? tex->texture_index
                                              : DR_SAMP_TEX_MANY;
         if (*t == DR_SAMP_TEX_NONE)
            *t = used;
         else if (*t != used)
            *t = DR_SAMP_TEX_MANY;
      } else {
         nir_src_rewrite(&tex->src[samp_idx].src, slot);
         tex->src[samp_idx].src_type = nir_tex_src_sampler_offset;
         tex->sampler_index = 0;
      }
   }

   return true;
}

/* nir_address_format_32bit_index_offset: (slot, offset) */
static bool
lower_resource_index(nir_builder *b, nir_intrinsic_instr *intr,
                     struct lower_state *s)
{
   const unsigned set = nir_intrinsic_desc_set(intr);
   const unsigned binding = nir_intrinsic_binding(intr);
   const struct dr_descriptor_set_binding_layout *bl =
      binding_layout(s, set, binding);
   const bool ubo = bl->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                    bl->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                    bl->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned first =
      binding_slot(s, set, binding, ubo ? DR_SLOT_UBO : DR_SLOT_SSBO);
   if (!ubo && b->shader->info.stage == MESA_SHADER_VERTEX)
      first += DR_VS_STORAGE_BASE;
   nir_def *index = nir_iadd_imm(b, intr->src[0].ssa, first);

   nir_def_replace(&intr->def, nir_vec2(b, index, nir_imm_int(b, 0)));
   return true;
}

/* The formats LDIB loads as the format: of the others, on Adreno 505, it
 * gives the bits of the texel as if of 8 bits a component, in halves of the
 * registers (the two components of RG32UI, the four of RGBA8 SNORM).  Those
 * are read by ISAM, through the texture of the image, which sees the stores
 * of the shader before it only once they are out of the caches.
 */
static bool
dr_ldib_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_NONE:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
      return true;
   default:
      return false;
   }
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                struct lower_state *s)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_resource_index(b, intr, s);

   case nir_intrinsic_vulkan_resource_reindex: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *index = nir_iadd(b, nir_channel(b, intr->src[0].ssa, 0),
                                intr->src[1].ssa);
      nir_def_replace(&intr->def,
                      nir_vec2(b, index, nir_channel(b, intr->src[0].ssa, 1)));
      return true;
   }

   case nir_intrinsic_load_vulkan_descriptor:
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;

   case nir_intrinsic_image_deref_load:
      /* the formats LDIB does not convert, read through the texture */
      if (!dr_ldib_format(nir_intrinsic_format(intr)))
         nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) |
                                           ACCESS_CAN_REORDER);
      FALLTHROUGH;
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_load_raw_intel:
   case nir_intrinsic_image_deref_store_raw_intel: {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *slot = deref_slot(b, s, deref, DR_SLOT_IMAGE);
      nir_rewrite_image_intrinsic(intr, slot, false);
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct lower_state *s = data;

   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), s);
   case nir_instr_type_intrinsic:
      return lower_intrinsic(b, nir_instr_as_intrinsic(instr), s);
   default:
      return false;
   }
}

bool
dr_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_shader_compile_info *info,
                         struct dr_slot_map *map)
{
   struct lower_state s = {
      .info = info,
      .map = map,
   };

   memset(map, 0, sizeof(*map));
   memset(map->samp_tex, DR_SAMP_TEX_NONE, sizeof(map->samp_tex));
   map->query_levels = false;

   bool progress = nir_shader_instructions_pass(nir, lower_instr,
                                                nir_metadata_control_flow, &s);

   /* what ir3 numbers the state of after the shader's own */
   nir->info.num_textures = map->count[DR_SLOT_TEX];
   nir->info.num_ubos = map->count[DR_SLOT_UBO];
   nir->info.num_ssbos = map->count[DR_SLOT_SSBO];
   nir->info.num_images = map->count[DR_SLOT_IMAGE];

   /* the images of ir3 after its storage buffers, in the slots of the
    * vertex shader too
    */
   if (nir->info.stage == MESA_SHADER_VERTEX &&
       (nir->info.num_ssbos || nir->info.num_images))
      nir->info.num_ssbos += DR_VS_STORAGE_BASE;

   if (s.failed)
      mesa_loge("doraji: more descriptors in a shader than there are slots");

   return progress;
}
