/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_SHADER_H
#define DR_SHADER_H

#include "dr_common.h"

#include "vk_shader.h"

#include "util/simple_mtx.h"

#include "ir3/ir3_shader.h"

struct nir_shader;
struct vk_shader_compile_info;

/* The kinds of the state a5xx has slots of, in each shader */
enum dr_slot_kind {
   DR_SLOT_TEX,
   DR_SLOT_SAMP,
   DR_SLOT_UBO,
   DR_SLOT_SSBO,
   DR_SLOT_IMAGE,
   DR_SLOT_KINDS,
};

#define DR_MAX_SETS     7
/* the sampled images and the input attachments of a stage, which share the
 * textures (cat5 numbers 128 of them, the samplers 16)
 */
#define DR_MAX_TEX      32
#define DR_MAX_SAMP     16
/* the uniform buffers of a stage, and its inline uniform blocks */
#define DR_MAX_INLINE_UBOS 4
#define DR_MAX_INLINE_UBO_SIZE 256
#define DR_MAX_UBOS     (15 + DR_MAX_INLINE_UBOS)
#define DR_MAX_SSBOS    8
#define DR_MAX_IMAGES   8

/* The storage buffers and images of the vertex shader go through the
 * storage state of the fragment shader (SB4_SSBO, which the vertex shader
 * has none of its own of), in the slots after those the fragment shader can
 * have: as the turnip of a5xx has them
 */
#define DR_VS_STORAGE_BASE (DR_MAX_SSBOS + DR_MAX_IMAGES)
#define DR_MAX_DYNAMIC  16

/* Where the descriptor of a slot is: in the map of a set, and for a dynamic
 * buffer the number of its offset among those of the set
 */
struct dr_slot {
   uint8_t set;
   bool dynamic;
   uint16_t dynamic_index;
   uint32_t offset;
   /* of an inline uniform block: its bytes, in the set at offset */
   uint32_t inline_size;
};

/* What the descriptor lowering numbered */
struct dr_slot_map {
   uint8_t count[DR_SLOT_KINDS];
   struct dr_slot tex[DR_MAX_TEX];
   struct dr_slot samp[DR_MAX_SAMP];
   struct dr_slot ubo[DR_MAX_UBOS];
   struct dr_slot ssbo[DR_MAX_SSBOS];
   struct dr_slot image[DR_MAX_IMAGES];
   /* the texture slot each sampler slot is used with, for the border
    * colour of the samplers without format: DR_SAMP_TEX_NONE when not
    * known or of more than one
    */
   uint8_t samp_tex[DR_MAX_SAMP];
   /* the shader asks for the number of the levels of a texture */
   bool query_levels;
};

#define DR_SAMP_TEX_NONE 0xff
#define DR_SAMP_TEX_MANY 0xfe

/* The program state of the draws of a fragment shader with a vertex shader,
 * written once (dr_cmd_draw.c): in the BO of the fragment shader, after the
 * instructions, for the first DR_BAKED_PROGRAMS vertex shaders
 */
#define DR_BAKED_PROGRAMS 4
#define DR_BAKED_PROGRAM_DW 512

struct dr_baked_program {
   /* the serial of the vertex shader */
   uint64_t vs;
   uint32_t size_dw;
   uint32_t max_loc;
};

struct dr_shader {
   struct vk_shader vk;

   /* for each shader of the device, another: what the baked programs know
    * the vertex shaders by, which a shader made after one destroyed does
    * not have
    */
   uint64_t serial;

   simple_mtx_t bake_mutex;
   /* the programs baked, which the draws read without the mutex */
   uint32_t baked_count;
   uint32_t baked_offset; /* in the BO */
   struct dr_baked_program baked[DR_BAKED_PROGRAMS];

   struct ir3_shader_variant *variant;

   /* the instructions, then the constant data of the shader: size bytes at
    * iova, of a BO other shaders are in too
    */
   struct dr_bo *bo;
   uint64_t iova;
   void *map;

   struct dr_slot_map slots;

   /* the push constants the shader reads: dwords from 0, at the vec4 of
    * IR3_CONST_ALLOC_PUSH_CONSTS
    */
   uint32_t push_dwords;

   /* a compute shader with atomics of the shared memory, which a3xx runs
    * otherwise
    */
   bool shared_atomics;

   /* a fragment shader of a3xx for samples: dr_render_state::window is in its
    * constants
    */
   bool ms_window;
   /* one the draws are repeated for each sample for: which one is too */
   bool ms_sample;
   /* one that has the depth clamped: enum dr_a3xx_clamp is too */
   bool clamps_depth;
   /* a shader of a3xx that reads samples: the sizes of its textures are too */
   bool ms_sizes;
   /* a3xx: the shader queries the levels of its textures */
   bool tex_lods;
   /* a3xx: the locations of the attributes the vertex shader loads itself,
    * see dr_a3xx_nir_pull_vertices()
    */
   uint32_t pull_locs;

   /* a vertex shader of a3xx with clip distances or the depth clamped and no
    * fragment shader: the one that does it
    */
   struct dr_shader *clip_fs;

   /* a fragment shader that reads input attachments, see dr_feedback.c */
   bool reads_input_attachments;

   /* the private memory: per_sp_size bytes for each SP core */
   struct {
      struct dr_bo *bo;
      uint32_t per_fiber_size;
      uint32_t per_sp_size;
   } pvtmem;

   /* a3xx: the shared memory of the workgroups that does not fit that of
    * the hardware, see dr_a3xx_nir_lower_big_shared()
    */
   struct dr_bo *shared_bo;
};

static inline const struct dr_slot *
dr_slots(const struct dr_slot_map *map, enum dr_slot_kind kind)
{
   switch (kind) {
   case DR_SLOT_TEX: return map->tex;
   case DR_SLOT_SAMP: return map->samp;
   case DR_SLOT_UBO: return map->ubo;
   case DR_SLOT_SSBO: return map->ssbo;
   default: return map->image;
   }
}

struct dr_device;

extern const struct vk_device_shader_ops dr_device_shader_ops;

VkResult dr_device_init_shaders(struct dr_device *dev);
void dr_device_finish_shaders(struct dr_device *dev);

/* dr_nir_lower_descriptors.c */
struct blob;
struct blob_reader;
void dr_variant_write(struct blob *blob, const struct ir3_shader_variant *v);
struct ir3_shader_variant *dr_variant_read(struct blob_reader *blob,
                                           struct ir3_compiler *compiler);

bool dr_nir_lower_descriptors(struct nir_shader *nir,
                              const struct vk_shader_compile_info *info,
                              struct dr_slot_map *map);

#endif /* DR_SHADER_H */
