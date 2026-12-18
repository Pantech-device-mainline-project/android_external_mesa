/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The constants of the shaders of a3xx, where the addresses of the buffers
 * are too, and their textures
 */

#include "dr_a3xx.h"

#include "util/format/u_format.h"
#include "util/half_float.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_descriptor_set.h"
#include "dr_device.h"

#define DR_A3XX_BCOLOR_DWORDS 16

static enum adreno_state_block
dr_a3xx_sb(mesa_shader_stage stage)
{
   /* the compute shaders run as fragment shaders */
   return stage == MESA_SHADER_VERTEX ? SB_VERT_SHADER : SB_FRAG_SHADER;
}

/* dwords to the constants of a shader, from vec4 on: the units are of two */
void
dr_a3xx_emit_consts(struct dr_cs *cs, mesa_shader_stage stage, uint32_t vec4,
                    uint32_t dwords, const uint32_t *values)
{
   assert(dwords && dwords % 4 == 0);

   dr_cs_pkt3(cs, CP_LOAD_STATE, 2 + dwords);
   dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(vec4 * 2) |
                  CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                  CP_LOAD_STATE_0_STATE_BLOCK(dr_a3xx_sb(stage)) |
                  CP_LOAD_STATE_0_NUM_UNIT(dwords / 2));
   dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_CONSTANTS));
   for (uint32_t i = 0; i < dwords; i++)
      dr_cs_emit(cs, values ? values[i] : 0);
}

/* The values of an allocation, those the shader has constants for */
static void
dr_a3xx_emit_alloc(struct dr_cs *cs, const struct ir3_shader_variant *v,
                   uint32_t offset_vec4, uint32_t size_vec4,
                   const uint32_t *values)
{
   if (!size_vec4 || offset_vec4 >= v->constlen)
      return;

   dr_a3xx_emit_consts(cs, v->type, offset_vec4,
                       MIN2(size_vec4, v->constlen - offset_vec4) * 4, values);
}

/* The ranges of the uniform buffers ir3 moved to the constants, zero past
 * the buffer.  None in the compute shaders: CP_RUN_OPENCL hangs after a load
 * from memory.
 */
static void
dr_a3xx_emit_ubo_ranges(struct dr_cmd_buffer *cmd,
                        const struct dr_shader *shader,
                        const struct dr_descriptor_state *ds)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   const struct ir3_ubo_analysis_state *state = &const_state->ubo_state;
   struct dr_cs *cs = &cmd->cs;

   for (uint32_t i = 0; i < state->num_enabled; i++) {
      const struct ir3_ubo_range *range = &state->range[i];
      const uint32_t block = range->ubo.block;
      uint32_t va = 0, in_buffer = 0;

      if (16 * v->constlen <= range->offset)
         continue;
      const uint32_t size =
         MIN2(range->end - range->start, 16 * v->constlen - range->offset);
      if (!size)
         continue;

      if (block == const_state->consts_ubo.idx) {
         va = shader->iova + v->info.constant_data_offset;
         in_buffer = size;
      } else if (block < shader->slots.count[DR_SLOT_UBO]) {
         uint32_t buffer_size;
         va = dr_slot_buffer(cmd, ds, &shader->slots.ubo[block],
                             &buffer_size);
         if (va && buffer_size > range->start)
            in_buffer = MIN2(align(buffer_size - range->start, 16), size);
      }

      /* First: values in the commands, after those from memory, lose what is
       * from there in the same 8 vec4 (const_upload_unit)
       */
      if (in_buffer < size) {
         dr_a3xx_emit_consts(cs, v->type, (range->offset + in_buffer) / 16,
                             (size - in_buffer) / 4, NULL);
      }
      if (in_buffer) {
         /* hangs now and then otherwise, after a draw and HLSQ_FLUSH */
         dr_a3xx_wfi(cs);
         dr_cs_pkt3(cs, CP_LOAD_STATE, 2);
         dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(range->offset / 8) |
                        CP_LOAD_STATE_0_STATE_SRC(SS_INDIRECT) |
                        CP_LOAD_STATE_0_STATE_BLOCK(dr_a3xx_sb(v->type)) |
                        CP_LOAD_STATE_0_NUM_UNIT(in_buffer / 8));
         dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_CONSTANTS) |
                        CP_LOAD_STATE_1_EXT_SRC_ADDR(va + range->start));
      }
   }
}

/* The addresses of the uniform buffers, which ldg reads what is not in the
 * constants of
 */
static void
dr_a3xx_emit_ubo_ptrs(struct dr_cmd_buffer *cmd,
                      const struct dr_shader *shader,
                      const struct dr_descriptor_state *ds)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   const struct ir3_const_allocation *alloc =
      &const_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS];

   if (!alloc->size_vec4)
      return;

   uint32_t ptrs[align(DR_MAX_UBOS + 8, 4)];
   memset(ptrs, 0, sizeof(ptrs));
   assert(alloc->size_vec4 * 4 <= ARRAY_SIZE(ptrs));

   for (uint32_t i = 0; i < const_state->num_ubos; i++) {
      uint32_t size;

      if (i == const_state->consts_ubo.idx)
         ptrs[i] = shader->iova + v->info.constant_data_offset;
      else if (i < shader->slots.count[DR_SLOT_UBO])
         ptrs[i] = dr_slot_buffer(cmd, ds, &shader->slots.ubo[i], &size);
   }

   dr_a3xx_emit_alloc(&cmd->cs, v, alloc->offset_vec4, alloc->size_vec4, ptrs);
}

/* The addresses and the sizes of the storage buffers, the storage images, the
 * window of the samples and the sizes of the textures that have them, then the
 * sizes of the uniform buffers
 */
static void
dr_a3xx_emit_buffers(struct dr_cmd_buffer *cmd, const struct dr_shader *shader,
                     const struct dr_descriptor_state *ds)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(v)->allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET];
   const uint32_t ssbos = shader->slots.count[DR_SLOT_SSBO];
   const uint32_t images = shader->slots.count[DR_SLOT_IMAGE];
   uint32_t table[align(DR_MAX_SSBOS * DR_A3XX_SSBO_DW +
                        DR_MAX_IMAGES * DR_A3XX_IMAGE_DW + 6 + DR_A3XX_CLAMP_DW +
                        DR_A3XX_TEX_TABLE * 2 + DR_A3XX_MAX_TEX * 2 +
                        DR_MAX_UBOS, 4)];

   if (!alloc->size_vec4)
      return;
   assert(alloc->size_vec4 * 4 <= ARRAY_SIZE(table));

   memset(table, 0, sizeof(table));
   for (uint32_t i = 0; i < ssbos; i++) {
      uint32_t size;
      table[i * DR_A3XX_SSBO_DW] =
         dr_slot_buffer(cmd, ds, &shader->slots.ssbo[i], &size);
      table[i * DR_A3XX_SSBO_DW + 1] = size;
   }
   uint32_t *next = &table[ssbos * DR_A3XX_SSBO_DW];
   for (uint32_t i = 0; i < images; i++, next += DR_A3XX_IMAGE_DW) {
      const struct dr_image_desc *desc =
         dr_slot_desc(ds, &shader->slots.image[i]);
      if (desc)
         memcpy(next, desc->view, DR_A3XX_IMAGE_DW * 4);
   }
   if (shader->ms_window) {
      *next++ = fui(cmd->state.render.window[0]);
      *next++ = fui(cmd->state.render.window[1]);
      *next++ = cmd->vk.dynamic_graphics_state.ms.sample_mask;
   }
   if (shader->ms_sample) {
      float offset[2];
      dr_a3xx_sample_offset(cmd->state.render.sample, offset);
      *next++ = cmd->state.render.sample;
      *next++ = fui(offset[0]);
      *next++ = fui(offset[1]);
   }
   if (shader->clamps_depth) {
      const struct vk_dynamic_graphics_state *dyn =
         &cmd->vk.dynamic_graphics_state;
      const VkViewport *vp = &dyn->vp.viewports[0];
      const bool bias = dyn->rs.depth_bias.enable;
      const bool d16 = cmd->state.render.depth_format == VK_FORMAT_D16_UNORM;

      next[DR_A3XX_CLAMP_SCALE] = fui(vp->maxDepth - vp->minDepth);
      next[DR_A3XX_CLAMP_OFFSET] = fui(vp->minDepth);
      next[DR_A3XX_CLAMP_MIN] = fui(MIN2(vp->minDepth, vp->maxDepth));
      next[DR_A3XX_CLAMP_MAX] = fui(MAX2(vp->minDepth, vp->maxDepth));
      next[DR_A3XX_CLAMP_BIAS] =
         fui(bias ? dyn->rs.depth_bias.constant_factor /
                       (d16 ? 65536.0f : 16777216.0f) : 0.0f);
      next[DR_A3XX_CLAMP_SLOPE] =
         fui(bias ? dyn->rs.depth_bias.slope_factor : 0.0f);
      next += DR_A3XX_CLAMP_DW;
   }
   if (shader->ms_sizes) {
      const uint32_t count = shader->slots.count[DR_SLOT_TEX];
      for (uint32_t i = 0; i < MIN2(count, DR_A3XX_TEX_TABLE); i++) {
         const struct dr_image_desc *desc =
            dr_slot_desc(ds, &shader->slots.tex[i]);
         if (desc)
            next[i] = desc->view[DR_A3XX_VIEW_MS_SIZE];
      }
      next += count;
   }
   if (shader->tex_lods) {
      const uint32_t count = shader->slots.count[DR_SLOT_TEX];
      const uint32_t samplers = shader->slots.count[DR_SLOT_SAMP];
      for (uint32_t i = 0; i < MIN2(count, DR_A3XX_TEX_TABLE); i++) {
         const struct dr_image_desc *desc =
            dr_slot_desc(ds, &shader->slots.tex[i]);
         if (desc)
            next[i] = (desc->view[0] & A3XX_TEX_CONST_0_MIPLVLS__MASK) >>
                      A3XX_TEX_CONST_0_MIPLVLS__SHIFT;
      }
      next += count;
      for (uint32_t i = 0; i < MIN2(samplers, DR_A3XX_MAX_TEX); i++) {
         const struct dr_sampler_desc *desc =
            dr_slot_desc(ds, &shader->slots.samp[i]);
         if (desc)
            memcpy(&next[i * 2], desc->samp, 8);
      }
      next += samplers * 2;
   }
   /* those of a shader that checks them: without, no place for them */
   for (uint32_t i = 0; i < shader->slots.count[DR_SLOT_UBO]; i++) {
      uint32_t size;
      if (dr_slot_buffer(cmd, ds, &shader->slots.ubo[i], &size))
         next[i] = size;
   }

   dr_a3xx_emit_alloc(&cmd->cs, v, alloc->offset_vec4, alloc->size_vec4, table);
}

void
dr_a3xx_emit_shader_consts(struct dr_cmd_buffer *cmd,
                           const struct dr_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   const struct dr_descriptor_state *ds =
      dr_cmd_descriptors(cmd, shader->vk.stage);

   dr_a3xx_emit_ubo_ranges(cmd, shader, ds);
   dr_a3xx_emit_ubo_ptrs(cmd, shader, ds);
   dr_a3xx_emit_buffers(cmd, shader, ds);

   if (v->imm_state.count) {
      dr_a3xx_emit_alloc(&cmd->cs, v,
                         const_state->allocs.max_const_offset_vec4,
                         DIV_ROUND_UP(v->imm_state.count, 4),
                         v->imm_state.values);
   }

   if (shader->push_dwords) {
      STATIC_ASSERT(sizeof(cmd->state.push_constants) % 16 == 0);
      dr_a3xx_emit_alloc(
         &cmd->cs, v,
         const_state->allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4,
         MIN2(DIV_ROUND_UP(shader->push_dwords, 4),
              sizeof(cmd->state.push_constants) / 16),
         (const uint32_t *)cmd->state.push_constants);
   }
}

/* The border colour of a sampler: as halves, then as dwords, the integers
 * after the floats, in the channels the texture has
 */
static void
dr_a3xx_border_color(uint32_t *entry, const struct dr_sampler_desc *samp,
                     enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   uint16_t *half = (uint16_t *)entry;

   for (uint32_t c = 0; c < 4; c++) {
      uint32_t native = c;

      /* the stencil is read as the last of four, see
       * dr_a3xx_view_descriptor()
       */
      if (format == PIPE_FORMAT_S8_UINT)
         native = c == 0 ? PIPE_SWIZZLE_W : PIPE_SWIZZLE_NONE;
      else if (format != PIPE_FORMAT_NONE &&
               !util_format_is_depth_or_stencil(format))
         native = desc->swizzle[c];
      if (native > PIPE_SWIZZLE_W)
         continue;

      if (samp->bcolor_int) {
         entry[12 + native] = samp->bcolor_value.uint32[c];
         half[8 + native] = samp->bcolor_value.uint32[c];
      } else {
         entry[8 + native] = fui(samp->bcolor_value.float32[c]);
         half[native] = _mesa_float_to_half(samp->bcolor_value.float32[c]);
         /* what an sRGB texture gives is the half below this one */
         if (c < 3 && util_format_is_srgb(format) && half[native] &&
             half[native] < _mesa_float_to_half(INFINITY))
            half[native]++;
      }
   }
}

/* The copy of a view, see struct dr_image_view: 0 after a failure */
static uint64_t
dr_a3xx_array_iova(struct dr_cmd_buffer *cmd, struct dr_image_view *view)
{
   struct dr_device *dev = cmd->cs.dev;

   simple_mtx_lock(&dev->array_mutex);
   if (!view->array.bo) {
      VkResult result = dr_bo_create(dev, dr_a3xx_array_size(view),
                                     "array of a cube", &view->array.bo);
      if (result == VK_SUCCESS)
         view->array.iova = view->array.bo->iova;
      else
         vk_command_buffer_set_error(&cmd->vk, result);
   }
   simple_mtx_unlock(&dev->array_mutex);

   return view->array.iova;
}

/* The view of a descriptor that has a copy */
static struct dr_image_view *
dr_a3xx_array_view(const struct dr_image_desc *desc)
{
   return desc ? (struct dr_image_view *)(uintptr_t)desc->base : NULL;
}

/* The RGBA8 copy of an ETC2 view, see struct dr_a3xx_decoded: 0 after a
 * failure
 */
static uint64_t
dr_a3xx_decoded_iova(struct dr_cmd_buffer *cmd, struct dr_image_view *view)
{
   struct dr_device *dev = cmd->cs.dev;
   struct dr_a3xx_decoded *decoded = view->decoded;

   simple_mtx_lock(&dev->array_mutex);
   if (!decoded->bo) {
      VkResult result = dr_bo_create(dev, decoded->layout.size,
                                     "decoded ETC2", &decoded->bo);
      if (result == VK_SUCCESS)
         decoded->iova = decoded->bo->iova;
      else
         vk_command_buffer_set_error(&cmd->vk, result);
   }
   simple_mtx_unlock(&dev->array_mutex);

   return decoded->iova;
}

/* The textures of the samplers with a border the alpha of which is not 1, of
 * views that have a copy for it, see struct dr_a3xx_decoded.  None when it is
 * not known which sampler is for which texture.
 */
static uint32_t
dr_a3xx_decoded_textures(const struct dr_slot_map *map,
                         const struct dr_descriptor_state *ds,
                         uint32_t num_tex, uint32_t num_samp)
{
   uint32_t mask = 0;

   if (map->query_levels)
      return 0;

   for (uint32_t i = 0; i < num_samp; i++) {
      if (map->samp_tex[i] >= num_tex)
         return 0;

      const struct dr_sampler_desc *samp = dr_slot_desc(ds, &map->samp[i]);
      if (!samp || !samp->bcolor_formatless ||
          (samp->bcolor_int ? samp->bcolor_value.uint32[3] == 1
                            : samp->bcolor_value.float32[3] == 1.0f))
         continue;

      const struct dr_image_view *view = dr_a3xx_array_view(
         dr_slot_desc(ds, &map->tex[map->samp_tex[i]]));
      if (view && view->decoded)
         mask |= BITFIELD_BIT(map->samp_tex[i]);
   }

   return mask;
}

/* A cube has its layers where a cube is read from, which is not where an array
 * would be, and one with depth has them where the RB takes them: the shaders
 * that read it otherwise read a copy of it, written again before the first of
 * them after a barrier.  True if something was, the state of the draws being
 * lost.
 */
bool
dr_a3xx_update_arrays(struct dr_cmd_buffer *cmd, const struct dr_shader *shader)
{
   bool copied = false;

   if (!shader)
      return false;

   const struct dr_slot_map *map = &shader->slots;
   const struct dr_descriptor_state *ds =
      dr_cmd_descriptors(cmd, shader->vk.stage);
   const uint32_t num_tex = MIN2(map->count[DR_SLOT_TEX], DR_A3XX_TEX_TABLE);
   const uint32_t decoded = dr_a3xx_decoded_textures(
      map, ds, num_tex, MIN2(map->count[DR_SLOT_SAMP], DR_A3XX_MAX_TEX));
   for (uint32_t i = 0; i < num_tex; i++) {
      struct dr_image_view *view =
         dr_a3xx_array_view(dr_slot_desc(ds, &map->tex[i]));
      const bool decode = decoded & BITFIELD_BIT(i);
      bool done = false;

      if (!view || (!view->array.needed && !decode))
         continue;
      for (uint32_t j = 0; j < cmd->state.array_count; j++)
         done |= cmd->state.arrays[j] == view;
      if (done || !(decode ? dr_a3xx_decoded_iova(cmd, view)
                           : dr_a3xx_array_iova(cmd, view)))
         continue;

      dr_a3xx_render_sysmem(cmd);
      if (decode)
         dr_a3xx_meta_decode_etc2(cmd, view);
      else
         dr_a3xx_meta_copy_array(cmd, view);
      copied = true;
      if (cmd->state.array_count < ARRAY_SIZE(cmd->state.arrays))
         cmd->state.arrays[cmd->state.array_count++] = view;
   }

   return copied;
}

/* With one level there is no level to compute for the hardware, which takes the
 * filter of the magnification then.  The textures of one level that are read
 * with a sampler where that is not the one of the minification: they get a
 * second level, and all the samplers they are read with one that ends before
 * it.  Not when it is not known which sampler is for which texture.
 */
static uint32_t
dr_a3xx_minified_textures(const struct dr_slot_map *map,
                          const struct dr_descriptor_state *ds,
                          uint32_t num_tex, uint32_t num_samp)
{
   uint32_t mask = 0;

   if (map->query_levels)
      return 0;

   for (uint32_t i = 0; i < num_samp; i++) {
      if (map->samp_tex[i] >= num_tex)
         return 0;

      const struct dr_sampler_desc *samp = dr_slot_desc(ds, &map->samp[i]);
      const struct dr_image_desc *tex =
         dr_slot_desc(ds, &map->tex[map->samp_tex[i]]);
      if (!samp || !tex || (tex->view[0] & A3XX_TEX_CONST_0_MIPLVLS__MASK))
         continue;

      const uint32_t mag = (samp->samp[0] & A3XX_TEX_SAMP_0_XY_MAG__MASK) >>
                           A3XX_TEX_SAMP_0_XY_MAG__SHIFT;
      const uint32_t min = (samp->samp[0] & A3XX_TEX_SAMP_0_XY_MIN__MASK) >>
                           A3XX_TEX_SAMP_0_XY_MIN__SHIFT;
      if (mag != min)
         mask |= BITFIELD_BIT(map->samp_tex[i]);
   }

   return mask;
}

/* Textures of a shader, within one half of the table of the TP */
static void
dr_a3xx_emit_tex_consts(struct dr_cs *cs,
                        const struct dr_image_desc *const *descs,
                        uint32_t first, uint32_t count, uint32_t off,
                        uint32_t minified, uint32_t decoded)
{
   const bool vs = off < DR_A3XX_FS_TEX_OFF;

   dr_cs_pkt3(cs, CP_LOAD_STATE, 2 + count * DR_A3XX_TEX_CONST_DWORDS);
   dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(off) |
                  CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                  CP_LOAD_STATE_0_STATE_BLOCK(vs ? SB_VERT_TEX : SB_FRAG_TEX) |
                  CP_LOAD_STATE_0_NUM_UNIT(count));
   dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_CONSTANTS));
   for (uint32_t i = first; i < first + count; i++) {
      const uint32_t *d = descs[i]->view;
      if (decoded & BITFIELD_BIT(i))
         d = dr_a3xx_array_view(descs[i])->decoded->descriptor;

      dr_cs_emit(cs, d[0] | COND(minified & BITFIELD_BIT(i),
                                 A3XX_TEX_CONST_0_MIPLVLS(1)));
      dr_cs_emit(cs, d[1]);
      dr_cs_emit(cs, d[2] | A3XX_TEX_CONST_2_INDX(DR_A3XX_BASETABLE_SZ * i));
      dr_cs_emit(cs, d[3]);
   }

   dr_cs_pkt3(cs, CP_LOAD_STATE, 2 + count * DR_A3XX_BASETABLE_SZ);
   dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(DR_A3XX_BASETABLE_SZ * off) |
                  CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                  CP_LOAD_STATE_0_STATE_BLOCK(vs ? SB_VERT_MIPADDR
                                                 : SB_FRAG_MIPADDR) |
                  CP_LOAD_STATE_0_NUM_UNIT(count * DR_A3XX_BASETABLE_SZ));
   dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_CONSTANTS));
   for (uint32_t i = first; i < first + count; i++) {
      const struct dr_image_view *view = dr_a3xx_array_view(descs[i]);

      for (uint32_t n = 0; n < DR_A3XX_BASETABLE_SZ; n++) {
         /* the second level is not read, but let it be somewhere */
         const uint32_t l = (minified & BITFIELD_BIT(i)) ? 0 : n;

         if (decoded & BITFIELD_BIT(i))
            dr_cs_emit(cs, view->decoded->iova +
                              view->decoded->descriptor[DR_A3XX_TEX_CONST_DWORDS +
                                                        MIN2(l, view->vk.level_count - 1)]);
         else if (view && view->array.needed && l < view->vk.level_count)
            dr_cs_emit(cs, view->array.iova + dr_a3xx_array_offset(view, l));
         else
            dr_cs_emit(cs, descs[i]->view[DR_A3XX_TEX_CONST_DWORDS + l]);
      }
   }
}

/* The textures and the samplers of a shader.  The vertex shader has its
 * textures first in the table, and the fragment shader must not need what
 * they take.
 */
void
dr_a3xx_emit_textures(struct dr_cmd_buffer *cmd, const struct dr_shader *shader)
{
   const struct dr_slot_map *map = &shader->slots;
   const struct dr_descriptor_state *ds =
      dr_cmd_descriptors(cmd, shader->vk.stage);
   const bool vs = shader->vk.stage == MESA_SHADER_VERTEX;
   const uint32_t off = vs ? 0 : DR_A3XX_FS_TEX_OFF;
   const enum adreno_state_block sb = vs ? SB_VERT_TEX : SB_FRAG_TEX;
   const uint32_t num_samp = MIN2(map->count[DR_SLOT_SAMP], DR_A3XX_MAX_TEX);
   const uint32_t num_tex =
      MIN2(map->count[DR_SLOT_TEX], vs ? DR_A3XX_MAX_TEX : DR_A3XX_TEX_TABLE);
   static const struct dr_image_desc no_image;
   static const struct dr_sampler_desc no_sampler;
   const uint32_t minified =
      dr_a3xx_minified_textures(map, ds, num_tex, num_samp);
   const uint32_t decoded =
      dr_a3xx_decoded_textures(map, ds, num_tex, num_samp);
   struct dr_cs *cs = &cmd->cs;
   bool border = false;

   /* one more for the fetches, if there is room */
   const uint32_t all_samp =
      num_tex ? MIN2(num_samp + 1, DR_A3XX_MAX_TEX) : num_samp;
   if (all_samp) {
      dr_cs_pkt3(cs, CP_LOAD_STATE, 2 + all_samp * 2);
      dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(off) |
                     CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                     CP_LOAD_STATE_0_STATE_BLOCK(sb) |
                     CP_LOAD_STATE_0_NUM_UNIT(all_samp));
      dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_SHADER));
      for (uint32_t i = 0; i < num_samp; i++) {
         const struct dr_sampler_desc *desc = dr_slot_desc(ds, &map->samp[i]);
         if (!desc)
            desc = &no_sampler;
         if (minified && (minified & BITFIELD_BIT(map->samp_tex[i]))) {
            /* 4.6 fixed point: above zero, but nearer to the first level */
            const uint32_t end = 16;
            const uint32_t min = desc->samp[1] >> A3XX_TEX_SAMP_1_MIN_LOD__SHIFT;
            const uint32_t max =
               (desc->samp[1] & A3XX_TEX_SAMP_1_MAX_LOD__MASK) >>
               A3XX_TEX_SAMP_1_MAX_LOD__SHIFT;

            dr_cs_emit(cs, desc->samp[0] & ~A3XX_TEX_SAMP_0_MIPFILTER_LINEAR);
            dr_cs_emit(cs,
                       (desc->samp[1] & A3XX_TEX_SAMP_1_LOD_BIAS__MASK) |
                       (MIN2(max, end) << A3XX_TEX_SAMP_1_MAX_LOD__SHIFT) |
                       (MIN2(min, end) << A3XX_TEX_SAMP_1_MIN_LOD__SHIFT));
         } else {
            dr_cs_emit(cs, desc->samp[0]);
            dr_cs_emit(cs, desc->samp[1]);
         }
         border |= desc->bcolor_formatless;
      }
      if (all_samp > num_samp) {
         dr_cs_emit(cs, 0);
         dr_cs_emit(cs, A3XX_TEX_SAMP_1_MAX_LOD(1023.0f / 64.0f));
      }
   }

   /* the last of the table when there are more than its half */
   const uint32_t tex_off = vs ? 0 : MIN2(off, DR_A3XX_TEX_TABLE - num_tex);
   if (!vs)
      dr_a3xx_emit_fs_tex_offset(cs, tex_off);

   if (num_tex) {
      const struct dr_image_desc *descs[DR_A3XX_TEX_TABLE];

      for (uint32_t i = 0; i < num_tex; i++) {
         descs[i] = dr_slot_desc(ds, &map->tex[i]);
         if (!descs[i])
            descs[i] = &no_image;
      }

      /* each half of the table takes only the block of its stage */
      const uint32_t first = tex_off < off ? off - tex_off : 0;
      if (first)
         dr_a3xx_emit_tex_consts(cs, descs, 0, first, tex_off, minified,
                                 decoded);
      dr_a3xx_emit_tex_consts(cs, descs, first, num_tex - first,
                              tex_off + first, minified, decoded);
   }

   if (border) {
      uint32_t entries[DR_A3XX_MAX_TEX * 2][DR_A3XX_BCOLOR_DWORDS] = { 0 };
      uint64_t iova;

      for (uint32_t i = 0; i < num_samp; i++) {
         const struct dr_sampler_desc *desc = dr_slot_desc(ds, &map->samp[i]);
         const uint32_t t = map->samp_tex[i];
         const struct dr_image_desc *img =
            t < num_tex ? dr_slot_desc(ds, &map->tex[t]) : NULL;

         if (desc && desc->bcolor_formatless)
            dr_a3xx_border_color(entries[off + i], desc,
                                 img ? img->format : PIPE_FORMAT_NONE);
      }

      void *map_ptr = dr_cmd_alloc(cmd, sizeof(entries), 64, &iova);
      if (!map_ptr)
         return;
      memcpy(map_ptr, entries, sizeof(entries));
      dr_cs_reg0(cs, vs ? REG_A3XX_TPL1_TP_VS_BORDER_COLOR_BASE_ADDR
                        : REG_A3XX_TPL1_TP_FS_BORDER_COLOR_BASE_ADDR, iova);
   }
}

/* The binding of the descriptors and the push constants, which emits nothing:
 * that of a5xx
 */
VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdBindDescriptorSets2(VkCommandBuffer commandBuffer,
                               const VkBindDescriptorSetsInfo *info)
{
   dr_a5xx_CmdBindDescriptorSets2(commandBuffer, info);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdPushDescriptorSet2(VkCommandBuffer commandBuffer,
                              const VkPushDescriptorSetInfo *info)
{
   dr_a5xx_CmdPushDescriptorSet2(commandBuffer, info);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdPushDescriptorSetWithTemplate2(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfo *info)
{
   dr_a5xx_CmdPushDescriptorSetWithTemplate2(commandBuffer, info);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdPushConstants2(VkCommandBuffer commandBuffer,
                          const VkPushConstantsInfo *info)
{
   dr_a5xx_CmdPushConstants2(commandBuffer, info);
}
