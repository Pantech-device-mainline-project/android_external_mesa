/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The descriptors bound and the push constants, and what of them a shader
 * uses written into its state: the slots the descriptor lowering numbered
 * (see dr_nir_lower_descriptors.c) and the constants of ir3
 */

#include "dr_cmd_buffer.h"

#include "vk_pipeline_layout.h"

#include "dr_bo.h"
#include "dr_descriptor_set.h"
#include "dr_device.h"

#include "vk_descriptor_update_template.h"
#include "vk_pipeline_layout.h"

static void
dr_bind_sets(struct dr_cmd_buffer *cmd, struct dr_descriptor_state *ds,
             const VkBindDescriptorSetsInfo *info)
{
   uint32_t dynamic = 0;

   for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
      VK_FROM_HANDLE(dr_descriptor_set, set, info->pDescriptorSets[i]);
      const uint32_t s = info->firstSet + i;

      ds->sets[s] = set;
      if (!set)
         continue;

      const uint32_t count = set->layout->vk.dynamic_descriptor_count;
      for (uint32_t d = 0; d < count; d++) {
         ds->dynamic_offsets[s][d] = dynamic < info->dynamicOffsetCount
                                        ? info->pDynamicOffsets[dynamic] : 0;
         dynamic++;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdBindDescriptorSets2(VkCommandBuffer commandBuffer,
                          const VkBindDescriptorSetsInfo *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   if (info->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      dr_bind_sets(cmd, &cmd->state.descriptors[0], info);
   if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      dr_bind_sets(cmd, &cmd->state.descriptors[1], info);

   cmd->state.dirty |= DR_DIRTY_DESCRIPTORS;
}

/* A push descriptor set: a copy of the one pushed before at the same set,
 * which the draws recorded before keep reading
 */
static struct dr_descriptor_set *
dr_push_set(struct dr_cmd_buffer *cmd, struct dr_descriptor_state *ds,
            uint32_t s, struct dr_descriptor_set_layout *layout)
{
   struct dr_descriptor_set *set = calloc(1, sizeof(*set) + layout->size);
   if (!set) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   util_dynarray_append(&cmd->push_sets, set);

   set->layout = layout;
   set->map = set + 1;

   const struct dr_descriptor_set *old = ds->sets[s];
   if (old && old->layout == layout)
      memcpy(set->map, old->map, layout->size);
   else
      dr_descriptor_set_init_samplers(set);

   ds->sets[s] = set;
   return set;
}

static void
dr_push_descriptors(struct dr_cmd_buffer *cmd, VkShaderStageFlags stages,
                    VkPipelineLayout _layout, uint32_t s,
                    const VkWriteDescriptorSet *writes, uint32_t write_count,
                    const struct vk_descriptor_update_template *templ,
                    const void *data)
{
   VK_FROM_HANDLE(vk_pipeline_layout, layout, _layout);
   struct dr_descriptor_set_layout *set_layout =
      dr_descriptor_set_layout(layout->set_layouts[s]);

   for (uint32_t b = 0; b < 2; b++) {
      if (!(stages & (b ? VK_SHADER_STAGE_COMPUTE_BIT
                        : VK_SHADER_STAGE_ALL_GRAPHICS)))
         continue;

      struct dr_descriptor_set *set =
         dr_push_set(cmd, &cmd->state.descriptors[b], s, set_layout);
      if (!set)
         return;

      for (uint32_t i = 0; i < write_count; i++)
         dr_descriptor_set_write(set, &writes[i]);
      if (templ)
         dr_descriptor_set_write_template(set, templ, data);
   }

   cmd->state.dirty |= DR_DIRTY_DESCRIPTORS;
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdPushDescriptorSet2(VkCommandBuffer commandBuffer,
                         const VkPushDescriptorSetInfo *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_push_descriptors(cmd, info->stageFlags, info->layout, info->set,
                       info->pDescriptorWrites, info->descriptorWriteCount,
                       NULL, NULL);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdPushDescriptorSetWithTemplate2(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfo *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ,
                  info->descriptorUpdateTemplate);
   const VkShaderStageFlags stages =
      templ->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
         ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_ALL_GRAPHICS;

   dr_push_descriptors(cmd, stages, info->layout, info->set, NULL, 0, templ,
                       info->pData);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdPushConstants2(VkCommandBuffer commandBuffer,
                     const VkPushConstantsInfo *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   memcpy((char *)cmd->state.push_constants + info->offset, info->pValues,
          info->size);
   cmd->state.dirty |= DR_DIRTY_PUSH_CONSTANTS;
}

static enum a4xx_state_block
dr_sb_shader(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX: return SB4_VS_SHADER;
   case MESA_SHADER_FRAGMENT: return SB4_FS_SHADER;
   default: return SB4_CS_SHADER;
   }
}

/* dwords to the constants of a shader, from vec4 on */
static void
dr_emit_consts(struct dr_cs *cs, mesa_shader_stage stage, uint32_t vec4,
               uint32_t dwords, const uint32_t *values)
{
   assert(dwords % 4 == 0);

   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3 + dwords);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(vec4) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(dr_sb_shader(stage)) |
                  CP_LOAD_STATE4_0_NUM_UNIT(dwords / 4));
   dr_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   dr_cs_emit(cs, 0);
   for (uint32_t i = 0; i < dwords; i++)
      dr_cs_emit(cs, values[i]);
}

/* vec4s of the constants of a shader, zero */
static void
dr_emit_consts_zero(struct dr_cs *cs, mesa_shader_stage stage, uint32_t vec4,
                    uint32_t count)
{
   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3 + 4 * count);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(vec4) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(dr_sb_shader(stage)) |
                  CP_LOAD_STATE4_0_NUM_UNIT(count));
   dr_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   dr_cs_emit(cs, 0);
   for (uint32_t i = 0; i < 4 * count; i++)
      dr_cs_emit(cs, 0);
}

/* vec4s of the constants of a shader from memory, read by the CP when it
 * gets there
 */
static void
dr_emit_consts_indirect(struct dr_cs *cs, mesa_shader_stage stage,
                        uint32_t vec4, uint32_t count, uint64_t iova)
{
   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(vec4) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(dr_sb_shader(stage)) |
                  CP_LOAD_STATE4_0_NUM_UNIT(count));
   dr_cs_emit_qw(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) | iova);
}

/* The state of a load of state: type, block, first slot, units */
static void
dr_load_state(struct dr_cs *cs, enum a4xx_state_block sb,
              enum a4xx_state_type type, uint32_t first, uint32_t units,
              uint32_t dwords)
{
   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3 + dwords);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(first) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                  CP_LOAD_STATE4_0_NUM_UNIT(units));
   dr_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(type));
   dr_cs_emit(cs, 0);
}

static const void *
dr_slot_desc(const struct dr_descriptor_state *ds, const struct dr_slot *slot)
{
   const struct dr_descriptor_set *set = ds->sets[slot->set];

   return set ? (const char *)set->map + slot->offset : NULL;
}

/* The address and the size of the buffer of a slot, 0 with none: an inline
 * uniform block copied out of the set, which is in the memory of the CPU
 */
static uint64_t
dr_slot_buffer(struct dr_cmd_buffer *cmd, const struct dr_descriptor_state *ds,
               const struct dr_slot *slot, uint32_t *size)
{
   const struct dr_buffer_desc *desc = dr_slot_desc(ds, slot);

   *size = 0;
   if (!desc)
      return 0;

   if (slot->inline_size) {
      uint64_t va;
      void *map = dr_cmd_alloc(cmd, align(slot->inline_size, 16), 16, &va);
      if (!map)
         return 0;
      memcpy(map, desc, slot->inline_size);
      *size = slot->inline_size;
      return va;
   }

   if (!desc->va)
      return 0;

   uint64_t va = desc->va;
   *size = desc->size;
   if (slot->dynamic)
      va += ds->dynamic_offsets[slot->set][slot->dynamic_index];
   return va;
}

/* The textures and the samplers: from tables in memory (TPL1_xS_TEX_CONST
 * and TPL1_xS_TEX_SAMP, which a sampler index of a register needs too), and
 * the border colours of the samplers from bcolor_first on in the table of
 * TPL1_xS_BORDER_COLOR_BASE
 */
static void
dr_emit_textures(struct dr_cmd_buffer *cmd, const struct dr_shader *shader,
                 const struct dr_descriptor_state *ds,
                 struct dr_bcolor *bcolor, uint32_t bcolor_first)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct dr_slot_map *map = &shader->slots;
   const struct ir3_ibo_mapping *m = &v->image_mapping;
   const mesa_shader_stage stage = v->type;
   struct dr_cs *cs = &cmd->cs;

   uint32_t num_tex = map->count[DR_SLOT_TEX];
   for (uint32_t i = 0; i < map->count[DR_SLOT_IMAGE]; i++) {
      if (m->image_to_tex[i] != UAV_INVALID)
         num_tex = MAX2(num_tex, m->tex_base + m->image_to_tex[i] + 1);
   }
   const uint32_t num_samp = map->count[DR_SLOT_SAMP];

   /* sixteen dwords a texture, four a sampler */
   const uint32_t tex_size = align(MAX2(num_tex, 1) * 64, 64);
   const uint32_t samp_size = align(MAX2(num_samp, 1) * 16, 64);
   uint64_t iova;
   uint32_t *tex = dr_cmd_alloc(cmd, tex_size + samp_size, 64, &iova);
   if (!tex)
      return;
   uint32_t *samp = tex + tex_size / 4;
   memset(tex, 0, tex_size + samp_size);

   for (uint32_t i = 0; i < map->count[DR_SLOT_TEX]; i++) {
      const struct dr_image_desc *desc = dr_slot_desc(ds, &map->tex[i]);
      if (desc)
         memcpy(&tex[i * 16], desc->tex, sizeof(desc->tex));
   }

   for (uint32_t i = 0; i < map->count[DR_SLOT_IMAGE]; i++) {
      if (m->image_to_tex[i] == UAV_INVALID)
         continue;
      const struct dr_image_desc *desc = dr_slot_desc(ds, &map->image[i]);
      if (desc) {
         memcpy(&tex[(m->tex_base + m->image_to_tex[i]) * 16], desc->tex,
                sizeof(desc->tex));
      }
   }

   for (uint32_t i = 0; i < num_samp; i++) {
      const struct dr_sampler_desc *desc = dr_slot_desc(ds, &map->samp[i]);
      if (!desc)
         continue;

      samp[i * 4 + 0] = desc->samp[0];
      samp[i * 4 + 1] = desc->samp[1];
      samp[i * 4 + 2] = desc->samp[2] |
                        A5XX_TEX_SAMP_2_BCOLOR_OFFSET(bcolor_first + i);
      samp[i * 4 + 3] = desc->samp[3];
      bcolor[i] = desc->bcolor;

      /* of a sampler without format, in the order of the texture */
      const uint8_t t = map->samp_tex[i];
      if (desc->bcolor_formatless && t < map->count[DR_SLOT_TEX]) {
         const struct dr_image_desc *img = dr_slot_desc(ds, &map->tex[t]);
         if (img && img->format != PIPE_FORMAT_NONE) {
            VkClearColorValue value = desc->bcolor_value;
            dr_bcolor_order(&value, img->format);
            dr_bcolor_init(&bcolor[i], &value, desc->bcolor_int);
         }
      }
   }

   uint32_t con_reg, samp_reg, count_reg;
   switch (stage) {
   case MESA_SHADER_VERTEX:
      con_reg = REG_A5XX_TPL1_VS_TEX_CONST;
      samp_reg = REG_A5XX_TPL1_VS_TEX_SAMP;
      count_reg = REG_A5XX_TPL1_VS_TEX_COUNT;
      break;
   case MESA_SHADER_FRAGMENT:
      con_reg = REG_A5XX_TPL1_FS_TEX_CONST;
      samp_reg = REG_A5XX_TPL1_FS_TEX_SAMP;
      count_reg = REG_A5XX_TPL1_FS_TEX_COUNT;
      break;
   default:
      con_reg = REG_A5XX_TPL1_CS_TEX_CONST;
      samp_reg = REG_A5XX_TPL1_CS_TEX_SAMP;
      count_reg = REG_A5XX_TPL1_CS_TEX_COUNT;
      break;
   }

   dr_cs_pkt4(cs, con_reg, 2);
   dr_cs_emit_qw(cs, iova);
   dr_cs_pkt4(cs, samp_reg, 2);
   dr_cs_emit_qw(cs, iova + tex_size);
   dr_cs_reg(cs, count_reg, map->count[DR_SLOT_IMAGE] ? ~0u : num_tex);
}

/* The uniform buffers ldc reads: the addresses and the sizes, the constant
 * data of the shader among them
 */
static void
dr_emit_ubos(struct dr_cmd_buffer *cmd, const struct dr_shader *shader,
             const struct dr_descriptor_state *ds)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   struct dr_cs *cs = &cmd->cs;

   /* all of them: ir3 counts only the loads it could have moved */
   uint32_t count = MAX2(const_state->num_ubos,
                         shader->slots.count[DR_SLOT_UBO]);
   if (const_state->consts_ubo.idx >= 0)
      count = MAX2(count, const_state->consts_ubo.idx + 1);
   if (!count)
      return;

   uint64_t va[count];
   uint32_t size[count];

   for (uint32_t i = 0; i < count; i++) {
      va[i] = 0;
      size[i] = 0;
      if (i == const_state->consts_ubo.idx) {
         va[i] = shader->iova + v->info.constant_data_offset;
         size[i] = v->constant_data_size;
      } else if (i < shader->slots.count[DR_SLOT_UBO]) {
         va[i] = dr_slot_buffer(cmd, ds, &shader->slots.ubo[i], &size[i]);
      }
   }

   /* the graphics stages share SB4_UBO: see fd5_emit.c */
   enum a4xx_state_block sb;
   uint32_t addr_off, size_off;
   switch (v->type) {
   case MESA_SHADER_VERTEX:
      sb = SB4_UBO, addr_off = 0, size_off = 0;
      break;
   case MESA_SHADER_FRAGMENT:
      sb = SB4_UBO, addr_off = 80, size_off = 16;
      break;
   default:
      sb = SB4_CS_UBO, addr_off = 0, size_off = 0;
      break;
   }

   dr_load_state(cs, sb, ST4_UBO, addr_off, count, 2 * count);
   for (uint32_t i = 0; i < count; i++)
      dr_cs_emit_qw(cs, va[i]);

   /* vec4s, 16 bits each, four buffers a unit: ldc reads 0 past them */
   const uint32_t units = DIV_ROUND_UP(count, 4);
   dr_load_state(cs, sb, ST4_CONSTANTS, size_off, units, 2 * units);
   for (uint32_t i = 0; i < units * 2; i++) {
      uint32_t dword = 0;
      for (uint32_t j = 0; j < 2; j++) {
         const uint32_t ubo = i * 2 + j;
         if (ubo < count)
            dword |= MIN2(DIV_ROUND_UP(size[ubo], 16), 0xffff) << (16 * j);
      }
      dr_cs_emit(cs, dword);
   }
}

/* The ranges of the uniform buffers ir3 moved to the constants */
static void
dr_emit_ubo_ranges(struct dr_cmd_buffer *cmd, const struct dr_shader *shader,
                   const struct dr_descriptor_state *ds)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   const struct ir3_ubo_analysis_state *state = &const_state->ubo_state;

   for (uint32_t i = 0; i < state->num_enabled; i++) {
      const struct ir3_ubo_range *range = &state->range[i];
      const uint32_t block = range->ubo.block;
      uint64_t va;

      if (16 * v->constlen <= range->offset)
         continue;
      const uint32_t size = MIN2(range->end - range->start,
                                 16 * v->constlen - range->offset);
      if (!size)
         continue;

      /* what of the range is in the buffer, the rest zero: not read past
       * it, nor left as it was
       */
      uint32_t in_buffer = 0;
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

      if (in_buffer) {
         dr_emit_consts_indirect(&cmd->cs, v->type, range->offset / 16,
                                 in_buffer / 16, va + range->start);
      }
      if (in_buffer < size) {
         dr_emit_consts_zero(&cmd->cs, v->type,
                             (range->offset + in_buffer) / 16,
                             (size - in_buffer) / 16);
      }
   }
}

static void
dr_emit_immediates(struct dr_cmd_buffer *cmd, const struct dr_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   const uint32_t base = const_state->allocs.max_const_offset_vec4;

   if (base >= v->constlen)
      return;

   const uint32_t vec4s =
      MIN2(DIV_ROUND_UP(v->imm_state.count, 4), v->constlen - base);
   if (vec4s)
      dr_emit_consts(&cmd->cs, v->type, base, vec4s * 4, v->imm_state.values);
}

static void
dr_emit_push_constants(struct dr_cmd_buffer *cmd,
                       const struct dr_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(v)->allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS];

   if (!alloc->size_vec4 || alloc->offset_vec4 >= v->constlen)
      return;

   uint32_t values[DR_MAX_PUSH_CONSTANTS_SIZE / 4 + 16] = { 0 };
   const uint32_t vec4s =
      MIN3(alloc->size_vec4, v->constlen - alloc->offset_vec4,
           ARRAY_SIZE(values) / 4);

   memcpy(values, cmd->state.push_constants,
          MIN2(sizeof(cmd->state.push_constants), vec4s * 16));
   dr_emit_consts(&cmd->cs, v->type, alloc->offset_vec4, vec4s * 4, values);
}

/* The storage buffers, then the storage images: the state of the fragment
 * shader (SB4_SSBO, which the graphics stages share) or of the compute
 * shader
 */
static void
dr_emit_storage(struct dr_cmd_buffer *cmd, const struct dr_shader *shader,
                const struct dr_descriptor_state *ds)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct dr_slot_map *map = &shader->slots;
   const uint32_t ssbos = map->count[DR_SLOT_SSBO];
   const uint32_t images = map->count[DR_SLOT_IMAGE];
   struct dr_cs *cs = &cmd->cs;

   /* the vertex shader in slots after those of the fragment shader */
   const enum a4xx_state_block sb =
      v->type == MESA_SHADER_COMPUTE ? SB4_CS_SSBO : SB4_SSBO;
   const uint32_t first =
      v->type == MESA_SHADER_VERTEX ? DR_VS_STORAGE_BASE : 0;

   if (ssbos) {
      uint64_t va[DR_MAX_SSBOS];
      uint32_t size[DR_MAX_SSBOS];

      for (uint32_t i = 0; i < ssbos; i++) {
         va[i] = dr_slot_buffer(cmd, ds, &map->ssbo[i], &size[i]);
         /* in dwords, past which the loads and the stores are dropped */
         size[i] = DIV_ROUND_UP(size[i], 4);
      }

      dr_load_state(cs, sb, ST4_CONSTANTS, first, ssbos, 2 * ssbos);
      for (uint32_t i = 0; i < ssbos; i++) {
         dr_cs_emit(cs, A5XX_SSBO_1_0_WIDTH(size[i] & 0xffff));
         dr_cs_emit(cs, A5XX_SSBO_1_1_HEIGHT(size[i] >> 16));
      }

      dr_load_state(cs, sb, ST4_UBO, first, ssbos, 2 * ssbos);
      for (uint32_t i = 0; i < ssbos; i++)
         dr_cs_emit_qw(cs, va[i]);
   }

   for (uint32_t i = 0; i < images; i++) {
      static const struct dr_image_desc none;
      const struct dr_image_desc *desc = dr_slot_desc(ds, &map->image[i]);
      const uint32_t slot = v->num_ssbos + i;

      if (!desc)
         desc = &none;

      /* the pitches and the texel size, at c448 + slot for the shader */
      dr_load_state(cs, sb, ST4_SHADER, slot, 1, 4);
      for (uint32_t d = 0; d < 4; d++)
         dr_cs_emit(cs, desc->ssbo0[d]);

      dr_load_state(cs, sb, ST4_CONSTANTS, slot, 1, 2);
      dr_cs_emit(cs, desc->ssbo1[0]);
      dr_cs_emit(cs, desc->ssbo1[1]);

      dr_load_state(cs, sb, ST4_UBO, slot, 1, 2);
      dr_cs_emit_qw(cs, desc->base);
   }
}

void
dr_emit_shader_state(struct dr_cmd_buffer *cmd, const struct dr_shader *shader,
                     struct dr_bcolor *bcolor, uint32_t bcolor_first)
{
   const struct dr_descriptor_state *ds =
      dr_cmd_descriptors(cmd, shader->vk.stage);

   /* the constants are not to change under what still runs */
   dr_cs_wfi(&cmd->cs);

   dr_emit_textures(cmd, shader, ds, bcolor, bcolor_first);
   dr_emit_ubos(cmd, shader, ds);
   dr_emit_ubo_ranges(cmd, shader, ds);
   dr_emit_immediates(cmd, shader);
   dr_emit_push_constants(cmd, shader);
   dr_emit_storage(cmd, shader, ds);
}
