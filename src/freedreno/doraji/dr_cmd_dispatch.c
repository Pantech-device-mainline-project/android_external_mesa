/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The dispatches: the program of the compute shader as cs_program_emit()
 * of fd5_compute.c has it, its state, and CP_EXEC_CS
 */

#include "dr_cmd_buffer.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_device.h"
#include "dr_hw.h"
#include "dr_sampler.h"

/* Where the instructions and the private memory of a shader are */
void
dr_emit_shader_obj(struct dr_cs *cs, const struct dr_shader *shader,
                   uint32_t reg)
{
   dr_cs_pkt4(cs, reg, 6);
   dr_cs_emit_qw(cs, shader->iova); /* SP_xS_OBJ_START */
   dr_cs_emit(cs, A5XX_SP_VS_PVT_MEM_PARAM_MEMSIZEPERITEM(
                     shader->pvtmem.per_fiber_size) |
                  A5XX_SP_VS_PVT_MEM_PARAM_HWSTACKOFFSET(
                     shader->pvtmem.per_sp_size));
   dr_cs_emit_qw(cs, shader->pvtmem.bo ? shader->pvtmem.bo->iova : 0);
   dr_cs_emit(cs, A5XX_SP_VS_PVT_MEM_SIZE_TOTALPVTMEMSIZE(
                     shader->pvtmem.per_sp_size));
}

/* The instructions loaded ahead, those of the shaders of at most 32 * 16 */
void
dr_emit_shader_load(struct dr_cs *cs, const struct dr_shader *shader,
                    enum a4xx_state_block sb)
{
   const struct ir3_shader_variant *v = shader->variant;

   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(0) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                  CP_LOAD_STATE4_0_NUM_UNIT(v->instrlen));
   dr_cs_emit_qw(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
                     shader->iova);
}

static void
dr_emit_cs_program(struct dr_cs *cs, const struct dr_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_info *i = &v->info;
   const enum a3xx_threadsize thrsz =
      i->double_threadsize ? FOUR_QUADS : TWO_QUADS;
   const uint32_t instrlen = v->instrlen > 32 ? 0 : v->instrlen;

   dr_cs_reg(cs, REG_A5XX_SP_SP_CNTL, 0);

   dr_cs_reg(cs, REG_A5XX_HLSQ_CONTROL_0_REG,
             A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(TWO_QUADS) |
             A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(thrsz) | 0x00000880);

   dr_cs_reg(cs, REG_A5XX_SP_CS_CTRL_REG0,
             A5XX_SP_CS_CTRL_REG0_THREADSIZE(thrsz) |
             A5XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(i->max_half_reg + 1) |
             A5XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(i->max_reg + 1) |
             A5XX_SP_CS_CTRL_REG0_BRANCHSTACK(ir3_shader_branchstack_hw(v)) |
             COND(instrlen, A5XX_SP_CS_CTRL_REG0_BUFFER) | 0x2);

   dr_cs_reg(cs, REG_A5XX_HLSQ_CS_CONFIG,
             A5XX_HLSQ_CS_CONFIG_CONSTOBJECTOFFSET(0) |
             A5XX_HLSQ_CS_CONFIG_SHADEROBJOFFSET(0) |
             A5XX_HLSQ_CS_CONFIG_ENABLED);

   dr_cs_reg(cs, REG_A5XX_HLSQ_CS_CNTL,
             A5XX_HLSQ_CS_CNTL_INSTRLEN(instrlen) |
             COND(v->has_ssbo, A5XX_HLSQ_CS_CNTL_SSBO_ENABLE));

   dr_cs_reg(cs, REG_A5XX_SP_CS_CONFIG,
             A5XX_SP_CS_CONFIG_CONSTOBJECTOFFSET(0) |
             A5XX_SP_CS_CONFIG_SHADEROBJOFFSET(0) |
             A5XX_SP_CS_CONFIG_ENABLED);

   assert(v->constlen % 4 == 0);
   dr_cs_pkt4(cs, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
   dr_cs_emit(cs, v->constlen / 4);
   dr_cs_emit(cs, instrlen);

   dr_emit_shader_obj(cs, shader, REG_A5XX_SP_CS_OBJ_START);

   dr_cs_reg(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 0x1f00000);

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_CS_CNTL_0, 2);
   dr_cs_emit(cs, A5XX_HLSQ_CS_CNTL_0_WGIDCONSTID(
                     ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID)) |
                  A5XX_HLSQ_CS_CNTL_0_UNK0(regid(63, 0)) |
                  A5XX_HLSQ_CS_CNTL_0_UNK1(regid(63, 0)) |
                  A5XX_HLSQ_CS_CNTL_0_LOCALIDREGID(ir3_find_sysval_regid(
                     v, SYSTEM_VALUE_LOCAL_INVOCATION_ID)));
   dr_cs_emit(cs, A5XX_HLSQ_CS_CNTL_1_WORKITEMRASTORDER(
                     WORKITEMRASTORDER_LINEAR));

   if (instrlen)
      dr_emit_shader_load(cs, shader, SB4_CS_SHADER);
}

/* What the shader reads of the dispatch, the numbers of the groups of an
 * indirect one copied from its buffer by the CP
 */
static void
dr_emit_cs_params(struct dr_cmd_buffer *cmd, const struct dr_shader *shader,
                  const uint32_t base[3], const uint32_t groups[3],
                  uint64_t indirect)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_state *const_state = ir3_const_state(v);
   const uint32_t offset =
      const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
   struct dr_cs *cs = &cmd->cs;

   if (!const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4 ||
       offset >= v->constlen)
      return;

   const uint32_t dwords =
      MIN2(align(const_state->num_driver_params, 4),
           MIN2((v->constlen - offset) * 4,
                align(dword_sizeof(struct ir3_driver_params_cs), 4)));
   if (!dwords)
      return;

   uint64_t iova;
   uint32_t *params = dr_cmd_alloc(cmd, align(dword_sizeof(struct ir3_driver_params_cs), 4) * 4,
                                   16, &iova);
   if (!params)
      return;

   const struct ir3_driver_params_cs cs_params = {
      .num_work_groups_x = groups[0],
      .num_work_groups_y = groups[1],
      .num_work_groups_z = groups[2],
      .work_dim = 3,
      .base_group_x = base[0],
      .base_group_y = base[1],
      .base_group_z = base[2],
      .subgroup_size = v->info.subgroup_size,
      .local_group_size_x = v->local_size[0],
      .local_group_size_y = v->local_size[1],
      .local_group_size_z = v->local_size[2],
      .subgroup_id_shift = util_logbase2(v->info.subgroup_size),
   };
   memset(params, 0, align(dword_sizeof(struct ir3_driver_params_cs), 4) * 4);
   memcpy(params, &cs_params, sizeof(cs_params));

   if (!indirect) {
      dr_cs_pkt7(cs, CP_LOAD_STATE4, 3 + dwords);
      dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(offset) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                     CP_LOAD_STATE4_0_NUM_UNIT(dwords / 4));
      dr_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      dr_cs_emit(cs, 0);
      for (uint32_t i = 0; i < dwords; i++)
         dr_cs_emit(cs, params[i]);
      return;
   }

   /* the numbers of the groups first in both */
   STATIC_ASSERT(offsetof(struct ir3_driver_params_cs, num_work_groups_x) == 0);
   for (uint32_t i = 0; i < 3; i++) {
      dr_cs_pkt7(cs, CP_MEM_TO_MEM, 5);
      dr_cs_emit(cs, 0);
      dr_cs_emit_qw(cs, iova + i * 4);
      dr_cs_emit_qw(cs, indirect + i * 4);
   }
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   dr_cs_wfi(cs);

   dr_cs_pkt7(cs, CP_LOAD_STATE4, 3);
   dr_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(offset) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                  CP_LOAD_STATE4_0_NUM_UNIT(dwords / 4));
   dr_cs_emit_qw(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) | iova);
}

static void
dr_dispatch(struct dr_cmd_buffer *cmd, const uint32_t base[3],
            const uint32_t groups[3], uint64_t indirect)
{
   const struct dr_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct dr_cs *cs = &cmd->cs;

   if (!shader)
      return;

   const struct ir3_shader_variant *v = shader->variant;

   if (v->writes_memory)
      cmd->state.uche_written = true;

   /* the program group of the draws writes registers of compute too, see
    * dr_emit_program_baked(): set again at the next draw
    */
   dr_cs_pkt7(cs, CP_SET_DRAW_STATE, 3);
   dr_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                  CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                  CP_SET_DRAW_STATE__0_GROUP_ID(0));
   dr_cs_emit_qw(cs, 0);

   dr_emit_cs_program(cs, shader);

   /* the border colours of the samplers of the compute shader */
   const uint32_t num_samp = shader->slots.count[DR_SLOT_SAMP];
   uint64_t bcolor_iova;
   struct dr_bcolor *bcolor =
      dr_cmd_alloc(cmd, MAX2(num_samp, 1) * sizeof(struct dr_bcolor), 128,
                   &bcolor_iova);
   if (!bcolor)
      return;
   dr_cs_pkt4(cs, REG_A5XX_TPL1_CS_BORDER_COLOR_BASE, 2);
   dr_cs_emit_qw(cs, bcolor_iova);

   dr_emit_shader_state(cmd, shader, bcolor, 0);
   dr_emit_cs_params(cmd, shader, base, groups, indirect);

   const uint16_t *local = v->local_size;

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   dr_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(local[0] - 1) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(local[1] - 1) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(local[2] - 1));
   dr_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(local[0] * groups[0]));
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(local[1] * groups[1]));
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(local[2] * groups[2]));
   dr_cs_emit(cs, 0);

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   dr_cs_emit(cs, 1);
   dr_cs_emit(cs, 1);
   dr_cs_emit(cs, 1);

   if (indirect) {
      dr_cs_pkt7(cs, CP_EXEC_CS_INDIRECT, 4);
      dr_cs_emit(cs, 0);
      dr_cs_emit_qw(cs, indirect);
      dr_cs_emit(cs, A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(local[0] - 1) |
                     A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(local[1] - 1) |
                     A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(local[2] - 1));
   } else {
      dr_cs_pkt7(cs, CP_EXEC_CS, 4);
      dr_cs_emit(cs, 0);
      dr_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(groups[0]));
      dr_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(groups[1]));
      dr_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(groups[2]));
   }

   /* the program of the draws is to be written out again */
   cmd->state.dirty |= DR_DIRTY_PROGRAM;
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                   uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY,
                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   const uint32_t base[3] = { baseGroupX, baseGroupY, baseGroupZ };
   const uint32_t groups[3] = { groupCountX, groupCountY, groupCountZ };

   if (!groupCountX || !groupCountY || !groupCountZ)
      return;

   dr_dispatch(cmd, base, groups, 0);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);
   const uint32_t base[3] = { 0, 0, 0 };
   const uint32_t groups[3] = { 0, 0, 0 };

   /* what wrote the buffer is in memory for the CP */
   dr_emit_flushes(&cmd->cs, cmd->cs.dev,
                   DR_FLUSH_CACHE | DR_WAIT_FOR_IDLE | DR_WAIT_FOR_ME);

   dr_dispatch(cmd, base, groups, buffer->iova + offset);
}
