/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The dispatches of a3xx, as the OpenCL blob has them: the compute shader in
 * the place of the fragment shader, the registers of the draws in a compute
 * pass, and CP_RUN_OPENCL
 */

#include "dr_a3xx.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_device.h"

/* Constants past those of the shader for what the hardware writes at the
 * start of each workgroup and the shader does not read
 */
#define DR_A3XX_CS_SCRATCH_VEC4 6

/* A register as CP_SET_CONSTANT names it */
#define CP_SET_CONSTANT_0_REG(reg) ((0x4 << 16) | ((reg) - 0x2000))

/* What downstream leaves in the register after a dispatch, 0x1e000050 */
#define DR_A3XX_HLSQ_CONTROL_0_END \
   (A3XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(FOUR_QUADS) | \
    A3XX_HLSQ_CONTROL_0_REG_FSSUPERTHREADENABLE | \
    A3XX_HLSQ_CONTROL_0_REG_FSONLYTEX | \
    A3XX_HLSQ_CONTROL_0_REG_CHUNKDISABLE | \
    A3XX_HLSQ_CONTROL_0_REG_CONSTMODE(1) | \
    A3XX_HLSQ_CONTROL_0_REG_LAZYUPDATEDISABLE)

struct dr_a3xx_cs_scratch {
   uint32_t next;
};

static uint32_t
dr_a3xx_cs_scratch(struct dr_a3xx_cs_scratch *s)
{
   /* three dwords each */
   const uint32_t reg = s->next;
   s->next += 3;
   return reg;
}

/* The constant of a driver param of count dwords if the shader has it */
static uint32_t
dr_a3xx_cs_param(const struct ir3_shader_variant *v,
                 struct dr_a3xx_cs_scratch *s, uint32_t param, uint32_t count)
{
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(v)->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
   const uint32_t reg = alloc->offset_vec4 * 4 + param;

   if (param + count <= alloc->size_vec4 * 4 && reg + count <= v->constlen * 4)
      return reg;

   return dr_a3xx_cs_scratch(s);
}

static void
dr_a3xx_emit_cs_params(struct dr_cmd_buffer *cmd,
                       const struct dr_shader *shader,
                       const uint32_t base[3], const uint32_t groups[3])
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(v)->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];

   if (!alloc->size_vec4 || alloc->offset_vec4 >= v->constlen)
      return;

   const struct ir3_driver_params_cs params = {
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
   STATIC_ASSERT(sizeof(params) % 16 == 0);

   dr_a3xx_emit_consts(&cmd->cs, v->type, alloc->offset_vec4,
                       MIN3(alloc->size_vec4, v->constlen - alloc->offset_vec4,
                            sizeof(params) / 16) * 4,
                       (const uint32_t *)&params);
}

static void
dr_a3xx_run(struct dr_cs *cs, uint32_t indirect)
{
   if (indirect) {
      /* not fetched before it is written */
      dr_cs_pkt3(cs, CP_WAIT_FOR_ME, 1);
      dr_cs_emit(cs, 0);
      dr_cs_pkt3(cs, CP_INDIRECT_BUFFER_PFD, 2);
      dr_cs_emit(cs, indirect);
      dr_cs_emit(cs, sizeof(struct dr_a3xx_dispatch_ib) / 4);
      dr_cs_reserve(cs, 1);
      dr_cs_emit(cs, CP_TYPE2_PKT);
   } else {
      dr_cs_pkt3(cs, CP_RUN_OPENCL, 1);
      dr_cs_emit(cs, 0);
   }
   dr_a3xx_wfi(cs);
}

/* Each dispatch deals its workgroups out to the SPs in turn, from the first
 * one on, and HLSQ may never finish a later draw, of any process, unless each
 * SP got a multiple of 16 quads: fill them up with an empty shader. The rule
 * was found by trying sizes; a quad is 4 invocations there whatever the shape
 * of the workgroup, unlike in dr_a3xx_wg_quads().
 */
static void
dr_a3xx_fill_quads(struct dr_cs *cs, const struct ir3_shader_variant *v,
                   const uint32_t groups[3], uint32_t indirect)
{
   static const uint32_t empty[8] = { 0x00000000, 0x03000000 /* end */ };
   const uint32_t quads =
      DIV_ROUND_UP(v->local_size[0] * v->local_size[1] * v->local_size[2],
                   4) % 16;

   if (!quads)
      return;

   dr_cs_reg0(cs, REG_A3XX_HLSQ_FS_CONTROL_REG,
              A3XX_HLSQ_FS_CONTROL_REG_CONSTLENGTH(v->constlen +
                                                   DR_A3XX_CS_SCRATCH_VEC4) |
              A3XX_HLSQ_FS_CONTROL_REG_INSTRLENGTH(1));
   dr_cs_reg0(cs, REG_A3XX_SP_FS_CTRL_REG0,
              A3XX_SP_FS_CTRL_REG0_THREADMODE(MULTI) |
              A3XX_SP_FS_CTRL_REG0_INSTRBUFFERMODE(BUFFER) |
              A3XX_SP_FS_CTRL_REG0_CACHEINVALID |
              A3XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(v->info.max_half_reg + 1) |
              A3XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(v->info.max_reg + 1) |
              A3XX_SP_FS_CTRL_REG0_THREADSIZE(
                 v->info.double_threadsize ? FOUR_QUADS : TWO_QUADS) |
              A3XX_SP_FS_CTRL_REG0_COMPUTEMODE |
              A3XX_SP_FS_CTRL_REG0_LENGTH(1));
   dr_cs_reg0(cs, REG_A3XX_SP_FS_LENGTH_REG, 1);

   dr_cs_pkt3(cs, CP_LOAD_STATE, 2 + ARRAY_SIZE(empty));
   dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(0) |
                  CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                  CP_LOAD_STATE_0_STATE_BLOCK(SB_FRAG_SHADER) |
                  CP_LOAD_STATE_0_NUM_UNIT(1));
   dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_SHADER) |
                  CP_LOAD_STATE_1_EXT_SRC_ADDR(0));
   for (uint32_t i = 0; i < ARRAY_SIZE(empty); i++)
      dr_cs_emit(cs, empty[i]);

   if (indirect) {
      /* as often as it takes, with the sizes the CP wrote */
      for (uint32_t i = quads; i % 16; i += quads)
         dr_a3xx_run(cs, indirect);
      return;
   }

   /* The rest to 16 in as many workgroups. 16 for each of the 4 SPs are
    * a multiple whatever their size.
    */
   const uint32_t local = (16 - quads) * 4;
   const uint32_t count = (groups[0] * groups[1] * groups[2]) % 64;

   if (!count)
      return;

   dr_cs_pkt0(cs, REG_A3XX_HLSQ_CL_NDRANGE_0_REG, 7);
   dr_cs_emit(cs, A3XX_HLSQ_CL_NDRANGE_0_REG_WORKDIM(3) |
                  A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE0(local) |
                  A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE1(1) |
                  A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE2(1));
   dr_cs_emit(cs, local * count);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 1);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 1);
   dr_cs_emit(cs, 0);
   dr_cs_pkt0(cs, REG_A3XX_HLSQ_CL_KERNEL_GROUP(0), 3);
   dr_cs_emit(cs, count);
   dr_cs_emit(cs, 1);
   dr_cs_emit(cs, 1);
   dr_a3xx_run(cs, 0);
}

/* indirect is a struct dr_a3xx_dispatch_ib with the groups, 0 when they are
 * those given
 */
static void
dr_a3xx_dispatch(struct dr_cmd_buffer *cmd, const uint32_t base[3],
                 const uint32_t groups[3], uint32_t indirect)
{
   const struct dr_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct dr_cs *cs = &cmd->cs;

   if (!shader)
      return;
   dr_a3xx_update_arrays(cmd, shader);

   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_info *info = &v->info;
   const uint16_t *local = v->local_size;
   const enum a3xx_threadsize thrsz =
      info->double_threadsize ? FOUR_QUADS : TWO_QUADS;
   const uint32_t constlen = v->constlen + DR_A3XX_CS_SCRATCH_VEC4;
   /* the instructions loaded ahead, those that fit */
   const bool buffer = v->instrlen <= 128;
   const uint32_t instrlen = buffer ? v->instrlen : 256;

   /* CP_RUN_OPENCL hangs after constants loaded from memory that no draw used */
   dr_cs_pkt3(cs, CP_EVENT_WRITE, 1);
   dr_cs_emit(cs, HLSQ_FLUSH);

   /* The first dispatch after draws hangs unless a context register is written
    * and waited for before the compute mode is turned on.
    */
   dr_a3xx_wfi(cs);
   dr_cs_reg0(cs, REG_A3XX_HLSQ_CONTROL_0_REG, DR_A3XX_HLSQ_CONTROL_0_END);
   dr_a3xx_wfi(cs);

   dr_cs_pkt0(cs, REG_A3XX_UCHE_CACHE_INVALIDATE0_REG, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, A3XX_UCHE_CACHE_INVALIDATE1_REG_OPCODE(INVALIDATE) |
                  A3XX_UCHE_CACHE_INVALIDATE1_REG_ENTIRE_CACHE);

   dr_cs_reg0(cs, REG_A3XX_RB_MSAA_CONTROL, A3XX_RB_MSAA_CONTROL_DISABLE);
   dr_cs_reg0(cs, REG_A3XX_RB_DEPTH_CONTROL, 0);
   dr_cs_pkt0(cs, REG_A3XX_RB_MODE_CONTROL, 2);
   dr_cs_emit(cs, A3XX_RB_MODE_CONTROL_GMEM_BYPASS |
                  A3XX_RB_MODE_CONTROL_RENDER_MODE(RB_COMPUTE_PASS));
   dr_cs_emit(cs, 0); /* RB_RENDER_CONTROL */
   dr_cs_reg0(cs, REG_A3XX_GRAS_SC_CONTROL,
              A3XX_GRAS_SC_CONTROL_RENDER_MODE(RB_COMPUTE_PASS));
   for (uint32_t i = 0; i < 4; i++)
      dr_cs_reg0(cs, REG_A3XX_RB_MRT_CONTROL(i), 0);

   dr_cs_pkt0(cs, REG_A3XX_HLSQ_CONTROL_0_REG, 2);
   dr_cs_emit(cs, A3XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(thrsz) |
                  A3XX_HLSQ_CONTROL_0_REG_COMPUTEMODE |
                  A3XX_HLSQ_CONTROL_0_REG_FSONLYTEX |
                  A3XX_HLSQ_CONTROL_0_REG_CHUNKDISABLE |
                  A3XX_HLSQ_CONTROL_0_REG_SPCONSTFULLUPDATE |
                  A3XX_HLSQ_CONTROL_0_REG_TPFULLUPDATE |
                  A3XX_HLSQ_CONTROL_0_REG_SINGLECONTEXT);
   dr_cs_emit(cs, 0);
   dr_cs_pkt0(cs, REG_A3XX_HLSQ_FS_CONTROL_REG, 3);
   dr_cs_emit(cs, A3XX_HLSQ_FS_CONTROL_REG_CONSTLENGTH(constlen) |
                  A3XX_HLSQ_FS_CONTROL_REG_CONSTSTARTOFFSET(0) |
                  A3XX_HLSQ_FS_CONTROL_REG_INSTRLENGTH(instrlen));
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   struct dr_a3xx_cs_scratch scratch = { .next = v->constlen * 4 };
   const uint32_t work_group_id =
      dr_a3xx_cs_param(v, &scratch, IR3_DP_CS(workgroup_id_x), 3);
   const uint32_t work_dim =
      dr_a3xx_cs_param(v, &scratch, IR3_DP_CS(work_dim), 1);
   const uint32_t local_group_size =
      dr_a3xx_cs_param(v, &scratch, IR3_DP_CS(local_group_size_x), 3);
   const uint32_t num_work_groups =
      dr_a3xx_cs_param(v, &scratch, IR3_DP_CS(num_work_groups_x), 3);
   const uint32_t unused0 = dr_a3xx_cs_scratch(&scratch);
   const uint32_t unused1 = dr_a3xx_cs_scratch(&scratch);
   const uint32_t first_invocation = dr_a3xx_cs_scratch(&scratch);
   assert(scratch.next <= constlen * 4);

   /* the sizes themselves, not one less as from a4xx on */
   dr_cs_pkt0(cs, REG_A3XX_HLSQ_CL_NDRANGE_0_REG, 9);
   dr_cs_emit(cs, A3XX_HLSQ_CL_NDRANGE_0_REG_WORKDIM(3) |
                  A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE0(local[0]) |
                  A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE1(local[1]) |
                  A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE2(local[2]));
   for (uint32_t i = 0; i < 3; i++) {
      dr_cs_emit(cs, local[i] * groups[i]);
      dr_cs_emit(cs, 0);
   }
   dr_cs_emit(cs, A3XX_HLSQ_CL_CONTROL_0_REG_WGIDCONSTID(work_group_id) |
                  A3XX_HLSQ_CL_CONTROL_0_REG_KERNELDIMCONSTID(work_dim) |
                  A3XX_HLSQ_CL_CONTROL_0_REG_LOCALIDREGID(ir3_find_sysval_regid(
                     v, SYSTEM_VALUE_LOCAL_INVOCATION_ID)));
   dr_cs_emit(cs, A3XX_HLSQ_CL_CONTROL_1_REG_UNK0CONSTID(unused0) |
                  A3XX_HLSQ_CL_CONTROL_1_REG_WORKGROUPSIZECONSTID(
                     local_group_size) |
                  COND(shader->shared_atomics,
                       A3XX_HLSQ_CL_CONTROL_1_REG_LOCALATOMICS));

   dr_cs_pkt0(cs, REG_A3XX_HLSQ_CL_KERNEL_CONST_REG, 4);
   dr_cs_emit(cs, A3XX_HLSQ_CL_KERNEL_CONST_REG_UNK0CONSTID(unused1) |
                  A3XX_HLSQ_CL_KERNEL_CONST_REG_NUMWGCONSTID(num_work_groups));
   for (uint32_t i = 0; i < 3; i++)
      dr_cs_emit(cs, groups[i]);
   dr_cs_reg0(cs, REG_A3XX_HLSQ_CL_WG_OFFSET_REG,
              A3XX_HLSQ_CL_WG_OFFSET_REG_WGOFFSETCONSTID(first_invocation));

   dr_cs_reg0(cs, REG_A3XX_SP_SP_CTRL_REG, A3XX_SP_SP_CTRL_REG_SLEEPMODE(1));
   dr_cs_pkt0(cs, REG_A3XX_SP_FS_CTRL_REG0, 2);
   dr_cs_emit(cs, A3XX_SP_FS_CTRL_REG0_THREADMODE(MULTI) |
                  A3XX_SP_FS_CTRL_REG0_INSTRBUFFERMODE(buffer ? BUFFER
                                                              : CACHE) |
                  A3XX_SP_FS_CTRL_REG0_CACHEINVALID |
                  A3XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(
                     info->max_half_reg + 1) |
                  A3XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(info->max_reg + 1) |
                  A3XX_SP_FS_CTRL_REG0_THREADSIZE(thrsz) |
                  COND(shader->shared_atomics,
                       A3XX_SP_FS_CTRL_REG0_SUPERTHREADMODE) |
                  A3XX_SP_FS_CTRL_REG0_COMPUTEMODE |
                  A3XX_SP_FS_CTRL_REG0_LENGTH(instrlen));
   dr_cs_emit(cs, A3XX_SP_FS_CTRL_REG1_CONSTLENGTH(constlen) |
                  A3XX_SP_FS_CTRL_REG1_CONSTMAXID(constlen - 1) |
                  A3XX_SP_FS_CTRL_REG1_INITIALOUTSTANDING(3));

   dr_cs_pkt0(cs, REG_A3XX_SP_FS_OBJ_OFFSET_REG, 5);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, (uint32_t)shader->iova | 7); /* SP_FS_OBJ_START_REG */
   dr_cs_emit(cs, A3XX_SP_FS_PVT_MEM_PARAM_MEMSIZEPERITEM(
                     shader->pvtmem.per_fiber_size) |
                  A3XX_SP_FS_PVT_MEM_PARAM_HWSTACKOFFSET(
                     shader->pvtmem.per_sp_size));
   dr_cs_emit(cs, shader->pvtmem.bo ? shader->pvtmem.bo->iova : 0);
   dr_cs_emit(cs, A3XX_SP_FS_PVT_MEM_SIZE_TOTALPVTMEMSIZE(
                     shader->pvtmem.per_sp_size));
   dr_cs_reg0(cs, REG_A3XX_SP_FS_OUTPUT_REG, 0);
   dr_cs_reg0(cs, REG_A3XX_SP_FS_LENGTH_REG, v->instrlen);

   dr_a3xx_emit_shader_consts(cmd, shader);
   dr_a3xx_emit_fs_tex_offset(cs);
   dr_a3xx_emit_textures(cmd, shader);
   dr_a3xx_emit_cs_params(cmd, shader, base, groups);

   if (buffer) {
      /* In the packet itself as the blob: the GPU hangs in CP_RUN_OPENCL
       * after a load from memory.
       */
      const uint32_t dwords = v->instrlen * 8;

      dr_cs_pkt3(cs, CP_LOAD_STATE, 2 + dwords);
      dr_cs_emit(cs, CP_LOAD_STATE_0_DST_OFF(0) |
                     CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                     CP_LOAD_STATE_0_STATE_BLOCK(SB_FRAG_SHADER) |
                     CP_LOAD_STATE_0_NUM_UNIT(v->instrlen));
      dr_cs_emit(cs, CP_LOAD_STATE_1_STATE_TYPE(ST_SHADER) |
                     CP_LOAD_STATE_1_EXT_SRC_ADDR(0));
      for (uint32_t i = 0; i < dwords; i++)
         dr_cs_emit(cs, ((const uint32_t *)v->bin)[i]);
   }

   dr_a3xx_run(cs, indirect);
   dr_a3xx_fill_quads(cs, v, groups, indirect);

   /* Out of the compute mode, as downstream ends its dispatches: with it left
    * on, the first dispatch of the next submit may hang.
    */
   dr_cs_reg0(cs, REG_A3XX_HLSQ_CL_CONTROL_0_REG, 0);
   dr_a3xx_wfi(cs);
   dr_cs_reg0(cs, REG_A3XX_HLSQ_CONTROL_0_REG,
              DR_A3XX_HLSQ_CONTROL_0_END | A3XX_HLSQ_CONTROL_0_REG_COMPUTEMODE);
   dr_a3xx_wfi(cs);
   dr_cs_pkt3(cs, CP_SET_CONSTANT, 2);
   dr_cs_emit(cs, CP_SET_CONSTANT_0_REG(REG_A3XX_HLSQ_CONTROL_0_REG));
   dr_cs_emit(cs, DR_A3XX_HLSQ_CONTROL_0_END);
   dr_a3xx_wfi(cs);

   /* the draws have these registers otherwise */
   cmd->state.dirty = DR_DIRTY_ALL;
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                        uint32_t baseGroupY, uint32_t baseGroupZ,
                        uint32_t groupCountX, uint32_t groupCountY,
                        uint32_t groupCountZ)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   const uint32_t base[3] = { baseGroupX, baseGroupY, baseGroupZ };
   const uint32_t groups[3] = { groupCountX, groupCountY, groupCountZ };

   if (!groupCountX || !groupCountY || !groupCountZ)
      return;

   dr_a3xx_dispatch(cmd, base, groups, 0);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                            VkDeviceSize offset)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);
   const struct dr_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   const uint32_t none[3] = { 0, 0, 0 };
   uint64_t iova;

   if (!shader)
      return;

   struct dr_a3xx_dispatch_ib *ib = dr_cmd_alloc(cmd, sizeof(*ib), 32, &iova);
   if (!ib)
      return;

   STATIC_ASSERT(REG_A3XX_HLSQ_CL_NDRANGE_0_REG + 1 + 6 ==
                 REG_A3XX_HLSQ_CL_CONTROL_0_REG);
   *ib = (struct dr_a3xx_dispatch_ib) {
      .size_hdr = pm4_pkt0_hdr(REG_A3XX_HLSQ_CL_NDRANGE_0_REG + 1, 6),
      .groups_hdr = pm4_pkt0_hdr(REG_A3XX_HLSQ_CL_KERNEL_GROUP(0), 3),
      .run_hdr = pm4_pkt3_hdr(CP_NOP, 1),
   };

   dr_a3xx_meta_patch_dispatch(cmd, buffer->iova + offset, iova,
                               shader->variant->local_size);
   dr_a3xx_dispatch(cmd, none, none, iova);
}
