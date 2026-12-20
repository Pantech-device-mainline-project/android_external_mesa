/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The dispatches of a3xx, as the OpenCL blob has them: the compute shader in
 * the place of the fragment shader, the registers of the draws in a compute
 * pass, and CP_RUN_OPENCL
 */

#include "pipe/p_state.h"

#include "freedreno_resource.h"

#include "fd3_compute.h"
#include "fd3_nir.h"
#include "fd3_context.h"
#include "fd3_emit.h"
#include "fd3_program.h"

/* Constants past those of the shader for what the hardware writes at the
 * start of each workgroup and the shader does not read
 */
#define FD3_CS_SCRATCH_VEC4 6

/* A register as CP_SET_CONSTANT names it */
#define CP_SET_CONSTANT_0_REG(reg) ((0x4 << 16) | ((reg) - 0x2000))

/* What downstream leaves in the register after a dispatch, 0x1e000050 */
#define FD3_HLSQ_CONTROL_0_END                                               \
   (A3XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(FOUR_QUADS) |                       \
    A3XX_HLSQ_CONTROL_0_REG_FSSUPERTHREADENABLE |                            \
    A3XX_HLSQ_CONTROL_0_REG_FSONLYTEX |                                      \
    A3XX_HLSQ_CONTROL_0_REG_CHUNKDISABLE |                                   \
    A3XX_HLSQ_CONTROL_0_REG_CONSTMODE(1) |                                   \
    A3XX_HLSQ_CONTROL_0_REG_LAZYUPDATEDISABLE)

static void
emit_reg(struct fd_ringbuffer *ring, uint32_t reg, uint32_t value)
{
   OUT_PKT0(ring, reg, 1);
   OUT_RING(ring, value);
}

/* three dwords each */
static uint32_t
cs_scratch(uint32_t *next)
{
   const uint32_t reg = *next;

   *next += 3;
   return reg;
}

/* The constant of a driver param of count dwords if the shader has it */
static uint32_t
cs_param(const struct ir3_shader_variant *v, uint32_t *next, uint32_t param,
         uint32_t count)
{
   const struct ir3_const_allocation *alloc =
      &ir3_const_state(v)->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS];
   const uint32_t reg = alloc->offset_vec4 * 4 + param;

   if (param + count <= alloc->size_vec4 * 4 && reg + count <= v->constlen * 4)
      return reg;

   return cs_scratch(next);
}

static void
fd3_launch_grid(struct fd_context *ctx,
                const struct pipe_grid_info *info) assert_dt
{
   static const struct ir3_shader_key key; /* static is implicitly zeroed */
   struct ir3_shader *shader = ir3_get_shader(ctx->compute);
   struct fd_ringbuffer *ring = ctx->batch->draw;
   const struct ir3_shader_variant *v;

   v = ir3_shader_variant(shader, key, false, &ctx->debug);
   if (!v)
      return;

   /* the indirect groups are read back in fd_launch_grid() */
   assert(!info->indirect);

   const bool shared_atomics = fd3_nir_has_shared_atomics(shader->nir);

   const struct ir3_info *si = &v->info;
   const uint16_t *local = v->local_size;
   const uint32_t *groups = info->grid;
   const enum a3xx_threadsize thrsz =
      si->double_threadsize ? FOUR_QUADS : TWO_QUADS;
   const uint32_t constlen = v->constlen + FD3_CS_SCRATCH_VEC4;
   /* the instructions loaded ahead, those that fit */
   const bool buffer = v->instrlen <= 128;
   const uint32_t instrlen = buffer ? v->instrlen : 256;

   /* CP_RUN_OPENCL hangs after constants loaded from memory that no draw used */
   OUT_PKT3(ring, CP_EVENT_WRITE, 1);
   OUT_RING(ring, HLSQ_FLUSH);

   /* The first dispatch after draws hangs unless a context register is written
    * and waited for before the compute mode is turned on.
    */
   OUT_WFI(ring);
   emit_reg(ring, REG_A3XX_HLSQ_CONTROL_0_REG, FD3_HLSQ_CONTROL_0_END);
   OUT_WFI(ring);

   OUT_PKT0(ring, REG_A3XX_UCHE_CACHE_INVALIDATE0_REG, 2);
   OUT_RING(ring, 0);
   OUT_RING(ring, A3XX_UCHE_CACHE_INVALIDATE1_REG_OPCODE(INVALIDATE) |
                     A3XX_UCHE_CACHE_INVALIDATE1_REG_ENTIRE_CACHE);

   emit_reg(ring, REG_A3XX_RB_MSAA_CONTROL, A3XX_RB_MSAA_CONTROL_DISABLE);
   emit_reg(ring, REG_A3XX_RB_DEPTH_CONTROL, 0);
   OUT_PKT0(ring, REG_A3XX_RB_MODE_CONTROL, 2);
   OUT_RING(ring, A3XX_RB_MODE_CONTROL_GMEM_BYPASS |
                     A3XX_RB_MODE_CONTROL_RENDER_MODE(RB_COMPUTE_PASS));
   OUT_RING(ring, 0); /* RB_RENDER_CONTROL */
   emit_reg(ring, REG_A3XX_GRAS_SC_CONTROL,
            A3XX_GRAS_SC_CONTROL_RENDER_MODE(RB_COMPUTE_PASS));
   for (uint32_t i = 0; i < 4; i++)
      emit_reg(ring, REG_A3XX_RB_MRT_CONTROL(i), 0);

   OUT_PKT0(ring, REG_A3XX_HLSQ_CONTROL_0_REG, 2);
   OUT_RING(ring, A3XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(thrsz) |
                     A3XX_HLSQ_CONTROL_0_REG_COMPUTEMODE |
                     A3XX_HLSQ_CONTROL_0_REG_FSONLYTEX |
                     A3XX_HLSQ_CONTROL_0_REG_CHUNKDISABLE |
                     A3XX_HLSQ_CONTROL_0_REG_SPCONSTFULLUPDATE |
                     A3XX_HLSQ_CONTROL_0_REG_TPFULLUPDATE |
                     A3XX_HLSQ_CONTROL_0_REG_SINGLECONTEXT);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A3XX_HLSQ_FS_CONTROL_REG, 3);
   OUT_RING(ring, A3XX_HLSQ_FS_CONTROL_REG_CONSTLENGTH(constlen) |
                     A3XX_HLSQ_FS_CONTROL_REG_CONSTSTARTOFFSET(0) |
                     A3XX_HLSQ_FS_CONTROL_REG_INSTRLENGTH(instrlen));
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);

   uint32_t next = v->constlen * 4;
   const uint32_t work_group_id =
      cs_param(v, &next, IR3_DP_CS(workgroup_id_x), 3);
   const uint32_t work_dim = cs_param(v, &next, IR3_DP_CS(work_dim), 1);
   const uint32_t local_group_size =
      cs_param(v, &next, IR3_DP_CS(local_group_size_x), 3);
   const uint32_t num_work_groups =
      cs_param(v, &next, IR3_DP_CS(num_work_groups_x), 3);
   const uint32_t unused0 = cs_scratch(&next);
   const uint32_t unused1 = cs_scratch(&next);
   const uint32_t first_invocation = cs_scratch(&next);
   assert(next <= constlen * 4);

   /* the sizes themselves, not one less as from a4xx on */
   OUT_PKT0(ring, REG_A3XX_HLSQ_CL_NDRANGE_0_REG, 9);
   OUT_RING(ring, A3XX_HLSQ_CL_NDRANGE_0_REG_WORKDIM(3) |
                     A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE0(local[0]) |
                     A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE1(local[1]) |
                     A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE2(local[2]));
   for (uint32_t i = 0; i < 3; i++) {
      OUT_RING(ring, local[i] * groups[i]);
      OUT_RING(ring, 0);
   }
   OUT_RING(ring, A3XX_HLSQ_CL_CONTROL_0_REG_WGIDCONSTID(work_group_id) |
                     A3XX_HLSQ_CL_CONTROL_0_REG_KERNELDIMCONSTID(work_dim) |
                     A3XX_HLSQ_CL_CONTROL_0_REG_LOCALIDREGID(
                        ir3_find_sysval_regid(
                           v, SYSTEM_VALUE_LOCAL_INVOCATION_ID)));
   OUT_RING(ring, A3XX_HLSQ_CL_CONTROL_1_REG_UNK0CONSTID(unused0) |
                     A3XX_HLSQ_CL_CONTROL_1_REG_WORKGROUPSIZECONSTID(
                        local_group_size) |
                     COND(shared_atomics,
                          A3XX_HLSQ_CL_CONTROL_1_REG_LOCALATOMICS));

   OUT_PKT0(ring, REG_A3XX_HLSQ_CL_KERNEL_CONST_REG, 4);
   OUT_RING(ring, A3XX_HLSQ_CL_KERNEL_CONST_REG_UNK0CONSTID(unused1) |
                     A3XX_HLSQ_CL_KERNEL_CONST_REG_NUMWGCONSTID(
                        num_work_groups));
   for (uint32_t i = 0; i < 3; i++)
      OUT_RING(ring, groups[i]);
   emit_reg(ring, REG_A3XX_HLSQ_CL_WG_OFFSET_REG,
            A3XX_HLSQ_CL_WG_OFFSET_REG_WGOFFSETCONSTID(first_invocation));

   emit_reg(ring, REG_A3XX_SP_SP_CTRL_REG, A3XX_SP_SP_CTRL_REG_SLEEPMODE(1));
   OUT_PKT0(ring, REG_A3XX_SP_FS_CTRL_REG0, 2);
   OUT_RING(ring,
            A3XX_SP_FS_CTRL_REG0_THREADMODE(MULTI) |
               A3XX_SP_FS_CTRL_REG0_INSTRBUFFERMODE(buffer ? BUFFER : CACHE) |
               A3XX_SP_FS_CTRL_REG0_CACHEINVALID |
               A3XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(si->max_half_reg + 1) |
               A3XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(si->max_reg + 1) |
               A3XX_SP_FS_CTRL_REG0_THREADSIZE(thrsz) |
               COND(shared_atomics, A3XX_SP_FS_CTRL_REG0_SUPERTHREADMODE) |
               A3XX_SP_FS_CTRL_REG0_COMPUTEMODE |
               A3XX_SP_FS_CTRL_REG0_LENGTH(instrlen));
   OUT_RING(ring, A3XX_SP_FS_CTRL_REG1_CONSTLENGTH(constlen) |
                     A3XX_SP_FS_CTRL_REG1_CONSTMAXID(constlen - 1) |
                     A3XX_SP_FS_CTRL_REG1_INITIALOUTSTANDING(3));

   OUT_PKT0(ring, REG_A3XX_SP_FS_OBJ_OFFSET_REG, 2);
   OUT_RING(ring, 0);
   OUT_RELOC(ring, v->bo, 0, 7, 0); /* SP_FS_OBJ_START_REG */
   fd3_emit_pvtmem(ctx, ring, v, REG_A3XX_SP_FS_PVT_MEM_PARAM);
   emit_reg(ring, REG_A3XX_SP_FS_OUTPUT_REG, 0);
   emit_reg(ring, REG_A3XX_SP_FS_LENGTH_REG, v->instrlen);

   fd3_emit_cs_state(ctx, ring, v, info);

   if (buffer) {
      /* In the packet itself as the blob: the GPU hangs in CP_RUN_OPENCL
       * after a load from memory.
       */
      const uint32_t dwords = v->instrlen * 8;

      OUT_PKT3(ring, CP_LOAD_STATE, 2 + dwords);
      OUT_RING(ring, CP_LOAD_STATE_0_DST_OFF(0) |
                        CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                        CP_LOAD_STATE_0_STATE_BLOCK(SB_FRAG_SHADER) |
                        CP_LOAD_STATE_0_NUM_UNIT(v->instrlen));
      OUT_RING(ring, CP_LOAD_STATE_1_STATE_TYPE(ST_SHADER) |
                        CP_LOAD_STATE_1_EXT_SRC_ADDR(0));
      for (uint32_t i = 0; i < dwords; i++)
         OUT_RING(ring, v->bin[i]);
   }

   OUT_PKT3(ring, CP_RUN_OPENCL, 1);
   OUT_RING(ring, 0);
   OUT_WFI(ring);

   /* Out of the compute mode, as downstream ends its dispatches: with it left
    * on, the first dispatch of the next submit may hang.
    */
   emit_reg(ring, REG_A3XX_HLSQ_CL_CONTROL_0_REG, 0);
   OUT_WFI(ring);
   emit_reg(ring, REG_A3XX_HLSQ_CONTROL_0_REG,
            FD3_HLSQ_CONTROL_0_END | A3XX_HLSQ_CONTROL_0_REG_COMPUTEMODE);
   OUT_WFI(ring);
   OUT_PKT3(ring, CP_SET_CONSTANT, 2);
   OUT_RING(ring, CP_SET_CONSTANT_0_REG(REG_A3XX_HLSQ_CONTROL_0_REG));
   OUT_RING(ring, FD3_HLSQ_CONTROL_0_END);
   OUT_WFI(ring);

   /* the draws have these registers otherwise */
   fd_context_all_dirty(ctx);
}

void
fd3_compute_init(struct pipe_context *pctx) disable_thread_safety_analysis
{
   struct fd_context *ctx = fd_context(pctx);

   ctx->launch_grid = fd3_launch_grid;
   pctx->create_compute_state = ir3_shader_compute_state_create;
   pctx->delete_compute_state = ir3_shader_state_delete;
}
