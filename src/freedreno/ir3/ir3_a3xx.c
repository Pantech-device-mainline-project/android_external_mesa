/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* a3xx has no storage descriptors: the buffers are read and written at their
 * addresses, of 32 bits, with ldg, stg and the global atomics.  The driver
 * lowers the storage buffers to global memory.
 */

/* the global atomics are those of a6xx */
#define GPU 600

#include "ir3_context.h"
#include "ir3_nir.h"

#include "nir_builder.h"

/* src[] = { address } */
static void
emit_intrinsic_load_global(struct ir3_context *ctx, nir_intrinsic_instr *intr,
                           struct ir3_instruction **dst)
{
   struct ir3_builder *b = &ctx->build;
   const unsigned ncomp = intr->num_components;

   compile_assert(ctx, intr->intrinsic == nir_intrinsic_load_global);
   compile_assert(ctx, intr->def.bit_size == 32);

   struct ir3_instruction *addr = ir3_get_src(ctx, &intr->src[0])[0];
   struct ir3_instruction *load =
      ir3_LDG(b, addr, 0, create_immed(b, 0), 0, create_immed(b, ncomp), 0);

   load->cat6.type = TYPE_U32;
   load->dsts[0]->wrmask = MASK(ncomp);
   load->barrier_class = IR3_BARRIER_BUFFER_R;
   load->barrier_conflict = IR3_BARRIER_BUFFER_W;

   ir3_split_dest(b, dst, load, 0, ncomp);
}

/* src[] = { value, address } */
static void
emit_intrinsic_store_global(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   const unsigned ncomp = nir_intrinsic_src_components(intr, 0);

   compile_assert(ctx, intr->intrinsic == nir_intrinsic_store_global);
   compile_assert(ctx, nir_src_bit_size(intr->src[0]) == 32);

   struct ir3_instruction *addr = ir3_get_src(ctx, &intr->src[1])[0];
   struct ir3_instruction *value =
      ir3_create_collect(b, ir3_get_src(ctx, &intr->src[0]), ncomp);
   struct ir3_instruction *stg =
      ir3_STG(b, addr, 0, create_immed(b, 0), 0, value, 0,
              create_immed(b, ncomp), 0);

   stg->cat6.type = TYPE_U32;
   stg->cat6.iim_val = 1;
   stg->barrier_class = IR3_BARRIER_BUFFER_W;
   stg->barrier_conflict = IR3_BARRIER_BUFFER_R | IR3_BARRIER_BUFFER_W;

   array_insert(ctx->block, ctx->block->keeps, stg);
}

/* src[] = { address, data } or { address, compare, data } */
static struct ir3_instruction *
emit_intrinsic_atomic_global(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   const type_t type =
      nir_atomic_op_type(op) == nir_type_int ? TYPE_S32 : TYPE_U32;
   struct ir3_instruction *addr = ir3_get_src(ctx, &intr->src[0])[0];
   struct ir3_instruction *data = ir3_get_src(ctx, &intr->src[1])[0];
   struct ir3_instruction *atomic;

   switch (op) {
   case nir_atomic_op_iadd:
      atomic = ir3_ATOMIC_G_ADD(b, addr, 0, data, 0);
      break;
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
      atomic = ir3_ATOMIC_G_MIN(b, addr, 0, data, 0);
      break;
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
      atomic = ir3_ATOMIC_G_MAX(b, addr, 0, data, 0);
      break;
   case nir_atomic_op_iand:
      atomic = ir3_ATOMIC_G_AND(b, addr, 0, data, 0);
      break;
   case nir_atomic_op_ior:
      atomic = ir3_ATOMIC_G_OR(b, addr, 0, data, 0);
      break;
   case nir_atomic_op_ixor:
      atomic = ir3_ATOMIC_G_XOR(b, addr, 0, data, 0);
      break;
   case nir_atomic_op_xchg:
      atomic = ir3_ATOMIC_G_XCHG(b, addr, 0, data, 0);
      break;
   case nir_atomic_op_cmpxchg:
      /* the new value, then what it is compared with */
      data = ir3_collect(b, ir3_get_src(ctx, &intr->src[2])[0], data);
      atomic = ir3_ATOMIC_G_CMPXCHG(b, addr, 0, data, 0);
      break;
   default:
      UNREACHABLE("Unknown global atomic op");
   }

   atomic->cat6.iim_val = 1;
   atomic->cat6.d = 1;
   atomic->cat6.type = type;
   atomic->barrier_class = IR3_BARRIER_BUFFER_W;
   atomic->barrier_conflict = IR3_BARRIER_BUFFER_R | IR3_BARRIER_BUFFER_W;

   /* even if nothing consume the result, we can't DCE the instruction: */
   array_insert(ctx->block, ctx->block->keeps, atomic);

   return atomic;
}

const struct ir3_context_funcs ir3_a3xx_funcs = {
   .emit_intrinsic_load_global = emit_intrinsic_load_global,
   .emit_intrinsic_store_global = emit_intrinsic_store_global,
   .emit_intrinsic_atomic_global = emit_intrinsic_atomic_global,
};

/* The atomics of the shared memory, one invocation of a quad at a time: as
 * the blob has them, which it does not do for those of the global memory
 */
static bool
lower_shared_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_shared_atomic &&
       intr->intrinsic != nir_intrinsic_shared_atomic_swap)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *id = nir_load_local_invocation_id(b);
   nir_def *quad =
      nir_ior(b, nir_iand_imm(b, nir_channel(b, id, 0), 1),
              nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, id, 1), 1), 1));
   nir_def *result = nir_undef(b, 1, intr->def.bit_size);

   for (unsigned i = 0; i < 4; i++) {
      nir_push_if(b, nir_ieq_imm(b, quad, i));
      nir_instr *clone = nir_instr_clone(b->shader, &intr->instr);
      nir_builder_instr_insert(b, clone);
      nir_pop_if(b, NULL);
      result = nir_if_phi(b, &nir_instr_as_intrinsic(clone)->def, result);
   }

   nir_def_replace(&intr->def, result);
   return true;
}

bool
ir3_a3xx_nir_lower_shared_atomics(nir_shader *shader)
{
   return nir_shader_intrinsics_pass(shader, lower_shared_atomic,
                                     nir_metadata_none, NULL);
}
