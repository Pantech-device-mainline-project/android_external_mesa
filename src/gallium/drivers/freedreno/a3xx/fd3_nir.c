/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What a3xx has no state for and the shaders do themselves */

#include "fd3_nir.h"

#include "nir.h"
#include "nir_builder.h"

#include "ir3/ir3_nir.h"

/* a3xx has no state of storage buffers: they are global memory, and the
 * constants at table_vec4 have the address and the size of each
 */
static bool
lower_ssbo(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint32_t table_vec4 = *(const uint32_t *)data;
   unsigned index_src;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      index_src = 0;
      break;
   case nir_intrinsic_store_ssbo:
      index_src = 1;
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *buffer =
      nir_load_const_ir3(b, FD3_SSBO_DW, 32,
                         nir_imul_imm(b, intr->src[index_src].ssa,
                                      FD3_SSBO_DW),
                         .base = table_vec4 * 4);
   nir_def *size = nir_channel(b, buffer, 1);

   if (intr->intrinsic == nir_intrinsic_get_ssbo_size) {
      nir_def_replace(&intr->def, size);
      return true;
   }

   const bool store = intr->intrinsic == nir_intrinsic_store_ssbo;
   const unsigned bit_size =
      store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
   const unsigned bytes =
      (store ? nir_src_num_components(intr->src[0])
             : intr->def.num_components) * bit_size / 8;

   nir_def *offset = intr->src[index_src + 1].ssa;
   nir_def *addr = nir_iadd(b, nir_channel(b, buffer, 0), offset);
   /* nothing is there to keep an access in the buffer otherwise */
   nir_def *inside =
      nir_iand(b, nir_uge_imm(b, size, bytes),
               nir_uge(b, nir_iadd_imm(b, size, -(int64_t)bytes), offset));

   nir_def *zero = store ? NULL :
      nir_imm_zero(b, intr->def.num_components, bit_size);

   nir_push_if(b, inside);

   nir_def *result = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
      result = nir_load_global(b, intr->def.num_components, bit_size, addr,
                               .access = nir_intrinsic_access(intr),
                               .align_mul = nir_intrinsic_align_mul(intr),
                               .align_offset =
                                  nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_store_ssbo:
      nir_store_global(b, intr->src[0].ssa, addr,
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .access = nir_intrinsic_access(intr),
                       .align_mul = nir_intrinsic_align_mul(intr),
                       .align_offset = nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_ssbo_atomic:
      result = nir_global_atomic(b, bit_size, addr, intr->src[2].ssa,
                                 .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   default:
      result =
         nir_global_atomic_swap(b, bit_size, addr, intr->src[2].ssa,
                                intr->src[3].ssa,
                                .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   }

   nir_pop_if(b, NULL);

   if (result) {
      nir_def_replace(&intr->def, nir_if_phi(b, result, zero));
   } else {
      nir_instr_remove(&intr->instr);
   }

   return true;
}

bool
fd3_nir_lower_ssbos(nir_shader *nir, uint32_t table_vec4)
{
   return nir_shader_intrinsics_pass(nir, lower_ssbo, nir_metadata_none,
                                     &table_vec4);
}

static nir_def *
folded_index(nir_builder *b)
{
   nir_def *hw = nir_load_local_invocation_id(b);

   return nir_iadd(b, nir_channel(b, hw, 0),
                   nir_ishl_imm(b, nir_channel(b, hw, 1), 1));
}

static bool
lower_folded_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint16_t *size = data;

   if (intr->intrinsic != nir_intrinsic_load_local_invocation_id &&
       intr->intrinsic != nir_intrinsic_load_local_invocation_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *index = folded_index(b);

   if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
      nir_def *id[3];
      uint32_t left = size[0] * size[1] * size[2];

      for (uint32_t i = 0; i < 3; i++) {
         left /= size[i];
         id[i] = left > 1 ? nir_umod_imm(b, index, size[i]) : index;
         index = left > 1 ? nir_udiv_imm(b, index, size[i]) : nir_imm_int(b, 0);
      }
      index = nir_vec(b, id, 3);
   }

   nir_def_replace(&intr->def, index);
   return true;
}

/* The hardware fills the quads of a row of invocations by half, and HLSQ may
 * never finish a later draw unless each SP got a multiple of 16 quads of 4
 * invocations.  The workgroup is given to it 2 wide and of such a multiple,
 * the ids of the shader computed from those, and the invocations past its
 * size do nothing.
 *
 * After nir_lower_compute_system_values().
 */
bool
fd3_nir_fold_workgroup(nir_shader *nir)
{
   uint16_t size[3];

   memcpy(size, nir->info.workgroup_size, sizeof(size));

   const uint32_t count = size[0] * size[1] * size[2];
   const uint32_t hw_count = align(count, 16 * 4);
   const uint32_t quads =
      DIV_ROUND_UP(size[0], 2) * DIV_ROUND_UP(size[1], 2) * size[2];
   if (nir->info.workgroup_size_variable ||
       (count == hw_count && quads <= DIV_ROUND_UP(count, 4)))
      return false;

   ir3_nir_lower_subgroups_of_one(nir);
   nir_shader_intrinsics_pass(nir, lower_folded_id, nir_metadata_control_flow,
                              size);
   nir->info.workgroup_size[0] = 2;
   nir->info.workgroup_size[1] = hw_count / 2;
   nir->info.workgroup_size[2] = 1;

   if (count < hw_count) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_cf_list body;

      nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_push_if(&b, nir_ult_imm(&b, folded_index(&b), count));
      nir_cf_reinsert(&body, b.cursor);
      nir_pop_if(&b, NULL);
      nir_progress(true, impl, nir_metadata_none);
   }
   return true;
}
