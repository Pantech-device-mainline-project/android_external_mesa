/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* a3xx has no descriptors of storage buffers: the shaders load, store and do
 * atomics at addresses.  Those and the sizes are in the constants, the
 * accesses past a buffer dropped here.
 */

#include "dr_a3xx.h"

#include "nir.h"
#include "nir_builder.h"

static nir_def *
load_table(nir_builder *b, nir_def *index, uint32_t table_vec4)
{
   if (b->shader->info.stage == MESA_SHADER_VERTEX)
      index = nir_iadd_imm(b, index, -DR_VS_STORAGE_BASE);

   return nir_load_const_ir3(b, DR_A3XX_SSBO_DW, 32,
                             nir_imul_imm(b, index, DR_A3XX_SSBO_DW),
                             .base = table_vec4 * 4);
}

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

   nir_def *buffer = load_table(b, intr->src[index_src].ssa, table_vec4);
   nir_def *size = nir_channel(b, buffer, 1);

   if (intr->intrinsic == nir_intrinsic_get_ssbo_size) {
      nir_def_replace(&intr->def, size);
      return true;
   }

   const bool store = intr->intrinsic == nir_intrinsic_store_ssbo;
   const unsigned bit_size =
      store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
   const unsigned bytes =
      (store ? nir_src_num_components(intr->src[0]) :
               intr->def.num_components) * bit_size / 8;

   nir_def *offset = intr->src[index_src + 1].ssa;
   nir_def *addr = nir_iadd(b, nir_channel(b, buffer, 0), offset);
   nir_def *inside =
      nir_iand(b, nir_uge_imm(b, size, bytes),
               nir_uge(b, nir_iadd_imm(b, size, -(int64_t)bytes), offset));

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
      /* zero past the buffer */
      nir_def *zero;
      nir_if *nif = nir_cf_node_as_if(
         nir_cf_node_prev(&nir_cursor_current_block(b->cursor)->cf_node));
      b->cursor = nir_after_cf_list(&nif->else_list);
      zero = nir_imm_zero(b, result->num_components, result->bit_size);
      b->cursor = nir_after_cf_node(&nif->cf_node);
      nir_def_replace(&intr->def, nir_if_phi(b, result, zero));
   } else {
      nir_instr_remove(&intr->instr);
   }

   return true;
}

/* The storage buffers to global memory, with table_vec4 the place of their
 * addresses and sizes
 */
bool
dr_a3xx_nir_lower_ssbos(nir_shader *nir, uint32_t table_vec4)
{
   return nir_shader_intrinsics_pass(nir, lower_ssbo, nir_metadata_none,
                                     &table_vec4);
}

/* The loads of the uniform buffers give zero past a buffer, the size of which
 * is at size_dword of the constants.  Of compute shaders, which have no range
 * of a uniform buffer in the constants.
 */
static bool
check_ubo(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint32_t size_dword = *(const uint32_t *)data;

   if (intr->intrinsic != nir_intrinsic_load_ubo)
      return false;

   const unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *offset = intr->src[1].ssa;
   nir_def *size = nir_load_const_ir3(b, 1, 32, intr->src[0].ssa,
                                      .base = size_dword);
   nir_def *inside =
      nir_iand(b, nir_uge_imm(b, size, bytes),
               nir_uge(b, nir_iadd_imm(b, size, -(int64_t)bytes), offset));

   /* the start of the buffer is there to read whatever its size is */
   nir_src_rewrite(&intr->src[1],
                   nir_bcsel(b, inside, offset, nir_imm_int(b, 0)));
   nir_intrinsic_set_range_base(intr, 0);
   nir_intrinsic_set_range(intr, ~0);

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *result =
      nir_bcsel(b, inside, &intr->def,
                nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
   nir_def_rewrite_uses_after(&intr->def, result);
   return true;
}

bool
dr_a3xx_nir_check_ubos(nir_shader *nir, uint32_t size_dword)
{
   return nir_shader_intrinsics_pass(nir, check_ubo,
                                     nir_metadata_control_flow, &size_dword);
}

/* The addresses of 64 bits vk_meta has, to those of 32 bits */
static bool
lower_global(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned addr_src;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
      addr_src = 0;
      break;
   case nir_intrinsic_store_global:
      addr_src = 1;
      break;
   default:
      return false;
   }

   if (nir_src_bit_size(intr->src[addr_src]) == 32)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[addr_src],
                   nir_u2u32(b, intr->src[addr_src].ssa));
   return true;
}

bool
dr_a3xx_nir_lower_global(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_global,
                                     nir_metadata_control_flow, NULL);
}

bool
dr_a3xx_nir_has_shared_atomics(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op =
               nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_shared_atomic ||
                op == nir_intrinsic_shared_atomic_swap)
               return true;
         }
      }
   }

   return false;
}
