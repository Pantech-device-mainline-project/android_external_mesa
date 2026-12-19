/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What a3xx has no state for and the shaders do themselves */

#include "fd3_nir.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_format_convert.h"

#include "util/format/u_format.h"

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
load_image(nir_builder *b, nir_def *index, uint32_t table_vec4, uint32_t first)
{
   return nir_load_const_ir3(b, 3, 32, nir_imul_imm(b, index, FD3_IMAGE_DW),
                             .base = table_vec4 * 4 + FD3_IMAGE_BASE_DW +
                                     first);
}

/* a3xx has no state of storage images either: global memory as the storage
 * buffers, the texels packed and unpacked here
 */
static bool
lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint32_t table_vec4 = *(const uint32_t *)data;

   switch (intr->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_samples:
      break;
   default:
      return false;
   }

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool is_1d = dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_BUF;
   const bool slices = dim == GLSL_SAMPLER_DIM_3D ||
                       dim == GLSL_SAMPLER_DIM_CUBE ||
                       nir_intrinsic_image_array(intr);

   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_image_samples) {
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 1, intr->def.bit_size));
      return true;
   }

   nir_def *index = intr->src[0].ssa;
   nir_def *size = load_image(b, index, table_vec4, FD3_IMAGE_WIDTH);

   if (intr->intrinsic == nir_intrinsic_image_size) {
      nir_def *comps[3];
      uint32_t n = 0;

      comps[n++] = nir_channel(b, size, 0);
      if (!is_1d)
         comps[n++] = nir_channel(b, size, 1);
      if (dim == GLSL_SAMPLER_DIM_3D)
         comps[n++] = nir_channel(b, size, 2);
      else if (nir_intrinsic_image_array(intr))
         comps[n++] = dim == GLSL_SAMPLER_DIM_CUBE
                         ? nir_udiv_imm(b, nir_channel(b, size, 2), 6)
                         : nir_channel(b, size, 2);
      assert(n == intr->def.num_components);
      nir_def_replace(&intr->def,
                      nir_u2uN(b, nir_vec(b, comps, n), intr->def.bit_size));
      return true;
   }

   /* x, then y but in 1D, then the slice */
   const enum pipe_format format = nir_intrinsic_format(intr);
   const uint32_t bytes = util_format_get_blocksize(format);
   nir_def *place = load_image(b, index, table_vec4, FD3_IMAGE_IOVA);
   nir_def *coord = intr->src[1].ssa;
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *inside = nir_ult(b, x, nir_channel(b, size, 0));
   nir_def *addr =
      nir_iadd(b, nir_channel(b, place, 0), nir_imul_imm(b, x, bytes));

   assert(format != PIPE_FORMAT_NONE);

   if (!is_1d) {
      nir_def *y = nir_channel(b, coord, 1);
      inside = nir_iand(b, inside, nir_ult(b, y, nir_channel(b, size, 1)));
      addr = nir_iadd(b, addr, nir_imul(b, y, nir_channel(b, place, 1)));
   }
   if (slices) {
      nir_def *z = nir_channel(b, coord, is_1d ? 1 : 2);
      inside = nir_iand(b, inside, nir_ult(b, z, nir_channel(b, size, 2)));
      addr = nir_iadd(b, addr, nir_imul(b, z, nir_channel(b, place, 2)));
   }

   const uint32_t bits = MIN2(bytes, 4) * 8;
   const uint32_t comps = bytes * 8 / bits;
   nir_def *result = NULL, *zero = NULL;

   if (intr->intrinsic == nir_intrinsic_image_load) {
      /* what is outside is as a texel of zeroes */
      zero = nir_imm_zero(b, comps, 32);
   } else if (intr->intrinsic != nir_intrinsic_image_store) {
      zero = nir_imm_zero(b, 1, 32);
   }

   nir_if *nif = nir_push_if(b, inside);
   switch (intr->intrinsic) {
   case nir_intrinsic_image_load:
      result = nir_u2u32(b, nir_load_global(b, comps, bits, addr,
                                            .access =
                                               nir_intrinsic_access(intr) &
                                               ~ACCESS_CAN_REORDER,
                                            .align_mul = bytes));
      break;
   case nir_intrinsic_image_store: {
      nir_def *value = nir_format_pack_rgba(b, format, intr->src[3].ssa);
      nir_store_global(b, nir_u2uN(b, nir_trim_vector(b, value, comps), bits),
                       addr, .access = nir_intrinsic_access(intr),
                       .align_mul = bytes);
      break;
   }
   case nir_intrinsic_image_atomic:
      result = nir_global_atomic(b, 32, addr, intr->src[3].ssa,
                                 .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   default:
      result =
         nir_global_atomic_swap(b, 32, addr, intr->src[3].ssa,
                                intr->src[4].ssa,
                                .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   }
   nir_pop_if(b, nif);

   if (!result) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   result = nir_if_phi(b, result, zero);
   if (intr->intrinsic == nir_intrinsic_image_load) {
      result = nir_format_unpack_rgba(b, result, format);
      result = nir_trim_vector(b, result, intr->def.num_components);
   }
   nir_def_replace(&intr->def, result);
   return true;
}

bool
fd3_nir_lower_images(nir_shader *nir, uint32_t table_vec4)
{
   return nir_shader_intrinsics_pass(nir, lower_image, nir_metadata_none,
                                     &table_vec4);
}

static bool
has_shared_atomics(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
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

/* the atomics are of the memory of the hardware only */
bool
fd3_nir_needs_big_shared(nir_shader *nir)
{
   return nir->info.stage == MESA_SHADER_COMPUTE &&
          nir->info.shared_size > FD3_LOCAL_MEM_SIZE &&
          !has_shared_atomics(nir);
}

static bool
lower_big_shared(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint32_t table_vec4 = *(const uint32_t *)data;

   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   const bool load = intr->intrinsic == nir_intrinsic_load_shared;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *base =
      nir_load_const_ir3(b, 1, 32,
                         nir_imm_int(b, FD3_BIG_SHARED_ENTRY * FD3_SSBO_DW),
                         .base = table_vec4 * 4);
   nir_def *id = nir_load_workgroup_id(b);
   nir_def *count = nir_load_num_workgroups(b);
   nir_def *index = nir_iadd(
      b, nir_channel(b, id, 0),
      nir_imul(b, nir_channel(b, count, 0),
               nir_iadd(b, nir_channel(b, id, 1),
                        nir_imul(b, nir_channel(b, count, 1),
                                 nir_channel(b, id, 2)))));
   nir_def *addr = nir_iadd(
      b,
      nir_iadd(b, base,
               nir_iadd_imm(b, intr->src[load ? 0 : 1].ssa,
                            nir_intrinsic_base(intr))),
      nir_imul_imm(b, nir_iand_imm(b, index, FD3_BIG_SHARED_SLOTS - 1),
                   FD3_MAX_SHARED_SIZE));

   if (load) {
      nir_def_replace(&intr->def,
                      nir_load_global(b, intr->def.num_components,
                                      intr->def.bit_size, addr,
                                      .align_mul = 4));
   } else {
      nir_store_global(b, intr->src[0].ssa, addr,
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .align_mul = 4);
      nir_instr_remove(&intr->instr);
   }
   return true;
}

/* The shared memory of a workgroup in the hardware is 8 KiB.  One that needs
 * more has it in a buffer instead, FD3_MAX_SHARED_SIZE bytes for each of the
 * last workgroups: they are run in order, and those of the 4 SPs are not that
 * far from each other.
 *
 * Before nir_lower_compute_system_values().
 */
bool
fd3_nir_lower_big_shared(nir_shader *nir, uint32_t table_vec4)
{
   return nir_shader_intrinsics_pass(nir, lower_big_shared,
                                     nir_metadata_control_flow, &table_vec4);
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
