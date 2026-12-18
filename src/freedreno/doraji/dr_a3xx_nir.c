/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* a3xx has no descriptors of storage buffers and images: the shaders load,
 * store and do atomics at addresses.  Those and the sizes are in the
 * constants, the accesses past them dropped here.
 */

#include "dr_a3xx.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_format_convert.h"

#include "ir3/ir3_nir.h"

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

static nir_def *
load_image(nir_builder *b, nir_def *index, uint32_t table_dword,
           uint32_t first, uint32_t comps)
{
   return nir_load_const_ir3(b, comps, 32,
                             nir_imul_imm(b, index, DR_A3XX_IMAGE_DW),
                             .base = table_dword + first);
}

/* The places and the sizes of the channels of R11G11B10_FLOAT, and of their
 * mantissas
 */
static const struct {
   uint8_t shift, bits, mantissa;
} r11g11b10[3] = { { 0, 11, 6 }, { 11, 11, 6 }, { 22, 10, 5 } };

/* The conversions from and to the halves take the denormals for zero.  Those
 * of the small floats are fixed point, and no denormals as floats.
 */
static nir_def *
unpack_rgba(nir_builder *b, nir_def *packed, enum pipe_format format)
{
   nir_def *rgba = nir_format_unpack_rgba(b, packed, format);

   if (format != PIPE_FORMAT_R11G11B10_FLOAT)
      return rgba;

   for (uint32_t c = 0; c < 3; c++) {
      const uint32_t m = r11g11b10[c].mantissa;
      nir_def *chan = nir_ubitfield_extract_imm(
         b, packed, r11g11b10[c].shift, r11g11b10[c].bits);
      nir_def *value =
         nir_bcsel(b, nir_ult_imm(b, chan, 1 << m),
                   nir_fmul_imm(b, nir_u2f32(b, chan), ldexp(1.0, -14 - (int)m)),
                   nir_channel(b, rgba, c));
      rgba = nir_vector_insert_imm(b, rgba, value, c);
   }

   return rgba;
}

static nir_def *
pack_rgba(nir_builder *b, enum pipe_format format, nir_def *rgba)
{
   nir_def *packed = nir_format_pack_rgba(b, format, rgba);

   if (format != PIPE_FORMAT_R11G11B10_FLOAT)
      return packed;

   for (uint32_t c = 0; c < 3; c++) {
      const uint32_t m = r11g11b10[c].mantissa;
      nir_def *value = nir_channel(b, rgba, c);
      nir_def *small = nir_iand(b, nir_fgt_imm(b, value, 0.0),
                                nir_flt_imm(b, value, ldexp(1.0, -14)));
      nir_def *chan = nir_f2u32(b, nir_fmul_imm(b, value,
                                                ldexp(1.0, 14 + (int)m)));
      /* zero from the conversion */
      packed = nir_ior(b, packed,
                       nir_bcsel(b, small,
                                 nir_ishl_imm(b, chan, r11g11b10[c].shift),
                                 nir_imm_int(b, 0)));
   }

   return packed;
}

static bool
lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint32_t table = *(const uint32_t *)data;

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
   nir_def *size = load_image(b, index, table, DR_A3XX_IMAGE_WIDTH, 3);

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
      nir_def_replace(&intr->def, nir_u2uN(b, nir_vec(b, comps, n),
                                           intr->def.bit_size));
      return true;
   }

   /* x, then y but in 1D, then the slice */
   const enum pipe_format format = nir_intrinsic_format(intr);
   const uint32_t bytes = util_format_get_blocksize(format);
   nir_def *place = load_image(b, index, table, DR_A3XX_IMAGE_IOVA, 3);
   nir_def *coord = intr->src[1].ssa;
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *inside = nir_ult(b, x, nir_channel(b, size, 0));
   nir_def *addr = nir_iadd(b, nir_channel(b, place, 0),
                            nir_imul_imm(b, x, bytes));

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
      nir_def *value = pack_rgba(b, format, intr->src[3].ssa);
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
      result = unpack_rgba(b, result, format);
      result = nir_trim_vector(b, result, intr->def.num_components);
   }
   nir_def_replace(&intr->def, result);
   return true;
}

/* The storage images to global memory, with table_dword the place of their
 * descriptions in the constants
 */
bool
dr_a3xx_nir_lower_images(nir_shader *nir, uint32_t table_dword)
{
   return nir_shader_intrinsics_pass(nir, lower_image, nir_metadata_none,
                                     &table_dword);
}

/* The loads of the uniform buffers give zero past a buffer, the size of which
 * is at size_dword of the constants.  Those of a known range are left alone in
 * the graphics stages, which have them in the constants.
 */
static bool
check_ubo(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint32_t size_dword = *(const uint32_t *)data;

   if (intr->intrinsic != nir_intrinsic_load_ubo)
      return false;

   if (b->shader->info.stage != MESA_SHADER_COMPUTE &&
       nir_intrinsic_range(intr) != ~0u)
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

/* The addresses of 64 bits vk_meta and the applications have, to those of 32
 * bits
 */
static bool
lower_global(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned addr_src;

   /* the address and the offset as one */
   if (intr->intrinsic == nir_intrinsic_load_global_offset ||
       intr->intrinsic == nir_intrinsic_store_global_offset) {
      const bool load = intr->intrinsic == nir_intrinsic_load_global_offset;

      b->cursor = nir_before_instr(&intr->instr);
      assert(nir_intrinsic_base(intr) == 0);
      nir_def *addr =
         nir_iadd(b, nir_u2u32(b, intr->src[load ? 0 : 1].ssa),
                  nir_ishl_imm(b, nir_u2u32(b, intr->src[load ? 1 : 2].ssa),
                               nir_intrinsic_offset_shift(intr)));
      if (load) {
         nir_def_replace(
            &intr->def,
            nir_load_global(b, intr->def.num_components, intr->def.bit_size,
                            addr, .access = nir_intrinsic_access(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr)));
      } else {
         nir_store_global(b, intr->src[0].ssa, addr,
                          .write_mask = nir_intrinsic_write_mask(intr),
                          .access = nir_intrinsic_access(intr),
                          .align_mul = nir_intrinsic_align_mul(intr),
                          .align_offset = nir_intrinsic_align_offset(intr));
         nir_instr_remove(&intr->instr);
      }
      return true;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
      addr_src = 0;
      break;
   case nir_intrinsic_store_global:
      addr_src = 1;
      break;
   default:
      return false;
   }

   if (intr->intrinsic == nir_intrinsic_load_global_constant)
      intr->intrinsic = nir_intrinsic_load_global;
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

/* The instance of the VFD has VFD_INSTANCEID_OFFSET in it: without it, as from
 * a4xx on
 */
static bool
lower_instance_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *id = nir_isub(b, &intr->def, nir_load_base_instance(b));
   nir_def_rewrite_uses_after(&intr->def, id);
   return true;
}

bool
dr_a3xx_nir_lower_instance_id(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_instance_id,
                                     nir_metadata_control_flow, NULL);
}

/* The size of a texture as its constants have it: a 2D array */
static nir_def *
load_tex_size(nir_builder *b, const nir_tex_instr *of)
{
   const int offset = nir_tex_instr_src_index(of, nir_tex_src_texture_offset);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1 + (offset >= 0));

   tex->op = nir_texop_txs;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->dest_type = nir_type_int32;
   tex->texture_index = of->texture_index;
   tex->texture_non_uniform = of->texture_non_uniform;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   if (offset >= 0) {
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_offset,
                                        of->src[offset].src.ssa);
   }
   nir_def_init(&tex->instr, &tex->def, 3, 32);
   nir_builder_instr_insert(b, &tex->instr);

   return &tex->def;
}

/* a3xx has no gather: the four texels on their own, each at its center, where
 * a linear filter gives it alone.  Those past an edge are as the sampler wraps
 * them, and for a cube of the next face.
 */
static nir_def *
gather_texel(nir_builder *b, const nir_tex_instr *tg4, nir_def *coord)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, tg4->num_srcs + 1);
   uint32_t n = 0;

   tex->op = nir_texop_txl;
   tex->sampler_dim = tg4->sampler_dim;
   tex->is_array = tg4->is_array;
   tex->is_shadow = tg4->is_shadow;
   tex->is_new_style_shadow = tg4->is_new_style_shadow;
   tex->coord_components = tg4->coord_components;
   tex->dest_type = tg4->dest_type;
   tex->texture_index = tg4->texture_index;
   tex->sampler_index = tg4->sampler_index;
   tex->texture_non_uniform = tg4->texture_non_uniform;
   tex->sampler_non_uniform = tg4->sampler_non_uniform;
   for (uint32_t i = 0; i < tg4->num_srcs; i++) {
      const nir_tex_src_type type = tg4->src[i].src_type;
      if (type == nir_tex_src_offset || type == nir_tex_src_lod)
         continue;
      tex->src[n++] = nir_tex_src_for_ssa(
         type, type == nir_tex_src_coord ? coord : tg4->src[i].src.ssa);
   }
   tex->src[n++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
   tex->num_srcs = n;
   nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex),
                tg4->def.bit_size);
   nir_builder_instr_insert(b, &tex->instr);

   return nir_channel(b, &tex->def, tg4->is_shadow ? 0 : tg4->component);
}

static bool
lower_gather(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_tg4)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   const int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int o = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   nir_def *coord = nir_f2f32(b, tex->src[c].src.ssa);
   nir_def *size =
      nir_i2f32(b, nir_trim_vector(b, load_tex_size(b, tex), 2));
   nir_def *uv, *axis[3] = { NULL };

   if (cube) {
      /* the largest of them is the face, and the others are on it */
      nir_def *a = nir_fabs(b, nir_trim_vector(b, coord, 3));
      nir_def *x = nir_channel(b, coord, 0), *y = nir_channel(b, coord, 1);
      nir_def *z = nir_channel(b, coord, 2);
      nir_def *ax = nir_channel(b, a, 0), *ay = nir_channel(b, a, 1);
      nir_def *az = nir_channel(b, a, 2);
      axis[2] = nir_iand(b, nir_fge(b, az, ax), nir_fge(b, az, ay));
      axis[1] = nir_iand(b, nir_inot(b, axis[2]), nir_fge(b, ay, ax));
      axis[0] = nir_inot(b, nir_ior(b, axis[1], axis[2]));

      nir_def *rma = nir_frcp(
         b, nir_bcsel(b, axis[2], az, nir_bcsel(b, axis[1], ay, ax)));
      /* sc and tc of the table of the API */
      nir_def *sc = nir_bcsel(
         b, axis[2], nir_fmul(b, x, nir_fsign(b, z)),
         nir_bcsel(b, axis[1], x, nir_fneg(b, nir_fmul(b, z,
                                                       nir_fsign(b, x)))));
      nir_def *tc = nir_bcsel(b, axis[1], nir_fmul(b, z, nir_fsign(b, y)),
                              nir_fneg(b, y));
      uv = nir_fadd_imm(
         b, nir_fmul_imm(b, nir_fmul(b, nir_vec2(b, sc, tc), rma), 0.5f),
         0.5f);
   } else {
      uv = nir_trim_vector(b, coord, 2);
   }

   const bool rect = tex->sampler_dim == GLSL_SAMPLER_DIM_RECT;
   nir_def *texel = nir_ffloor(
      b, nir_fadd_imm(b, rect ? uv : nir_fmul(b, uv, size), -0.5f));
   nir_def *rsize = nir_frcp(b, size);

   static const int8_t corners[4][2] = { { 0, 1 }, { 1, 1 }, { 1, 0 }, { 0, 0 } };
   nir_def *texels[4];
   for (uint32_t i = 0; i < 4; i++) {
      nir_def *at;

      if (nir_tex_instr_has_explicit_tg4_offsets(tex)) {
         at = nir_fadd(b, texel, nir_imm_vec2(b, tex->tg4_offsets[i][0] + 0.5f,
                                              tex->tg4_offsets[i][1] + 0.5f));
      } else {
         at = nir_fadd(b, texel, nir_imm_vec2(b, corners[i][0] + 0.5f,
                                              corners[i][1] + 0.5f));
         if (o >= 0)
            at = nir_fadd(b, at, nir_i2f32(b, tex->src[o].src.ssa));
      }
      if (!rect)
         at = nir_fmul(b, at, rsize);

      if (cube) {
         /* back to a direction: past an edge the other one grows by as much,
          * which keeps it in the row or the column on the next face
          */
         at = nir_fadd_imm(b, nir_fmul_imm(b, at, 2.0f), -1.0f);
         nir_def *grow = nir_fmax(b, nir_fabs(b, at), nir_imm_float(b, 1.0f));
         nir_def *s = nir_fmul(b, nir_channel(b, at, 0),
                               nir_channel(b, grow, 1));
         nir_def *t = nir_fmul(b, nir_channel(b, at, 1),
                               nir_channel(b, grow, 0));
         nir_def *sign = nir_bcsel(
            b, axis[2], nir_channel(b, coord, 2),
            nir_bcsel(b, axis[1], nir_channel(b, coord, 1),
                      nir_channel(b, coord, 0)));
         nir_def *m = nir_bcsel(b, nir_flt_imm(b, sign, 0.0f),
                                nir_imm_float(b, -1.0f),
                                nir_imm_float(b, 1.0f));
         /* of the next face it is as far from the edge on the other side:
          * 1 - d once divided by the 1 + d it is past by
          */
         nir_def *past = nir_fmax(b, nir_channel(b, grow, 0),
                                  nir_channel(b, grow, 1));
         nir_def *major =
            nir_fmul(b, m, nir_fmul(b, past, nir_fsub_imm(b, 2.0f, past)));
         nir_def *dx = nir_vec3(b, major, nir_fneg(b, t),
                                nir_fneg(b, nir_fmul(b, s, m)));
         nir_def *dy = nir_vec3(b, s, major, nir_fmul(b, t, m));
         nir_def *dz = nir_vec3(b, nir_fmul(b, s, m), nir_fneg(b, t), major);
         at = nir_bcsel(b, axis[2], dz, nir_bcsel(b, axis[1], dy, dx));
      }
      if (tex->is_array) {
         nir_def *layer = nir_channel(b, coord, tex->coord_components - 1);
         at = cube ? nir_vec4(b, nir_channel(b, at, 0), nir_channel(b, at, 1),
                              nir_channel(b, at, 2), layer)
                   : nir_vec3(b, nir_channel(b, at, 0), nir_channel(b, at, 1),
                              layer);
      }
      texels[i] = gather_texel(b, tex, at);
   }

   nir_def_replace(&tex->def, nir_vec(b, texels, 4));
   return true;
}

bool
dr_a3xx_nir_lower_gather(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, lower_gather, nir_metadata_control_flow,
                              NULL);
}

static bool
is_tex_ms(const nir_tex_instr *tex)
{
   return tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
          tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;
}

/* The samples of a texel are one after the other, in tiles of 4x4 texels: as
 * a texture of one sample, 4 times as wide, each row of such a tile is a tile.
 *
 * Of those that are too wide for it each row of tiles is a layer, the tiles of
 * it in rows of DR_A3XX_WIDE_MS_WIDTH texels, see dr_a3xx_wide_ms_descriptor().
 */
static bool
lower_tex_ms(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const uint32_t size_dword = *(const uint32_t *)data;

   if (!is_tex_ms(tex))
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   if (tex->op == nir_texop_texture_samples) {
      nir_def_replace(&tex->def, nir_imm_intN_t(b, 4, tex->def.bit_size));
      return true;
   }
   if (tex->op != nir_texop_txs && tex->op != nir_texop_txf_ms)
      return false;

   const int offset = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   nir_def *size = nir_load_const_ir3(
      b, 1, 32,
      offset >= 0 ? nir_u2u32(b, tex->src[offset].src.ssa) : nir_imm_int(b, 0),
      .base = size_dword + tex->texture_index);
   nir_def *last_x = nir_iand_imm(b, size, DR_A3XX_MS_SIZE_MASK);
   nir_def *last_y = nir_iand_imm(
      b, nir_ushr_imm(b, size, DR_A3XX_MS_SIZE_HEIGHT_SHIFT),
      DR_A3XX_MS_SIZE_MASK);
   nir_def *wide = nir_ine_imm(b, nir_iand_imm(b, size, DR_A3XX_MS_SIZE_WIDE),
                               0);
   /* the rows of tiles of a layer of the image */
   nir_def *tile_rows = nir_imul_imm(
      b, nir_iadd_imm(b, nir_udiv_imm(b, last_y, DR_A3XX_WIDE_MS_ROWS), 1),
      DR_A3XX_WIDE_MS_ROWS / 4);

   if (tex->op == nir_texop_txs) {
      nir_def *comps[3] = {
         nir_iadd_imm(b, last_x, 1),
         nir_iadd_imm(b, last_y, 1),
      };
      if (tex->def.num_components > 2) {
         nir_def *layers = nir_channel(b, load_tex_size(b, tex), 2);
         comps[2] = nir_bcsel(b, wide, nir_udiv(b, layers, tile_rows), layers);
      }
      nir_def_replace(&tex->def,
                      nir_u2uN(b, nir_vec(b, comps, tex->def.num_components),
                               tex->def.bit_size));
      return true;
   }

   const int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *coord = nir_i2i32(b, tex->src[c].src.ssa);
   nir_def *sample =
      nir_i2i32(b, nir_steal_tex_src(tex, nir_tex_src_ms_index));
   nir_def *x = nir_umin(b, nir_channel(b, coord, 0), last_x);
   nir_def *y = nir_umin(b, nir_channel(b, coord, 1), last_y);
   nir_def *layer = tex->is_array ? nir_channel(b, coord, 2)
                                  : nir_imm_int(b, 0);

   /* 16 to a tile of 4x4 texels, then one to a row, then the sample */
   nir_def *sx = nir_ishl_imm(b, nir_iand_imm(b, x, ~3), 2);
   sx = nir_iadd(b, sx, nir_ishl_imm(b, nir_iand_imm(b, y, 3), 2));
   sx = nir_iadd(b, sx, sample);
   nir_def *row = nir_iand_imm(b, x, 3);

   nir_def *wide_x = nir_iand_imm(b, sx, DR_A3XX_WIDE_MS_WIDTH - 1);
   nir_def *wide_y = nir_imul_imm(
      b, nir_udiv_imm(b, sx, DR_A3XX_WIDE_MS_WIDTH), 4);
   nir_def *wide_layer =
      nir_iadd(b, nir_imul(b, layer, tile_rows), nir_ushr_imm(b, y, 2));

   coord = nir_bcsel(
      b, wide, nir_vec3(b, wide_x, nir_iadd(b, wide_y, row), wide_layer),
      nir_vec3(b, sx, nir_iadd(b, nir_iand_imm(b, y, ~3), row), layer));

   const int c2 = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_src_rewrite(&tex->src[c2].src, coord);
   nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_int(b, 0));
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->coord_components = 3;
   return true;
}

/* size_dword: the constants that have the DR_A3XX_VIEW_MS_SIZE of each texture */
bool
dr_a3xx_nir_lower_tex_ms(nir_shader *nir, uint32_t size_dword)
{
   return nir_shader_tex_pass(nir, lower_tex_ms, nir_metadata_control_flow,
                              &size_dword);
}

static bool
has_tex(nir_shader *nir, bool (*is)(const nir_tex_instr *tex))
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                is(nir_instr_as_tex(instr)))
               return true;
         }
      }
   }

   return false;
}

bool
dr_a3xx_nir_has_tex_ms(nir_shader *nir)
{
   return has_tex(nir, is_tex_ms);
}

/* The textureGrad() that can be anisotropic */
static bool
is_tex_grad(const nir_tex_instr *tex)
{
   return tex->op == nir_texop_txd &&
          tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
          nir_alu_type_get_base_type(tex->dest_type) == nir_type_float &&
          nir_tex_instr_src_index(tex, nir_tex_src_projector) < 0 &&
          nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0;
}

static bool
is_tex_lod(const nir_tex_instr *tex)
{
   return tex->op == nir_texop_lod || is_tex_grad(tex);
}

bool
dr_a3xx_nir_has_tex_lod(nir_shader *nir)
{
   return has_tex(nir, is_tex_lod);
}

static nir_def *
load_lod_const(nir_builder *b, const nir_tex_instr *tex,
               nir_tex_src_type type, uint32_t index, uint32_t dwords,
               uint32_t base)
{
   const int offset = nir_tex_instr_src_index(tex, type);

   return nir_load_const_ir3(
      b, 1, 32,
      offset >= 0 ? nir_imul_imm(b, nir_u2u32(b, tex->src[offset].src.ssa),
                                 dwords)
                  : nir_imm_int(b, 0),
      .base = base + index * dwords);
}

/* The size of level 0 of the texture */
static nir_def *
tex_size(nir_builder *b, const nir_tex_instr *tex)
{
   const int t = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   nir_tex_instr *txs = nir_tex_instr_create(b->shader, 1 + (t >= 0));

   txs->op = nir_texop_txs;
   txs->sampler_dim = tex->sampler_dim;
   txs->dest_type = nir_type_int32;
   txs->texture_index = tex->texture_index;
   txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   if (t >= 0) {
      txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_offset,
                                        tex->src[t].src.ssa);
   }
   nir_def_init(&txs->instr, &txs->def, nir_tex_instr_dest_size(txs), 32);
   nir_builder_instr_insert(b, &txs->instr);
   return nir_i2f32(b, &txs->def);
}

/* sam.grad has the gradients of one invocation for all of the quad, so the
 * level is computed, see ir3_finalize_nir(), with which there is no
 * anisotropy: the average of the lookups along the longer gradient, of the
 * level of the shorter one as far as maxAnisotropy allows.
 */
static bool
lower_tex_grad(nir_builder *b, nir_tex_instr *tex,
               const struct dr_a3xx_lod_consts *consts)
{
   const int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *coord = tex->src[c].src.ssa;
   nir_def *d[2], *rho[2];
   nir_def *size = nir_trim_vector(b, tex_size(b, tex), 2);

   for (uint32_t i = 0; i < 2; i++) {
      const int s = nir_tex_instr_src_index(
         tex, i ? nir_tex_src_ddy : nir_tex_src_ddx);
      d[i] = nir_f2f32(b, tex->src[s].src.ssa);
      nir_def *texels = nir_fmul(b, d[i], size);
      rho[i] = nir_fsqrt(b, nir_fdot(b, texels, texels));
   }

   nir_def *samp = load_lod_const(b, tex, nir_tex_src_sampler_offset,
                                  tex->sampler_index, 2, consts->samp_dword);
   nir_def *aniso = nir_ushr_imm(
      b, nir_iand_imm(b, samp, A3XX_TEX_SAMP_0_ANISO__MASK),
      A3XX_TEX_SAMP_0_ANISO__SHIFT);
   /* neither of the filters is when both are of the nearest */
   nir_def *on = nir_ine_imm(
      b, nir_iand_imm(b, samp, A3XX_TEX_SAMP_0_XY_MAG(A3XX_TEX_ANISO) |
                               A3XX_TEX_SAMP_0_XY_MIN(A3XX_TEX_ANISO)), 0);
   nir_def *limit = nir_bcsel(
      b, on, nir_u2f32(b, nir_ishl(b, nir_imm_int(b, 1), aniso)),
      nir_imm_float(b, 1.0f));

   nir_def *x = nir_fge(b, rho[0], rho[1]);
   nir_def *major = nir_bcsel(b, x, d[0], d[1]);
   nir_def *longer = nir_fmax(b, rho[0], rho[1]);
   nir_def *shorter = nir_fmin(b, rho[0], rho[1]);
   /* not more than the texels there are: one when magnified */
   nir_def *count = nir_fceil(
      b, nir_fmin(b, nir_fdiv(b, longer, nir_fmax(b, shorter,
                                                  nir_imm_float(b, 1e-6f))),
                  longer));
   count = nir_fmax(b, nir_fmin(b, count, limit), nir_imm_float(b, 1.0f));
   nir_def *rcp = nir_frcp(b, count);
   nir_def *lod = nir_flog2(b, nir_fmul(b, longer, rcp));

   nir_function_impl *impl = b->impl;
   nir_variable *sum = nir_local_variable_create(
      impl, glsl_vector_type(tex->def.bit_size == 16 ? GLSL_TYPE_FLOAT16
                                                     : GLSL_TYPE_FLOAT,
                             tex->def.num_components), "aniso_sum");
   nir_variable *iter =
      nir_local_variable_create(impl, glsl_float_type(), "aniso_i");
   nir_store_var(b, sum,
                 nir_imm_zero(b, tex->def.num_components, tex->def.bit_size),
                 nir_component_mask(tex->def.num_components));
   nir_store_var(b, iter, nir_imm_float(b, 0.0f), 1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, iter);
      nir_break_if(b, nir_fge(b, i, count));

      nir_def *at = nir_fadd_imm(
         b, nir_fmul(b, nir_fadd_imm(b, i, 0.5f), rcp), -0.5f);
      nir_def *move = nir_f2fN(b, nir_fmul(b, major, at), coord->bit_size);
      nir_def *comps[4];
      for (uint32_t j = 0; j < coord->num_components; j++) {
         comps[j] = nir_channel(b, coord, j);
         if (j < 2)
            comps[j] = nir_fadd(b, comps[j], nir_channel(b, move, j));
      }

      nir_def *moved = nir_vec(b, comps, coord->num_components);

      nir_tex_instr *txl =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      nir_builder_instr_insert(b, &txl->instr);
      txl->op = nir_texop_txl;
      nir_tex_instr_remove_src(
         txl, nir_tex_instr_src_index(txl, nir_tex_src_ddx));
      nir_tex_instr_remove_src(
         txl, nir_tex_instr_src_index(txl, nir_tex_src_ddy));
      nir_src_rewrite(
         &txl->src[nir_tex_instr_src_index(txl, nir_tex_src_coord)].src,
         moved);
      nir_tex_instr_add_src(txl, nir_tex_src_lod, lod);

      nir_store_var(b, sum, nir_fadd(b, nir_load_var(b, sum), &txl->def),
                    nir_component_mask(tex->def.num_components));
      nir_store_var(b, iter, nir_fadd_imm(b, i, 1.0f), 1);
   }
   nir_pop_loop(b, loop);

   nir_def *res = nir_fmul(b, nir_load_var(b, sum),
                           nir_f2fN(b, rcp, tex->def.bit_size));
   nir_def_replace(&tex->def, res);
   return true;
}

/* a3xx has no getlod: from the derivatives, and what the sampler and the
 * texture have, see dr_a3xx_emit_buffers()
 */
static bool
lower_tex_lod(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct dr_a3xx_lod_consts *consts = data;

   if (!is_tex_lod(tex))
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   if (tex->op == nir_texop_txd)
      return lower_tex_grad(b, tex, consts);

   const int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   const uint32_t dims =
      glsl_get_sampler_dim_coordinate_components(tex->sampler_dim);
   nir_def *coord = nir_trim_vector(b, nir_f2f32(b, tex->src[c].src.ssa), dims);
   nir_def *dx = nir_ddx(b, coord), *dy = nir_ddy(b, coord);

   nir_def *size = tex_size(b, tex);

   if (cube) {
      /* the derivatives of s / |m| and t / |m|, of which half is the face */
      nir_def *a = nir_fabs(b, coord);
      nir_def *ax = nir_channel(b, a, 0), *ay = nir_channel(b, a, 1);
      nir_def *az = nir_channel(b, a, 2);
      nir_def *z = nir_iand(b, nir_fge(b, az, ax), nir_fge(b, az, ay));
      nir_def *y = nir_fge(b, ay, ax);
      nir_def *d[2] = { dx, dy }, *v[3] = { coord, dx, dy }, *st[3], *m[3];

      for (uint32_t i = 0; i < 3; i++) {
         nir_def *vx = nir_channel(b, v[i], 0), *vy = nir_channel(b, v[i], 1);
         nir_def *vz = nir_channel(b, v[i], 2);
         st[i] = nir_bcsel(b, z, nir_vec2(b, vx, vy),
                           nir_bcsel(b, y, nir_vec2(b, vx, vz),
                                     nir_vec2(b, vy, vz)));
         m[i] = nir_bcsel(b, z, vz, nir_bcsel(b, y, vy, vx));
      }
      nir_def *rcp = nir_frcp(b, m[0]);
      nir_def *at = nir_fmul(b, st[0], rcp);
      for (uint32_t i = 0; i < 2; i++) {
         d[i] = nir_fmul(b, nir_fsub(b, st[i + 1], nir_fmul(b, at, m[i + 1])),
                         nir_fmul_imm(b, rcp, 0.5f));
      }
      dx = d[0];
      dy = d[1];
   } else {
      size = nir_trim_vector(b, size, dims);
   }

   dx = nir_fmul(b, dx, size);
   dy = nir_fmul(b, dy, size);
   nir_def *lod = nir_fmul_imm(
      b, nir_flog2(b, nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy))),
      0.5f);

   /* A3XX_TEX_SAMP_0, A3XX_TEX_SAMP_1 and the last level */
   nir_def *samp[2];
   for (uint32_t i = 0; i < 2; i++)
      samp[i] = load_lod_const(b, tex, nir_tex_src_sampler_offset,
                               tex->sampler_index, 2, consts->samp_dword + i);
   nir_def *last = load_lod_const(b, tex, nir_tex_src_texture_offset,
                                  tex->texture_index, 1, consts->tex_dword);

   nir_def *bias = nir_ishr_imm(b, nir_ishl_imm(b, samp[1], 21), 21);
   nir_def *min = nir_ushr_imm(b, samp[1], A3XX_TEX_SAMP_1_MIN_LOD__SHIFT);
   nir_def *max = nir_ushr_imm(
      b, nir_iand_imm(b, samp[1], A3XX_TEX_SAMP_1_MAX_LOD__MASK),
      A3XX_TEX_SAMP_1_MAX_LOD__SHIFT);
   lod = nir_fadd(b, lod, nir_fmul_imm(b, nir_i2f32(b, bias), 1.0f / 64.0f));

   nir_def *level = nir_fmax(b, lod, nir_fmul_imm(b, nir_u2f32(b, min),
                                                  1.0f / 64.0f));
   level = nir_fmin(b, level, nir_fmul_imm(b, nir_u2f32(b, max), 1.0f / 64.0f));
   level = nir_fmin(b, nir_fmax(b, level, nir_imm_float(b, 0.0f)),
                    nir_u2f32(b, last));
   nir_def *linear = nir_ine_imm(
      b, nir_iand_imm(b, samp[0], A3XX_TEX_SAMP_0_MIPFILTER_LINEAR), 0);
   level = nir_bcsel(b, linear, level,
                     nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, level, 0.5f)),
                                  -1.0f));

   nir_def_replace(&tex->def,
                   nir_f2fN(b, nir_vec2(b, level, lod), tex->def.bit_size));
   return true;
}

bool
dr_a3xx_nir_lower_tex_lod(nir_shader *nir,
                          const struct dr_a3xx_lod_consts *consts)
{
   const bool progress =
      nir_shader_tex_pass(nir, lower_tex_lod, nir_metadata_none,
                          (void *)consts);

   if (progress)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   return progress;
}

static bool
lower_fetch_sampler(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_txf)
      return false;

   nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
   tex->sampler_index = *(const uint32_t *)data;
   tex->sampler_non_uniform = false;
   return true;
}

/* The levels of a fetch are those the sampler has: one of its own, with all */
bool
dr_a3xx_nir_lower_fetch_sampler(nir_shader *nir, uint32_t sampler)
{
   return nir_shader_tex_pass(nir, lower_fetch_sampler,
                              nir_metadata_control_flow, &sampler);
}

/* The texels of the buffer of a texture */
static nir_def *
load_texel_count(nir_builder *b, const nir_tex_instr *of)
{
   nir_def *size = load_tex_size(b, of);

   /* the full rows, and the last one */
   return nir_iadd(b, nir_imul_imm(b, nir_iadd_imm(
                                         b, nir_channel(b, size, 1), -1),
                                   DR_A3XX_TEXEL_BUFFER_WIDTH),
                   nir_channel(b, size, 2));
}

/* The texel buffers, textures of rows: zero past the last texel */
static bool
lower_tex_buf(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   if (tex->op == nir_texop_txs) {
      nir_def_replace(&tex->def, nir_u2uN(b, load_texel_count(b, tex),
                                          tex->def.bit_size));
      return true;
   }
   if (tex->op != nir_texop_txf)
      return false;

   const int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *index =
      nir_i2i32(b, nir_channel(b, tex->src[c].src.ssa, 0));
   nir_def *inside = nir_ult(b, index, load_texel_count(b, tex));

   index = nir_bcsel(b, inside, index, nir_imm_int(b, 0));
   nir_src_rewrite(
      &tex->src[c].src,
      nir_vec2(b, nir_iand_imm(b, index, DR_A3XX_TEXEL_BUFFER_WIDTH - 1),
               nir_ushr_imm(b, index,
                            util_logbase2(DR_A3XX_TEXEL_BUFFER_WIDTH))));
   tex->coord_components = 2;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   if (nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0)
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_int(b, 0));

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *texel =
      nir_bcsel(b, inside, &tex->def,
                nir_imm_zero(b, tex->def.num_components, tex->def.bit_size));
   nir_def_rewrite_uses_after(&tex->def, texel);
   return true;
}

bool
dr_a3xx_nir_lower_tex_buf(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, lower_tex_buf, nir_metadata_control_flow,
                              NULL);
}

/* Where the samples are, in 1/16 of a pixel off its center, see
 * dr_a3xx_raster_scale()
 */
static const int8_t dr_a3xx_samples[4][2] = {
   { -6, -2 }, { 2, -6 }, { -2, 6 }, { 6, 2 },
};

void
dr_a3xx_sample_offset(uint32_t sample, float offset[2])
{
   for (uint32_t i = 0; i < 2; i++)
      offset[i] = dr_a3xx_samples[sample][i] / 16.0f;
}

/* The coordinates at the center, and what they change by to the next pixel.
 * Those times 1/w, and 1/w, are linear on the screen.
 */
struct barycentric {
   nir_def *ij;
   nir_def *center, *dx, *dy;
};

struct sample_state {
   struct dr_a3xx_sample_options options;
   struct barycentric bary[2];
   nir_def *centroid[2];
   nir_def *inside;
};

/* where all of the quad is */
static const struct barycentric *
get_barycentric(nir_builder *b, struct sample_state *state, bool linear)
{
   struct barycentric *bary = &state->bary[linear];

   if (bary->ij)
      return bary;

   const nir_cursor cursor = b->cursor;
   b->cursor = nir_before_impl(b->impl);

   bary->ij = nir_load_barycentric_pixel(
      b, 32,
      .interp_mode = linear ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH);
   nir_def *w = linear ? nir_imm_float(b, 1.0f)
                       : nir_channel(b, nir_load_frag_coord(b), 3);
   bary->center = nir_vec3(b, nir_fmul(b, nir_channel(b, bary->ij, 0), w),
                           nir_fmul(b, nir_channel(b, bary->ij, 1), w), w);
   bary->dx = nir_ddx(b, bary->center);
   bary->dy = nir_ddy(b, bary->center);

   /* what is at the cursor may be the first instruction */
   b->cursor = cursor;
   return bary;
}

static nir_def *
barycentric_at(nir_builder *b, const struct barycentric *bary, nir_def *offset)
{
   return nir_fadd(
      b, bary->center,
      nir_fadd(b, nir_fmul(b, bary->dx, nir_channel(b, offset, 0)),
               nir_fmul(b, bary->dy, nir_channel(b, offset, 1))));
}

static nir_def *
barycentric_ij(nir_builder *b, nir_def *at)
{
   return nir_fmul(b, nir_trim_vector(b, at, 2),
                   nir_frcp(b, nir_channel(b, at, 2)));
}

/* The least of the coordinates of the three vertices, times the same */
static nir_def *
min_barycentric(nir_builder *b, nir_def *ijw)
{
   nir_def *i = nir_channel(b, ijw, 0), *j = nir_channel(b, ijw, 1);
   nir_def *k = nir_fsub(b, nir_fsub(b, nir_channel(b, ijw, 2), i), j);

   return nir_fmin(b, nir_fmin(b, i, j), k);
}

static nir_def *
imm_sample_offset(nir_builder *b, uint32_t sample)
{
   float offset[2];

   dr_a3xx_sample_offset(sample, offset);
   return nir_imm_vec2(b, offset[0], offset[1]);
}

/* a3xx gives no coordinates at the centroids, whatever is turned on for them:
 * those at the center if it is in the primitive, or at the sample that is the
 * most inside of it.
 */
static nir_def *
get_centroid(nir_builder *b, struct sample_state *state, bool linear)
{
   if (state->centroid[linear])
      return state->centroid[linear];

   const struct barycentric *bary = get_barycentric(b, state, linear);
   const nir_cursor cursor = b->cursor;
   nir_def *best = NULL, *best_inside = NULL;

   b->cursor = nir_after_instr(nir_def_instr(bary->dy));
   for (uint32_t i = 0; i < ARRAY_SIZE(dr_a3xx_samples); i++) {
      nir_def *at = barycentric_at(b, bary, imm_sample_offset(b, i));
      nir_def *inside = min_barycentric(b, at);

      if (!best) {
         best = at;
         best_inside = inside;
         continue;
      }
      nir_def *better = nir_flt(b, best_inside, inside);
      best = nir_bcsel(b, better, at, best);
      best_inside = nir_bcsel(b, better, inside, best_inside);
   }

   state->centroid[linear] =
      nir_bcsel(b, nir_fge_imm(b, min_barycentric(b, bary->center), 0.0f),
                bary->ij, barycentric_ij(b, best));
   b->cursor = cursor;
   return state->centroid[linear];
}

/* The samples that are in the primitive, which a3xx does not tell either */
static nir_def *
build_sample_mask_in(nir_builder *b, struct sample_state *state)
{
   const struct barycentric *bary = get_barycentric(b, state, true);
   nir_def *mask = nir_imm_int(b, 0);

   for (uint32_t i = 0; i < ARRAY_SIZE(dr_a3xx_samples); i++) {
      nir_def *at = barycentric_at(b, bary, imm_sample_offset(b, i));
      mask = nir_bcsel(b, nir_fge_imm(b, min_barycentric(b, at), 0.0f),
                       nir_ior_imm(b, mask, 1u << i), mask);
   }
   /* it is run for one at least */
   mask = nir_bcsel(b, nir_ieq_imm(b, mask, 0), nir_imm_int(b, 0xf), mask);
   /* without those the pipeline has turned off */
   return nir_iand(b, mask, nir_load_const_ir3(
                               b, 1, 32, nir_imm_int(b, 0),
                               .base = state->options.window_dword + 2));
}

static nir_def *
load_sample_const(nir_builder *b, const struct sample_state *state,
                  uint32_t first, uint32_t count)
{
   return nir_load_const_ir3(b, count, 32, nir_imm_int(b, 0),
                             .base = state->options.sample_dword + first);
}

/* Which sample the draw is for, and where that is off the center */
static nir_def *
build_sample_id(nir_builder *b, const struct sample_state *state)
{
   return state->options.per_sample ? load_sample_const(b, state, 0, 1)
                                    : nir_imm_int(b, 0);
}

static nir_def *
build_sample_offset(nir_builder *b, const struct sample_state *state)
{
   return state->options.per_sample ? load_sample_const(b, state, 1, 2)
                                    : nir_imm_vec2(b, 0.0f, 0.0f);
}

static nir_def *
build_offset_of_sample(nir_builder *b, const struct sample_state *state,
                       nir_def *sample)
{
   nir_def *offset = nir_imm_vec2(b, 0.0f, 0.0f);

   if (!state->options.msaa)
      return offset;

   for (uint32_t i = 0; i < ARRAY_SIZE(dr_a3xx_samples); i++)
      offset = nir_bcsel(b, nir_ieq_imm(b, sample, i),
                         imm_sample_offset(b, i), offset);
   return offset;
}

static bool
lower_samples(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct sample_state *state = data;
   const struct dr_a3xx_sample_options *options = &state->options;
   nir_def *result = NULL;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_sample_id:
      result = build_sample_id(b, state);
      break;
   case nir_intrinsic_load_sample_pos:
      result = nir_fadd_imm(b, build_sample_offset(b, state), 0.5f);
      break;
   case nir_intrinsic_load_sample_pos_from_id:
      result = nir_fadd_imm(
         b, build_offset_of_sample(b, state, intr->src[0].ssa), 0.5f);
      break;
   case nir_intrinsic_load_sample_mask_in:
      if (options->per_sample)
         result = nir_ishl(b, nir_imm_int(b, 1), build_sample_id(b, state));
      else if (options->msaa)
         result = build_sample_mask_in(b, state);
      else
         result = nir_imm_int(b, 1);
      break;
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset: {
      const bool linear =
         nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE;
      const bool centroid =
         intr->intrinsic == nir_intrinsic_load_barycentric_centroid;

      if (intr->intrinsic != nir_intrinsic_load_barycentric_at_offset &&
          !options->msaa) {
         result = get_barycentric(b, state, linear)->ij;
         break;
      }
      if (centroid && !options->per_sample) {
         result = get_centroid(b, state, linear);
         break;
      }

      /* run for a sample, the only one it covers is that one */
      nir_def *offset =
         intr->intrinsic == nir_intrinsic_load_barycentric_at_offset
            ? nir_f2f32(b, intr->src[0].ssa) :
         intr->intrinsic == nir_intrinsic_load_barycentric_at_sample
            ? build_offset_of_sample(b, state, intr->src[0].ssa)
            : build_sample_offset(b, state);
      const struct barycentric *bary = get_barycentric(b, state, linear);
      result = barycentric_ij(b, barycentric_at(b, bary, offset));
      break;
   }
   case nir_intrinsic_store_output: {
      if (nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_SAMPLE_MASK)
         return false;

      nir_def *bit = nir_ishl(b, nir_imm_int(b, 1), build_sample_id(b, state));
      nir_demote_if(b, nir_ieq_imm(
         b, nir_iand(b, nir_u2u32(b, intr->src[0].ssa), bit), 0));
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }

   nir_def_replace(&intr->def, result->bit_size == intr->def.bit_size
                                  ? result
                                  : nir_type_convert(
                                       b, result, nir_type_float,
                                       nir_type_float | intr->def.bit_size,
                                       nir_rounding_mode_undef));
   return true;
}

/* The place in the targets, not in the part of them that is drawn to, see
 * dr_a3xx_next_window(), and that of the sample if it is run for each; and
 * the w right
 */
static bool
lower_frag_coord(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct sample_state *state = data;

   if (intr->intrinsic != nir_intrinsic_load_frag_coord)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *coord = &intr->def;
   /* with the 4 samples the w of the hardware is 4 times what it is */
   coord = nir_vector_insert_imm(
      b, coord, nir_fmul_imm(b, nir_channel(b, coord, 3), 0.25), 3);
   if (state->options.per_sample) {
      nir_def *offset = build_sample_offset(b, state);
      nir_def *zw = nir_channels(b, coord, 0xc);
      nir_def *at = nir_fadd(
         b, zw,
         nir_fadd(b, nir_fmul(b, nir_ddx(b, zw), nir_channel(b, offset, 0)),
                  nir_fmul(b, nir_ddy(b, zw), nir_channel(b, offset, 1))));
      nir_def *xy = nir_fadd(b, nir_trim_vector(b, coord, 2), offset);
      coord = nir_vec4(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                       nir_channel(b, at, 0), nir_channel(b, at, 1));
   }
   nir_def *window = nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0),
                                        .base = state->options.window_dword);
   for (uint32_t c = 0; c < 2; c++) {
      coord = nir_vector_insert_imm(
         b, coord,
         nir_fadd(b, nir_channel(b, coord, c), nir_channel(b, window, c)), c);
   }
   nir_def_rewrite_uses_after(&intr->def, coord);
   return true;
}

bool
dr_a3xx_nir_lower_samples(nir_shader *nir,
                          const struct dr_a3xx_sample_options *options)
{
   struct sample_state state = { .options = *options };
   bool progress = false;

   if (options->msaa) {
      progress |= nir_shader_intrinsics_pass(
         nir, lower_frag_coord, nir_metadata_control_flow, &state);
   }
   progress |= nir_shader_intrinsics_pass(nir, lower_samples,
                                          nir_metadata_control_flow, &state);
   nir->info.fs.uses_sample_shading = false;
   return progress;
}

/* Whether a fragment shader is to be run for each sample: a3xx does not, the
 * draws are repeated for each, see dr_a3xx_next_sample().  Those that write a
 * mask of the samples are too, which is not among the outputs of a3xx.
 */
bool
dr_a3xx_nir_per_sample(nir_shader *nir)
{
   /* also what is only declared to use the sample id or position, which the
    * optimizations have removed by now
    */
   if (nir->info.fs.uses_sample_shading)
      return true;

   nir_foreach_shader_in_variable(var, nir) {
      if (var->data.sample)
         return true;
   }
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == FRAG_RESULT_SAMPLE_MASK)
         return true;
   }

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op =
               nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_sample_id ||
                op == nir_intrinsic_load_sample_pos)
               return true;
         }
      }
   }

   return false;
}

/* a3xx clips to planes alone: the distances go to the fragment shader, which
 * drops what is outside, in varyings the API leaves to the driver
 */
#define DR_A3XX_VARYING_SLOT_KILL0 VARYING_SLOT_VAR29

static nir_variable *
create_kill_var(nir_shader *nir, nir_variable_mode mode, uint32_t i,
                uint32_t count)
{
   nir_variable *var = nir_variable_create(
      nir, mode, glsl_vec_type(MIN2(count - i * 4, 4)), "dr_kill");

   var->data.location = DR_A3XX_VARYING_SLOT_KILL0 + i;
   var->data.interpolation = INTERP_MODE_SMOOTH;
   return var;
}

/* The distances to the clip planes, then for those to the cull planes whether
 * the vertex is outside: -1 in all of a primitive that has all of them there
 */
void
dr_a3xx_nir_write_clip(nir_shader *nir, uint32_t clips, uint32_t culls)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *values[8];
   uint32_t count = 0;

   /* merged by now: the cull distances are in the same array of slots, after
    * the clip distances
    */
   for (uint32_t i = 0; i < clips + culls; i++) {
      nir_def *distance = nir_imm_float(&b, 0.0f);

      nir_foreach_shader_out_variable(var, nir) {
         if (var->data.location != VARYING_SLOT_CLIP_DIST0 &&
             var->data.location != VARYING_SLOT_CLIP_DIST1)
            continue;
         const uint32_t first =
            (var->data.location - VARYING_SLOT_CLIP_DIST0) * 4 +
            var->data.location_frac;
         if (i >= first && i < first + glsl_get_length(var->type)) {
            distance = nir_load_array_var_imm(&b, var, i - first);
            break;
         }
      }
      values[count++] =
         i < clips ? distance
                   : nir_bcsel(&b, nir_flt_imm(&b, distance, 0.0f),
                               nir_imm_float(&b, -1.0f),
                               nir_imm_float(&b, 1.0f));
   }

   for (uint32_t i = 0; i * 4 < count; i++) {
      const uint32_t comps = MIN2(count - i * 4, 4);
      nir_store_var(&b, create_kill_var(nir, nir_var_shader_out, i, count),
                    nir_vec(&b, &values[i * 4], comps), BITFIELD_MASK(comps));
   }
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* The hardware takes the window coordinates to 1/16 of a pixel by rounding the
 * positive ones but cutting the fraction off the negative ones: those above or
 * left of the centre of the first pixel with less than half of 1/16 over a
 * whole one end up 1/16 further down or right.  Only those are moved back half
 * of 1/16, which the cut then rounds: the varyings are interpolated from where
 * the vertices are before they are rounded, so the others are left alone.
 * The transform of the viewport is in user clip plane 1, half of 1/16 of a
 * pixel in clip plane 2, see dr_a3xx_emit_snap(): plane 0 shares a vec4 with
 * what is loaded for each draw.
 */
void
dr_a3xx_nir_snap_position(nir_shader *nir)
{
   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_out,
                                      VARYING_SLOT_POS);
   if (!var)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *pos = nir_load_var(&b, var);
   nir_def *xform = nir_load_user_clip_plane(&b, .ucp_id = 1);
   nir_def *step = nir_load_user_clip_plane(&b, .ucp_id = 2);
   nir_def *w = nir_channel(&b, pos, 3);
   /* those behind are clipped */
   nir_def *front = nir_fgt_imm(&b, w, 0.0f);
   nir_def *rcp_w = nir_frcp(&b, w);
   nir_def *xy[2];

   for (uint32_t i = 0; i < 2; i++) {
      nir_def *c = nir_channel(&b, pos, i);
      /* the window coordinate in 1/16 of a pixel, worked out in the order
       * of the hardware: the cut is off for whole ones, and for those with
       * half or more it is what rounding gives too
       */
      nir_def *window =
         nir_fadd(&b, nir_fmul(&b, nir_fmul(&b, c, rcp_w),
                               nir_channel(&b, xform, i * 2)),
                  nir_channel(&b, xform, i * 2 + 1));
      nir_def *q = nir_fmul_imm(&b, window, 16.0f);
      nir_def *frac = nir_ffract(&b, q);
      /* a whole one is left as it is, but for y one divided by w, which the
       * hardware may get just short of the whole one
       */
      nir_def *whole = nir_feq_imm(&b, frac, 0.0f);
      if (i == 1)
         whole = nir_iand(&b, whole, nir_feq_imm(&b, w, 1.0f));
      nir_def *near = nir_fgt_imm(&b, frac, 63.0f / 64.0f);
      nir_def *cut = nir_iand(&b, nir_iand(&b, front, nir_flt_imm(&b, q, 0.0f)),
                              nir_iand(&b, nir_ior(&b, nir_flt_imm(&b, frac, 0.5f), near),
                                       nir_inot(&b, whole)));
      xy[i] = nir_bcsel(&b, cut,
                        nir_fsub(&b, c, nir_fmul(&b, w,
                                                 nir_channel(&b, step, i))),
                        c);
   }
   nir_store_var(&b, var, nir_vec4(&b, xy[0], xy[1], nir_imm_float(&b, 0.0f),
                                   nir_imm_float(&b, 0.0f)), 0x3);
   nir_progress(true, impl, nir_metadata_control_flow);
}

void
dr_a3xx_nir_clip(nir_shader *nir, uint32_t clips, uint32_t culls)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   const uint32_t count = clips + culls;
   nir_def *outside = nir_imm_false(&b);

   for (uint32_t i = 0; i * 4 < count; i++) {
      nir_def *values =
         nir_load_var(&b, create_kill_var(nir, nir_var_shader_in, i, count));

      for (uint32_t c = 0; c < values->num_components; c++) {
         nir_def *value = nir_channel(&b, values, c);
         /* -1 but for what the interpolation loses */
         outside = nir_ior(&b, outside,
                           i * 4 + c < clips ? nir_flt_imm(&b, value, 0.0f)
                                             : nir_fle_imm(&b, value, -0.9999f));
      }
   }
   nir_demote_if(&b, outside);
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* Without clipping a3xx clamps the depth of the vertices, so that of the pixels
 * between them is not that of the primitive: the fragment shader has it from a
 * varying of the driver, the z of the position.
 */
#define DR_A3XX_VARYING_SLOT_Z VARYING_SLOT_VAR28

void
dr_a3xx_nir_write_z(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_variable *pos = nir_find_variable_with_location(
      nir, nir_var_shader_out, VARYING_SLOT_POS);
   nir_variable *z = nir_variable_create(nir, nir_var_shader_out,
                                         glsl_float_type(), "dr_z");

   z->data.location = DR_A3XX_VARYING_SLOT_Z;
   nir_store_var(&b, z, nir_channel(&b, nir_load_var(&b, pos), 2), 0x1);
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* With early_fragment_tests the depth of the shader is ignored, and the GPU
 * hangs when it comes after the tests.
 */
bool
dr_a3xx_nir_drop_early_depth(nir_shader *nir)
{
   bool progress = false;

   if (!nir->info.fs.early_fragment_tests)
      return false;

   nir_foreach_shader_out_variable_safe(var, nir) {
      if (var->data.location == FRAG_RESULT_DEPTH ||
          var->data.location == FRAG_RESULT_STENCIL) {
         var->data.mode = nir_var_shader_temp;
         var->data.location = 0;
         progress = true;
      }
   }
   if (progress)
      nir_fixup_deref_modes(nir);

   return progress;
}

static bool
lower_frag_coord_z(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def *const *z = data;

   if (intr->intrinsic != nir_intrinsic_load_frag_coord ||
       &intr->instr == nir_def_instr(z[1]))
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def_rewrite_uses_after(
      &intr->def, nir_vector_insert_imm(b, &intr->def, z[0], 2));
   return true;
}

/* dword: where in the constants enum dr_a3xx_clamp is */
void
dr_a3xx_nir_clamp_depth(nir_shader *nir, uint32_t dword)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *var = nir_variable_create(nir, nir_var_shader_in,
                                           glsl_float_type(), "dr_z");
   nir_def *clamp[DR_A3XX_CLAMP_DW];

   var->data.location = DR_A3XX_VARYING_SLOT_Z;
   var->data.interpolation = INTERP_MODE_SMOOTH;
   /* that of the sample, if it is run for each */
   var->data.sample = true;

   for (uint32_t i = 0; i < DR_A3XX_CLAMP_DW; i++)
      clamp[i] = nir_load_const_ir3(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = dword + i);

   nir_def *coord = nir_load_frag_coord(&b);
   nir_def *z = nir_fmul(&b, nir_load_var(&b, var), nir_channel(&b, coord, 3));
   z = nir_fadd(&b, nir_fmul(&b, z, clamp[DR_A3XX_CLAMP_SCALE]),
                clamp[DR_A3XX_CLAMP_OFFSET]);
   nir_def *slope = nir_fmax(&b, nir_fabs(&b, nir_ddx(&b, z)),
                             nir_fabs(&b, nir_ddy(&b, z)));
   z = nir_fadd(&b, z, nir_fadd(&b, clamp[DR_A3XX_CLAMP_BIAS],
                                nir_fmul(&b, slope,
                                         clamp[DR_A3XX_CLAMP_SLOPE])));
   z = nir_fmin(&b, nir_fmax(&b, z, clamp[DR_A3XX_CLAMP_MIN]),
                clamp[DR_A3XX_CLAMP_MAX]);

   if (!nir_find_variable_with_location(nir, nir_var_shader_out,
                                        FRAG_RESULT_DEPTH) &&
       !nir->info.fs.early_fragment_tests) {
      nir_variable *depth = nir_variable_create(
         nir, nir_var_shader_out, glsl_float_type(), "dr_depth");
      depth->data.location = FRAG_RESULT_DEPTH;
      b.cursor = nir_after_impl(impl);
      nir_store_var(&b, depth, z, 0x1);
   }
   nir_progress(true, impl, nir_metadata_control_flow);

   nir_def *of[2] = { z, coord };
   nir_shader_intrinsics_pass(nir, lower_frag_coord_z,
                              nir_metadata_control_flow, of);
}

struct big_shared {
   uint32_t iova;
   uint32_t size;
};

static bool
lower_big_shared(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct big_shared *state = data;

   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   const bool load = intr->intrinsic == nir_intrinsic_load_shared;

   b->cursor = nir_before_instr(&intr->instr);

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
      nir_iadd_imm(b, intr->src[load ? 0 : 1].ssa,
                   state->iova + nir_intrinsic_base(intr)),
      nir_imul_imm(b, nir_iand_imm(b, index, DR_A3XX_BIG_SHARED_SLOTS - 1),
                   state->size));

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
 * more has it in memory at iova instead, size bytes for each of the last
 * workgroups: they are run in order, and those of the 4 SPs are not that far
 * from each other.
 *
 * Before nir_lower_compute_system_values().
 */
bool
dr_a3xx_nir_lower_big_shared(nir_shader *nir, uint32_t iova, uint32_t size)
{
   const struct big_shared state = { .iova = iova, .size = size };

   return nir_shader_intrinsics_pass(nir, lower_big_shared,
                                     nir_metadata_control_flow,
                                     (void *)&state);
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

static bool
lower_folded_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint16_t *size = data;

   if (intr->intrinsic != nir_intrinsic_load_local_invocation_id &&
       intr->intrinsic != nir_intrinsic_load_local_invocation_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *hw = nir_load_local_invocation_id(b);
   nir_def *index = nir_iadd(b, nir_channel(b, hw, 0),
                             nir_ishl_imm(b, nir_channel(b, hw, 1), 1));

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

/* A row of invocations fills its quads by half: twice the threads, and a
 * barrier needs room for the registers of all of them.  Have it 2 wide, the
 * ids computed from there.
 *
 * And of a multiple of 16 quads, the invocations past those of the workgroup
 * with nothing to do: HLSQ may never finish a later draw, of any process,
 * unless each SP got a multiple of 16. Which SP gets a workgroup depends on
 * which is done first, so that it can't be made up for after the dispatch. The
 * rule was found by trying sizes; a quad is 4 invocations there whatever the
 * shape of the workgroup, unlike in dr_a3xx_wg_quads().
 *
 * After nir_lower_compute_system_values().
 */
bool
dr_a3xx_nir_fold_workgroup(nir_shader *nir)
{
   uint16_t size[3];

   memcpy(size, nir->info.workgroup_size, sizeof(size));

   const uint32_t count = size[0] * size[1] * size[2];
   const uint32_t hw_count = align(count, 16 * 4);
   if (nir->info.workgroup_size_variable ||
       (count == hw_count &&
        dr_a3xx_wg_quads(size) <= DIV_ROUND_UP(count, 4)))
      return false;

   /* the subgroups are those of the workgroup as it was */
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
      nir_def *hw = nir_load_local_invocation_id(&b);
      nir_def *index = nir_iadd(&b, nir_channel(&b, hw, 0),
                                nir_ishl_imm(&b, nir_channel(&b, hw, 1), 1));
      nir_push_if(&b, nir_ult_imm(&b, index, count));
      nir_cf_reinsert(&body, b.cursor);
      nir_pop_if(&b, NULL);
      nir_progress(true, impl, nir_metadata_none);
   }
   return true;
}

struct ms_outputs {
   const struct dr_a3xx_ms_targets *targets;
   /* the bases of the outputs of the second halves, by location */
   int base[2 * DR_A3XX_MAX_RTS];
   unsigned num_outputs;
   uint32_t holes;
};

static bool
lower_ms_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct ms_outputs *state = data;
   const struct dr_a3xx_ms_targets *targets = state->targets;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   if (io.location < FRAG_RESULT_DATA0 || io.location > FRAG_RESULT_DATA7)
      return false;

   const uint32_t index = io.location - FRAG_RESULT_DATA0;
   const uint32_t target = BITFIELD_BIT(index);

   /* of no attachment, where a second half is */
   if (state->holes & target) {
      nir_instr_remove(&intr->instr);
      return true;
   }
   const bool split = targets->split32 & target;
   if (!split && !(targets->unorm10 & target))
      return false;

   const uint32_t component = nir_intrinsic_component(intr);
   const uint32_t write_mask = nir_intrinsic_write_mask(intr);
   const nir_alu_type type =
      nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));
   nir_def *value = intr->src[0].ssa;
   nir_def *comps[4];
   uint32_t count = 0, mask = 0;
   /* z and w of 128 bits, as x and y */
   const uint32_t half =
      index < DR_A3XX_MAX_RTS && (targets->split128 & target)
         ? targets->half[index] : DR_A3XX_NO_HALF;
   nir_def *high[4];
   uint32_t high_mask = 0;
   for (uint32_t c = 0; half != DR_A3XX_NO_HALF && c < 4; c++)
      high[c] = nir_undef(b, 1, 32);

   b->cursor = nir_before_instr(&intr->instr);
   if (value->bit_size != 32)
      value = nir_convert_to_bit_size(b, value, type, 32);

   for (uint32_t c = 0; c < value->num_components; c++) {
      nir_def *chan = nir_channel(b, value, c);

      if (!split) {
         comps[count++] = nir_fdiv_imm(b, nir_u2f32(b, chan),
                                       component + c == 3 ? 3.0 : 1023.0);
         mask |= write_mask & BITFIELD_BIT(c);
      } else if (component + c < 2) {
         comps[count++] = nir_iand_imm(b, chan, 0xffff);
         comps[count++] = nir_ushr_imm(b, chan, 16);
         mask |= write_mask & BITFIELD_BIT(c) ? 0x3 << c * 2 : 0;
      } else if (half != DR_A3XX_NO_HALF && (write_mask & BITFIELD_BIT(c))) {
         const uint32_t h = (component + c - 2) * 2;
         high[h] = nir_iand_imm(b, chan, 0xffff);
         high[h + 1] = nir_ushr_imm(b, chan, 16);
         high_mask |= 0x3 << h;
      }
   }

   if (high_mask) {
      nir_io_semantics hio = io;
      hio.location = FRAG_RESULT_DATA0 + half;
      hio.medium_precision = false;
      if (state->base[half] < 0)
         state->base[half] = state->num_outputs++;
      nir_store_output(b, nir_vec(b, high, 4), intr->src[1].ssa,
                       .base = state->base[half], .write_mask = high_mask,
                       .component = 0, .src_type = nir_type_uint32,
                       .io_semantics = hio);
   }
   if (!count) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   /* all of the bits are needed */
   io.medium_precision = false;
   nir_store_output(b, nir_vec(b, comps, count), intr->src[1].ssa,
                    .base = nir_intrinsic_base(intr), .write_mask = mask,
                    .component = split ? component * 2 : component,
                    .src_type = split ? nir_type_uint32 : nir_type_float32,
                    .io_semantics = io);
   nir_instr_remove(&intr->instr);
   return true;
}

/* What the RB does not take with samples, see dr_a3xx_ms_output() */
bool
dr_a3xx_nir_ms_outputs(nir_shader *nir,
                       const struct dr_a3xx_ms_targets *targets)
{
   struct ms_outputs state = {
      .targets = targets,
      .base = { -1, -1, -1, -1, -1, -1, -1, -1 },
      .num_outputs = nir->num_outputs,
   };

   u_foreach_bit(i, targets->split128) {
      if (targets->half[i] < DR_A3XX_MAX_RTS)
         state.holes |= BITFIELD_BIT(targets->half[i]);
   }
   if (!targets->split32 && !targets->unorm10)
      return false;

   bool progress = nir_shader_intrinsics_pass(nir, lower_ms_output,
                                              nir_metadata_control_flow, &state);
   nir->num_outputs = state.num_outputs;
   return progress;
}

/* The locations of the attributes of a vertex shader */
uint32_t
dr_a3xx_nir_vertex_locs(nir_shader *nir)
{
   uint32_t locs = 0;

   nir_foreach_shader_in_variable(var, nir) {
      if (var->data.location < VERT_ATTRIB_GENERIC0)
         continue;
      locs |= BITFIELD_RANGE(var->data.location - VERT_ATTRIB_GENERIC0,
                             glsl_count_attribute_slots(var->type, true));
   }

   return locs;
}

/* Component c of an attribute that is in the dwords w from its first byte */
static nir_def *
pull_component(nir_builder *b, nir_def **w, nir_def *fmt, nir_def *scale,
               unsigned c)
{
   static const unsigned sizes[4][4] = {
      { 8, 8, 8, 8 }, { 16, 16, 16, 16 }, { 32, 32, 32, 32 }, { 10, 10, 10, 2 },
   };
   nir_def *kind =
      nir_iand_imm(b, nir_ushr_imm(b, fmt, DR_A3XX_PULL_KIND_SHIFT), 3);
   nir_def *type =
      nir_iand_imm(b, nir_ushr_imm(b, fmt, DR_A3XX_PULL_TYPE_SHIFT), 7);
   nir_def *raw = NULL, *sx = NULL;

   for (int k = 3; k >= 0; k--) {
      const unsigned bits = sizes[k][c];
      nir_def *v;

      switch (k) {
      case 0:
         v = nir_ushr_imm(b, w[0], 8 * c);
         break;
      case 1:
         v = nir_ushr_imm(b, w[c / 2], 16 * (c & 1));
         break;
      case 2:
         v = w[c];
         break;
      default:
         v = nir_ushr_imm(b, w[0], 10 * c);
         break;
      }

      nir_def *u = v, *s = v;
      if (bits < 32) {
         u = nir_iand_imm(b, v, BITFIELD_MASK(bits));
         s = nir_ishr_imm(b, nir_ishl_imm(b, v, 32 - bits), 32 - bits);
      }
      if (!raw) {
         raw = u;
         sx = s;
      } else {
         nir_def *is = nir_ieq_imm(b, kind, k);
         raw = nir_bcsel(b, is, u, raw);
         sx = nir_bcsel(b, is, s, sx);
      }
   }

   nir_def *uf = nir_u2f32(b, raw), *sf = nir_i2f32(b, sx);
   nir_def *flt = nir_bcsel(b, nir_ieq_imm(b, kind, 1),
                            nir_f2f32(b, nir_u2u16(b, raw)), raw);
   nir_def *res = raw;
   res = nir_bcsel(b, nir_ieq_imm(b, type, DR_A3XX_PULL_SINT), sx, res);
   res = nir_bcsel(b, nir_ieq_imm(b, type, DR_A3XX_PULL_FLOAT), flt, res);
   res = nir_bcsel(b, nir_ieq_imm(b, type, DR_A3XX_PULL_USCALED), uf, res);
   res = nir_bcsel(b, nir_ieq_imm(b, type, DR_A3XX_PULL_SSCALED), sf, res);
   res = nir_bcsel(b, nir_ieq_imm(b, type, DR_A3XX_PULL_UNORM),
                   nir_fmul(b, uf, scale), res);
   res = nir_bcsel(b, nir_ieq_imm(b, type, DR_A3XX_PULL_SNORM),
                   nir_fmax(b, nir_fmul(b, sf, scale), nir_imm_float(b, -1.0f)),
                   res);
   return res;
}

struct pull_options {
   uint32_t locs;
   uint32_t dword;
};

static bool
pull_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pull_options *options = data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_src *offset = nir_get_io_offset_src(intr);
   if (sem.location < VERT_ATTRIB_GENERIC0 || !nir_src_is_const(*offset))
      return false;
   const unsigned loc =
      sem.location - VERT_ATTRIB_GENERIC0 + nir_src_as_uint(*offset);
   if (!(options->locs & BITFIELD_BIT(loc)))
      return false;
   const unsigned entry =
      options->dword +
      util_bitcount(options->locs & BITFIELD_MASK(loc)) * DR_A3XX_PULL_DW;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *e = nir_load_const_ir3(b, 4, 32, zero, .base = entry);
   nir_def *e2 = nir_load_const_ir3(b, 4, 32, zero, .base = entry + 4);
   nir_def *fmt = nir_channel(b, e, 3);
   nir_def *on = nir_test_mask(b, fmt, DR_A3XX_PULL_ON);

   nir_push_if(b, on);

   nir_def *index =
      nir_iadd(b, nir_load_vertex_id_zero_base(b), nir_load_first_vertex(b));
   nir_def *inside = nir_ult(b, index, nir_channel(b, e, 2));
   nir_def *addr = nir_iadd(b, nir_channel(b, e, 0),
                            nir_imul(b, index, nir_channel(b, e, 1)));
   nir_def *lo = nir_iand_imm(b, addr, 3);
   nir_def *base = nir_iand_imm(b, addr, ~3u);
   /* the dwords the attribute is in, none past the buffer */
   nir_def *dwords = nir_bcsel(
      b, inside,
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, lo, 3), nir_channel(b, e2, 0)),
                   2),
      zero);

   nir_def *d[5];
   for (unsigned k = 0; k < 5; k++) {
      nir_push_if(b, nir_ult(b, nir_imm_int(b, k), dwords));
      nir_def *v = nir_load_global(b, 1, 32, nir_iadd_imm(b, base, 4 * k),
                                   .access = ACCESS_NON_WRITEABLE,
                                   .align_mul = 4);
      nir_pop_if(b, NULL);
      d[k] = nir_if_phi(b, v, zero);
   }

   /* from the first byte */
   nir_def *shift = nir_ishl_imm(b, lo, 3);
   nir_def *aligned = nir_ieq_imm(b, lo, 0);
   nir_def *w[4];
   for (unsigned k = 0; k < 4; k++) {
      w[k] = nir_bcsel(
         b, aligned, d[k],
         nir_ior(b, nir_ushr(b, d[k], shift),
                 nir_ishl(b, d[k + 1], nir_isub_imm(b, 32, shift))));
   }

   nir_def *comps[4];
   for (unsigned c = 0; c < 4; c++)
      comps[c] = pull_component(b, w, fmt, nir_channel(b, e2, c == 3 ? 2 : 1), c);

   nir_def *bgra = nir_test_mask(b, fmt, DR_A3XX_PULL_BGRA);
   nir_def *red = comps[0];
   comps[0] = nir_bcsel(b, bgra, comps[2], red);
   comps[2] = nir_bcsel(b, bgra, red, comps[2]);

   /* those the format has not as (0, 0, 0, 1) */
   nir_def *type =
      nir_iand_imm(b, nir_ushr_imm(b, fmt, DR_A3XX_PULL_TYPE_SHIFT), 7);
   nir_def *integer = nir_uge_imm(b, type, DR_A3XX_PULL_UINT);
   integer = nir_iand(b, integer, nir_ilt_imm(b, type, DR_A3XX_PULL_FLOAT));
   nir_def *one = nir_bcsel(b, integer, nir_imm_int(b, 1), nir_imm_float(b, 1.0f));
   nir_def *count = nir_iand_imm(b, fmt, 7);
   for (unsigned c = 0; c < 4; c++) {
      comps[c] = nir_bcsel(b, nir_ult(b, nir_imm_int(b, c), count), comps[c],
                           c == 3 ? one : zero);
   }
   nir_def *pulled = nir_vec(b, comps, 4);

   nir_pop_if(b, NULL);
   pulled = nir_if_phi(b, pulled, nir_imm_zero(b, 4, 32));

   const unsigned comp = nir_intrinsic_component(intr);
   nir_def *res = nir_channels(b, pulled,
                               BITFIELD_MASK(intr->def.num_components) << comp);
   if (intr->def.bit_size == 16) {
      res = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) ==
                  nir_type_float
               ? nir_f2f16(b, res)
               : nir_u2u16(b, res);
   }
   res = nir_bcsel(b, on, res, &intr->def);
   /* the blocks are new: all the uses but that of the select */
   nir_def_rewrite_uses(&intr->def, res);
   nir_src_rewrite(&nir_def_as_alu(res)->src[2].src, &intr->def);
   return true;
}

bool
dr_a3xx_nir_pull_vertices(nir_shader *nir, uint32_t locs, uint32_t dword)
{
   const struct pull_options options = { .locs = locs, .dword = dword };

   return nir_shader_intrinsics_pass(nir, pull_input, nir_metadata_none,
                                     (void *)&options);
}
