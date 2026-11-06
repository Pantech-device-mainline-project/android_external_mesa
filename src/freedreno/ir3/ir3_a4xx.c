/*
 * Copyright © 2017-2018 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

/* 500 gets us LDIB but doesn't change any other a4xx instructions */
#define GPU 500

#include "ir3_context.h"
#include "ir3_image.h"

/* SSBO data is available at this CB address, addressed like regular consts
 * containing the following data in each vec4:
 *
 * [ base address, pitch, array_pitch, cpp ]
 *
 * These mirror the values uploaded to A4XX_SSBO_0 state. For A5XX, these are
 * uploaded manually by the driver.
 */
#define A4XX_SSBO_CB_BASE(i) (0x700 + ((i) << 2))

/*
 * Handlers for instructions changed/added in a4xx:
 */

/* Convert byte offset to address of appropriate width for GPU */
static struct ir3_instruction *
byte_offset_to_address(struct ir3_context *ctx,
      nir_src *ssbo,
      struct ir3_instruction *byte_offset)
{
   struct ir3_builder *b = &ctx->build;

   if (ctx->compiler->gen == 4) {
      uint32_t index = nir_src_as_uint(*ssbo);
      unsigned cb = A4XX_SSBO_CB_BASE(index);
      byte_offset = ir3_ADD_U(b, create_uniform(b, cb), 0, byte_offset, 0);
   }

   if (ctx->compiler->is_64bit) {
      return ir3_collect(b, byte_offset, create_immed(b, 0));
   } else {
      return byte_offset;
   }
}

/* src[] = { buffer_index, offset }. No const_index */
static void
emit_intrinsic_load_ssbo(struct ir3_context *ctx, nir_intrinsic_instr *intr,
                         struct ir3_instruction **dst)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *ldgb, *src0, *src1, *byte_offset, *offset;

   struct ir3_instruction *ssbo = ir3_ssbo_to_ibo(ctx, intr->src[0]);

   byte_offset = ir3_get_src(ctx, &intr->src[1])[0];
   offset = ir3_get_src(ctx, &intr->src[2])[0];

   /* src0 is uvec2(offset*4, 0), src1 is offset.. nir already *= 4: */
   src0 = byte_offset_to_address(ctx, &intr->src[0], byte_offset);
   src1 = offset;

   ldgb = ir3_LDGB(b, ssbo, 0, src0, 0, src1, 0);
   ldgb->dsts[0]->wrmask = MASK(intr->num_components);
   ldgb->cat6.iim_val = intr->num_components;
   ldgb->cat6.d = 4;
   ldgb->cat6.type = TYPE_U32;
   ldgb->barrier_class = IR3_BARRIER_BUFFER_R;
   ldgb->barrier_conflict = IR3_BARRIER_BUFFER_W;

   ir3_split_dest(b, dst, ldgb, 0, intr->num_components);
}

/* src[] = { value, block_index, offset }. const_index[] = { write_mask } */
static void
emit_intrinsic_store_ssbo(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *stgb, *src0, *src1, *src2, *byte_offset, *offset;
   unsigned wrmask = nir_intrinsic_write_mask(intr);
   unsigned ncomp = ffs(~wrmask) - 1;

   assert(wrmask == BITFIELD_MASK(intr->num_components));

   struct ir3_instruction *ssbo = ir3_ssbo_to_ibo(ctx, intr->src[1]);

   byte_offset = ir3_get_src(ctx, &intr->src[2])[0];
   offset = ir3_get_src(ctx, &intr->src[3])[0];

   /* src0 is value, src1 is offset, src2 is uvec2(offset*4, 0)..
    * nir already *= 4:
    */
   src0 = ir3_create_collect(b, ir3_get_src(ctx, &intr->src[0]), ncomp);
   src1 = offset;
   src2 = byte_offset_to_address(ctx, &intr->src[1], byte_offset);

   stgb = ir3_STGB(b, ssbo, 0, src0, 0, src1, 0, src2, 0);
   stgb->cat6.iim_val = ncomp;
   stgb->cat6.d = 4;
   stgb->cat6.type = TYPE_U32;
   stgb->barrier_class = IR3_BARRIER_BUFFER_W;
   stgb->barrier_conflict = IR3_BARRIER_BUFFER_R | IR3_BARRIER_BUFFER_W;

   array_insert(ctx->block, ctx->block->keeps, stgb);
}

static struct ir3_instruction *
emit_atomic(struct ir3_builder *b, nir_atomic_op op, struct ir3_instruction *bo,
            struct ir3_instruction *data, struct ir3_instruction *offset,
            struct ir3_instruction *byte_offset)
{
   switch (op) {
   case nir_atomic_op_iadd:
      return ir3_ATOMIC_S_ADD(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_imin:
      return ir3_ATOMIC_S_MIN(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_umin:
      return ir3_ATOMIC_S_MIN(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_imax:
      return ir3_ATOMIC_S_MAX(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_umax:
      return ir3_ATOMIC_S_MAX(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_iand:
      return ir3_ATOMIC_S_AND(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_ior:
      return ir3_ATOMIC_S_OR(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_ixor:
      return ir3_ATOMIC_S_XOR(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_xchg:
      return ir3_ATOMIC_S_XCHG(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   case nir_atomic_op_cmpxchg:
      return ir3_ATOMIC_S_CMPXCHG(b, bo, 0, data, 0, offset, 0, byte_offset, 0);
   default:
      UNREACHABLE("boo");
   }
}

/*
 * SSBO atomic intrinsics
 *
 * All of the SSBO atomic memory operations read a value from memory,
 * compute a new value using one of the operations below, write the new
 * value to memory, and return the original value read.
 *
 * All operations take 3 sources except CompSwap that takes 4. These
 * sources represent:
 *
 * 0: The SSBO buffer index.
 * 1: The byte offset into the SSBO buffer of the variable that the atomic
 *    operation will operate on.
 * 2: The data parameter to the atomic function (i.e. the value to add
 *    in, etc).
 * 3: CompSwap: the second data parameter.
 *    Non-CompSwap: The dword offset into the SSBO buffer variable.
 * 4: CompSwap: The dword offset into the SSBO buffer variable.
 *
 * We use custom ssbo_*_ir3 intrinsics generated by ir3_nir_lower_io_offsets()
 * so we can have the dword offset generated in NIR.
 */
static struct ir3_instruction *
emit_intrinsic_atomic_ssbo(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   type_t type = nir_atomic_op_type(op) == nir_type_int ? TYPE_S32 : TYPE_U32;

   struct ir3_instruction *ssbo = ir3_ssbo_to_ibo(ctx, intr->src[0]);

   struct ir3_instruction *data = ir3_get_src(ctx, &intr->src[2])[0];
   /* 64b byte offset */
   struct ir3_instruction *byte_offset =
      byte_offset_to_address(ctx, &intr->src[0], ir3_get_src(ctx, &intr->src[1])[0]);
   /* dword offset for everything but cmpxchg */
   struct ir3_instruction *src3 = ir3_get_src(ctx, &intr->src[3])[0];

   if (op == nir_atomic_op_cmpxchg) {
      /* for cmpxchg, src0 is [ui]vec2(data, compare): */
      data = ir3_collect(b, src3, data);
      src3 = ir3_get_src(ctx, &intr->src[4])[0];
   }

   struct ir3_instruction *atomic =
      emit_atomic(b, op, ssbo, data, src3, byte_offset);

   atomic->cat6.iim_val = 1;
   atomic->cat6.d = 4;
   atomic->cat6.type = type;
   atomic->barrier_class = IR3_BARRIER_BUFFER_W;
   atomic->barrier_conflict = IR3_BARRIER_BUFFER_R | IR3_BARRIER_BUFFER_W;

   /* a5xx returns the old value in the register of the dword offset, as
    * the blob has it (see emit_intrinsic_atomic_shared())
    */
   if (ctx->compiler->gen == 5)
      ir3_reg_tie(atomic->dsts[0], atomic->srcs[2]);

   /* even if nothing consume the result, we can't DCE the instruction: */
   array_insert(ctx->block, ctx->block->keeps, atomic);

   return atomic;
}

static struct ir3_instruction *
get_image_offset(struct ir3_context *ctx, const nir_intrinsic_instr *instr,
                 struct ir3_instruction *const *coords, bool byteoff)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *offset;
   unsigned index = nir_src_as_uint(instr->src[0]);
   unsigned ncoords = ir3_get_image_coords(instr, NULL);

   /* to calculate the byte offset (yes, uggg) we need (up to) three
    * const values to know the bytes per pixel, and y and z stride:
    */
   unsigned cb;
   if (ctx->compiler->gen > 4) {
      const struct ir3_const_state *const_state = ir3_const_state(ctx->so);
      assert(const_state->image_dims.mask & (1 << index));

      cb = ir3_const_reg(const_state, IR3_CONST_ALLOC_IMAGE_DIMS, 0) +
         const_state->image_dims.off[index];
   } else {
      index += ctx->s->info.num_ssbos;
      cb = A4XX_SSBO_CB_BASE(index);
   }

   /* offset = coords.x * bytes_per_pixel: */
   if (ctx->compiler->gen == 4)
      offset = ir3_MUL_S24(b, coords[0], 0, create_uniform(b, cb + 3), 0);
   else
      offset = ir3_MUL_S24(b, coords[0], 0, create_uniform(b, cb + 0), 0);
   if (ncoords > 1) {
      /* offset += coords.y * y_pitch: (where y_pitch is the layer_size from
       * .z for 1D arrays.)
       */
      uint32_t pitch_index =
         nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_1D ? 2 : 1;
      offset =
         ir3_MAD_S24(b, create_uniform(b, cb + pitch_index), 0, coords[1], 0, offset, 0);
   }
   if (ncoords > 2) {
      /* offset += coords.z * z_pitch: */
      offset =
         ir3_MAD_S24(b, create_uniform(b, cb + 2), 0, coords[2], 0, offset, 0);
   }

   /* a4xx: must add in the base address: */
   if (ctx->compiler->gen == 4)
      offset = ir3_ADD_U(b, offset, 0, create_uniform(b, cb + 0), 0);

   if (!byteoff) {
      /* Some cases, like atomics, seem to use dword offset instead
       * of byte offsets.. blob just puts an extra shr.b in there
       * in those cases:
       */
      offset = ir3_SHR_B(b, offset, 0, create_immed(b, 2), 0);
   }

   if (ctx->compiler->is_64bit)
      return ir3_collect(b, offset, create_immed(b, 0));
   else
      return offset;
}

/* src[] = { deref, coord, sample_index }. const_index[] = {} */
static void
emit_intrinsic_load_image(struct ir3_context *ctx, nir_intrinsic_instr *intr,
                          struct ir3_instruction **dst)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *const *coords = ir3_get_src(ctx, &intr->src[1]);
   struct ir3_instruction *ibo = ir3_image_to_ibo(ctx, intr->src[0]);
   struct ir3_instruction *offset = get_image_offset(ctx, intr, coords, true);
   unsigned ncoords = ir3_get_image_coords(intr, NULL);
   unsigned ncomp =
      ir3_get_num_components_for_image_format(nir_intrinsic_format(intr));

   struct ir3_instruction *ldib;
   /* At least A420 does not have LDIB. Use LDGB and perform conversion
    * ourselves.
    *
    * TODO: Actually do the conversion. ES 3.1 only requires this for
    * single-component 32-bit types anyways.
    */
   if (ctx->compiler->gen > 4) {
      ldib = ir3_LDIB(
            b, ibo, 0, offset, 0, ir3_create_collect(b, coords, ncoords), 0);
   } else {
      ldib = ir3_LDGB(
            b, ibo, 0, offset, 0, ir3_create_collect(b, coords, ncoords), 0);
      switch (nir_intrinsic_format(intr)) {
      case PIPE_FORMAT_R32_UINT:
      case PIPE_FORMAT_R32_SINT:
      case PIPE_FORMAT_R32_FLOAT:
         break;
      default:
         /* For some reason even more 32-bit components don't work. */
         assert(0);
         break;
      }
   }
   ldib->dsts[0]->wrmask = MASK(intr->num_components);
   /* a5xx: LDIB writes the four components of the texel whatever is asked
    * of it (the blob always has it load four): a load of one component, as
    * those of imageAtomicLoad() are, wrote over the three registers after
    * its own.
    */
   if (ctx->compiler->gen == 5)
      ldib->dsts[0]->wrmask = MASK(4);
   ldib->cat6.iim_val = ncomp;
   ldib->cat6.d = ncoords;
   ldib->cat6.type = ir3_get_type_for_image_intrinsic(intr);
   ldib->cat6.typed = true;
   ldib->barrier_class = IR3_BARRIER_IMAGE_R;
   ldib->barrier_conflict = IR3_BARRIER_IMAGE_W;

   ir3_split_dest(b, dst, ldib, 0, intr->num_components);
}

/* src[] = { index, coord, sample_index, value }. const_index[] = {} */
static void
emit_intrinsic_store_image(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *stib, *offset;
   struct ir3_instruction *const *value = ir3_get_src(ctx, &intr->src[3]);
   struct ir3_instruction *const *coords = ir3_get_src(ctx, &intr->src[1]);
   struct ir3_instruction *ibo = ir3_image_to_ibo(ctx, intr->src[0]);
   unsigned ncoords = ir3_get_image_coords(intr, NULL);
   unsigned ncomp =
      ir3_get_num_components_for_image_format(nir_intrinsic_format(intr));

   /* src0 is value
    * src1 is coords
    * src2 is 64b byte offset
    */

   offset = get_image_offset(ctx, intr, coords, true);

   /* NOTE: stib seems to take byte offset, but stgb.typed can be used
    * too and takes a dword offset.. not quite sure yet why blob uses
    * one over the other in various cases.
    */

   stib = ir3_STIB(b, ibo, 0, ir3_create_collect(b, value, ncomp), 0,
                   ir3_create_collect(b, coords, ncoords), 0, offset, 0);
   stib->cat6.iim_val = ncomp;
   stib->cat6.d = ncoords;
   stib->cat6.type = ir3_get_type_for_image_intrinsic(intr);
   stib->cat6.typed = true;
   stib->barrier_class = IR3_BARRIER_IMAGE_W;
   stib->barrier_conflict = IR3_BARRIER_IMAGE_R | IR3_BARRIER_IMAGE_W;

   array_insert(ctx->block, ctx->block->keeps, stib);
}

/* src[] = { deref, coord, sample_index, value, compare }. const_index[] = {} */
static struct ir3_instruction *
emit_intrinsic_atomic_image(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *atomic, *src0, *src1, *src2;
   struct ir3_instruction *const *coords = ir3_get_src(ctx, &intr->src[1]);
   struct ir3_instruction *image = ir3_image_to_ibo(ctx, intr->src[0]);
   unsigned ncoords = ir3_get_image_coords(intr, NULL);
   nir_atomic_op op = nir_intrinsic_atomic_op(intr);

   /* src0 is value (or uvec2(value, compare))
    * src1 is coords
    * src2 is 64b byte offset
    */
   src0 = ir3_get_src(ctx, &intr->src[3])[0];
   src1 = ir3_create_collect(b, coords, ncoords);
   src2 = get_image_offset(ctx, intr, coords, ctx->compiler->gen == 4);

   if (op == nir_atomic_op_cmpxchg)
      src0 = ir3_collect(b, ir3_get_src(ctx, &intr->src[4])[0], src0);

   atomic = emit_atomic(b, op, image, src0, src1, src2);
   atomic->cat6.iim_val = 1;
   atomic->cat6.d = ncoords;
   atomic->cat6.type = ir3_get_type_for_image_intrinsic(intr);
   atomic->cat6.typed = ctx->compiler->gen == 5;
   atomic->barrier_class = IR3_BARRIER_IMAGE_W;
   atomic->barrier_conflict = IR3_BARRIER_IMAGE_R | IR3_BARRIER_IMAGE_W;

   /* even if nothing consume the result, we can't DCE the instruction: */
   array_insert(ctx->block, ctx->block->keeps, atomic);

   return atomic;
}

static void
a5xx_add_u64_u32(struct ir3_builder *b, struct ir3_instruction *lo,
                 struct ir3_instruction *hi, struct ir3_instruction *add_lo,
                 struct ir3_instruction **out_lo,
                 struct ir3_instruction **out_hi)
{
   struct ir3_instruction *new_lo = ir3_ADD_U(b, lo, 0, add_lo, 0);
   if (hi) {
      struct ir3_instruction *carry = ir3_CMPS_U(b, new_lo, 0, lo, 0);
      carry->cat2.condition = IR3_COND_LT;
      *out_hi = ir3_ADD_U(b, hi, 0, carry, 0);
   } else {
      *out_hi = NULL;
   }
   *out_lo = new_lo;
}

static void
a5xx_add_u64_const(struct ir3_builder *b, struct ir3_instruction **lo,
                   struct ir3_instruction **hi, uint64_t uoff)
{
   if (uoff == 0)
      return;

   uint32_t lo_add = (uint32_t)uoff;
   uint32_t hi_add = (uint32_t)(uoff >> 32);

   if (lo_add != 0)
      a5xx_add_u64_u32(b, *lo, *hi, create_immed(b, lo_add), lo, hi);
   if (*hi && hi_add != 0)
      *hi = ir3_ADD_U(b, *hi, 0, create_immed(b, hi_add), 0);
}

/* A5xx lacks ldg.a/stg.a, so fold any dynamic or out-of-range byte offset into
 * the 64-bit base VA before emitting scalar-offset ldg/stg.
 */
static void
a5xx_global_addr(struct ir3_context *ctx, nir_intrinsic_instr *intr,
                 unsigned addr_src_idx, int off_src_idx,
                 struct ir3_instruction **out_lo,
                 struct ir3_instruction **out_hi, int32_t *out_imm,
                 int32_t max_imm)
{
   struct ir3_builder *b = &ctx->build;
   nir_src *addr_src = &intr->src[addr_src_idx];
   struct ir3_instruction *const *base = ir3_get_src(ctx, addr_src);
   struct ir3_instruction *lo;
   struct ir3_instruction *hi = NULL;

   if (ctx->compiler->is_64bit) {
      if (nir_src_bit_size(*addr_src) == 64) {
         if (base[0]->opc == OPC_META_COLLECT && base[0]->srcs_count == 2) {
            lo = ir3_64b_get_lo(base[0]);
            hi = ir3_64b_get_hi(base[0]);
         } else {
            struct ir3_instruction *comps[2];
            ir3_split_dest(b, comps, base[0], 0, 2);
            lo = comps[0];
            hi = comps[1];
         }
      } else {
         lo = base[0];
         hi = nir_src_num_components(*addr_src) >= 2 ? base[1] :
                                                       create_immed(b, 0);
      }
   } else {
      lo = base[0];
   }
   /* in bytes, as the immediate offset of ldg/stg */
   int64_t const_off = 0;

   if (off_src_idx >= 0) {
      unsigned shift = nir_intrinsic_offset_shift(intr);
      /* base is in the units of the offset too
       * (dEQP-VK.ssbo.phys.layout.single_basic_type.scalar.lowp_ivec4)
       */
      const_off = (int64_t)nir_intrinsic_base(intr) << shift;

      if (nir_src_is_const(intr->src[off_src_idx])) {
         const_off += (int64_t)nir_src_as_uint(intr->src[off_src_idx]) << shift;
      } else {
         struct ir3_instruction *off = ir3_get_src(ctx, &intr->src[off_src_idx])[0];
         if (shift > 0)
            off = ir3_SHL_B(b, off, 0, create_immed(b, shift), 0);
         a5xx_add_u64_u32(b, lo, hi, off, &lo, &hi);
      }
   }

   /* the immediate offset of ldg/stg, of 13 bits */
   if (const_off >= -(max_imm + 1) && const_off <= max_imm) {
      *out_imm = (int32_t)const_off;
   } else {
      a5xx_add_u64_const(b, &lo, &hi, (uint64_t)const_off);
      *out_imm = 0;
   }

   *out_lo = lo;
   *out_hi = hi;
}

static struct ir3_instruction *
a5xx_pack_global_addr(struct ir3_context *ctx, struct ir3_instruction *lo,
                      struct ir3_instruction *hi)
{
   if (hi)
      return ir3_collect(&ctx->build, lo, hi);
   return lo;
}

static void
emit_intrinsic_load_global(struct ir3_context *ctx, nir_intrinsic_instr *intr,
                           struct ir3_instruction **dst)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *lo, *hi;
   int32_t imm = 0;
   int off_src_idx =
      intr->intrinsic == nir_intrinsic_load_global_offset ? 1 : -1;

   /* Found by trying: ldg of one component read another address with an
    * immediate offset past 255 bytes, those of more did not
    * (dEQP-VK.ssbo.phys.layout.random.scalar.30)
    */
   a5xx_global_addr(ctx, intr, 0, off_src_idx, &lo, &hi, &imm,
                    intr->num_components > 1 ? 4095 : 255);

   struct ir3_instruction *addr = a5xx_pack_global_addr(ctx, lo, hi);
   struct ir3_instruction *load =
      ir3_LDG(b, addr, 0, create_immed(b, imm), 0,
              create_immed(b, intr->num_components), 0);

   load->cat6.type = type_uint_size(intr->def.bit_size);
   load->dsts[0]->wrmask = MASK(intr->num_components);
   load->barrier_class = IR3_BARRIER_BUFFER_R;
   load->barrier_conflict = IR3_BARRIER_BUFFER_W;

   ir3_split_dest(b, dst, load, 0, intr->num_components);
}

static void
emit_intrinsic_store_global(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   struct ir3_instruction *const *value = ir3_get_src(ctx, &intr->src[0]);
   struct ir3_instruction *lo, *hi;
   int32_t imm = 0;
   int off_src_idx =
      intr->intrinsic == nir_intrinsic_store_global_offset ? 2 : -1;

   a5xx_global_addr(ctx, intr, 1, off_src_idx, &lo, &hi, &imm, 4095);

   unsigned elem_bytes = intr->src[0].ssa->bit_size / 8;
   unsigned wrmask = nir_intrinsic_write_mask(intr);

   while (wrmask) {
      int start, count;
      u_bit_scan_consecutive_range(&wrmask, &start, &count);

      int32_t st_imm = imm + start * (int32_t)elem_bytes;
      struct ir3_instruction *st_lo = lo;
      struct ir3_instruction *st_hi = hi;

      if (st_imm < -4096 || st_imm > 4095) {
         a5xx_add_u64_const(b, &st_lo, &st_hi, (uint64_t)(int64_t)st_imm);
         st_imm = 0;
      }

      struct ir3_instruction *addr = a5xx_pack_global_addr(ctx, st_lo, st_hi);
      struct ir3_instruction *stg =
         ir3_STG(b, addr, 0, create_immed(b, st_imm), 0,
                 ir3_create_collect(b, &value[start], count), 0,
                 create_immed(b, count), 0);
      stg->cat6.type = type_uint_size(intr->src[0].ssa->bit_size);
      stg->barrier_class = IR3_BARRIER_BUFFER_W;
      stg->barrier_conflict = IR3_BARRIER_BUFFER_R | IR3_BARRIER_BUFFER_W;

      array_insert(ctx->block, ctx->block->keeps, stg);
   }
}

static struct ir3_instruction *
emit_intrinsic_atomic_global(struct ir3_context *ctx, nir_intrinsic_instr *intr)
{
   struct ir3_builder *b = &ctx->build;
   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   type_t type = nir_atomic_op_type(op) == nir_type_int ? TYPE_S32 : TYPE_U32;

   /* No atomics on raw addresses before a6xx: they go through a storage slot
    * that the driver points at the whole GPU address space (which the iommu
    * of a5xx keeps below 4 GB), the address being the offset in it.
    */
   if (!ctx->so->shader_options.global_uav) {
      ir3_context_error(ctx, "Global atomics are unimplemented on A5xx\n");
      return NULL;
   }

   struct ir3_instruction *lo, *hi;
   int32_t imm = 0;
   a5xx_global_addr(ctx, intr, 0, -1, &lo, &hi, &imm, 4095);
   if (imm)
      lo = ir3_ADD_U(b, lo, 0, create_immed(b, imm), 0);

   struct ir3_instruction *ssbo =
      create_immed(b, ctx->so->shader_options.global_uav_slot);
   struct ir3_instruction *data = ir3_get_src(ctx, &intr->src[1])[0];
   struct ir3_instruction *byte_offset =
      ctx->compiler->is_64bit ? ir3_collect(b, lo, create_immed(b, 0)) : lo;
   struct ir3_instruction *dword_offset =
      ir3_SHR_B(b, lo, 0, create_immed(b, 2), 0);

   if (op == nir_atomic_op_cmpxchg) {
      /* data and compare, as for the storage buffers */
      data = ir3_collect(b, ir3_get_src(ctx, &intr->src[2])[0], data);
   }

   struct ir3_instruction *atomic =
      emit_atomic(b, op, ssbo, data, dword_offset, byte_offset);

   atomic->cat6.iim_val = 1;
   atomic->cat6.d = 4;
   atomic->cat6.type = type;
   atomic->barrier_class = IR3_BARRIER_BUFFER_W;
   atomic->barrier_conflict = IR3_BARRIER_BUFFER_R | IR3_BARRIER_BUFFER_W;
   ir3_reg_tie(atomic->dsts[0], atomic->srcs[2]);
   array_insert(ctx->block, ctx->block->keeps, atomic);

   ctx->so->uses_global_uav = true;
   return atomic;
}

const struct ir3_context_funcs ir3_a4xx_funcs = {
   .emit_intrinsic_load_ssbo = emit_intrinsic_load_ssbo,
   .emit_intrinsic_store_ssbo = emit_intrinsic_store_ssbo,
   .emit_intrinsic_atomic_ssbo = emit_intrinsic_atomic_ssbo,
   .emit_intrinsic_load_image = emit_intrinsic_load_image,
   .emit_intrinsic_store_image = emit_intrinsic_store_image,
   .emit_intrinsic_atomic_image = emit_intrinsic_atomic_image,
   .emit_intrinsic_image_size = emit_intrinsic_image_size_tex,
   .emit_intrinsic_load_global = emit_intrinsic_load_global,
   .emit_intrinsic_store_global = emit_intrinsic_store_global,
   .emit_intrinsic_atomic_global = emit_intrinsic_atomic_global,
};
