/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What a3xx has no packets for, done by dispatches of the driver: the copies
 * of buffers and images, the large fills, and the commands that take their parameters
 * from a buffer, which are written to the command stream ahead of the CP
 */

#include "dr_a3xx.h"

#include "nir.h"
#include "nir_builder.h"

#include "util/format/u_format.h"
#include "util/u_pack_color.h"
#include "vk_format.h"
#include "vk_meta.h"
#include "vk_texcompress_etc2.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_device.h"
#include "dr_image.h"

/* The fills the CP writes itself */
#define DR_A3XX_CP_FILL_MAX 1024

enum dr_a3xx_meta_key {
   /* the offset itself is the key of the loads of the GMEM */
   DR_A3XX_META_PATCH_DISPATCH = VK_META_OBJECT_KEY_DRIVER_OFFSET + 1,
   /* of units of 1 << n bytes, n up to 4, and which of the two are tiled */
   DR_A3XX_META_COPY,
   DR_A3XX_META_COPY_DST_TILED = 1 << 3,
   DR_A3XX_META_COPY_SRC_TILED = 1 << 4,
   DR_A3XX_META_FILL = DR_A3XX_META_COPY + (1 << 5),
   DR_A3XX_META_PATCH_DRAW = DR_A3XX_META_FILL + 8,
   DR_A3XX_META_PATCH_DRAW_INDEXED,
   DR_A3XX_META_COPY_QUERIES,
   DR_A3XX_META_COUNT_SKIPPED,
   DR_A3XX_META_DECODE_ETC2,
};

/* Units of memory, stride bytes from one to the next, in rows and slices:
 * from x and y on, which the address has already but in tiles
 */
struct dr_a3xx_rect {
   uint32_t iova;
   uint32_t pitch;
   uint32_t slice;
   uint32_t stride;
   uint32_t x;
   uint32_t y;
};

struct dr_a3xx_copy {
   struct dr_a3xx_rect dst;
   struct dr_a3xx_rect src;
   /* in units */
   uint32_t width;
   uint32_t height;
};

struct dr_a3xx_fill {
   struct dr_a3xx_rect dst;
   uint32_t width;
   uint32_t height;
   uint32_t value[4];
};

/* the workgroups of the copies and of the fills */
#define DR_A3XX_RECT_WG_WIDTH  16
#define DR_A3XX_RECT_WG_HEIGHT 4
#define DR_A3XX_COPY_QUERIES_WG 16

/* ETC2 RGB8A1 to RGBA8, in bytes: the blocks of src, the texels of dst */
struct dr_a3xx_decode {
   uint32_t dst;
   uint32_t dst_pitch;
   uint32_t dst_slice;
   uint32_t src;
   uint32_t src_pitch;
   uint32_t src_slice;
   uint32_t width;
   uint32_t height;
};

struct dr_a3xx_patch_dispatch {
   uint32_t src;
   uint32_t ib;
   uint32_t local[3];
};

/* What the dispatches of the driver write over */
struct dr_a3xx_meta_save {
   struct dr_shader *shader;
   uint32_t push_constants[DR_MAX_PUSH_CONSTANTS_SIZE / 4];
};

static void
dr_a3xx_meta_begin(struct dr_cmd_buffer *cmd, struct dr_a3xx_meta_save *save)
{
   save->shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   memcpy(save->push_constants, cmd->state.push_constants,
          sizeof(save->push_constants));
}

static void
dr_a3xx_meta_end(struct dr_cmd_buffer *cmd,
                 const struct dr_a3xx_meta_save *save)
{
   cmd->state.shaders[MESA_SHADER_COMPUTE] = save->shader;
   memcpy(cmd->state.push_constants, save->push_constants,
          sizeof(save->push_constants));
   cmd->state.dirty = DR_DIRTY_ALL;
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                       const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   vk_meta_copy_buffer(&cmd->vk, &cmd->cs.dev->meta, pCopyBufferInfo);
   dr_a3xx_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                      VkDeviceSize dstOffset, VkDeviceSize fillSize,
                      uint32_t data)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, dst, dstBuffer);
   const VkDeviceAddressRangeKHR range = {
      .address = dst->iova + dstOffset,
      .size = vk_buffer_range(&dst->vk, dstOffset, fillSize) & ~3ull,
   };

   if (range.size <= DR_A3XX_CP_FILL_MAX) {
      dr_a3xx_mem_write(&cmd->cs, range.address, &data, range.size / 4, true);
      return;
   }

   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   vk_meta_fill_memory(&cmd->vk, &cmd->cs.dev->meta, &range, 0, data);
   dr_a3xx_meta_end(cmd, &save);
}

/* An invocation that reads the groups of a VkDispatchIndirectCommand and
 * writes them to the packets of dr_a3xx_dispatch_ib
 */
static nir_shader *
build_patch_dispatch(void)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dr-a3xx-patch-dispatch");
   nir_builder *b = &builder;

   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *push[5];
   for (uint32_t i = 0; i < ARRAY_SIZE(push); i++)
      push[i] = nir_load_push_constant(b, 1, 32, nir_imm_int(b, i * 4),
                                       .range = sizeof(uint32_t) * 5);

   nir_def *groups =
      nir_load_global(b, 3, 32, push[0], .align_mul = 4);
   nir_def *none = nir_imm_false(b);

   for (uint32_t i = 0; i < 3; i++) {
      nir_def *n = nir_channel(b, groups, i);

      none = nir_ior(b, none, nir_ieq_imm(b, n, 0));
      nir_store_global(
         b, nir_imul(b, n, push[2 + i]),
         nir_iadd_imm(b, push[1],
                      offsetof(struct dr_a3xx_dispatch_ib, size[i].global)),
         .align_mul = 4);
   }
   nir_store_global(
      b, groups,
      nir_iadd_imm(b, push[1], offsetof(struct dr_a3xx_dispatch_ib, groups)),
      .align_mul = 4);
   nir_store_global(
      b,
      nir_bcsel(b, none, nir_imm_int(b, pm4_pkt3_hdr(CP_NOP, 1)),
                nir_imm_int(b, pm4_pkt3_hdr(CP_RUN_OPENCL, 1))),
      nir_iadd_imm(b, push[1], offsetof(struct dr_a3xx_dispatch_ib, run_hdr)),
      .align_mul = 4);

   return b->shader;
}

/* The end of the buffer of the instanced attribute i, in instances from first
 * on: 0 if it is at none of the size ones, or where a part ends anyway
 */
static nir_def *
build_fetch_end(nir_builder *b, nir_def *fetch_iova, nir_def *i,
                nir_def *first, nir_def *size)
{
   nir_def *fetch = nir_iadd(
      b, fetch_iova, nir_imul_imm(b, i, sizeof(struct dr_a3xx_fetch)));
   nir_def *last = nir_load_global(
      b, 1, 32,
      nir_iadd_imm(b, fetch, offsetof(struct dr_a3xx_fetch, last)),
      .align_mul = 4);
   nir_def *left = nir_isub(b, last, first);
   nir_def *end = nir_iadd_imm(b, left, 1);
   nir_def *valid = nir_iand(
      b, nir_ult(b, left, size),
      nir_ine_imm(b, nir_iand_imm(b, end, DR_A3XX_DRAW_INSTANCES - 1), 0));

   return nir_bcsel(b, valid, end, nir_imm_int(b, 0));
}

/* The instances from first on that a part draws, from start to end: the parts
 * end at each DR_A3XX_DRAW_INSTANCES of them, and where the buffer of an
 * attribute does, as dr_a3xx_emit_instanced() has it. Past the last one start
 * is size or more.
 */
static void
build_draw_part(nir_builder *b, nir_def *part, nir_def *size, nir_def *first,
                nir_def *fetch_iova, nir_def *fetch_count, nir_def **start,
                nir_def **end)
{
   const struct glsl_type *uint = glsl_uint_type();
   nir_variable *i_var = nir_local_variable_create(b->impl, uint, "i");
   nir_variable *j_var = nir_local_variable_create(b->impl, uint, "j");
   nir_variable *rank_var = nir_local_variable_create(b->impl, uint, "rank");
   nir_variable *last_var = nir_local_variable_create(b->impl, uint, "last");
   /* those that begin at the end of a buffer before this part */
   nir_variable *ends_var = nir_local_variable_create(b->impl, uint, "ends");
   /* where this part begins if it is one of those */
   nir_variable *at_var = nir_local_variable_create(b->impl, uint, "at");
   nir_def *zero = nir_imm_int(b, 0);

   nir_store_var(b, i_var, zero, 0x1);
   nir_store_var(b, ends_var, zero, 0x1);
   nir_store_var(b, at_var, zero, 0x1);
   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);
      nir_break_if(b, nir_uge(b, i, fetch_count));
      nir_def *end_i = build_fetch_end(b, fetch_iova, i, first, size);

      /* the parts before the one that begins there; of those at the same
       * place only the last one draws
       */
      nir_store_var(b, rank_var,
                    nir_iadd_imm(b, nir_udiv_imm(b, end_i,
                                                 DR_A3XX_DRAW_INSTANCES), 1),
                    0x1);
      nir_store_var(b, last_var, nir_imm_int(b, 1), 0x1);
      nir_store_var(b, j_var, zero, 0x1);
      nir_push_loop(b);
      {
         nir_def *j = nir_load_var(b, j_var);
         nir_break_if(b, nir_uge(b, j, fetch_count));
         nir_def *end_j = build_fetch_end(b, fetch_iova, j, first, size);
         nir_def *same = nir_ieq(b, end_i, end_j);
         nir_def *ahead = nir_iand(
            b, nir_ine_imm(b, end_j, 0),
            nir_ior(b, nir_ult(b, end_j, end_i),
                    nir_iand(b, same, nir_ult(b, j, i))));

         nir_store_var(b, rank_var,
                       nir_iadd(b, nir_load_var(b, rank_var),
                                nir_b2i32(b, ahead)), 0x1);
         nir_store_var(b, last_var,
                       nir_bcsel(b, nir_iand(b, same, nir_ult(b, i, j)), zero,
                                 nir_load_var(b, last_var)), 0x1);
         nir_store_var(b, j_var, nir_iadd_imm(b, j, 1), 0x1);
      }
      nir_pop_loop(b, NULL);

      nir_def *rank = nir_load_var(b, rank_var);
      nir_def *valid = nir_ine_imm(b, end_i, 0);
      nir_store_var(b, ends_var,
                    nir_iadd(b, nir_load_var(b, ends_var),
                             nir_b2i32(b, nir_iand(b, valid,
                                                   nir_ult(b, rank, part)))),
                    0x1);
      nir_store_var(
         b, at_var,
         nir_bcsel(b, nir_iand(b, valid, nir_ieq(b, rank, part)),
                   nir_bcsel(b, nir_ine_imm(b, nir_load_var(b, last_var), 0),
                             end_i, size),
                   nir_load_var(b, at_var)), 0x1);
      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 0x1);
   }
   nir_pop_loop(b, NULL);

   nir_def *at = nir_load_var(b, at_var);
   *start = nir_bcsel(
      b, nir_ine_imm(b, at, 0), at,
      nir_imul_imm(b, nir_isub(b, part, nir_load_var(b, ends_var)),
                   DR_A3XX_DRAW_INSTANCES));

   /* until the next one */
   nir_store_var(b, last_var,
                 nir_iadd_imm(b, nir_iand_imm(b, *start,
                                              ~(DR_A3XX_DRAW_INSTANCES - 1)),
                              DR_A3XX_DRAW_INSTANCES), 0x1);
   nir_store_var(b, i_var, zero, 0x1);
   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);
      nir_break_if(b, nir_uge(b, i, fetch_count));
      nir_def *end_i = build_fetch_end(b, fetch_iova, i, first, size);
      nir_def *next = nir_load_var(b, last_var);

      nir_store_var(b, last_var,
                    nir_bcsel(b, nir_ult(b, *start, end_i),
                              nir_umin(b, next, end_i), next), 0x1);
      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 0x1);
   }
   nir_pop_loop(b, NULL);
   *end = nir_load_var(b, last_var);
}

/* An invocation for each struct dr_a3xx_draw_ib, that writes what a
 * VkDrawIndirectCommand or a VkDrawIndexedIndirectCommand has of it
 */
static nir_shader *
build_patch_draw(bool indexed)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dr-a3xx-patch-draw");
   nir_builder *b = &builder;

   b->shader->info.workgroup_size[0] = DR_A3XX_DRAW_IB_CHUNKS;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

#define PUSH(field)                                                         \
   nir_load_push_constant(                                                  \
      b, 1, 32, nir_imm_int(b, offsetof(struct dr_a3xx_patch_draw, field)), \
      .range = sizeof(struct dr_a3xx_patch_draw))
#define STORE(field, value)                                                 \
   nir_store_global(                                                        \
      b, value,                                                             \
      nir_iadd_imm(b, ib, offsetof(struct dr_a3xx_draw_ib, field)),         \
      .align_mul = 4)

   nir_def *info = nir_load_global(b, 4, 32, PUSH(info), .align_mul = 4);
   nir_def *src = nir_channel(b, info, 0);
   nir_def *cmd = nir_load_global(b, 4, 32, src, .align_mul = 4);
   nir_def *count = nir_channel(b, cmd, 0);
   nir_def *instances = nir_channel(b, cmd, 1);
   nir_def *first = nir_channel(b, cmd, 2);
   nir_def *vertex_base = nir_channel(b, cmd, indexed ? 3 : 2);
   nir_def *first_instance =
      indexed ? nir_load_global(b, 1, 32, nir_iadd_imm(b, src, 16),
                                .align_mul = 4)
              : nir_channel(b, cmd, 3);

   nir_def *part = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *ib = nir_iadd(b, PUSH(ib),
                          nir_imul(b, part, PUSH(ib_stride)));
   nir_def *fetch_count = PUSH(fetch_count);
   nir_def *fetches = ib;
   ib = nir_iadd(b, ib, nir_imul_imm(b, fetch_count, 12));
   nir_def *before = nir_channel(b, info, 1);
   nir_def *size = nir_imul_imm(b, PUSH(chunks), DR_A3XX_DRAW_INSTANCES);

   nir_push_if(b, nir_ieq_imm(b, part, 0));
   {
      nir_def *more =
         nir_iand(b, nir_ine_imm(b, count, 0),
                  nir_ult(b, nir_iadd(b, before, size), instances));
      nir_store_global(b, nir_b2i32(b, more), nir_channel(b, info, 3),
                       .align_mul = 4);
   }
   nir_pop_if(b, NULL);

   nir_def *done, *next;
   build_draw_part(b, part, size, nir_iadd(b, first_instance, before),
                   PUSH(fetch_iova), fetch_count, &done, &next);
   nir_def *past_all = nir_uge(b, done, size);
   done = nir_iadd(b, before, done);
   next = nir_iadd(b, before, next);
   nir_def *none = nir_ior(b, past_all,
                           nir_ior(b, nir_ieq_imm(b, count, 0),
                                   nir_uge(b, done, instances)));
   nir_def *n = nir_isub(b, nir_umin(b, instances, next), done);

   STORE(hdr, nir_bcsel(
                 b, none,
                 nir_imm_int(b, pm4_pkt3_hdr(
                                   CP_NOP,
                                   sizeof(struct dr_a3xx_draw_ib) / 4 - 1)),
                 nir_imm_int(b, pm4_pkt0_hdr(REG_A3XX_VFD_INDEX_MIN, 4))));
   first_instance = nir_iadd(b, first_instance, done);
   STORE(first_instance, first_instance);

   /* the instanced attributes from that instance on, zero past the buffer */
   nir_variable *var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_store_var(b, var, nir_imm_int(b, 0), 0x1);
   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, var);
      nir_break_if(b, nir_uge(b, i, fetch_count));

      nir_def *fetch = nir_load_global(
         b, 4, 32,
         nir_iadd(b, PUSH(fetch_iova),
                  nir_imul_imm(b, i, sizeof(struct dr_a3xx_fetch))),
         .align_mul = 4);
      nir_def *instr_0 = nir_channel(b, fetch, 0);
      nir_def *past =
         nir_ult(b, nir_channel(b, fetch, 3), first_instance);

      instr_0 = nir_bcsel(
         b, past,
         nir_iand_imm(b, instr_0,
                      (uint32_t)~A3XX_VFD_FETCH_INSTR_0_BUFSTRIDE__MASK),
         instr_0);
      nir_def *iova = nir_bcsel(
         b, past, PUSH(zero_iova),
         nir_iadd(b, nir_channel(b, fetch, 1),
                  nir_imul(b, first_instance, nir_channel(b, fetch, 2))));
      nir_store_global(
         b, nir_vec2(b, instr_0, iova),
         nir_iadd_imm(b, nir_iadd(b, fetches, nir_imul_imm(b, i, 12)), 4),
         .align_mul = 4);
      nir_store_var(b, var, nir_iadd_imm(b, i, 1), 0x1);
   }
   nir_pop_loop(b, NULL);

   STORE(vertex_base, vertex_base);
   STORE(params[IR3_DP_VS(vtxid_base)], vertex_base);
   STORE(params[IR3_DP_VS(instid_base)], first_instance);
   STORE(params[IR3_DP_VS(draw_id)], nir_channel(b, info, 2));
   STORE(initiator, nir_ior(b, PUSH(initiator),
                            nir_ishl_imm(b, nir_iadd_imm(b, n, -1), 24)));
   STORE(count, count);

   if (indexed) {
      nir_def *bytes = PUSH(index_bytes), *size = PUSH(index_size);
      nir_def *last = nir_udiv(b, size, bytes);

      /* none of the indices past the buffer */
      first = nir_umin(b, first, last);
      STORE(index_iova,
            nir_iadd(b, PUSH(index_iova), nir_imul(b, first, bytes)));
      STORE(index_bytes,
            nir_imul(b, nir_umin(b, count, nir_isub(b, last, first)), bytes));
   }
#undef STORE
#undef PUSH

   return b->shader;
}

/* An invocation for each query, as vkCmdCopyQueryPoolResults(): the results
 * in 32 bits, which the samples of a query do not reach
 */
static nir_shader *
build_copy_queries(void)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dr-a3xx-copy-queries");
   nir_builder *b = &builder;

   b->shader->info.workgroup_size[0] = DR_A3XX_COPY_QUERIES_WG;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

#define PUSH(field)                                                         \
   nir_load_push_constant(                                                  \
      b, 1, 32, nir_imm_int(b, offsetof(struct dr_a3xx_copy_query, field)), \
      .range = sizeof(struct dr_a3xx_copy_query))
#define LOAD(field)                                                         \
   nir_load_global(                                                         \
      b, 1, 32,                                                             \
      nir_iadd_imm(b, src, offsetof(struct dr_a3xx_query_slot, field)),     \
      .align_mul = 4)

   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_push_if(b, nir_ult(b, id, PUSH(count)));

   nir_def *src = nir_iadd(b, PUSH(src),
                           nir_imul_imm(b, id,
                                        sizeof(struct dr_a3xx_query_slot)));
   nir_def *dst = nir_iadd(b, PUSH(dst), nir_imul(b, id, PUSH(stride)));
   nir_def *flags = PUSH(flags), *zero = nir_imm_int(b, 0);
   nir_def *available = LOAD(available);
   nir_def *is64 = nir_test_mask(b, flags, VK_QUERY_RESULT_64_BIT);
   nir_def *result = zero;

   for (uint32_t c = 0; c < 16; c += 4)
      result = nir_iadd(b, result, nir_isub(b, LOAD(stop[c]), LOAD(start[c])));
   result = nir_isub(b, result, LOAD(skipped));
   result = nir_bcsel(b, nir_ine_imm(b, available, 0), result, zero);

   nir_push_if(b, nir_ior(b, nir_ine_imm(b, available, 0),
                          nir_test_mask(b, flags,
                                        VK_QUERY_RESULT_PARTIAL_BIT)));
   {
      nir_store_global(b, result, dst, .align_mul = 4);
      nir_push_if(b, is64);
      nir_store_global(b, zero, nir_iadd_imm(b, dst, 4), .align_mul = 4);
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_test_mask(b, flags,
                                VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
   {
      nir_def *at = nir_iadd(b, dst, nir_bcsel(b, is64, nir_imm_int(b, 8),
                                               nir_imm_int(b, 4)));
      nir_store_global(b, available, at, .align_mul = 4);
      nir_push_if(b, is64);
      nir_store_global(b, zero, nir_iadd_imm(b, at, 4), .align_mul = 4);
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_pop_if(b, NULL);
#undef LOAD
#undef PUSH

   return b->shader;
}

/* The samples not to count to those before in the query */
static nir_shader *
build_count_skipped(void)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dr-a3xx-count-skipped");
   nir_builder *b = &builder;

   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *slot = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
                                          .range = 4);
#define ADDR(field)                                                         \
   nir_iadd_imm(b, slot, offsetof(struct dr_a3xx_query_slot, field))
#define LOAD(field) nir_load_global(b, 1, 32, ADDR(field), .align_mul = 4)

   nir_def *skipped = LOAD(skipped);
   for (uint32_t c = 0; c < 16; c += 4) {
      skipped = nir_iadd(b, skipped, nir_isub(b, LOAD(skip_stop[c]),
                                              LOAD(skip_start[c])));
   }
   nir_store_global(b, skipped, ADDR(skipped), .align_mul = 4);
#undef LOAD
#undef ADDR

   return b->shader;
}

static nir_def *
load_push(nir_builder *b, uint32_t offset, uint32_t comps)
{
   return nir_load_push_constant(b, comps, 32, nir_imm_int(b, offset),
                                 .range = sizeof(struct dr_a3xx_copy));
}

/* Where the unit of an invocation is in the rectangle at an offset of the
 * push constants
 */
static nir_def *
rect_addr(nir_builder *b, uint32_t rect, nir_def *id, bool tiled)
{
#define RECT(field) load_push(b, rect + offsetof(struct dr_a3xx_rect, field), 1)
   nir_def *x = nir_channel(b, id, 0), *y = nir_channel(b, id, 1);
   nir_def *addr = nir_iadd(b, RECT(iova),
                            nir_imul(b, nir_channel(b, id, 2), RECT(slice)));

   if (tiled) {
      x = nir_iadd(b, x, RECT(x));
      y = nir_iadd(b, y, RECT(y));

      /* the rows of tiles, then the units of the row of tiles */
      nir_def *in_tile = nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, y, 3), 2),
                                 nir_iand_imm(b, x, 3));
      x = nir_ior(b, nir_ishl_imm(b, nir_ushr_imm(b, x, 2), 4), in_tile);
      y = nir_iand_imm(b, y, ~3);
   }

   addr = nir_iadd(b, addr, nir_imul(b, y, RECT(pitch)));
   return nir_iadd(b, addr, nir_imul(b, x, RECT(stride)));
#undef RECT
}

static nir_shader *
build_rect(const char *name, bool copy, uint32_t key)
{
   nir_builder builder =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "%s", name);
   nir_builder *b = &builder;
   const uint32_t unit = 1u << (key & 7);
   const uint32_t bits = MIN2(unit, 4) * 8;
   const uint32_t comps = unit / (bits / 8);

   STATIC_ASSERT(offsetof(struct dr_a3xx_copy, dst) ==
                 offsetof(struct dr_a3xx_fill, dst));
   STATIC_ASSERT(sizeof(struct dr_a3xx_fill) <= sizeof(struct dr_a3xx_copy));

   b->shader->info.workgroup_size[0] = DR_A3XX_RECT_WG_WIDTH;
   b->shader->info.workgroup_size[1] = DR_A3XX_RECT_WG_HEIGHT;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *id = nir_load_global_invocation_id(b, 32);
   nir_def *size = load_push(b, copy ? offsetof(struct dr_a3xx_copy, width)
                                     : offsetof(struct dr_a3xx_fill, width), 2);

   nir_push_if(b, nir_ball(b, nir_ult(b, nir_trim_vector(b, id, 2), size)));
   {
      nir_def *value;

      if (copy) {
         value = nir_load_global(
            b, comps, bits,
            rect_addr(b, offsetof(struct dr_a3xx_copy, src), id,
                      key & DR_A3XX_META_COPY_SRC_TILED),
            .align_mul = unit);
      } else {
         value = load_push(b, offsetof(struct dr_a3xx_fill, value), comps);
         value = nir_u2uN(b, value, bits);
      }
      nir_store_global(
         b, value,
         rect_addr(b, offsetof(struct dr_a3xx_copy, dst), id,
                   copy && (key & DR_A3XX_META_COPY_DST_TILED)),
         .align_mul = unit);
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

/* The hardware has no bfe: the extracts the compiler lowers, the same where
 * the bits are not 0
 */
static bool
lower_bfe(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op == nir_op_ubfe)
      alu->op = nir_op_ubitfield_extract;
   else if (alu->op == nir_op_ibfe)
      alu->op = nir_op_ibitfield_extract;
   else
      return false;
   return true;
}

static nir_shader *
build_decode_etc2(void)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dr-a3xx-decode-etc2");
   nir_builder *b = &builder;

   b->shader->info.workgroup_size[0] = DR_A3XX_RECT_WG_WIDTH;
   b->shader->info.workgroup_size[1] = DR_A3XX_RECT_WG_HEIGHT;
   b->shader->info.workgroup_size[2] = 1;

#define ARG(field) load_push(b, offsetof(struct dr_a3xx_decode, field), 1)
   nir_def *id = nir_load_global_invocation_id(b, 32);
   nir_def *x = nir_channel(b, id, 0), *y = nir_channel(b, id, 1);
   nir_def *z = nir_channel(b, id, 2);

   nir_push_if(b, nir_iand(b, nir_ult(b, x, ARG(width)),
                           nir_ult(b, y, ARG(height))));
   {
      nir_def *src = nir_iadd(b, ARG(src), nir_imul(b, z, ARG(src_slice)));
      src = nir_iadd(b, src, nir_imul(b, nir_ushr_imm(b, y, 2), ARG(src_pitch)));
      src = nir_iadd(b, src, nir_ishl_imm(b, nir_ushr_imm(b, x, 2), 3));
      nir_def *block = nir_load_global(b, 2, 32, src, .align_mul = 8);
      nir_def *payload =
         nir_vec4(b, nir_channel(b, block, 0), nir_channel(b, block, 1),
                  nir_imm_int(b, 0), nir_imm_int(b, 0));

      nir_def *color = vk_texcompress_etc2_decode(
         b, payload, nir_vec2(b, x, y),
         nir_imm_int(b, VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK));

      /* of n / 255 */
      nir_def *texel = nir_imm_int(b, 0);
      for (uint32_t c = 0; c < 4; c++) {
         nir_def *v = nir_f2u32(
            b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, nir_channel(b, color, c)),
                                               255.0f)));
         texel = nir_ior(b, texel, nir_ishl_imm(b, v, 8 * c));
      }

      nir_def *dst = nir_iadd(b, ARG(dst), nir_imul(b, z, ARG(dst_slice)));
      dst = nir_iadd(b, dst, nir_imul(b, y, ARG(dst_pitch)));
      dst = nir_iadd(b, dst, nir_ishl_imm(b, x, 2));
      nir_store_global(b, texel, dst, .align_mul = 4);
   }
   nir_pop_if(b, NULL);
#undef ARG

   nir_shader_alu_pass(b->shader, lower_bfe, nir_metadata_all, NULL);
   return b->shader;
}

static nir_shader *
build_meta(uint32_t key)
{
   if (key == DR_A3XX_META_DECODE_ETC2)
      return build_decode_etc2();
   if (key == DR_A3XX_META_PATCH_DISPATCH)
      return build_patch_dispatch();
   if (key == DR_A3XX_META_COPY_QUERIES)
      return build_copy_queries();
   if (key == DR_A3XX_META_COUNT_SKIPPED)
      return build_count_skipped();
   if (key == DR_A3XX_META_PATCH_DRAW ||
       key == DR_A3XX_META_PATCH_DRAW_INDEXED)
      return build_patch_draw(key == DR_A3XX_META_PATCH_DRAW_INDEXED);
   if (key >= DR_A3XX_META_FILL)
      return build_rect("dr-a3xx-fill", false, key - DR_A3XX_META_FILL);
   return build_rect("dr-a3xx-copy", true, key - DR_A3XX_META_COPY);
}

/* The pipeline of a key, with push constants alone */
static VkResult
dr_a3xx_get_meta(struct dr_device *dev, uint32_t key,
                 uint32_t push_size, VkPipelineLayout *layout,
                 VkPipeline *pipeline)
{
   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = push_size,
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &range, &key, sizeof(key), layout);
   if (result != VK_SUCCESS)
      return result;

   *pipeline = vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
   if (*pipeline != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_meta(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, &key,
                                            sizeof(key), pipeline);
   ralloc_free(nir_info.nir);

   return result;
}

static void
dr_a3xx_meta_dispatch(struct dr_cmd_buffer *cmd, uint32_t key,
                      const void *push, uint32_t push_size, uint32_t x,
                      uint32_t y, uint32_t z)
{
   struct dr_device *dev = cmd->cs.dev;
   const VkCommandBuffer handle = dr_cmd_buffer_to_handle(cmd);
   VkPipelineLayout layout;
   VkPipeline pipeline;

   VkResult result = dr_a3xx_get_meta(dev, key, push_size, &layout, &pipeline);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   dev->vk.dispatch_table.CmdBindPipeline(
      handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   dev->vk.dispatch_table.CmdPushConstants(
      handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
   dev->vk.dispatch_table.CmdDispatch(handle, x, y, z);
}

/* The groups at src to the packets at ib, which the CP is to call after */
void
dr_a3xx_meta_patch_dispatch(struct dr_cmd_buffer *cmd, uint32_t src,
                            uint32_t ib, const uint16_t local[3])
{
   const struct dr_a3xx_patch_dispatch args = {
      .src = src,
      .ib = ib,
      .local = { local[0], local[1], local[2] },
   };
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   dr_a3xx_meta_dispatch(cmd, DR_A3XX_META_PATCH_DISPATCH, &args, sizeof(args),
                         1, 1, 1);
   dr_a3xx_meta_end(cmd, &save);

   /* out of UCHE before the CP reads it */
   dr_a3xx_emit_flush_all(&cmd->cs);
}

void
dr_a3xx_meta_copy_queries(struct dr_cmd_buffer *cmd,
                          const struct dr_a3xx_copy_query *args)
{
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   dr_a3xx_meta_dispatch(cmd, DR_A3XX_META_COPY_QUERIES, args, sizeof(*args),
                         DIV_ROUND_UP(args->count, DR_A3XX_COPY_QUERIES_WG), 1,
                         1);
   dr_a3xx_meta_end(cmd, &save);
}

void
dr_a3xx_meta_count_skipped(struct dr_cmd_buffer *cmd, uint32_t slot)
{
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   dr_a3xx_meta_dispatch(cmd, DR_A3XX_META_COUNT_SKIPPED, &slot, sizeof(slot), 1,
                         1, 1);
   dr_a3xx_meta_end(cmd, &save);

   /* the render pass goes on */
   if (cmd->state.render.active) {
      dr_a3xx_emit_draw_init(&cmd->cs);
      dr_a3xx_emit_render_targets(cmd);
   }
}

/* The draws of args->ib: the state of the dispatch is left to the caller to
 * replace
 */
void
dr_a3xx_meta_patch_draw(struct dr_cmd_buffer *cmd, bool indexed,
                        const struct dr_a3xx_patch_draw *args)
{
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   dr_a3xx_meta_dispatch(cmd,
                         indexed ? DR_A3XX_META_PATCH_DRAW_INDEXED
                                 : DR_A3XX_META_PATCH_DRAW,
                         args, sizeof(*args),
                         args->parts / DR_A3XX_DRAW_IB_CHUNKS, 1, 1);
   dr_a3xx_meta_end(cmd, &save);
}

static void
dr_a3xx_copy(struct dr_cmd_buffer *cmd, const struct dr_a3xx_rect *dst,
             bool dst_tiled, const struct dr_a3xx_rect *src, bool src_tiled,
             uint32_t unit, uint32_t width, uint32_t height, uint32_t slices)
{
   struct dr_a3xx_copy args = {
      .dst = *dst,
      .src = *src,
      .width = width,
      .height = height,
   };

   if (!width || !height || !slices)
      return;

   /* rows of bytes: in the largest units all of it is aligned to */
   if (!dst_tiled && !src_tiled && dst->stride == unit && src->stride == unit) {
      uint32_t all = width * unit | dst->iova | src->iova | 16;
      if (height > 1)
         all |= dst->pitch | src->pitch;
      if (slices > 1)
         all |= dst->slice | src->slice;

      const uint32_t larger = 1u << (ffs(all) - 1);
      args.width = width * unit / larger;
      args.dst.stride = args.src.stride = unit = larger;
   }

   dr_a3xx_meta_dispatch(cmd, DR_A3XX_META_COPY + util_logbase2(unit) +
                              (dst_tiled ? DR_A3XX_META_COPY_DST_TILED : 0) +
                              (src_tiled ? DR_A3XX_META_COPY_SRC_TILED : 0),
                         &args, sizeof(args),
                         DIV_ROUND_UP(args.width, DR_A3XX_RECT_WG_WIDTH),
                         DIV_ROUND_UP(height, DR_A3XX_RECT_WG_HEIGHT), slices);
}

/* The layers of a cube to where those of an array are */
void
dr_a3xx_meta_copy_array(struct dr_cmd_buffer *cmd,
                        const struct dr_image_view *view)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   const struct fdl_layout *layout = &image->layout[0];
   struct dr_a3xx_meta_save save;

   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < view->vk.level_count; i++) {
      const uint32_t level = view->vk.base_mip_level + i;
      const uint32_t pitch = fdl_pitch(layout, level);
      const struct dr_a3xx_rect dst = {
         .iova = view->array.iova + dr_a3xx_array_offset(view, i),
         .pitch = pitch,
         .slice = dr_a3xx_array_slice(view, i),
         .stride = 1,
      };
      const struct dr_a3xx_rect src = {
         .iova = dr_image_iova(image, level, view->vk.base_array_layer),
         .pitch = pitch,
         .slice = fdl_layer_stride(layout, level),
         .stride = 1,
      };
      dr_a3xx_copy(cmd, &dst, false, &src, false, 1, pitch,
                   MIN2(dst.slice, layout->slices[level].size0) / pitch,
                   view->vk.layer_count);
   }
   dr_a3xx_meta_end(cmd, &save);
   dr_a3xx_emit_flush_all(&cmd->cs);
}

/* The halves of an image of 128 bits with samples, see struct dr_image: 0
 * after a failure
 */
uint64_t
dr_a3xx_halves_iova(struct dr_cmd_buffer *cmd, struct dr_image *image)
{
   struct dr_device *dev = cmd->cs.dev;

   simple_mtx_lock(&dev->array_mutex);
   if (!image->halves.bo) {
      VkResult result = dr_bo_create(dev, image->halves.layout.size * 2,
                                     "halves", &image->halves.bo);
      if (result == VK_SUCCESS)
         image->halves.iova = image->halves.bo->iova;
      else
         vk_command_buffer_set_error(&cmd->vk, result);
   }
   simple_mtx_unlock(&dev->array_mutex);

   return image->halves.iova;
}

/* The samples of the layers of a view of 128 bits to the halves of the image,
 * or from them, see struct dr_image
 */
void
dr_a3xx_meta_halves(struct dr_cmd_buffer *cmd, const struct dr_image_view *view,
                    uint32_t layers, bool to_image)
{
   struct dr_image *image = container_of(view->vk.image, struct dr_image, vk);
   const struct fdl_layout *layout = &image->layout[0];
   const struct fdl_layout *half = &image->halves.layout;
   const uint32_t level = view->vk.base_mip_level;
   struct dr_a3xx_meta_save save;

   if (!dr_a3xx_halves_iova(cmd, image))
      return;

   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t l = 0; l < layers; l++) {
      const uint32_t layer = view->vk.base_array_layer + l;

      for (uint32_t h = 0; h < 2; h++) {
         /* the pixels, their samples as slices */
         const struct dr_a3xx_rect img = {
            .iova = dr_image_iova(image, level, layer) + h * 8,
            .pitch = fdl_pitch(layout, level),
            .slice = 16,
            .stride = layout->cpp,
         };
         const struct dr_a3xx_rect part = {
            .iova = image->halves.iova + h * half->size +
                    fdl_surface_offset(half, level, layer),
            .pitch = fdl_pitch(half, level),
            .slice = 8,
            .stride = half->cpp,
         };

         dr_a3xx_copy(cmd, to_image ? &img : &part,
                      to_image ? layout->tile_mode : half->tile_mode,
                      to_image ? &part : &img,
                      to_image ? half->tile_mode : layout->tile_mode, 8,
                      u_minify(layout->width0, level),
                      u_minify(layout->height0, level), 4);
      }
   }
   dr_a3xx_meta_end(cmd, &save);
   dr_a3xx_emit_flush_all(&cmd->cs);
}

/* The texels of an ETC2 RGB8A1 view to its RGBA8 copy, see
 * struct dr_a3xx_decoded
 */
void
dr_a3xx_meta_decode_etc2(struct dr_cmd_buffer *cmd,
                         const struct dr_image_view *view)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   const struct fdl_layout *src = &image->layout[0];
   const struct fdl_layout *dst = &view->decoded->layout;
   const bool is_3d = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;
   const uint32_t layer = is_3d ? 0 : view->vk.base_array_layer;
   struct dr_a3xx_meta_save save;

   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < view->vk.level_count; i++) {
      const uint32_t level = view->vk.base_mip_level + i;
      const struct dr_a3xx_decode args = {
         .dst = view->decoded->iova + fdl_surface_offset(dst, level, layer),
         .dst_pitch = fdl_pitch(dst, level),
         .dst_slice = fdl_layer_stride(dst, level),
         .src = dr_image_iova(image, level, layer),
         .src_pitch = fdl_pitch(src, level),
         .src_slice = fdl_layer_stride(src, level),
         .width = u_minify(src->width0, level),
         .height = u_minify(src->height0, level),
      };
      const uint32_t slices =
         is_3d ? u_minify(src->depth0, level) : view->vk.layer_count;

      dr_a3xx_meta_dispatch(cmd, DR_A3XX_META_DECODE_ETC2, &args, sizeof(args),
                            DIV_ROUND_UP(args.width, DR_A3XX_RECT_WG_WIDTH),
                            DIV_ROUND_UP(args.height, DR_A3XX_RECT_WG_HEIGHT),
                            slices);
   }
   dr_a3xx_meta_end(cmd, &save);
   dr_a3xx_emit_flush_all(&cmd->cs);
}

/* The bytes of the texels an aspect has: the stencil of Z24S8 is the last,
 * which its depth leaves alone
 */
struct dr_a3xx_aspect {
   uint32_t offset;
   uint32_t unit;
};

/* of the two parts of a depth, for 4 samples */
#define DR_A3XX_MAX_PARTS 8

static uint32_t
dr_a3xx_aspect_parts(const struct fdl_layout *layout,
                     VkImageAspectFlags aspects,
                     struct dr_a3xx_aspect parts[DR_A3XX_MAX_PARTS])
{
   const uint32_t size = layout->cpp / layout->nr_samples;
   uint32_t count = 0;

   /* the samples of a texel are one after the other */
   for (uint32_t at = 0; at < layout->cpp; at += size) {
      if (layout->format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
          aspects == VK_IMAGE_ASPECT_STENCIL_BIT) {
         parts[count++] = (struct dr_a3xx_aspect) { at + 3, 1 };
      } else if (layout->format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
                 aspects == VK_IMAGE_ASPECT_DEPTH_BIT) {
         parts[count++] = (struct dr_a3xx_aspect) { at, 2 };
         parts[count++] = (struct dr_a3xx_aspect) { at + 2, 1 };
      } else {
         parts[count++] = (struct dr_a3xx_aspect) { at, size };
      }
   }

   return count;
}

static const struct fdl_layout *
dr_a3xx_layout(const struct dr_image *image, VkImageAspectFlags aspects)
{
   return &image->layout[dr_image_aspect_plane(image, aspects)];
}

/* The rectangle of a copy of an image at an offset, of its texels */
static struct dr_a3xx_rect
dr_a3xx_image_rect(const struct dr_image *image,
                   const VkImageSubresourceLayers *sub, VkOffset3D offset)
{
   const uint32_t plane = dr_image_aspect_plane(image, sub->aspectMask);
   const struct fdl_layout *layout = &image->layout[plane];
   struct dr_a3xx_rect rect = {
      .iova = dr_image_plane_iova(image, plane, sub->mipLevel,
                                  sub->baseArrayLayer + offset.z),
      .pitch = fdl_pitch(layout, sub->mipLevel),
      .slice = fdl_layer_stride(layout, sub->mipLevel),
      .stride = layout->cpp,
      .x = util_format_get_nblocksx(layout->format, offset.x),
      .y = util_format_get_nblocksy(layout->format, offset.y),
   };

   if (!layout->tile_mode)
      rect.iova += rect.y * rect.pitch + rect.x * rect.stride;
   return rect;
}

/* The slices of a copy: the layers, or the depth of 3D */
static uint32_t
dr_a3xx_copy_slices(const struct dr_image *image,
                    const VkImageSubresourceLayers *sub, VkExtent3D extent)
{
   return image->vk.image_type == VK_IMAGE_TYPE_3D
             ? extent.depth
             : vk_image_subresource_layer_count(&image->vk, sub);
}

static void
dr_a3xx_copy_buffer_image(struct dr_cmd_buffer *cmd,
                          const struct dr_buffer *buffer,
                          const struct dr_image *image,
                          const VkBufferImageCopy2 *region, bool to_image)
{
   const VkImageSubresourceLayers *sub = &region->imageSubresource;
   const struct fdl_layout *layout = dr_a3xx_layout(image, sub->aspectMask);
   const struct vk_image_buffer_layout mem =
      vk_image_buffer_copy_layout(&image->vk, region);
   struct dr_a3xx_aspect parts[DR_A3XX_MAX_PARTS];
   const uint32_t count = dr_a3xx_aspect_parts(layout, sub->aspectMask, parts);

   for (uint32_t i = 0; i < count; i++) {
      struct dr_a3xx_rect img =
         dr_a3xx_image_rect(image, sub, region->imageOffset);
      const struct dr_a3xx_rect buf = {
         .iova = buffer->iova + region->bufferOffset +
                 parts[i].offset - parts[0].offset,
         .pitch = mem.row_stride_B,
         .slice = mem.image_stride_B,
         .stride = mem.element_size_B,
      };
      const bool tiled = layout->tile_mode;

      img.iova += parts[i].offset;
      dr_a3xx_copy(
         cmd, to_image ? &img : &buf, to_image && tiled,
         to_image ? &buf : &img, !to_image && tiled, parts[i].unit,
         util_format_get_nblocksx(layout->format, region->imageExtent.width),
         util_format_get_nblocksy(layout->format, region->imageExtent.height),
         dr_a3xx_copy_slices(image, sub, region->imageExtent));
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                              const VkCopyBufferToImageInfo2 *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, info->srcBuffer);
   VK_FROM_HANDLE(dr_image, image, info->dstImage);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < info->regionCount; i++)
      dr_a3xx_copy_buffer_image(cmd, buffer, image, &info->pRegions[i], true);
   dr_a3xx_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                              const VkCopyImageToBufferInfo2 *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, image, info->srcImage);
   VK_FROM_HANDLE(dr_buffer, buffer, info->dstBuffer);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < info->regionCount; i++)
      dr_a3xx_copy_buffer_image(cmd, buffer, image, &info->pRegions[i], false);
   dr_a3xx_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyImage2(VkCommandBuffer commandBuffer,
                      const VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, src, info->srcImage);
   VK_FROM_HANDLE(dr_image, dst, info->dstImage);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t r = 0; r < info->regionCount; r++) {
      const VkImageCopy2 *region = &info->pRegions[r];
      const VkImageSubresourceLayers *from = &region->srcSubresource;
      const VkImageSubresourceLayers *to = &region->dstSubresource;
      const struct fdl_layout *layout = dr_a3xx_layout(src, from->aspectMask);
      const struct fdl_layout *dst_layout = dr_a3xx_layout(dst, to->aspectMask);
      struct dr_a3xx_aspect parts[DR_A3XX_MAX_PARTS];
      const uint32_t count =
         dr_a3xx_aspect_parts(layout, from->aspectMask, parts);

      for (uint32_t i = 0; i < count; i++) {
         struct dr_a3xx_rect s = dr_a3xx_image_rect(src, from, region->srcOffset);
         struct dr_a3xx_rect d = dr_a3xx_image_rect(dst, to, region->dstOffset);

         s.iova += parts[i].offset;
         d.iova += parts[i].offset;
         /* the extent is in the texels of the source, the slices of 3D may
          * be the layers of the other
          */
         dr_a3xx_copy(
            cmd, &d, dst_layout->tile_mode, &s, layout->tile_mode,
            parts[i].unit,
            util_format_get_nblocksx(layout->format, region->extent.width),
            util_format_get_nblocksy(layout->format, region->extent.height),
            MAX2(dr_a3xx_copy_slices(src, from, region->extent),
                 dr_a3xx_copy_slices(dst, to, region->extent)));
      }
   }
   dr_a3xx_meta_end(cmd, &save);
}

/* Filled with a texel, whatever the format and the tiles are, as far as the
 * rows go, which are of a multiple of 32 bytes
 */
static void
dr_a3xx_clear_image(struct dr_cmd_buffer *cmd, const struct dr_image *image,
                    const uint32_t texel[4], uint32_t range_count,
                    const VkImageSubresourceRange *ranges)
{
   const bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t r = 0; r < range_count; r++) {
      const VkImageSubresourceRange *range = &ranges[r];
      const struct fdl_layout *layout =
         dr_a3xx_layout(image, range->aspectMask);
      const uint32_t levels =
         vk_image_subresource_level_count(&image->vk, range);
      struct dr_a3xx_aspect parts[DR_A3XX_MAX_PARTS];
      const uint32_t count =
         dr_a3xx_aspect_parts(layout, range->aspectMask, parts);

      for (uint32_t i = 0; i < count * levels; i++) {
         const uint32_t level = range->baseMipLevel + i / count;
         const struct dr_a3xx_aspect *part = &parts[i % count];
         const uint32_t size = layout->cpp / layout->nr_samples;
         const bool whole = part->unit == size;
         const uint32_t unit = whole ? 16 : part->unit;
         const uint32_t rows = u_minify(layout->height0, level);

         /* the other samples by the fill of the first */
         if (whole && part->offset)
            continue;

         struct dr_a3xx_fill args = {
            .dst = {
               .iova = dr_image_iova(image, level, range->baseArrayLayer) +
                       part->offset,
               .pitch = fdl_pitch(layout, level),
               .slice = fdl_layer_stride(layout, level),
               .stride = whole ? 16 : layout->cpp,
            },
            .height = layout->tile_mode ? align(rows, 4) : rows,
         };

         args.width = args.dst.pitch / args.dst.stride;
         for (uint32_t b = 0; b < unit; b++) {
            ((uint8_t *)args.value)[b] =
               ((const uint8_t *)texel)[part->offset % size + b % part->unit];
         }

         dr_a3xx_meta_dispatch(
            cmd, DR_A3XX_META_FILL + util_logbase2(unit), &args, sizeof(args),
            DIV_ROUND_UP(args.width, DR_A3XX_RECT_WG_WIDTH),
            DIV_ROUND_UP(args.height, DR_A3XX_RECT_WG_HEIGHT),
            is_3d ? u_minify(layout->depth0, level)
                  : vk_image_subresource_layer_count(&image->vk, range));
      }
   }
   dr_a3xx_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                           VkImageLayout imageLayout,
                           const VkClearColorValue *pColor,
                           uint32_t rangeCount,
                           const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, image, _image);
   uint32_t texel[4] = { 0 };

   util_format_pack_rgba(image->layout[0].format, texel, pColor->uint32, 1);
   dr_a3xx_clear_image(cmd, image, texel, rangeCount, pRanges);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage _image,
                                  VkImageLayout imageLayout,
                                  const VkClearDepthStencilValue *pDepthStencil,
                                  uint32_t rangeCount,
                                  const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, image, _image);
   const uint32_t texel[4] = {
      util_pack_z_stencil(image->layout[0].format, pDepthStencil->depth,
                          pDepthStencil->stencil),
   };

   dr_a3xx_clear_image(cmd, image, texel, rangeCount, pRanges);
}

/* The draws of vk_meta */
VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdClearAttachments(VkCommandBuffer commandBuffer,
                            uint32_t attachmentCount,
                            const VkClearAttachment *pAttachments,
                            uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_a3xx_pause_query(cmd);
   dr_a5xx_CmdClearAttachments(commandBuffer, attachmentCount, pAttachments,
                               rectCount, pRects);
   dr_a3xx_resume_query(cmd);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdBlitImage2(VkCommandBuffer commandBuffer,
                      const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, src, pBlitImageInfo->srcImage);

   dr_a3xx_pause_query(cmd);
   if (!(src->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)) {
      dr_meta_blit_image(cmd, pBlitImageInfo);
      dr_a3xx_resume_query(cmd);
      return;
   }

   /* layer by layer: those of a cube are not read as an array, see
    * dr_a3xx_view_descriptor()
    */
   for (uint32_t i = 0; i < pBlitImageInfo->regionCount; i++) {
      VkImageBlit2 region = pBlitImageInfo->pRegions[i];
      VkBlitImageInfo2 info = *pBlitImageInfo;
      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region.srcSubresource);

      info.regionCount = 1;
      info.pRegions = &region;
      region.srcSubresource.layerCount = 1;
      region.dstSubresource.layerCount = 1;
      for (uint32_t l = 0; l < layers; l++) {
         dr_meta_blit_image(cmd, &info);
         region.srcSubresource.baseArrayLayer++;
         region.dstSubresource.baseArrayLayer++;
      }
   }
   dr_a3xx_resume_query(cmd);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdResolveImage2(VkCommandBuffer commandBuffer,
                         const VkResolveImageInfo2 *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_a3xx_pause_query(cmd);
   dr_a5xx_CmdResolveImage2(commandBuffer, info);
   dr_a3xx_resume_query(cmd);
}
