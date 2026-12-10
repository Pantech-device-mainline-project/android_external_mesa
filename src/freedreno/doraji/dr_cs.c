/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_cs.h"

#include "dr_bo.h"
#include "dr_device.h"

/* the size of the chunks, but for the commands that need more */
#define DR_CS_CHUNK_MIN_DW (16 * 1024 / 4)

void
dr_cs_init(struct dr_cs *cs, struct dr_device *dev, const char *name)
{
   *cs = (struct dr_cs) {
      .dev = dev,
      .name = name,
      .status = VK_SUCCESS,
   };
   util_dynarray_init(&cs->chunks, NULL);
}

void
dr_cs_reset(struct dr_cs *cs)
{
   util_dynarray_foreach(&cs->chunks, struct dr_cs_chunk, chunk)
      dr_bo_destroy(cs->dev, chunk->bo);
   util_dynarray_clear(&cs->chunks);

   cs->cur = cs->end = NULL;
   cs->ibs = NULL;
   cs->ib_start = NULL;
   cs->status = VK_SUCCESS;
}

void
dr_cs_finish(struct dr_cs *cs)
{
   dr_cs_reset(cs);
   util_dynarray_fini(&cs->chunks);
}

void
dr_cs_flush(struct dr_cs *cs)
{
   if (!util_dynarray_num_elements(&cs->chunks, struct dr_cs_chunk))
      return;

   struct dr_cs_chunk *chunk =
      util_dynarray_last_ptr(&cs->chunks, struct dr_cs_chunk);
   chunk->used_dw = cs->cur - (uint32_t *)chunk->bo->map;
}

/* what was written since ib_start in the chunk being written, as an IB */
static void
dr_cs_ib_add(struct dr_cs *cs)
{
   if (!cs->ibs || !cs->ib_start || cs->cur == cs->ib_start)
      return;

   const struct dr_cs_chunk *chunk =
      util_dynarray_last_ptr(&cs->chunks, struct dr_cs_chunk);
   const struct dr_cs_ib ib = {
      .iova = chunk->bo->iova +
              (cs->ib_start - (uint32_t *)chunk->bo->map) * 4,
      .size_dw = cs->cur - cs->ib_start,
   };
   util_dynarray_append(cs->ibs, ib);
}

void
dr_cs_ib_begin(struct dr_cs *cs, struct util_dynarray *ibs)
{
   cs->ibs = ibs;
   cs->ib_start = cs->cur;
}

void
dr_cs_ib_end(struct dr_cs *cs)
{
   dr_cs_ib_add(cs);
   cs->ibs = NULL;
   cs->ib_start = NULL;
}

bool
dr_cs_reserve_slow(struct dr_cs *cs, uint32_t dwords)
{
   if (cs->status != VK_SUCCESS)
      return false;

   dr_cs_ib_add(cs);
   dr_cs_flush(cs);

   uint32_t size_dw = MAX2(DR_CS_CHUNK_MIN_DW, align(dwords, 1024));
   struct dr_cs_chunk chunk = {
      .size_dw = size_dw,
   };

   VkResult result = dr_bo_create(cs->dev, size_dw * 4, cs->name, &chunk.bo);
   if (result == VK_SUCCESS) {
      result = dr_bo_map(cs->dev, chunk.bo);
      if (result != VK_SUCCESS)
         dr_bo_destroy(cs->dev, chunk.bo);
   }
   if (result != VK_SUCCESS) {
      cs->status = result;
      cs->cur = cs->end = NULL;
      return false;
   }

   util_dynarray_append(&cs->chunks, chunk);
   cs->cur = chunk.bo->map;
   cs->end = cs->cur + size_dw;
   if (cs->ibs)
      cs->ib_start = cs->cur;

   return true;
}
