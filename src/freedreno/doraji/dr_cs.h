/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The command streams: dwords for the CP, in chunks of BOs, each chunk a
 * command of the submit
 */

#ifndef DR_CS_H
#define DR_CS_H

#include "dr_common.h"

#include "util/u_dynarray.h"

#include "common/fd5_hw.h"
#include "common/freedreno_common.h"
#include "common/freedreno_pm4.h"

struct dr_cs_chunk {
   struct dr_bo *bo;
   uint32_t used_dw;
   uint32_t size_dw;
};

/* A place in a command stream: a chunk, and a dword in it */
struct dr_cs_mark {
   uint32_t chunk;
   uint32_t dw;
};

/* A part of a command stream, which another calls as an IB */
struct dr_cs_ib {
   uint64_t iova;
   uint32_t size_dw;
};

struct dr_cs {
   struct dr_device *dev;
   const char *name;

   /* what is written from ib_start on goes into ibs as struct dr_cs_ib, a
    * chunk at a time, until dr_cs_ib_end(): NULL when it does not
    */
   struct util_dynarray *ibs;
   uint32_t *ib_start;

   /* struct dr_cs_chunk, the last one being written */
   struct util_dynarray chunks;

   uint32_t *cur;
   uint32_t *end;

   /* the first failure, which vkEndCommandBuffer() returns */
   VkResult status;
};

void dr_cs_init(struct dr_cs *cs, struct dr_device *dev, const char *name);
void dr_cs_finish(struct dr_cs *cs);
void dr_cs_reset(struct dr_cs *cs);

/* Room for dwords dwords in a chunk; false after a failure, the dwords then
 * going nowhere
 */
bool dr_cs_reserve_slow(struct dr_cs *cs, uint32_t dwords);

static inline bool
dr_cs_reserve(struct dr_cs *cs, uint32_t dwords)
{
   if (likely(cs->end - cs->cur >= dwords))
      return true;
   return dr_cs_reserve_slow(cs, dwords);
}

/* After dr_cs_reserve() */
static inline void
dr_cs_emit(struct dr_cs *cs, uint32_t dword)
{
   if (likely(cs->cur < cs->end))
      *cs->cur++ = dword;
}

static inline void
dr_cs_emit_qw(struct dr_cs *cs, uint64_t qword)
{
   dr_cs_emit(cs, (uint32_t)qword);
   dr_cs_emit(cs, (uint32_t)(qword >> 32));
}

/* A type 4 packet: count registers from reg, the dwords of which follow */
static inline void
dr_cs_pkt4(struct dr_cs *cs, uint32_t reg, uint32_t count)
{
   dr_cs_reserve(cs, 1 + count);
   dr_cs_emit(cs, pm4_pkt4_hdr(reg, count));
}

/* A type 7 packet: the opcode, the count dwords of which follow */
static inline void
dr_cs_pkt7(struct dr_cs *cs, uint8_t opcode, uint32_t count)
{
   dr_cs_reserve(cs, 1 + count);
   dr_cs_emit(cs, pm4_pkt7_hdr(opcode, count));
}

/* The packets of a3xx and a4xx: a type 0 one, count registers from reg, and
 * a type 3 one, which has at least one dword
 */
static inline void
dr_cs_pkt0(struct dr_cs *cs, uint32_t reg, uint32_t count)
{
   dr_cs_reserve(cs, 1 + count);
   dr_cs_emit(cs, pm4_pkt0_hdr(reg, count));
}

static inline void
dr_cs_pkt3(struct dr_cs *cs, uint8_t opcode, uint32_t count)
{
   assert(count);
   dr_cs_reserve(cs, 1 + count);
   dr_cs_emit(cs, pm4_pkt3_hdr(opcode, count));
}

static inline void
dr_cs_reg0(struct dr_cs *cs, uint32_t reg, uint32_t value)
{
   dr_cs_pkt0(cs, reg, 1);
   dr_cs_emit(cs, value);
}

/* One register */
static inline void
dr_cs_reg(struct dr_cs *cs, uint32_t reg, uint32_t value)
{
   dr_cs_pkt4(cs, reg, 1);
   dr_cs_emit(cs, value);
}

static inline void
dr_cs_wfi(struct dr_cs *cs)
{
   dr_cs_pkt7(cs, CP_WAIT_FOR_IDLE, 0);
}

/* The dwords written to the chunk being written */
void dr_cs_flush(struct dr_cs *cs);

/* what is written from now on, as IBs into ibs */
void dr_cs_ib_begin(struct dr_cs *cs, struct util_dynarray *ibs);
void dr_cs_ib_end(struct dr_cs *cs);

#endif /* DR_CS_H */
