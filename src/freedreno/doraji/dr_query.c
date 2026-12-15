/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The queries, as fd5_query.c has them: the samples that passed counted by
 * the RB into memory at ZPASS_DONE, the timestamps written by RB_DONE_TS;
 * and the events, a dword of memory each.
 */

#include "util/os_time.h"
#include "vk_query_pool.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_cmd_buffer.h"
#include "dr_device.h"
#include "dr_hw.h"

/* the slot of a query: what the RB writes 16 aligned */
struct dr_query_slot {
   uint64_t available;
   uint64_t result;
   uint64_t start;
   uint64_t pad0;
   uint64_t stop;
   uint64_t pad1[3];
};

struct dr_query_pool {
   struct vk_query_pool vk;
   struct dr_bo *bo;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

static uint64_t
dr_query_iova(const struct dr_query_pool *pool, uint32_t query)
{
   return pool->bo->iova + query * sizeof(struct dr_query_slot);
}

#define dr_query_field(pool, query, field)                                  \
   (dr_query_iova(pool, query) + offsetof(struct dr_query_slot, field))

static struct dr_query_slot *
dr_query_slot(const struct dr_query_pool *pool, uint32_t query)
{
   return (struct dr_query_slot *)pool->bo->map + query;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateQueryPool(VkDevice _device, const VkQueryPoolCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   assert(pCreateInfo->queryType == VK_QUERY_TYPE_OCCLUSION ||
          pCreateInfo->queryType == VK_QUERY_TYPE_TIMESTAMP);

   struct dr_query_pool *pool =
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      dr_bo_create(dev, MAX2(pCreateInfo->queryCount, 1) *
                           sizeof(struct dr_query_slot),
                   "query pool", &pool->bo);
   if (result == VK_SUCCESS)
      result = dr_bo_map(dev, pool->bo);
   if (result != VK_SUCCESS) {
      if (pool->bo)
         dr_bo_destroy(dev, pool->bo);
      vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
      return result;
   }

   memset(pool->bo->map, 0, pCreateInfo->queryCount *
                               sizeof(struct dr_query_slot));

   *pQueryPool = dr_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyQueryPool(VkDevice _device, VkQueryPool queryPool,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);

   if (!pool)
      return;

   dr_bo_destroy(dev, pool->bo);
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
dr_ResetQueryPool(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
                  uint32_t queryCount)
{
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);

   for (uint32_t i = 0; i < queryCount; i++) {
      struct dr_query_slot *slot = dr_query_slot(pool, firstQuery + i);
      slot->available = 0;
      slot->result = 0;
   }
}

static bool
dr_query_available(const struct dr_query_pool *pool, uint32_t query)
{
   return p_atomic_read(&dr_query_slot(pool, query)->available) != 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_GetQueryPoolResults(VkDevice _device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount,
                       size_t dataSize, void *pData, VkDeviceSize stride,
                       VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);
   VkResult status = VK_SUCCESS;

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;
      bool available = dr_query_available(pool, query);

      if (!available && (flags & VK_QUERY_RESULT_WAIT_BIT)) {
         /* what it waits for was submitted: some seconds are plenty */
         const int64_t timeout = os_time_get_nano() + 10ll * 1000000000;
         while (!(available = dr_query_available(pool, query))) {
            if (os_time_get_nano() > timeout)
               return vk_device_set_lost(&dev->vk, "query timeout");
            os_time_sleep(10);
         }
      }

      p_atomic_read(&dr_query_slot(pool, query)->available);
      const uint64_t result = dr_query_slot(pool, query)->result;
      char *dst = (char *)pData + i * stride;
      const bool write = available || (flags & VK_QUERY_RESULT_PARTIAL_BIT);

      if (!available)
         status = VK_NOT_READY;

      if (flags & VK_QUERY_RESULT_64_BIT) {
         if (write)
            ((uint64_t *)dst)[0] = result;
         if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
            ((uint64_t *)dst)[1] = available;
      } else {
         if (write)
            ((uint32_t *)dst)[0] = result;
         if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
            ((uint32_t *)dst)[1] = available;
      }
   }

   return status;
}

static void
dr_mem_write64(struct dr_cs *cs, uint64_t iova, uint64_t value)
{
   dr_cs_pkt7(cs, CP_MEM_WRITE, 4);
   dr_cs_emit_qw(cs, iova);
   dr_cs_emit_qw(cs, value);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                     uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);
   struct dr_cs *cs = &cmd->cs;

   /* not over what the queries before still write */
   dr_cs_wfi(cs);
   for (uint32_t i = 0; i < queryCount; i++) {
      dr_cs_pkt7(cs, CP_MEM_WRITE, 6);
      dr_cs_emit_qw(cs, dr_query_iova(pool, firstQuery + i));
      dr_cs_emit_qw(cs, 0); /* available */
      dr_cs_emit_qw(cs, 0); /* result */
   }
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

/* the count of the samples that passed into iova */
static void
dr_emit_sample_count(struct dr_cmd_buffer *cmd, uint64_t iova)
{
   struct dr_cs *cs = &cmd->cs;

   dr_cs_reg(cs, REG_A5XX_RB_SAMPLE_COUNT_CONTROL,
             A5XX_RB_SAMPLE_COUNT_CONTROL_COPY);
   dr_cs_pkt4(cs, REG_A5XX_RB_SAMPLE_COUNT_ADDR, 2);
   dr_cs_emit_qw(cs, iova);
   dr_emit_event(cs, cmd->cs.dev, ZPASS_DONE, false);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t query, VkQueryControlFlags flags,
                           uint32_t index)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);

   assert(pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION);
   if (cmd->state.render.active)
      cmd->state.render.no_binning = true;
   dr_emit_sample_count(cmd, dr_query_field(pool, query, start));
   cmd->state.occlusion_start = dr_query_field(pool, query, start);
}

/* the count written over a mark, waited for */
static void
dr_emit_sample_count_wait(struct dr_cmd_buffer *cmd, uint64_t iova)
{
   struct dr_cs *cs = &cmd->cs;

   dr_mem_write64(cs, iova, ~0ull);
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);

   dr_emit_sample_count(cmd, iova);

   dr_cs_pkt7(cs, CP_WAIT_REG_MEM, 6);
   dr_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_NE) |
                  CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY));
   dr_cs_emit_qw(cs, iova);
   dr_cs_emit(cs, CP_WAIT_REG_MEM_3_REF(0xffffffff));
   dr_cs_emit(cs, CP_WAIT_REG_MEM_4_MASK(0xffffffff));
   dr_cs_emit(cs, CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(16));
}

uint64_t
dr_query_pause(struct dr_cmd_buffer *cmd)
{
   uint64_t scratch;

   if (!cmd->state.occlusion_start ||
       !dr_cmd_alloc(cmd, 32, 16, &scratch))
      return 0;
   dr_emit_sample_count_wait(cmd, scratch);
   return scratch;
}

void
dr_query_resume(struct dr_cmd_buffer *cmd, uint64_t scratch)
{
   struct dr_cs *cs = &cmd->cs;
   const uint64_t start = cmd->state.occlusion_start;

   if (!scratch || !start)
      return;
   dr_emit_sample_count_wait(cmd, scratch + 16);

   /* start += after - before */
   dr_cs_pkt7(cs, CP_MEM_TO_MEM, 9);
   dr_cs_emit(cs, CP_MEM_TO_MEM_0_DOUBLE | CP_MEM_TO_MEM_0_NEG_C);
   dr_cs_emit_qw(cs, start);
   dr_cs_emit_qw(cs, start);
   dr_cs_emit_qw(cs, scratch + 16);
   dr_cs_emit_qw(cs, scratch);
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

/* In a render pass of several views, the query takes as many in a row: the
 * first counts them all, and the others are there, of nothing
 */
static void
dr_query_end_views(struct dr_cmd_buffer *cmd, struct dr_query_pool *pool,
                   uint32_t query)
{
   struct dr_cs *cs = &cmd->cs;
   const uint32_t views = cmd->state.render.active
                             ? util_bitcount(cmd->state.render.view_mask)
                             : 0;

   for (uint32_t i = 1; i < views; i++) {
      dr_cs_pkt7(cs, CP_MEM_WRITE, 6);
      dr_cs_emit_qw(cs, dr_query_iova(pool, query + i));
      dr_cs_emit_qw(cs, 1); /* available */
      dr_cs_emit_qw(cs, 0); /* result */
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                         uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);
   struct dr_cs *cs = &cmd->cs;
   const uint64_t stop = dr_query_field(pool, query, stop);
   const uint64_t result = dr_query_field(pool, query, result);

   cmd->state.occlusion_start = 0;

   /* the count written over a mark, which is then waited away */
   dr_mem_write64(cs, stop, ~0ull);
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);

   dr_emit_sample_count(cmd, stop);

   dr_cs_pkt7(cs, CP_WAIT_REG_MEM, 6);
   dr_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_NE) |
                  CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY));
   dr_cs_emit_qw(cs, stop);
   dr_cs_emit(cs, CP_WAIT_REG_MEM_3_REF(0xffffffff));
   dr_cs_emit(cs, CP_WAIT_REG_MEM_4_MASK(0xffffffff));
   dr_cs_emit(cs, CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(16));

   /* result += stop - start */
   dr_cs_pkt7(cs, CP_MEM_TO_MEM, 9);
   dr_cs_emit(cs, CP_MEM_TO_MEM_0_DOUBLE | CP_MEM_TO_MEM_0_NEG_C);
   dr_cs_emit_qw(cs, result);
   dr_cs_emit_qw(cs, result);
   dr_cs_emit_qw(cs, stop);
   dr_cs_emit_qw(cs, dr_query_field(pool, query, start));
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);

   dr_mem_write64(cs, dr_query_field(pool, query, available), 1);
   dr_query_end_views(cmd, pool, query);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                      VkPipelineStageFlags2 stage, VkQueryPool queryPool,
                      uint32_t query)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);
   struct dr_cs *cs = &cmd->cs;

   /* in GMEM, written for each tile */
   if (cmd->state.render.active)
      cmd->state.render.no_gmem = true;

   /* in a render pass of several views, one for each view in a row */
   const uint32_t views =
      cmd->state.render.active && cmd->state.render.view_mask
         ? util_bitcount(cmd->state.render.view_mask)
         : 1;

   /* after all that was before it, over a mark the availability waits to
    * be gone: the event writes after the CP goes on
    */
   for (uint32_t i = 0; i < views; i++)
      dr_mem_write64(cs, dr_query_field(pool, query + i, result), ~0ull);
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   dr_cs_wfi(cs);
   for (uint32_t i = 0; i < views; i++) {
      dr_cs_pkt7(cs, CP_EVENT_WRITE, 4);
      dr_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(RB_DONE_TS) |
                     CP_EVENT_WRITE_0_TIMESTAMP);
      dr_cs_emit_qw(cs, dr_query_field(pool, query + i, result));
      dr_cs_emit(cs, 0);
   }

   dr_cs_wfi(cs);
   for (uint32_t i = 0; i < views; i++) {
      dr_cs_pkt7(cs, CP_WAIT_REG_MEM, 6);
      dr_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_NE) |
                     CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY));
      /* the high half, which a timestamp never has all ones */
      dr_cs_emit_qw(cs, dr_query_field(pool, query + i, result) + 4);
      dr_cs_emit(cs, CP_WAIT_REG_MEM_3_REF(0xffffffff));
      dr_cs_emit(cs, CP_WAIT_REG_MEM_4_MASK(0xffffffff));
      dr_cs_emit(cs, CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(16));
   }
   for (uint32_t i = 0; i < views; i++)
      dr_mem_write64(cs, dr_query_field(pool, query + i, available), 1);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t firstQuery, uint32_t queryCount,
                           VkBuffer dstBuffer, VkDeviceSize dstOffset,
                           VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_query_pool, pool, queryPool);
   VK_FROM_HANDLE(dr_buffer, buffer, dstBuffer);
   struct dr_cs *cs = &cmd->cs;
   const bool is64 = flags & VK_QUERY_RESULT_64_BIT;
   const uint32_t elem = is64 ? 8 : 4;
   const uint32_t copy_flags = is64 ? CP_MEM_TO_MEM_0_DOUBLE : 0;

   /* what wrote the slots is in memory: the queries were ended before on
    * the one queue, so they are done after the wait for idle, without the
    * availability polled (which hangs after renderings resumed in other
    * command buffers)
    */
   dr_cs_wfi(cs);
   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   /* nor read by CP_COND_EXEC ahead of the writes of the ME */
   dr_cs_pkt7(cs, CP_WAIT_FOR_ME, 0);

   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;
      const uint64_t dst = buffer->iova + dstOffset + i * stride;
      const uint64_t available = dr_query_field(pool, query, available);
      const uint64_t result = dr_query_field(pool, query, result);

      if (flags & (VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_PARTIAL_BIT)) {
         dr_cs_pkt7(cs, CP_MEM_TO_MEM, 5);
         dr_cs_emit(cs, copy_flags);
         dr_cs_emit_qw(cs, dst);
         dr_cs_emit_qw(cs, result);
      } else {
         /* the result of the available ones only: the packets after
          * CP_COND_EXEC are to be in its chunk of the stream
          */
         dr_cs_reserve(cs, 7 + 6);
         dr_cs_pkt7(cs, CP_COND_EXEC, 6);
         dr_cs_emit_qw(cs, available);
         dr_cs_emit_qw(cs, dr_global_iova(cmd->cs.dev, zero));
         dr_cs_emit(cs, 0);
         dr_cs_emit(cs, 6);
         dr_cs_pkt7(cs, CP_MEM_TO_MEM, 5);
         dr_cs_emit(cs, copy_flags);
         dr_cs_emit_qw(cs, dst);
         dr_cs_emit_qw(cs, result);
      }

      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         dr_cs_pkt7(cs, CP_MEM_TO_MEM, 5);
         dr_cs_emit(cs, copy_flags);
         dr_cs_emit_qw(cs, dst + elem);
         dr_cs_emit_qw(cs, available);
      }
   }

   dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

/*
 * The events
 */

struct dr_event {
   struct vk_object_base base;
   struct dr_bo *bo;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)

uint64_t
dr_event_iova(VkEvent _event)
{
   VK_FROM_HANDLE(dr_event, event, _event);

   return event->bo->iova;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateEvent(VkDevice _device, const VkEventCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator, VkEvent *pEvent)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   struct dr_event *event = vk_object_zalloc(&dev->vk, pAllocator,
                                             sizeof(*event),
                                             VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = dr_bo_create(dev, 64, "event", &event->bo);
   if (result == VK_SUCCESS)
      result = dr_bo_map(dev, event->bo);
   if (result != VK_SUCCESS) {
      if (event->bo)
         dr_bo_destroy(dev, event->bo);
      vk_object_free(&dev->vk, pAllocator, event);
      return result;
   }

   *(volatile uint32_t *)event->bo->map = 0;
   *pEvent = dr_event_to_handle(event);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyEvent(VkDevice _device, VkEvent _event,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_event, event, _event);

   if (!event)
      return;

   dr_bo_destroy(dev, event->bo);
   vk_object_free(&dev->vk, pAllocator, event);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_event, event, _event);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   return *(volatile uint32_t *)event->bo->map ? VK_EVENT_SET
                                               : VK_EVENT_RESET;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_SetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(dr_event, event, _event);

   *(volatile uint32_t *)event->bo->map = 1;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_ResetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(dr_event, event, _event);

   *(volatile uint32_t *)event->bo->map = 0;
   return VK_SUCCESS;
}

/* the event written after all that was before it */
static void
dr_write_event(struct dr_cmd_buffer *cmd, struct dr_event *event,
               uint32_t value)
{
   struct dr_cs *cs = &cmd->cs;

   dr_emit_flushes(cs, cmd->cs.dev,
                   DR_FLUSH_CCU_COLOR | DR_FLUSH_CCU_DEPTH | DR_FLUSH_CACHE |
                   DR_WAIT_FOR_IDLE);
   dr_cs_pkt7(cs, CP_MEM_WRITE, 3);
   dr_cs_emit_qw(cs, event->bo->iova);
   dr_cs_emit(cs, value);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdSetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_event, event, _event);

   dr_write_event(cmd, event, 1);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdResetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                  VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_event, event, _event);

   dr_write_event(cmd, event, 0);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdWaitEvents2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                  const VkEvent *pEvents,
                  const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_cs *cs = &cmd->cs;

   for (uint32_t i = 0; i < eventCount; i++) {
      VK_FROM_HANDLE(dr_event, event, pEvents[i]);

      dr_cs_pkt7(cs, CP_WAIT_REG_MEM, 6);
      dr_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_EQ) |
                     CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY));
      dr_cs_emit_qw(cs, event->bo->iova);
      dr_cs_emit(cs, CP_WAIT_REG_MEM_3_REF(1));
      dr_cs_emit(cs, CP_WAIT_REG_MEM_4_MASK(~0u));
      dr_cs_emit(cs, CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(16));
   }

   /* and what is after them sees what was before the set */
   dr_emit_flushes(cs, cmd->cs.dev, DR_FLUSH_ALL);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdWriteBufferMarker2AMD(VkCommandBuffer commandBuffer,
                            VkPipelineStageFlags2 stage, VkBuffer dstBuffer,
                            VkDeviceSize dstOffset, uint32_t marker)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, dstBuffer);
   struct dr_cs *cs = &cmd->cs;

   /* after what was before it of the stage: all, but at the top */
   if (stage & ~(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT))
      dr_cs_wfi(cs);
   dr_cs_pkt7(cs, CP_MEM_WRITE, 3);
   dr_cs_emit_qw(cs, buffer->iova + dstOffset);
   dr_cs_emit(cs, marker);
}
