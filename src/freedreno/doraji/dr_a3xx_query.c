/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The occlusion queries of a3xx, as fd3_query.c has them, and the events.
 * The CP does no arithmetic on memory: the counts at the start and at the end
 * of a query stay in its slot, and who reads the result takes the difference.
 *
 * There are no timestamps: the counters there are count the clocks of the
 * GPU, which change.
 */

#include "dr_a3xx.h"

#include "util/os_time.h"
#include "vk_query_pool.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_device.h"

struct dr_a3xx_query_pool {
   struct vk_query_pool vk;
   struct dr_bo *bo;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_a3xx_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

#define dr_a3xx_query_iova(pool, query, field)                              \
   ((uint32_t)(pool)->bo->iova +                                            \
    (query) * (uint32_t)sizeof(struct dr_a3xx_query_slot) +                 \
    (uint32_t)offsetof(struct dr_a3xx_query_slot, field))

static struct dr_a3xx_query_slot *
dr_a3xx_query_slot(const struct dr_a3xx_query_pool *pool, uint32_t query)
{
   return (struct dr_a3xx_query_slot *)pool->bo->map + query;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a3xx_CreateQueryPool(VkDevice _device,
                        const VkQueryPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   const uint64_t size = (uint64_t)MAX2(pCreateInfo->queryCount, 1) *
                         sizeof(struct dr_a3xx_query_slot);

   struct dr_a3xx_query_pool *pool =
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = dr_bo_create(dev, size, "query pool", &pool->bo);
   if (result == VK_SUCCESS)
      result = dr_bo_map(dev, pool->bo);
   if (result != VK_SUCCESS) {
      if (pool->bo)
         dr_bo_destroy(dev, pool->bo);
      vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
      return result;
   }

   memset(pool->bo->map, 0, size);

   *pQueryPool = dr_a3xx_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_DestroyQueryPool(VkDevice _device, VkQueryPool queryPool,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);

   if (!pool)
      return;

   dr_bo_destroy(dev, pool->bo);
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_ResetQueryPool(VkDevice device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);

   for (uint32_t i = 0; i < queryCount; i++)
      p_atomic_set(&dr_a3xx_query_slot(pool, firstQuery + i)->available, 0);
}

static bool
dr_a3xx_query_available(const struct dr_a3xx_query_pool *pool, uint32_t query)
{
   return p_atomic_read(&dr_a3xx_query_slot(pool, query)->available) != 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a3xx_GetQueryPoolResults(VkDevice _device, VkQueryPool queryPool,
                            uint32_t firstQuery, uint32_t queryCount,
                            size_t dataSize, void *pData, VkDeviceSize stride,
                            VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);
   VkResult status = VK_SUCCESS;

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;
      const struct dr_a3xx_query_slot *slot = dr_a3xx_query_slot(pool, query);
      bool available = dr_a3xx_query_available(pool, query);

      if (!available && (flags & VK_QUERY_RESULT_WAIT_BIT)) {
         /* what it waits for was submitted: some seconds are plenty */
         const int64_t timeout = os_time_get_nano() + 10ll * 1000000000;
         while (!(available = dr_a3xx_query_available(pool, query))) {
            if (os_time_get_nano() > timeout)
               return vk_device_set_lost(&dev->vk, "query timeout");
            os_time_sleep(10);
         }
      }

      /* nothing is known of one that has not ended */
      uint64_t result = 0;
      if (available) {
         for (uint32_t c = 0; c < ARRAY_SIZE(slot->start); c += 4)
            result += slot->stop[c] - slot->start[c];
         result -= slot->skipped;
      } else {
         status = VK_NOT_READY;
      }

      char *dst = (char *)pData + i * stride;
      const bool write = available || (flags & VK_QUERY_RESULT_PARTIAL_BIT);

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

/* Waits for a dword of memory to be a value, or not to be */
static void
dr_a3xx_wait_mem(struct dr_cs *cs, uint32_t iova, uint32_t value, bool equal)
{
   dr_cs_pkt3(cs, CP_WAIT_REG_MEM, 5);
   dr_cs_emit(cs, CP_COND_WRITE_0_FUNCTION(equal ? WRITE_EQ : WRITE_NE) |
                  CP_COND_WRITE_0_POLL_MEMORY);
   dr_cs_emit(cs, iova);
   dr_cs_emit(cs, value);
   dr_cs_emit(cs, ~0u);
   dr_cs_emit(cs, 16); /* the clocks between the reads */
}

static void
dr_a3xx_write_dword(struct dr_cs *cs, uint32_t iova, uint32_t value)
{
   dr_a3xx_mem_write(cs, iova, &value, 1, false);
}

/* The counts of the samples that passed to iova, which are there after: over
 * a mark that is waited for to be gone
 */
static void
dr_a3xx_emit_sample_count(struct dr_cs *cs, uint32_t iova)
{
   dr_a3xx_wfi(cs);
   dr_a3xx_write_dword(cs, iova, ~0u);
   dr_a3xx_wfi(cs);

   dr_cs_reg0(cs, REG_A3XX_RB_SAMPLE_COUNT_ADDR, iova);
   dr_cs_reg0(cs, REG_A3XX_RB_SAMPLE_COUNT_CONTROL,
              A3XX_RB_SAMPLE_COUNT_CONTROL_COPY);

   dr_cs_pkt3(cs, CP_DRAW_INDX, 3);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, DI_PT_POINTLIST_PSIZE | DI_SRC_SEL_AUTO_INDEX << 6 |
                  IGNORE_VISIBILITY << 9 | 1 << 14);
   dr_cs_emit(cs, 0);

   dr_cs_pkt3(cs, CP_EVENT_WRITE, 1);
   dr_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(ZPASS_DONE));
   /* without it the counts stay in the RB, and the wait never ends */
   dr_cs_pkt3(cs, CP_EVENT_WRITE, 1);
   dr_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
   dr_a3xx_wfi(cs);
   dr_a3xx_wait_mem(cs, iova, ~0u, false);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                          uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);

   dr_a3xx_wfi(&cmd->cs);
   for (uint32_t i = 0; i < queryCount; i++) {
      dr_a3xx_write_dword(
         &cmd->cs, dr_a3xx_query_iova(pool, firstQuery + i, available), 0);
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer,
                                VkQueryPool queryPool, uint32_t query,
                                VkQueryControlFlags flags, uint32_t index)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);

   dr_a3xx_render_sysmem(cmd);
   cmd->state.queries++;
   cmd->state.query_iova = dr_a3xx_query_iova(pool, query, available);
   dr_a3xx_write_dword(&cmd->cs, dr_a3xx_query_iova(pool, query, skipped), 0);
   dr_a3xx_emit_sample_count(&cmd->cs, dr_a3xx_query_iova(pool, query, start));
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer,
                              VkQueryPool queryPool, uint32_t query,
                              uint32_t index)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);
   struct dr_cs *cs = &cmd->cs;
   /* in a render pass of several views the query takes as many in a row: the
    * first counts them all, the others nothing
    */
   const uint32_t views = cmd->state.render.active
                             ? util_bitcount(cmd->state.render.view_mask) : 0;

   cmd->state.queries--;
   dr_a3xx_emit_sample_count(cs, dr_a3xx_query_iova(pool, query, stop));
   dr_a3xx_write_dword(cs, dr_a3xx_query_iova(pool, query, available), 1);

   for (uint32_t i = 1; i < views; i++) {
      const uint32_t zero = 0;
      dr_a3xx_mem_write(cs, dr_a3xx_query_iova(pool, query + i, start), &zero,
                        sizeof(((struct dr_a3xx_query_slot *)0)->start) / 2,
                        true);
      dr_a3xx_write_dword(cs, dr_a3xx_query_iova(pool, query + i, skipped),
                          0);
      dr_a3xx_write_dword(cs, dr_a3xx_query_iova(pool, query + i, available),
                          1);
   }
}

/* The samples of the draws of the driver, as the clears and the blits are, are
 * not of the query going on: they are counted apart, and added up by a
 * dispatch, as there may be many
 */
void
dr_a3xx_pause_query(struct dr_cmd_buffer *cmd)
{
   if (cmd->state.queries && !cmd->state.query_paused++) {
      dr_a3xx_emit_sample_count(
         &cmd->cs, cmd->state.query_iova +
                   offsetof(struct dr_a3xx_query_slot, skip_start));
   }
}

void
dr_a3xx_resume_query(struct dr_cmd_buffer *cmd)
{
   if (!cmd->state.queries || --cmd->state.query_paused)
      return;

   dr_a3xx_emit_sample_count(
      &cmd->cs, cmd->state.query_iova +
                offsetof(struct dr_a3xx_query_slot, skip_stop));
   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_meta_count_skipped(cmd, cmd->state.query_iova);
   dr_a3xx_emit_flush_all(&cmd->cs);
}

/* Not asked for, with no valid bits: nothing, and there */
VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                           VkPipelineStageFlags2 stage, VkQueryPool queryPool,
                           uint32_t query)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);

   dr_a3xx_write_dword(&cmd->cs, dr_a3xx_query_iova(pool, query, available), 1);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer,
                                VkQueryPool queryPool, uint32_t firstQuery,
                                uint32_t queryCount, VkBuffer dstBuffer,
                                VkDeviceSize dstOffset, VkDeviceSize stride,
                                VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_a3xx_query_pool, pool, queryPool);
   VK_FROM_HANDLE(dr_buffer, buffer, dstBuffer);
   const struct dr_a3xx_copy_query args = {
      .src = dr_a3xx_query_iova(pool, firstQuery, available),
      .dst = buffer->iova + dstOffset,
      .stride = stride,
      .count = queryCount,
      .flags = flags,
   };

   if (!queryCount)
      return;

   /* what the CP wrote, for the shader; the queries ended before on the one
    * queue are done after it
    */
   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_meta_copy_queries(cmd, &args);
}

/*
 * The events: a dword of memory each, see dr_query.c
 */

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdSetEvent2(VkCommandBuffer commandBuffer, VkEvent event,
                     const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_write_dword(&cmd->cs, dr_event_iova(event), 1);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdResetEvent2(VkCommandBuffer commandBuffer, VkEvent event,
                       VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_a3xx_emit_flush_all(&cmd->cs);
   dr_a3xx_write_dword(&cmd->cs, dr_event_iova(event), 0);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdWaitEvents2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                       const VkEvent *pEvents,
                       const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   for (uint32_t i = 0; i < eventCount; i++)
      dr_a3xx_wait_mem(&cmd->cs, dr_event_iova(pEvents[i]), 1, true);

   /* and what is after them sees what was before the set */
   dr_a3xx_emit_flush_all(&cmd->cs);
   cmd->state.array_count = 0;
   cmd->state.dirty |= DR_DIRTY_DESCRIPTORS;
}
