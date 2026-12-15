/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The command buffers of a3xx: the packets are of type 0 and 3, and the
 * addresses of 32 bits
 */

#include "dr_a3xx.h"

#include "dr_bo.h"
#include "dr_buffer.h"
#include "dr_cmd_buffer.h"
#include "dr_device.h"

/* the dwords of a CP_MEM_WRITE */
#define DR_A3XX_MEM_WRITE_MAX_DW 64

/* What the shaders and the RB wrote out to memory, and UCHE dropped */
static void
dr_a3xx_emit_flush_all(struct dr_cs *cs)
{
   dr_a3xx_wfi(cs);
   dr_cs_pkt3(cs, CP_EVENT_WRITE, 1);
   dr_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
   dr_a3xx_wfi(cs);

   dr_cs_pkt0(cs, REG_A3XX_UCHE_CACHE_INVALIDATE0_REG, 2);
   dr_cs_emit(cs, A3XX_UCHE_CACHE_INVALIDATE0_REG_ADDR(0));
   dr_cs_emit(cs, A3XX_UCHE_CACHE_INVALIDATE1_REG_ADDR(0) |
                  A3XX_UCHE_CACHE_INVALIDATE1_REG_OPCODE(INVALIDATE) |
                  A3XX_UCHE_CACHE_INVALIDATE1_REG_ENTIRE_CACHE);
   dr_a3xx_wfi(cs);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a3xx_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                           const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);

   memset(&cmd->state, 0, sizeof(cmd->state));
   cmd->state.dirty = DR_DIRTY_ALL;
   vk_dynamic_graphics_state_init(&cmd->vk.dynamic_graphics_state);
   cmd->vk.dynamic_graphics_state.vi = &cmd->state.vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations = &cmd->state.sl;

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      dr_a3xx_wfi(&cmd->cs);
      dr_cs_pkt3(&cmd->cs, CP_INVALIDATE_STATE, 1);
      dr_cs_emit(&cmd->cs, 0x7fff);
      dr_a3xx_emit_flush_all(&cmd->cs);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a3xx_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      dr_a3xx_emit_flush_all(&cmd->cs);

   dr_cs_flush(&cmd->cs);
   if (cmd->cs.status != VK_SUCCESS)
      vk_command_buffer_set_error(&cmd->vk, cmd->cs.status);

   return vk_command_buffer_end(&cmd->vk);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                            const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_a3xx_emit_flush_all(&cmd->cs);
}

/* Written by the CP. data is one dword repeated when fill.
 *
 * TODO: the large fills with a dispatch
 */
static void
dr_a3xx_mem_write(struct dr_cs *cs, uint64_t iova, const uint32_t *data,
                  uint64_t dwords, bool fill)
{
   while (dwords) {
      const uint32_t n = MIN2(dwords, DR_A3XX_MEM_WRITE_MAX_DW);

      dr_cs_pkt3(cs, CP_MEM_WRITE, 1 + n);
      dr_cs_emit(cs, iova);
      for (uint32_t i = 0; i < n; i++)
         dr_cs_emit(cs, fill ? *data : data[i]);

      iova += n * 4;
      dwords -= n;
      if (!fill)
         data += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                        VkDeviceSize dstOffset, VkDeviceSize dataSize,
                        const void *pData)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, dst, dstBuffer);

   dr_a3xx_mem_write(&cmd->cs, dst->iova + dstOffset, pData, dataSize / 4,
                     false);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                      VkDeviceSize dstOffset, VkDeviceSize fillSize,
                      uint32_t data)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, dst, dstBuffer);

   const uint64_t size =
      vk_buffer_range(&dst->vk, dstOffset, fillSize) & ~3ull;
   dr_a3xx_mem_write(&cmd->cs, dst->iova + dstOffset, &data, size / 4, true);
}
