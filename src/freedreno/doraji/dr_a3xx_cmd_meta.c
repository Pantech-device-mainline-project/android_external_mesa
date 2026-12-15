/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What a3xx has no packets for, done by dispatches of the driver: the copies
 * of buffers, the large fills, and the commands that take their parameters
 * from a buffer, which are written to the command stream ahead of the CP
 */

#include "dr_a3xx.h"

#include "nir.h"
#include "nir_builder.h"

#include "vk_meta.h"

#include "dr_buffer.h"
#include "dr_device.h"

/* The fills the CP writes itself */
#define DR_A3XX_CP_FILL_MAX 1024

enum dr_a3xx_meta_key {
   DR_A3XX_META_PATCH_DISPATCH = VK_META_OBJECT_KEY_DRIVER_OFFSET,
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

static VkResult
dr_a3xx_get_patch_dispatch(struct dr_device *dev, VkPipelineLayout *layout,
                           VkPipeline *pipeline)
{
   const enum dr_a3xx_meta_key key = DR_A3XX_META_PATCH_DISPATCH;
   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct dr_a3xx_patch_dispatch),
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
      .nir = build_patch_dispatch(),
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

/* The groups at src to the packets at ib, which the CP is to call after */
void
dr_a3xx_meta_patch_dispatch(struct dr_cmd_buffer *cmd, uint32_t src,
                            uint32_t ib, const uint16_t local[3])
{
   struct dr_device *dev = cmd->cs.dev;
   const VkCommandBuffer handle = dr_cmd_buffer_to_handle(cmd);
   const struct dr_a3xx_patch_dispatch args = {
      .src = src,
      .ib = ib,
      .local = { local[0], local[1], local[2] },
   };
   struct dr_a3xx_meta_save save;
   VkPipelineLayout layout;
   VkPipeline pipeline;

   VkResult result = dr_a3xx_get_patch_dispatch(dev, &layout, &pipeline);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   dr_a3xx_meta_begin(cmd, &save);
   dev->vk.dispatch_table.CmdBindPipeline(
      handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   dev->vk.dispatch_table.CmdPushConstants(
      handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
   dev->vk.dispatch_table.CmdDispatch(handle, 1, 1, 1);
   dr_a3xx_meta_end(cmd, &save);

   /* out of UCHE before the CP reads it */
   dr_a3xx_emit_flush_all(&cmd->cs);
}
