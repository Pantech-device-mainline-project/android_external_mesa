/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_cmd_buffer.h"

#include "vk_command_pool.h"

#include "dr_bo.h"
#include "dr_device.h"
#include "dr_hw.h"

#define DR_CMD_UPLOAD_SIZE (64 * 1024)

static void
dr_cmd_push_sets_reset(struct dr_cmd_buffer *cmd)
{
   util_dynarray_foreach(&cmd->push_sets, void *, set)
      free(*set);
   util_dynarray_clear(&cmd->push_sets);
}

static void
dr_cmd_upload_reset(struct dr_cmd_buffer *cmd)
{
   util_dynarray_foreach(&cmd->upload.bos, struct dr_bo *, bo)
      dr_bo_cache_put(cmd->cs.dev, *bo);
   util_dynarray_clear(&cmd->upload.bos);
   cmd->upload.offset = 0;
}

void *
dr_cmd_alloc(struct dr_cmd_buffer *cmd, uint32_t size, uint32_t alignment,
             uint64_t *iova)
{
   struct dr_bo *bo = NULL;
   uint32_t offset = align(cmd->upload.offset, alignment);

   if (util_dynarray_num_elements(&cmd->upload.bos, struct dr_bo *)) {
      bo = util_dynarray_top(&cmd->upload.bos, struct dr_bo *);
      if (offset + size > bo->size)
         bo = NULL;
   }

   if (!bo) {
      VkResult result =
         dr_bo_cache_get(cmd->cs.dev,
                         MAX2(align(size, 4096), DR_CMD_UPLOAD_SIZE), "upload",
                         &bo);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return NULL;
      }
      util_dynarray_append(&cmd->upload.bos, bo);
      offset = 0;
   }

   cmd->upload.offset = offset + size;
   *iova = bo->iova + offset;
   return (char *)bo->map + offset;
}

static VkResult
dr_cmd_buffer_create(struct vk_command_pool *pool, VkCommandBufferLevel level,
                     struct vk_command_buffer **out)
{
   struct dr_device *dev = container_of(pool->base.device, struct dr_device,
                                        vk);

   struct dr_cmd_buffer *cmd =
      vk_zalloc(&pool->alloc, sizeof(*cmd), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmd)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_command_buffer_init_params params = {
      .pool = pool,
      .ops = &dr_cmd_buffer_ops,
      .level = level,
      .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
                         dev->vk.command_dispatch_table,
   };
   VkResult result = vk_command_buffer_init_with_params(&cmd->vk, &params);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return result;
   }

   dr_cs_init(&cmd->cs, dev, "command buffer");
   dr_cs_init(&cmd->rp_cs, dev, "render pass");
   util_dynarray_init(&cmd->rp_ibs, NULL);
   util_dynarray_init(&cmd->rp_patches, NULL);
   dr_cs_init(&cmd->bin_cs, dev, "binning");
   util_dynarray_init(&cmd->bin_ibs, NULL);
   util_dynarray_init(&cmd->rp_draws, NULL);
   util_dynarray_init(&cmd->rp_barriers, NULL);
   util_dynarray_init(&cmd->upload.bos, NULL);
   util_dynarray_init(&cmd->push_sets, NULL);

   *out = &cmd->vk;
   return VK_SUCCESS;
}

static void
dr_cmd_buffer_reset(struct vk_command_buffer *vk_cmd,
                    VkCommandBufferResetFlags flags)
{
   struct dr_cmd_buffer *cmd = container_of(vk_cmd, struct dr_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd->vk);
   if (cmd->rp_recording) {
      struct dr_cs cs = cmd->cs;
      cmd->cs = cmd->rp_cs;
      cmd->rp_cs = cs;
      cmd->rp_recording = false;
   }
   dr_cs_reset(&cmd->cs);
   dr_cs_reset(&cmd->rp_cs);
   util_dynarray_clear(&cmd->rp_ibs);
   util_dynarray_clear(&cmd->rp_patches);
   cmd->rp_binning = false;
   dr_cs_reset(&cmd->bin_cs);
   util_dynarray_clear(&cmd->bin_ibs);
   util_dynarray_clear(&cmd->rp_draws);
   util_dynarray_clear(&cmd->rp_barriers);
   dr_cmd_upload_reset(cmd);
   dr_cmd_push_sets_reset(cmd);
}

static void
dr_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct dr_cmd_buffer *cmd = container_of(vk_cmd, struct dr_cmd_buffer, vk);

   if (cmd->rp_recording) {
      struct dr_cs cs = cmd->cs;
      cmd->cs = cmd->rp_cs;
      cmd->rp_cs = cs;
   }
   dr_cs_finish(&cmd->cs);
   dr_cs_finish(&cmd->rp_cs);
   util_dynarray_fini(&cmd->rp_ibs);
   util_dynarray_fini(&cmd->rp_patches);
   dr_cs_finish(&cmd->bin_cs);
   util_dynarray_fini(&cmd->bin_ibs);
   util_dynarray_fini(&cmd->rp_draws);
   util_dynarray_fini(&cmd->rp_barriers);
   dr_cmd_upload_reset(cmd);
   util_dynarray_fini(&cmd->upload.bos);
   dr_cmd_push_sets_reset(cmd);
   util_dynarray_fini(&cmd->push_sets);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&cmd->vk.pool->alloc, cmd);
}

const struct vk_command_buffer_ops dr_cmd_buffer_ops = {
   .create = dr_cmd_buffer_create,
   .reset = dr_cmd_buffer_reset,
   .destroy = dr_cmd_buffer_destroy,
};

VKAPI_ATTR VkResult VKAPI_CALL
dr_a5xx_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);

   memset(&cmd->state, 0, sizeof(cmd->state));
   cmd->state.dirty = DR_DIRTY_ALL;
   /* of what was before the command buffer, nothing is known */
   cmd->state.uche_written = true;
   cmd->state.lrz_cntl = ~0u;
   vk_dynamic_graphics_state_init(&cmd->vk.dynamic_graphics_state);
   cmd->vk.dynamic_graphics_state.vi = &cmd->state.vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations = &cmd->state.sl;

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      dr_emit_init_hw(&cmd->cs, cmd->cs.dev);
   else if (pBeginInfo->flags &
            VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)
      dr_cmd_inherit_rendering(cmd, pBeginInfo);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_a5xx_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   /* all of it in memory for what waits for the submit */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      dr_emit_flushes(&cmd->cs, cmd->cs.dev, DR_FLUSH_ALL);

   dr_cs_flush(&cmd->cs);
   if (cmd->cs.status != VK_SUCCESS)
      vk_command_buffer_set_error(&cmd->vk, cmd->cs.status);
   if (cmd->rp_cs.status != VK_SUCCESS)
      vk_command_buffer_set_error(&cmd->vk, cmd->rp_cs.status);

   return vk_command_buffer_end(&cmd->vk);
}

/* TODO: the stages and the accesses, for less than all of the caches */
VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);

   dr_emit_flushes(&cmd->cs, cmd->cs.dev, DR_FLUSH_ALL);
   cmd->state.uche_written = false;
   /* what was drawn into the copies is to be read, see dr_feedback.c */
   if (cmd->state.render.active && cmd->state.fb.mask)
      cmd->state.fb.barrier = true;

   /* in a secondary, by the primary, which knows of the copies */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
       cmd->state.render.inherited) {
      const uint32_t chunks =
         util_dynarray_num_elements(&cmd->cs.chunks, struct dr_cs_chunk);
      if (chunks) {
         const struct dr_cs_chunk *chunk =
            util_dynarray_last_ptr(&cmd->cs.chunks, struct dr_cs_chunk);
         const struct dr_cs_mark mark = {
            .chunk = chunks - 1,
            .dw = cmd->cs.cur - (uint32_t *)chunk->bo->map,
         };
         util_dynarray_append(&cmd->rp_barriers, mark);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                      uint32_t commandBufferCount,
                      const VkCommandBuffer *pCmdBuffers)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_cs *cs = &cmd->cs;

   /* TODO: GMEM with secondaries, which may have queries */
   if (cmd->state.render.active)
      cmd->state.render.no_gmem = true;
   /* what the secondaries draw LRZ does not know of */
   cmd->state.lrz.view = NULL;
   /* and what they read of the colour attachments */
   if (cmd->state.render.active)
      dr_feedback_begin(cmd);
   dr_cmd_write_layer_bases(cmd);

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(dr_cmd_buffer, secondary, pCmdBuffers[i]);

      const uint32_t view_mask = cmd->state.render.active &&
                                 cmd->state.render.view_mask
                                    ? cmd->state.render.view_mask : 1;

      /* each chunk of it as an IB2, for each view */
      u_foreach_bit(view, view_mask) {
         if (cmd->state.render.view_mask) {
            dr_cmd_set_view(cmd, view);
            dr_cs_pkt7(cs, CP_MEM_WRITE, 3);
            dr_cs_emit_qw(cs, dr_global_iova(cs->dev, view));
            dr_cs_emit(cs, view);
            dr_cs_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         }

         /* in parts between its barriers, at which what was drawn into
          * the copies is copied back, for the draws after to read
          */
         const struct dr_cs_mark *mark =
            util_dynarray_begin(&secondary->rp_barriers);
         const struct dr_cs_mark *marks_end =
            util_dynarray_end(&secondary->rp_barriers);
         uint32_t c = 0;
         util_dynarray_foreach(&secondary->cs.chunks, struct dr_cs_chunk,
                               chunk) {
            uint32_t start = 0;
            for (; mark < marks_end && mark->chunk == c; mark++) {
               if (mark->dw > start)
                  dr_cmd_call_ib(cmd, chunk->bo->iova + start * 4,
                                 mark->dw - start);
               start = mark->dw;
               if (cmd->state.render.active && cmd->state.fb.mask) {
                  cmd->state.fb.barrier = true;
                  dr_feedback_begin(cmd);
               }
            }
            if (chunk->used_dw > start)
               dr_cmd_call_ib(cmd, chunk->bo->iova + start * 4,
                              chunk->used_dw - start);
            c++;
         }
      }
   }

   /* what they wrote of the state is not known */
   cmd->state.dirty = DR_DIRTY_ALL;
   cmd->state.uche_written = true;
   cmd->state.lrz_cntl = ~0u;
   BITSET_COPY(cmd->vk.dynamic_graphics_state.dirty,
               cmd->vk.dynamic_graphics_state.set);
}
