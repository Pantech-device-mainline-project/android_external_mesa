/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_queue.h"

#include "util/u_dynarray.h"

#include "vk_drm_syncobj.h"

#include "dr_bo.h"
#include "dr_cmd_buffer.h"
#include "dr_cs.h"
#include "dr_device.h"
#include "dr_drm.h"
#include "dr_physical_device.h"

static void
dr_add_syncobjs(struct util_dynarray *out, struct vk_sync *sync,
                uint64_t value)
{
   struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(sync);
   assert(syncobj);

   struct drm_msm_syncobj s = {
      .handle = syncobj->syncobj,
      /* 0 for the binary ones */
      .point = (sync->flags & VK_SYNC_IS_TIMELINE) ? value : 0,
   };
   util_dynarray_append(out, s);
}

static void
dr_add_cmd(struct util_dynarray *cmds, const struct dr_bo *bo,
           uint32_t offset, uint32_t size_bytes)
{
   struct drm_msm_gem_submit_cmd cmd = {
      .type = MSM_SUBMIT_CMD_BUF,
      .submit_idx = bo->submit_index,
      .submit_offset = offset,
      .size = size_bytes,
   };
   util_dynarray_append(cmds, cmd);
}

static VkResult
dr_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct dr_queue *queue = container_of(vk_queue, struct dr_queue, vk);
   struct dr_device *dev = container_of(vk_queue->base.device,
                                        struct dr_device, vk);
   struct util_dynarray in_syncs, out_syncs, cmds, bos;
   VkResult result = VK_SUCCESS;

   util_dynarray_init(&in_syncs, NULL);
   util_dynarray_init(&out_syncs, NULL);
   util_dynarray_init(&cmds, NULL);
   util_dynarray_init(&bos, NULL);

   for (uint32_t i = 0; i < submit->wait_count; i++)
      dr_add_syncobjs(&in_syncs, submit->waits[i].sync,
                      submit->waits[i].wait_value);
   for (uint32_t i = 0; i < submit->signal_count; i++)
      dr_add_syncobjs(&out_syncs, submit->signals[i].sync,
                      submit->signals[i].signal_value);

   /* Every BO, for now: the command buffers do not track theirs yet. Held
    * until the kernel has the submit, so that none is freed under it.
    */
   simple_mtx_lock(&dev->bo_mutex);

   uint32_t index = 0;
   list_for_each_entry(struct dr_bo, bo, &dev->bos, link) {
      struct drm_msm_gem_submit_bo sbo = {
         .flags = MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE,
         .handle = bo->handle,
         .presumed = bo->iova,
      };
      bo->submit_index = index++;
      util_dynarray_append(&bos, sbo);
   }

   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct dr_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct dr_cmd_buffer, vk);

      util_dynarray_foreach(&cmd->cs.chunks, struct dr_cs_chunk, chunk) {
         if (chunk->used_dw)
            dr_add_cmd(&cmds, chunk->bo, 0, chunk->used_dw * 4);
      }
   }

   /* the kernel wants something to run, for the fences */
   if (!util_dynarray_num_elements(&cmds, struct drm_msm_gem_submit_cmd))
      dr_add_cmd(&cmds, dev->global_bo, 0, 4);

   uint32_t nr_in = util_dynarray_num_elements(
      &in_syncs, struct drm_msm_syncobj);
   uint32_t nr_out = util_dynarray_num_elements(
      &out_syncs, struct drm_msm_syncobj);

   struct drm_msm_gem_submit req = {
      .flags = MSM_PIPE_3D0 |
               (nr_in ? MSM_SUBMIT_SYNCOBJ_IN : 0) |
               (nr_out ? MSM_SUBMIT_SYNCOBJ_OUT : 0),
      .nr_bos = index,
      .nr_cmds = util_dynarray_num_elements(&cmds,
                                            struct drm_msm_gem_submit_cmd),
      .bos = (uintptr_t)bos.data,
      .cmds = (uintptr_t)cmds.data,
      .queueid = queue->msm_queue_id,
      .in_syncobjs = (uintptr_t)in_syncs.data,
      .out_syncobjs = (uintptr_t)out_syncs.data,
      .nr_in_syncobjs = nr_in,
      .nr_out_syncobjs = nr_out,
      .syncobj_stride = sizeof(struct drm_msm_syncobj),
   };

   int ret = dr_drm_submit(dev->fd, &req);

   simple_mtx_unlock(&dev->bo_mutex);

   if (ret)
      result = vk_device_set_lost(&dev->vk, "submit failed: %s",
                                  strerror(-ret));

   util_dynarray_fini(&in_syncs);
   util_dynarray_fini(&out_syncs);
   util_dynarray_fini(&cmds);
   util_dynarray_fini(&bos);

   return result;
}

VkResult
dr_queue_init(struct dr_device *dev, struct dr_queue *queue,
              const VkDeviceQueueCreateInfo *create_info, uint32_t index)
{
   const VkDeviceQueueGlobalPriorityCreateInfoKHR *prio_info =
      vk_find_struct_const(create_info->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   const VkQueueGlobalPriorityKHR global = prio_info
      ? prio_info->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;

   /* of those the queue family has, which the query tells */
   VkQueueFamilyGlobalPriorityPropertiesKHR props;
   dr_physical_device_get_global_priorities(dev->pdev, &props);
   bool valid = false;
   for (uint32_t i = 0; i < props.priorityCount; i++)
      valid |= props.priorities[i] == global;
   if (!valid && dev->vk.enabled_features.globalPriorityQuery)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   VkResult result = vk_queue_init(&queue->vk, &dev->vk, create_info, index);
   if (result != VK_SUCCESS)
      return result;

   /* to those of the kernel, 0 the highest, as turnip */
   const uint32_t level =
      global == VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR ? 3 :
      global == VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR ? 1 :
      global == VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR ? 0 : 2;
   /* with one ring there are only a high, a normal and a low one: rounded up,
    * the medium was the low one, below what the kernel gives to others
    */
   const uint32_t prio = dev->pdev->priority_count <= 3
      ? (dev->pdev->priority_count - 1) * level / 3
      : DIV_ROUND_UP((dev->pdev->priority_count - 1) * level, 3);
   if (dr_drm_submitqueue_new(dev->fd, prio, &queue->msm_queue_id)) {
      vk_queue_finish(&queue->vk);
      return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                       "could not make a submit queue");
   }

   queue->vk.driver_submit = dr_queue_submit;

   return VK_SUCCESS;
}

void
dr_queue_finish(struct dr_device *dev, struct dr_queue *queue)
{
   vk_queue_finish(&queue->vk);
   dr_drm_submitqueue_close(dev->fd, queue->msm_queue_id);
}
