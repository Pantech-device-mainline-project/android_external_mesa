/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_device.h"

#include <fcntl.h>
#include <unistd.h>

#include "common/freedreno_pm4.h"

#include "dr_bo.h"
#include "dr_cmd_buffer.h"
#include "dr_physical_device.h"
#include "dr_shader.h"

#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"

static VkResult
dr_device_init_global(struct dr_device *dev)
{
   VkResult result = dr_bo_create(dev, align(sizeof(struct dr_global), 4096), "global",
                                   &dev->global_bo);
   if (result != VK_SUCCESS)
      return result;

   result = dr_bo_map(dev, dev->global_bo);
   if (result != VK_SUCCESS)
      return result;

   struct dr_global *global = dev->global_bo->map;
   memset(global, 0, sizeof(*global));
   /* one dword: a CP_NOP of type 3 has two */
   global->nop[0] = dev->pdev->info->chip < 5 ? CP_TYPE2_PKT
                                              : pm4_pkt7_hdr(CP_NOP, 0);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateDevice(VkPhysicalDevice physicalDevice,
                const VkDeviceCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator,
                VkDevice *pDevice)
{
   VK_FROM_HANDLE(dr_physical_device, pdev, physicalDevice);
   VkResult result;

   /* the commands of Adreno 4xx are not written yet */
   if (pdev->info->chip != 3 && pdev->info->chip != 5)
      return vk_errorf(pdev, VK_ERROR_INITIALIZATION_FAILED,
                       "no commands for Adreno %uxx yet", pdev->info->chip);

   struct dr_device *dev =
      vk_zalloc2(&pdev->vk.instance->alloc, pAllocator, sizeof(*dev), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* the commands of the generation, then the common entrypoints */
   const struct vk_device_entrypoint_table *gen_entrypoints;
   switch (pdev->info->chip) {
   case 3:
      gen_entrypoints = &dr_a3xx_device_entrypoints;
      break;
   case 4:
      gen_entrypoints = &dr_a4xx_device_entrypoints;
      break;
   default:
      gen_entrypoints = &dr_a5xx_device_entrypoints;
      break;
   }

   /* a3xx records the secondaries as a list of their commands: its IBs do not
    * nest as deep as they would need
    */
   const bool replay_secondaries = pdev->info->chip == 3;

   struct vk_device_dispatch_table dispatch_table;
   if (replay_secondaries) {
      vk_device_dispatch_table_from_entrypoints(
         &dispatch_table, &vk_cmd_enqueue_unless_primary_device_entrypoints,
         true);
   }
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, gen_entrypoints, !replay_secondaries);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &dr_device_entrypoints, false);

   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table, pCreateInfo,
                           pAllocator);
   if (result != VK_SUCCESS) {
      vk_free2(&pdev->vk.instance->alloc, pAllocator, dev);
      return result;
   }

   dev->pdev = pdev;
   dev->vk.command_buffer_ops = &dr_cmd_buffer_ops;
   if (replay_secondaries) {
      vk_device_dispatch_table_from_entrypoints(
         &dev->cmd_dispatch, gen_entrypoints, true);
      vk_device_dispatch_table_from_entrypoints(
         &dev->cmd_dispatch, &dr_device_entrypoints, false);
      vk_device_dispatch_table_from_entrypoints(
         &dev->cmd_dispatch, &vk_common_device_entrypoints, false);
      dev->vk.command_dispatch_table = &dev->cmd_dispatch;
   }
   dev->vk.shader_ops = &dr_device_shader_ops;
   simple_mtx_init(&dev->bo_mutex, mtx_plain);
   simple_mtx_init(&dev->shader_mutex, mtx_plain);
   simple_mtx_init(&dev->vsc_mutex, mtx_plain);
   simple_mtx_init(&dev->scratch_mutex, mtx_plain);
   simple_mtx_init(&dev->array_mutex, mtx_plain);
   util_dynarray_init(&dev->old_scratch_bos, NULL);
   list_inithead(&dev->bos);

   dev->fd = open(pdev->path, O_RDWR | O_CLOEXEC);
   if (dev->fd < 0) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "could not open %s", pdev->path);
      goto fail_open;
   }
   vk_device_set_drm_fd(&dev->vk, dev->fd);

   result = dr_device_init_global(dev);
   if (result != VK_SUCCESS)
      goto fail_shaders;

   result = dr_device_init_shaders(dev);
   if (result != VK_SUCCESS)
      goto fail_shaders;

   result = dr_device_init_meta(dev);
   if (result != VK_SUCCESS)
      goto fail_meta;

   /* the queues of the families, whose counts the runtime checked */
   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *info = &pCreateInfo->pQueueCreateInfos[i];

      for (uint32_t q = 0; q < info->queueCount; q++) {
         result = dr_queue_init(dev, &dev->queues[dev->queue_count], info, q);
         if (result != VK_SUCCESS)
            goto fail_queue;
         dev->queue_count++;
      }
   }

   *pDevice = dr_device_to_handle(dev);
   return VK_SUCCESS;

fail_queue:
   for (uint32_t i = 0; i < dev->queue_count; i++)
      dr_queue_finish(dev, &dev->queues[i]);
   dr_device_finish_meta(dev);
fail_meta:
   dr_device_finish_shaders(dev);
fail_shaders:
   dr_bo_destroy(dev, dev->shader_bo);
   dr_bo_destroy(dev, dev->global_bo);
   close(dev->fd);
fail_open:
   simple_mtx_destroy(&dev->shader_mutex);
   simple_mtx_destroy(&dev->scratch_mutex);
   simple_mtx_destroy(&dev->array_mutex);
   simple_mtx_destroy(&dev->vsc_mutex);
   simple_mtx_destroy(&dev->bo_mutex);
   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   if (!dev)
      return;

   for (uint32_t i = 0; i < dev->queue_count; i++)
      dr_queue_finish(dev, &dev->queues[i]);

   dr_device_finish_meta(dev);
   dr_device_finish_shaders(dev);
   if (dev->vsc_bo)
      dr_bo_destroy(dev, dev->vsc_bo);
   if (dev->scratch_bo)
      dr_bo_destroy(dev, dev->scratch_bo);
   util_dynarray_foreach(&dev->old_scratch_bos, struct dr_bo *, bo)
      dr_bo_destroy(dev, *bo);
   util_dynarray_fini(&dev->old_scratch_bos);
   simple_mtx_destroy(&dev->scratch_mutex);
   simple_mtx_destroy(&dev->array_mutex);
   dr_bo_destroy(dev, dev->global_bo);
   dr_bo_destroy(dev, dev->shader_bo);
   simple_mtx_destroy(&dev->shader_mutex);
   dr_bo_cache_finish(dev);
   assert(list_is_empty(&dev->bos));
   simple_mtx_destroy(&dev->vsc_mutex);

   close(dev->fd);
   simple_mtx_destroy(&dev->bo_mutex);
   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
}
