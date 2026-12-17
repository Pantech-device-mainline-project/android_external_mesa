/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_buffer.h"

#include "vk_android.h"

#include "dr_bo.h"
#include "dr_device.h"
#include "dr_formats.h"
#include "dr_memory.h"
#include "dr_physical_device.h"

/* a cache line, which is what the limits of the offsets say too */
#define DR_BUFFER_ALIGN 64

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateBuffer(VkDevice _device, const VkBufferCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   /* no memory is as large, and the size it needs would overflow */
   if (pCreateInfo->size > dev->vk.physical->properties.maxBufferSize)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   struct dr_buffer *buffer =
      vk_buffer_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pBuffer = dr_buffer_to_handle(buffer);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyBuffer(VkDevice _device, VkBuffer _buffer,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);

   if (!buffer)
      return;

   vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
}

VKAPI_ATTR void VKAPI_CALL
dr_GetDeviceBufferMemoryRequirements(
   VkDevice _device,
   const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = align64(pInfo->pCreateInfo->size, DR_BUFFER_ALIGN),
      .alignment = DR_BUFFER_ALIGN,
      .memoryTypeBits = 0x1,
   };

   vk_foreach_struct(stype, ext, pMemoryRequirements->pNext) {
      switch (stype) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *req = (void *)ext;
         req->prefersDedicatedAllocation = false;
         req->requiresDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(stype);
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_BindBufferMemory2(VkDevice _device, uint32_t bindInfoCount,
                     const VkBindBufferMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(dr_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(dr_device_memory, mem, pBindInfos[i].memory);

      buffer->iova = mem->bo->iova + pBindInfos[i].memoryOffset;
      buffer->vk.device_address = buffer->iova;

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status && status->pResult)
         *status->pResult = VK_SUCCESS;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
#if DETECT_OS_ANDROID
   if (pExternalBufferInfo->handleType ==
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) {
      vk_android_get_ahb_buffer_properties(physicalDevice, pExternalBufferInfo,
                                           pExternalBufferProperties);
      return;
   }
#endif
   pExternalBufferProperties->externalMemoryProperties =
      dr_external_memory_properties(pExternalBufferInfo->handleType);
}

VKAPI_ATTR uint64_t VKAPI_CALL
dr_GetBufferOpaqueCaptureAddress(VkDevice device,
                                 const VkBufferDeviceAddressInfo *pInfo)
{
   /* bufferDeviceAddressCaptureReplay is not supported */
   return 0;
}
