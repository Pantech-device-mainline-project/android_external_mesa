/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_memory.h"

#include "util/u_atomic.h"

#include <sys/mman.h>

#include "vk_android.h"
#include "vk_memory.h"
#include "vk_debug_utils.h"

#if DETECT_OS_ANDROID
#include <vndk/hardware_buffer.h>
#endif

#include <unistd.h>

#include "dr_bo.h"
#include "dr_device.h"
#include "dr_image.h"
#include "dr_physical_device.h"

VKAPI_ATTR VkResult VKAPI_CALL
dr_AllocateMemory(VkDevice _device,
                  const VkMemoryAllocateInfo *pAllocateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   assert(pAllocateInfo->memoryTypeIndex == 0);

   if (pAllocateInfo->allocationSize > dev->pdev->heap_size)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   struct dr_device_memory *mem =
      vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator,
                              sizeof(*mem));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkImportMemoryFdInfoKHR *fd_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   VkResult result;

   if (fd_info && fd_info->handleType) {
      assert(fd_info->handleType ==
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
             fd_info->handleType ==
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

      result = dr_bo_import(dev, fd_info->fd, &mem->bo);
      if (result == VK_SUCCESS &&
          mem->bo->size < pAllocateInfo->allocationSize) {
         dr_bo_destroy(dev, mem->bo);
         result = vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }

      /* the memory owns the fd once imported */
      if (result == VK_SUCCESS)
         close(fd_info->fd);
#if DETECT_OS_ANDROID
   } else if (mem->vk.ahardware_buffer) {
      /* the dma-buf of the AHB, imported or the runtime allocated */
      const native_handle_t *handle =
         AHardwareBuffer_getNativeHandle(mem->vk.ahardware_buffer);
      result = handle && handle->numFds > 0
         ? dr_bo_import(dev, handle->data[0], &mem->bo)
         : vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

      const VkMemoryDedicatedAllocateInfo *dedicated =
         vk_find_struct_const(pAllocateInfo->pNext,
                              MEMORY_DEDICATED_ALLOCATE_INFO);
      VK_FROM_HANDLE(dr_image, image, dedicated ? dedicated->image
                                                : VK_NULL_HANDLE);
      if (result == VK_SUCCESS && image &&
          vk_image_is_android_hardware_buffer(&image->vk)) {
         result = dr_image_ahb_layout(dev, image, mem->vk.ahardware_buffer);
         if (result != VK_SUCCESS)
            dr_bo_destroy(dev, mem->bo);
      }
#endif
   } else {
      result = dr_bo_create(dev, pAllocateInfo->allocationSize,
                            "vkAllocateMemory()", &mem->bo);
      if (result == VK_SUCCESS) {
         mem->heap_size = mem->bo->size;
         vk_memory_budget_add(dev->pdev->budget, 0, mem->heap_size);
      }
   }

   if (result != VK_SUCCESS) {
      vk_device_memory_report_emit(&dev->vk, result, true, false, 0,
                                   pAllocateInfo->allocationSize,
                                   VK_OBJECT_TYPE_DEVICE_MEMORY, 0, 0);
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return result;
   }

   vk_device_memory_report_emit(&dev->vk, VK_SUCCESS, true,
                                mem->vk.import_handle_type != 0,
                                mem->bo->handle,
                                mem->bo->size, VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uint64_t)(uintptr_t)mem, 0);

   *pMem = dr_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_FreeMemory(VkDevice _device, VkDeviceMemory _mem,
              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_device_memory, mem, _mem);

   if (!mem)
      return;

   vk_memory_budget_sub(dev->pdev->budget, 0, mem->heap_size);
   vk_device_memory_report_emit(&dev->vk, VK_SUCCESS, false,
                                mem->vk.import_handle_type != 0,
                                mem->bo->handle, mem->bo->size,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uint64_t)(uintptr_t)mem, 0);
   if (mem->placed)
      munmap(mem->placed, mem->placed_size);
   dr_bo_destroy(dev, mem->bo);
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_MapMemory2KHR(VkDevice _device, const VkMemoryMapInfoKHR *pMemoryMapInfo,
                 void **ppData)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_device_memory, mem, pMemoryMapInfo->memory);

   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed =
         vk_find_struct_const(pMemoryMapInfo->pNext,
                              MEMORY_MAP_PLACED_INFO_EXT);
      const uint64_t size = vk_device_memory_range(
         &mem->vk, pMemoryMapInfo->offset, pMemoryMapInfo->size);
      VkResult result = dr_bo_map_placed(dev, mem->bo, pMemoryMapInfo->offset,
                                         size, placed->pPlacedAddress);
      if (result != VK_SUCCESS)
         return result;

      mem->placed = placed->pPlacedAddress;
      mem->placed_size = size;
      *ppData = placed->pPlacedAddress;
      return VK_SUCCESS;
   }

   /* the BO stays mapped until it is freed */
   VkResult result = dr_bo_map(dev, mem->bo);
   if (result != VK_SUCCESS)
      return result;

   *ppData = (char *)mem->bo->map + pMemoryMapInfo->offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_UnmapMemory2KHR(VkDevice _device,
                   const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_device_memory, mem, pMemoryUnmapInfo->memory);

   if (!mem->placed)
      return VK_SUCCESS;

   /* the range left to the application, reserved or not */
   if (pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
      void *map = mmap(mem->placed, mem->placed_size, PROT_NONE,
                       MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (map == MAP_FAILED)
         return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);
   } else {
      munmap(mem->placed, mem->placed_size);
   }
   mem->placed = NULL;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_FlushMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                           const VkMappedMemoryRange *pMemoryRanges)
{
   /* the one memory type is coherent */
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_InvalidateMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory,
                             VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(dr_device_memory, mem, memory);

   *pCommittedMemoryInBytes = mem->bo->size;
}

VKAPI_ATTR uint64_t VKAPI_CALL
dr_GetDeviceMemoryOpaqueCaptureAddress(
   VkDevice device, const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   /* bufferDeviceAddressCaptureReplay is not supported */
   return 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_GetMemoryFdKHR(VkDevice _device, const VkMemoryGetFdInfoKHR *pGetFdInfo,
                  int *pFd)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_device_memory, mem, pGetFdInfo->memory);

   /* an opaque fd is the dma-buf as well */
   const int fd = dr_bo_export(dev, mem->bo);
   if (fd < 0)
      return vk_error(dev, VK_ERROR_TOO_MANY_OBJECTS);

   *pFd = fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_GetMemoryFdPropertiesKHR(VkDevice _device,
                            VkExternalMemoryHandleTypeFlagBits handleType,
                            int fd,
                            VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   pMemoryFdProperties->memoryTypeBits = 0x1;
   return VK_SUCCESS;
}
