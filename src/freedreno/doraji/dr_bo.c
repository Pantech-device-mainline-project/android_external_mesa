/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_bo.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "vk_debug_utils.h"
#include "vk_physical_device.h"

#include "dr_device.h"
#include "dr_physical_device.h"
#include "dr_drm.h"

VkResult
dr_bo_create(struct dr_device *dev, uint64_t size, const char *name,
             struct dr_bo **out)
{
   struct dr_bo *bo = vk_zalloc(&dev->vk.alloc, sizeof(*bo), 8,
                                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!bo)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   bo->size = align64(size, 4096);

   /* a3xx prefetches past what it reads: not into a page that is not there,
    * a fault of which hangs it
    */
   const uint64_t guard = dev->pdev->info->chip == 3 ? 4096 : 0;

   /* write combined: what the memory type says, coherent for the CPU */
   if (dr_drm_gem_new(dev->fd, bo->size + guard, MSM_BO_WC, &bo->handle)) {
      vk_free(&dev->vk.alloc, bo);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   if (dr_drm_gem_info(dev->fd, bo->handle, MSM_INFO_GET_IOVA, &bo->iova)) {
      dr_drm_gem_close(dev->fd, bo->handle);
      vk_free(&dev->vk.alloc, bo);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   if (name)
      dr_drm_gem_set_name(dev->fd, bo->handle, name);

   bo->refcnt = 1;

   vk_address_binding_report(dev->vk.physical->instance, &dev->vk.base,
                             bo->iova, bo->size,
                             VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);

   simple_mtx_lock(&dev->bo_mutex);
   list_addtail(&bo->link, &dev->bos);
   dev->bo_count++;
   simple_mtx_unlock(&dev->bo_mutex);

   *out = bo;
   return VK_SUCCESS;
}

/* a dma-buf: the kernel gives the handle it has for it, of a BO imported or
 * made here before
 */
VkResult
dr_bo_import(struct dr_device *dev, int fd, struct dr_bo **out)
{
   uint32_t handle;

   if (drmPrimeFDToHandle(dev->fd, fd, &handle))
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   simple_mtx_lock(&dev->bo_mutex);

   list_for_each_entry(struct dr_bo, bo, &dev->bos, link) {
      if (bo->handle == handle) {
         bo->refcnt++;
         simple_mtx_unlock(&dev->bo_mutex);
         *out = bo;
         return VK_SUCCESS;
      }
   }

   const off_t size = lseek(fd, 0, SEEK_END);
   uint64_t iova;
   struct dr_bo *bo = NULL;
   VkResult result = VK_ERROR_INVALID_EXTERNAL_HANDLE;

   if (size > 0 &&
       !dr_drm_gem_info(dev->fd, handle, MSM_INFO_GET_IOVA, &iova)) {
      bo = vk_zalloc(&dev->vk.alloc, sizeof(*bo), 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   if (!bo) {
      simple_mtx_unlock(&dev->bo_mutex);
      dr_drm_gem_close(dev->fd, handle);
      return vk_error(dev, result);
   }

   bo->handle = handle;
   bo->size = size;
   bo->iova = iova;
   bo->refcnt = 1;
   list_addtail(&bo->link, &dev->bos);
   dev->bo_count++;

   simple_mtx_unlock(&dev->bo_mutex);

   *out = bo;
   return VK_SUCCESS;
}

int
dr_bo_export(struct dr_device *dev, struct dr_bo *bo)
{
   int fd;

   if (drmPrimeHandleToFD(dev->fd, bo->handle, DRM_CLOEXEC | DRM_RDWR, &fd))
      return -1;

   return fd;
}

void
dr_bo_destroy(struct dr_device *dev, struct dr_bo *bo)
{
   if (!bo)
      return;

   simple_mtx_lock(&dev->bo_mutex);
   if (--bo->refcnt) {
      simple_mtx_unlock(&dev->bo_mutex);
      return;
   }
   list_del(&bo->link);
   dev->bo_count--;
   simple_mtx_unlock(&dev->bo_mutex);

   if (bo->map)
      munmap(bo->map, bo->size);

   vk_address_binding_report(dev->vk.physical->instance, &dev->vk.base,
                             bo->iova, bo->size,
                             VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);

   /* the kernel keeps it until the GPU is done with it */
   dr_drm_gem_close(dev->fd, bo->handle);
   vk_free(&dev->vk.alloc, bo);
}

/* a map of the BO at an address of the application (VK_EXT_map_memory_placed)
 * besides the one of the driver
 */
VkResult
dr_bo_map_placed(struct dr_device *dev, struct dr_bo *bo, uint64_t offset,
                 uint64_t size, void *addr)
{
   uint64_t mmap_offset;

   if (dr_drm_gem_info(dev->fd, bo->handle, MSM_INFO_GET_OFFSET,
                       &mmap_offset))
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   void *map = mmap(addr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                    dev->fd, mmap_offset + offset);
   if (map == MAP_FAILED)
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   return VK_SUCCESS;
}

VkResult
dr_bo_map(struct dr_device *dev, struct dr_bo *bo)
{
   uint64_t offset;

   if (bo->map)
      return VK_SUCCESS;

   if (dr_drm_gem_info(dev->fd, bo->handle, MSM_INFO_GET_OFFSET, &offset))
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   void *map = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED,
                    dev->fd, offset);
   if (map == MAP_FAILED)
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   bo->map = map;
   return VK_SUCCESS;
}

VkResult
dr_bo_cache_get(struct dr_device *dev, uint64_t size, const char *name,
                struct dr_bo **out)
{
   size = align64(size, 4096);

   simple_mtx_lock(&dev->bo_mutex);
   for (uint32_t i = dev->bo_cache_count; i-- > 0;) {
      struct dr_bo *bo = dev->bo_cache[i];
      if (bo->size != size)
         continue;
      dev->bo_cache[i] = dev->bo_cache[--dev->bo_cache_count];
      simple_mtx_unlock(&dev->bo_mutex);
      *out = bo;
      return VK_SUCCESS;
   }
   simple_mtx_unlock(&dev->bo_mutex);

   VkResult result = dr_bo_create(dev, size, name, out);
   if (result != VK_SUCCESS)
      return result;
   result = dr_bo_map(dev, *out);
   if (result != VK_SUCCESS)
      dr_bo_destroy(dev, *out);
   return result;
}

void
dr_bo_cache_put(struct dr_device *dev, struct dr_bo *bo)
{
   if (bo->size <= DR_BO_CACHE_MAX_BYTES) {
      simple_mtx_lock(&dev->bo_mutex);
      if (dev->bo_cache_count < DR_BO_CACHE_SIZE) {
         dev->bo_cache[dev->bo_cache_count++] = bo;
         simple_mtx_unlock(&dev->bo_mutex);
         return;
      }
      simple_mtx_unlock(&dev->bo_mutex);
   }
   dr_bo_destroy(dev, bo);
}

void
dr_bo_cache_finish(struct dr_device *dev)
{
   while (dev->bo_cache_count)
      dr_bo_destroy(dev, dev->bo_cache[--dev->bo_cache_count]);
}

void
dr_bo_ref(struct dr_device *dev, struct dr_bo *bo)
{
   simple_mtx_lock(&dev->bo_mutex);
   bo->refcnt++;
   simple_mtx_unlock(&dev->bo_mutex);
}
