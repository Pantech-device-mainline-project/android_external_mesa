/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_instance.h"

#include "util/detect_os.h"
#include "vk_dispatch_trampolines.h"

#include "dr_physical_device.h"

static const struct vk_instance_extension_table dr_instance_extensions = {
   .KHR_device_group_creation = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
};

VKAPI_ATTR VkResult VKAPI_CALL
dr_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = DR_API_VERSION;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                        uint32_t *pPropertyCount,
                                        VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &dr_instance_extensions, pPropertyCount, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkInstance *pInstance)
{
   struct dr_instance *instance;
   VkResult result;

   if (!pAllocator)
      pAllocator = vk_default_allocator();

   instance = vk_zalloc(pAllocator, sizeof(*instance), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &dr_instance_entrypoints, true);

   result = vk_instance_init(&instance->vk, &dr_instance_extensions,
                             &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return vk_error(NULL, result);
   }

   instance->vk.physical_devices.try_create_for_drm =
      dr_physical_device_try_create;
   instance->vk.physical_devices.destroy = dr_physical_device_destroy;

   *pInstance = dr_instance_to_handle(instance);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroyInstance(VkInstance _instance,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_instance, instance, _instance);

   if (!instance)
      return;

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
dr_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(dr_instance, instance, _instance);

   PFN_vkVoidFunction func =
      vk_instance_get_proc_addr(instance ? &instance->vk : NULL,
                                &dr_instance_entrypoints, pName);

#if DETECT_OS_ANDROID
   /* The loader of Android exports the functions of the physical devices of
    * Vulkan 1.1 to the instances of 1.0 too, and calls what it got here for
    * them without a check.
    */
   if (!func && instance && pName) {
      func = vk_physical_device_dispatch_table_get_if_supported(
         &vk_physical_device_trampolines, pName, VK_API_VERSION_1_1,
         &instance->vk.enabled_extensions);
   }
#endif

   return func;
}

/* The loader wants a second GetInstanceProcAddr, for the LD_PRELOAD issues
 * some apps have.
 */
PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return dr_GetInstanceProcAddr(instance, pName);
}
