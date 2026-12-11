/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_MEMORY_H
#define DR_MEMORY_H

#include "dr_common.h"

#include "vk_device_memory.h"

struct dr_device_memory {
   struct vk_device_memory vk;

   struct dr_bo *bo;
   /* what it takes of the heap: none when imported */
   uint64_t heap_size;

   /* where the application had it mapped, VK_EXT_map_memory_placed */
   void *placed;
   uint64_t placed_size;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

#endif /* DR_MEMORY_H */
