/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_PHYSICAL_DEVICE_H
#define DR_PHYSICAL_DEVICE_H

#include "dr_common.h"

#include <sys/types.h>

#include "common/freedreno_dev_info.h"

#include "vk_physical_device.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"

struct _drmDevice;
struct ir3_compiler;

struct dr_physical_device {
   struct vk_physical_device vk;

   /* the render node, which each device opens again for an address space
    * of its own
    */
   char path[64];
   int fd;

   struct fd_dev_id dev_id;
   const struct fd_dev_info *info;
   char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

   /* the priorities of the submit queues of the kernel: 0 the highest */
   uint32_t priority_count;

   uint32_t gmem_size;
   uint64_t gmem_base;

   /* the highest bank bit of the memory, which the tiled layouts follow */
   uint32_t highest_bank_bit;

   struct ir3_compiler *compiler;

   /* the one heap: system memory */
   uint64_t heap_size;
   /* what the memory objects take of it, of all the instances of the
    * process
    */
   struct vk_memory_budget *budget;

   /* the nodes of the DRM device */
   bool has_primary;
   dev_t primary_devid;
   dev_t render_devid;

   struct vk_sync_type syncobj_type;
   /* msm has no timeline syncobjs before Linux 6.15 */
   struct vk_sync_timeline_type timeline_type;
   const struct vk_sync_type *sync_types[3];
};

VK_DEFINE_HANDLE_CASTS(dr_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

void dr_physical_device_get_global_priorities(
   const struct dr_physical_device *pdev,
   VkQueueFamilyGlobalPriorityPropertiesKHR *props);

VkResult dr_physical_device_try_create(struct vk_instance *vk_instance,
                                       struct _drmDevice *drm_device,
                                       struct vk_physical_device **out);
void dr_physical_device_destroy(struct vk_physical_device *vk_pdev);

#endif /* DR_PHYSICAL_DEVICE_H */
