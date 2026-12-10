/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_INSTANCE_H
#define DR_INSTANCE_H

#include "dr_common.h"

#include "vk_instance.h"

struct dr_instance {
   struct vk_instance vk;
};

VK_DEFINE_HANDLE_CASTS(dr_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)

#endif /* DR_INSTANCE_H */
