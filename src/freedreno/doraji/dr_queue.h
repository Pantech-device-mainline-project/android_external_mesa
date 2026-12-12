/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_QUEUE_H
#define DR_QUEUE_H

#include "dr_common.h"

#include "vk_queue.h"

struct dr_queue {
   struct vk_queue vk;

   /* the submit queue of the kernel */
   uint32_t msm_queue_id;
};

VkResult dr_queue_init(struct dr_device *dev, struct dr_queue *queue,
                       const VkDeviceQueueCreateInfo *create_info,
                       uint32_t index);
void dr_queue_finish(struct dr_device *dev, struct dr_queue *queue);

#endif /* DR_QUEUE_H */
