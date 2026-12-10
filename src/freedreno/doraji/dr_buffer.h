/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_BUFFER_H
#define DR_BUFFER_H

#include "dr_common.h"

#include "vk_buffer.h"

struct dr_buffer {
   struct vk_buffer vk;

   /* the address of the GPU it is bound at */
   uint64_t iova;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)

#endif /* DR_BUFFER_H */
