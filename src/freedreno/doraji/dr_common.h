/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_COMMON_H
#define DR_COMMON_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "util/list.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"

#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"

#include "dr_entrypoints.h"

/* the queues of the graphics family, and of all: the one of the family of
 * dispatches and transfers besides
 */
#define DR_GRAPHICS_QUEUES 2
#define DR_MAX_QUEUES (DR_GRAPHICS_QUEUES + 1)

/* the BOs kept of the command buffers, and the largest of them */
#define DR_BO_CACHE_SIZE 64
#define DR_BO_CACHE_MAX_BYTES (256 * 1024)

/* the BOs the shaders share, each shader on pages of its own */
#define DR_SHADER_BO_SIZE (256 * 1024)

/* The highest version of the API doraji implements, for the instance */
/* the layers of the layered renderings secondaries clear layers of */
#define DR_LAYER_BASES 256
#define DR_LAYER_BASE_RTS 8

#define DR_API_VERSION VK_MAKE_VERSION(1, 4, VK_HEADER_VERSION)

/* The version of the API of a device, by its generation */
static inline uint32_t
dr_api_version(unsigned chip)
{
   switch (chip) {
   case 3:
      return VK_MAKE_API_VERSION(0, 1, 1, VK_HEADER_VERSION);
   case 4:
      break;
   case 5:
      return DR_API_VERSION;
   }
   return 0;
}

/* The version of the conformance tests of the API of a generation, not one it
 * was submitted with. The tests know those of their own time alone
 * (dEQP-VK.api.driver_properties.conformance_version): the ones of Android 12
 * 1.1.6.3 and no 1.4, the current ones 1.4.3.0 and later.
 */
static inline VkConformanceVersion
dr_conformance_version(unsigned chip)
{
   switch (chip) {
   case 3:
      return (VkConformanceVersion) { 1, 1, 6, 3 };
   case 4:
      break;
   case 5:
      return (VkConformanceVersion) { 1, 4, 7, 1 };
   }
   return (VkConformanceVersion) { 0 };
}

struct dr_instance;
struct dr_physical_device;
struct dr_device;
struct dr_queue;
struct dr_bo;
struct dr_cs;
struct dr_cmd_buffer;

#endif /* DR_COMMON_H */
