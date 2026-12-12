/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_BO_H
#define DR_BO_H

#include "dr_common.h"

/* A buffer object of the kernel, at an address of the GPU the kernel gave */
struct dr_bo {
   uint32_t handle;
   uint64_t size;
   uint64_t iova;
   void *map;

   /* the memories the BO is imported to more than once share it */
   uint32_t refcnt;

   /* in dr_device::bos, which every submit hands the kernel */
   struct list_head link;
   uint32_t submit_index;
};

VkResult dr_bo_create(struct dr_device *dev, uint64_t size, const char *name,
                      struct dr_bo **out);
VkResult dr_bo_import(struct dr_device *dev, int fd, struct dr_bo **out);
int dr_bo_export(struct dr_device *dev, struct dr_bo *bo);
void dr_bo_destroy(struct dr_device *dev, struct dr_bo *bo);
/* one more dr_bo_destroy() until it is */
void dr_bo_ref(struct dr_device *dev, struct dr_bo *bo);
VkResult dr_bo_map(struct dr_device *dev, struct dr_bo *bo);

/* For the command buffers: a mapped BO of size bytes, one given back before
 * if there is; given back when the GPU is done with what is in it
 */
VkResult dr_bo_cache_get(struct dr_device *dev, uint64_t size,
                         const char *name, struct dr_bo **out);
void dr_bo_cache_put(struct dr_device *dev, struct dr_bo *bo);
void dr_bo_cache_finish(struct dr_device *dev);
VkResult dr_bo_map_placed(struct dr_device *dev, struct dr_bo *bo,
                          uint64_t offset, uint64_t size, void *addr);

#endif /* DR_BO_H */
