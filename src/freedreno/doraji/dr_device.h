/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_DEVICE_H
#define DR_DEVICE_H

#include "dr_common.h"

#include "vk_device.h"
#include "vk_meta.h"

#include "dr_queue.h"

struct dr_device {
   struct vk_device vk;
   /* of a3xx: the commands themselves, which the secondaries are replayed
    * through into the primary
    */
   struct vk_device_dispatch_table cmd_dispatch;
   struct dr_physical_device *pdev;

   /* the render node opened again: an address space of the GPU of its own */
   int fd;

   /* the user interface of Android asks for two queues of the graphics
    * family: each one is a submit queue of the kernel
    */
   struct dr_queue queues[DR_MAX_QUEUES];
   uint32_t queue_count;

   /* all the buffer objects, which every submit hands the kernel */
   simple_mtx_t bo_mutex;
   struct list_head bos;
   uint32_t bo_count;

   /* the BOs of the command buffers that were reset, mapped, for the next
    * ones: a new one each frame is a round of the kernel and of page
    * faults each frame
    */
   struct dr_bo *bo_cache[DR_BO_CACHE_SIZE];
   uint32_t bo_cache_count;

   /* the BO the next shaders go to, from shader_bo_offset on: one BO a
    * shader is hundreds of them for every submit to hand the kernel
    */
   simple_mtx_t shader_mutex;
   struct dr_bo *shader_bo;
   uint32_t shader_bo_offset;

   /* what the GPU reads and writes for the device as a whole, see
    * struct dr_global
    */
   struct dr_bo *global_bo;

   /* a3xx: for dr_image_view::array */
   simple_mtx_t array_mutex;

   /* the fragment shader of the pipelines of none */
   struct dr_shader *empty_fs;

   /* the clears, see dr_cmd_meta.c */
   struct vk_meta_device meta;

   /* the visibility streams of the binning pass (see dr_cmd_gmem.c), made
    * the first time a render pass bins, which most processes never do
    */
   /* the serial of the next shader, see struct dr_shader */
   uint64_t shader_serial;

   /* the copies of the attachments of dr_feedback.c: the last one made,
    * which the GPU uses for one render pass at a time, and those before it,
    * which command buffers may still use
    */
   simple_mtx_t scratch_mutex;
   struct dr_bo *scratch_bo;
   struct util_dynarray old_scratch_bos;

   simple_mtx_t vsc_mutex;
   struct dr_bo *vsc_bo;
   bool vsc_failed;
};

VkResult dr_device_init_meta(struct dr_device *dev);
void dr_device_finish_meta(struct dr_device *dev);

/* the layout of dr_device::global_bo */
struct dr_global {
   /* a CP_NOP, for the submits of no command buffer */
   uint32_t nop[16];
   /* where the events write the timestamps no one reads */
   uint64_t event_dummy[8];
   /* what CP_COND_EXEC compares a timestamp of 0 with */
   uint32_t zero[4];
   /* the view a secondary within a render pass of multiview is executed for */
   uint32_t view[4];
   /* the bases of the color targets and of the depth for each layer of the
    * layered rendering secondaries are executed in, see dr_cmd_set_layer()
    */
   uint64_t layer_base[DR_LAYER_BASES][DR_LAYER_BASE_RTS + 1];
};

#define dr_global_iova(dev, member) \
   ((dev)->global_bo->iova + offsetof(struct dr_global, member))

VK_DEFINE_HANDLE_CASTS(dr_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

#endif /* DR_DEVICE_H */
