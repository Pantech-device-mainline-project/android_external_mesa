/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_drm.h"

#include <errno.h>
#include <xf86drm.h>

int
dr_drm_get_param(int fd, uint32_t param, uint64_t *value)
{
   struct drm_msm_param req = {
      .pipe = MSM_PIPE_3D0,
      .param = param,
   };

   int ret = drmCommandWriteRead(fd, DRM_MSM_GET_PARAM, &req, sizeof(req));
   if (ret)
      return ret;

   *value = req.value;
   return 0;
}

int
dr_drm_gem_new(int fd, uint64_t size, uint32_t flags, uint32_t *handle)
{
   struct drm_msm_gem_new req = {
      .size = size,
      .flags = flags,
   };

   int ret = drmCommandWriteRead(fd, DRM_MSM_GEM_NEW, &req, sizeof(req));
   if (ret)
      return ret;

   *handle = req.handle;
   return 0;
}

int
dr_drm_gem_info(int fd, uint32_t handle, uint32_t info, uint64_t *value)
{
   struct drm_msm_gem_info req = {
      .handle = handle,
      .info = info,
   };

   int ret = drmCommandWriteRead(fd, DRM_MSM_GEM_INFO, &req, sizeof(req));
   if (ret)
      return ret;

   *value = req.value;
   return 0;
}

/* For the debugfs listings and the devcoredumps; the kernel keeps 31
 * characters.
 */
void
dr_drm_gem_set_name(int fd, uint32_t handle, const char *name)
{
   struct drm_msm_gem_info req = {
      .handle = handle,
      .info = MSM_INFO_SET_NAME,
      .value = (uintptr_t)name,
      .len = strnlen(name, 31),
   };

   /* only old kernels lack it */
   drmCommandWrite(fd, DRM_MSM_GEM_INFO, &req, sizeof(req));
}

void
dr_drm_gem_close(int fd, uint32_t handle)
{
   struct drm_gem_close req = {
      .handle = handle,
   };

   drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &req);
}

int
dr_drm_submitqueue_new(int fd, uint32_t prio, uint32_t *id)
{
   struct drm_msm_submitqueue req = {
      .flags = 0,
      .prio = prio,
   };

   int ret = drmCommandWriteRead(fd, DRM_MSM_SUBMITQUEUE_NEW, &req,
                                 sizeof(req));
   if (ret)
      return ret;

   *id = req.id;
   return 0;
}

void
dr_drm_submitqueue_close(int fd, uint32_t id)
{
   drmCommandWrite(fd, DRM_MSM_SUBMITQUEUE_CLOSE, &id, sizeof(id));
}

int
dr_drm_submit(int fd, struct drm_msm_gem_submit *submit)
{
   int ret;

   do {
      ret = drmCommandWriteRead(fd, DRM_MSM_GEM_SUBMIT, submit,
                                sizeof(*submit));
   } while (ret == -EINTR || ret == -EAGAIN);

   return ret;
}
