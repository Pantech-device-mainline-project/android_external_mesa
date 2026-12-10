/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What doraji asks of the msm kernel driver */

#ifndef DR_DRM_H
#define DR_DRM_H

#include "dr_common.h"

#include "drm-uapi/msm_drm.h"

int dr_drm_get_param(int fd, uint32_t param, uint64_t *value);

int dr_drm_gem_new(int fd, uint64_t size, uint32_t flags, uint32_t *handle);
int dr_drm_gem_info(int fd, uint32_t handle, uint32_t info, uint64_t *value);
void dr_drm_gem_set_name(int fd, uint32_t handle, const char *name);
void dr_drm_gem_close(int fd, uint32_t handle);

int dr_drm_submitqueue_new(int fd, uint32_t prio, uint32_t *id);
void dr_drm_submitqueue_close(int fd, uint32_t id);

int dr_drm_submit(int fd, struct drm_msm_gem_submit *submit);

#endif /* DR_DRM_H */
