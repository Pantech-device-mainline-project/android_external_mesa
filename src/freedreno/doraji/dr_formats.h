/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_FORMATS_H
#define DR_FORMATS_H

#include "dr_common.h"

#include "util/format/u_format.h"

#include "fdl/fd5_format_table.h"

/* What the hardware does with a format, from the table of fdl */
bool dr_format_vertex_supported(enum pipe_format format);
bool dr_format_texture_supported(enum pipe_format format);
bool dr_format_color_supported(enum pipe_format format);
bool dr_format_depth_supported(enum pipe_format format);

VkExternalMemoryProperties
dr_external_memory_properties(VkExternalMemoryHandleTypeFlagBits type);

#endif /* DR_FORMATS_H */
