/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef FD3_NIR_H_
#define FD3_NIR_H_

#include <stdbool.h>
#include <stdint.h>

struct nir_shader;

/* dwords of a storage buffer in the constants: its address and its size */
#define FD3_SSBO_DW 2
/* the storage buffers of a stage */
#define FD3_MAX_SSBOS 8

bool fd3_nir_lower_ssbos(struct nir_shader *nir, uint32_t table_vec4);
bool fd3_nir_fold_workgroup(struct nir_shader *nir);

#endif /* FD3_NIR_H_ */
