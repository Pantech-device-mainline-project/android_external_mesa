/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What only a3xx has: the packets of type 0 and 3, the addresses of 32 bits,
 * the buffers at addresses in the constants
 */

#ifndef DR_A3XX_H
#define DR_A3XX_H

#include "dr_cmd_buffer.h"
#include "dr_cs.h"
#include "dr_shader.h"

#include "common/fd3_hw.h"

/* The storage buffers of a shader, at IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET:
 * the address and the size of each
 */
#define DR_A3XX_SSBO_DW 2

static inline void
dr_a3xx_wfi(struct dr_cs *cs)
{
   dr_cs_pkt3(cs, CP_WAIT_FOR_IDLE, 1);
   dr_cs_emit(cs, 0);
}

/* dr_a3xx_nir.c */
bool dr_a3xx_nir_lower_global(struct nir_shader *nir);
bool dr_a3xx_nir_check_ubos(struct nir_shader *nir, uint32_t size_dword);
bool dr_a3xx_nir_lower_ssbos(struct nir_shader *nir, uint32_t table_vec4);
bool dr_a3xx_nir_has_shared_atomics(struct nir_shader *nir);

/* dr_a3xx_cmd_descriptors.c: the constants of a shader but the driver params */
void dr_a3xx_emit_consts(struct dr_cs *cs, mesa_shader_stage stage,
                         uint32_t vec4, uint32_t dwords,
                         const uint32_t *values);
void dr_a3xx_emit_shader_consts(struct dr_cmd_buffer *cmd,
                                const struct dr_shader *shader);

#endif /* DR_A3XX_H */
