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

/* What of an indirect dispatch comes from the buffer, as packets the CP calls
 * after a dispatch wrote them
 */
struct dr_a3xx_dispatch_ib {
   uint32_t size_hdr; /* from HLSQ_CL_NDRANGE_1_REG on */
   struct {
      uint32_t global;
      uint32_t offset;
   } size[3];
   uint32_t groups_hdr; /* from HLSQ_CL_KERNEL_GROUP on */
   uint32_t groups[3];
   uint32_t run_hdr; /* CP_RUN_OPENCL, or CP_NOP without groups */
   uint32_t run;
};

/* dr_a3xx_cmd_buffer.c */
void dr_a3xx_emit_flush_all(struct dr_cs *cs);
void dr_a3xx_mem_write(struct dr_cs *cs, uint64_t iova, const uint32_t *data,
                       uint64_t dwords, bool fill);

/* dr_a3xx_formats.c */
enum a3xx_vtx_fmt dr_a3xx_pipe2vtx(enum pipe_format format);
enum a3xx_tex_fmt dr_a3xx_pipe2tex(enum pipe_format format);
enum a3xx_color_fmt dr_a3xx_pipe2color(enum pipe_format format);
enum a3xx_color_swap dr_a3xx_pipe2swap(enum pipe_format format);
enum a3xx_color_fmt dr_a3xx_fs_output_format(enum pipe_format format);
uint32_t dr_a3xx_tex_swiz(enum pipe_format format, unsigned swizzle_r,
                          unsigned swizzle_g, unsigned swizzle_b,
                          unsigned swizzle_a);

/* dr_a3xx_cmd_meta.c */
void dr_a3xx_meta_patch_dispatch(struct dr_cmd_buffer *cmd, uint32_t src,
                                 uint32_t ib, const uint16_t local[3]);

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
