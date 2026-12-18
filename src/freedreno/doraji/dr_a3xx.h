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
#include "vk_format.h"

/* The storage buffers of a shader, at IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET:
 * the address and the size of each
 */
#define DR_A3XX_SSBO_DW 2

/* Then the storage images and texel buffers, which are linear: the address,
 * the bytes from a row and from a slice to the next, and the size in texels,
 * the layers as the depth
 */
#define DR_A3XX_IMAGE_DW 8
enum {
   DR_A3XX_IMAGE_IOVA,
   DR_A3XX_IMAGE_PITCH,
   DR_A3XX_IMAGE_SLICE,
   DR_A3XX_IMAGE_WIDTH,
   DR_A3XX_IMAGE_HEIGHT,
   DR_A3XX_IMAGE_DEPTH,
};

/* A view in a descriptor: the dwords of the texture, then the addresses of
 * its levels, as many as the TP has in its table
 */
#define DR_A3XX_TEX_CONST_DWORDS 4
#define DR_A3XX_BASETABLE_SZ     14

/* where the textures of the fragment and the compute shaders begin in the
 * tables of the TP, after those of the vertex shader.  With more than these,
 * as the input attachments are besides the sampled images, they begin before,
 * in what the vertex shader leaves: see dr_a3xx_emit_textures().
 */
#define DR_A3XX_MAX_TEX    16
#define DR_A3XX_FS_TEX_OFF DR_A3XX_MAX_TEX
#define DR_A3XX_TEX_TABLE  (2 * DR_A3XX_MAX_TEX)

/* the texels of a row of a texel buffer, a texture of them */
#define DR_A3XX_TEXEL_BUFFER_WIDTH 2048

static inline void
dr_a3xx_wfi(struct dr_cs *cs)
{
   dr_cs_pkt3(cs, CP_WAIT_FOR_IDLE, 1);
   dr_cs_emit(cs, 0);
}

static inline void
dr_a3xx_emit_fs_tex_offset(struct dr_cs *cs, uint32_t first)
{
   dr_cs_reg0(cs, REG_A3XX_TPL1_TP_FS_TEX_OFFSET,
              A3XX_TPL1_TP_FS_TEX_OFFSET_SAMPLEROFFSET(DR_A3XX_FS_TEX_OFF) |
              A3XX_TPL1_TP_FS_TEX_OFFSET_MEMOBJOFFSET(first) |
              A3XX_TPL1_TP_FS_TEX_OFFSET_BASETABLEPTR(DR_A3XX_BASETABLE_SZ *
                                                      first));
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

/* The textures that the samples of an image too wide are read as, see
 * dr_a3xx_wide_ms_descriptor(): the texels of a row, the rows 32768 samples
 * take at most, and what the rows of the image are aligned to
 */
#define DR_A3XX_WIDE_MS_WIDTH  2048
#define DR_A3XX_WIDE_MS_HEIGHT 64
#define DR_A3XX_WIDE_MS_ROWS   32

/* What the constants of a shader have of a texture with samples, whose width
 * and height are others: those of the image less one, and whether it is one of
 * those too wide.  In a view it is in the place of the second level.
 */
#define DR_A3XX_MS_SIZE_HEIGHT_SHIFT 14
#define DR_A3XX_MS_SIZE_MASK         0x3fff
#define DR_A3XX_MS_SIZE_WIDE         (1u << 31)
#define DR_A3XX_VIEW_MS_SIZE         (DR_A3XX_TEX_CONST_DWORDS + 1)

/* The pixels with samples a draw reaches, in x and in y: the rasterizer has
 * 8192 in each, 4 of them to a pixel
 */
#define DR_A3XX_MS_WINDOW 2048

/* Of RB_MRT_BUF_INFO, in bytes */
#define DR_A3XX_MAX_COLOR_PITCH (0x7fff << 5)

/* What of an indirect draw comes from the buffer: the draws of 256 instances
 * at most each, what the packet takes
 */
#define DR_A3XX_DRAW_INSTANCES 256
#define DR_A3XX_DRAW_IB_CHUNKS 16

/* Those past the first chunks are written over each other, this many at a
 * time, as often as there is a pass recorded for it: 266240 instances in all
 */
#define DR_A3XX_DRAW_MORE_CHUNKS 128
#define DR_A3XX_DRAW_MORE_PASSES 8

struct dr_a3xx_draw_ib {
   uint32_t hdr; /* from VFD_INDEX_MIN on, or CP_NOP over it all */
   uint32_t index_min;
   uint32_t index_max;
   uint32_t first_instance;
   uint32_t vertex_base;
   uint32_t params_hdr[3]; /* CP_LOAD_STATE, or CP_NOP */
   uint32_t params[8];
   uint32_t draw_hdr; /* CP_DRAW_INDX */
   uint32_t viz;
   uint32_t initiator;
   uint32_t count;
   uint32_t index_iova;
   uint32_t index_bytes;
};

/* The parts that the instances of chunks are drawn in: another one where the
 * buffer of an instanced attribute ends in a chunk.  The shader writes as many
 * at a time as a chunk of the first pass has.
 */
static inline uint32_t
dr_a3xx_draw_parts(uint32_t chunks, uint32_t instanced)
{
   return align(chunks + instanced, DR_A3XX_DRAW_IB_CHUNKS);
}

/* which draw they are of, in memory for the CP to write */
struct dr_a3xx_draw_info {
   uint32_t src;
   uint32_t done; /* the instances before */
   uint32_t draw_id;
   uint32_t more; /* where the shader writes whether there are others after */
};

/* what the shader that writes them is given: before each is a CP_TYPE0 of
 * three dwords for each VFD_FETCH, if some are of instanced attributes
 */
struct dr_a3xx_patch_draw {
   uint32_t info; /* struct dr_a3xx_draw_info */
   uint32_t chunks;
   uint32_t parts; /* dr_a3xx_draw_parts() */
   uint32_t ib;
   uint32_t ib_stride;
   uint32_t fetch_iova; /* struct dr_a3xx_fetch */
   uint32_t fetch_count;
   uint32_t zero_iova;
   uint32_t initiator;
   uint32_t index_iova;
   uint32_t index_size;
   uint32_t index_bytes;
};

/* A query in its pool: the RB writes 16 counters at a time, of which each
 * fourth has the samples that passed
 */
struct dr_a3xx_query_slot {
   uint32_t available;
   /* of the samples from start to stop, those of the draws of the driver */
   uint32_t skipped;
   uint32_t pad[14];
   uint64_t start[16];
   uint64_t stop[16];
   /* around the last of them */
   uint64_t skip_start[16];
   uint64_t skip_stop[16];
};

/* what the shader that copies their results is given */
struct dr_a3xx_copy_query {
   uint32_t src;
   uint32_t dst;
   uint32_t stride;
   uint32_t count;
   uint32_t flags; /* VkQueryResultFlags */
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
enum pipe_format dr_a3xx_ms_output(enum pipe_format format);
enum a3xx_color_fmt dr_a3xx_ms_color(enum pipe_format format);
uint32_t dr_a3xx_tex_swiz(enum pipe_format format, unsigned swizzle_r,
                          unsigned swizzle_g, unsigned swizzle_b,
                          unsigned swizzle_a);

void dr_a3xx_get_format_features(enum pipe_format format,
                                 VkFormatFeatureFlags2 *linear,
                                 VkFormatFeatureFlags2 *optimal,
                                 VkFormatFeatureFlags2 *buffer);

/* dr_a3xx_cmd_draw.c */
#define DR_A3XX_MAX_RTS 4
enum adreno_rb_depth_format dr_a3xx_depth_format(enum pipe_format format);
void dr_a3xx_emit_snorm(struct dr_cs *cs);
void dr_a3xx_emit_draw_init(struct dr_cs *cs);
void dr_a3xx_emit_render_targets(struct dr_cmd_buffer *cmd);
void dr_a3xx_cmd_set_layer(struct dr_cmd_buffer *cmd, uint32_t layer);

/* dr_a3xx_cmd_gmem.c */
void dr_a3xx_emit_render_control(struct dr_cmd_buffer *cmd, uint32_t value,
                                 uint32_t pitch);
void dr_a3xx_render_begin(struct dr_cmd_buffer *cmd);
void dr_a3xx_render_sysmem(struct dr_cmd_buffer *cmd);
void dr_a3xx_render_end(struct dr_cmd_buffer *cmd);

/* dr_a3xx_image.c */
struct dr_image;
struct dr_image_view;
struct dr_buffer_view;
void dr_a3xx_image_storage_desc(uint32_t *d, const struct dr_image_view *view,
                                const struct dr_image *image);
void dr_a3xx_buffer_storage_desc(uint32_t *d,
                                 const struct dr_buffer_view *view);
void dr_a3xx_image_plane_layout(struct dr_image *image, uint32_t plane,
                                enum pipe_format format);

/* dr_a3xx_cmd_meta.c */
void dr_a3xx_meta_patch_dispatch(struct dr_cmd_buffer *cmd, uint32_t src,
                                 uint32_t ib, const uint16_t local[3]);

void dr_a3xx_meta_patch_draw(struct dr_cmd_buffer *cmd, bool indexed,
                             const struct dr_a3xx_patch_draw *args);

void dr_a3xx_meta_copy_queries(struct dr_cmd_buffer *cmd,
                               const struct dr_a3xx_copy_query *args);
void dr_a3xx_meta_count_skipped(struct dr_cmd_buffer *cmd, uint32_t slot);
void dr_a3xx_pause_query(struct dr_cmd_buffer *cmd);
void dr_a3xx_resume_query(struct dr_cmd_buffer *cmd);

void dr_a3xx_meta_copy_array(struct dr_cmd_buffer *cmd,
                             const struct dr_image_view *view);
void dr_a3xx_merge_halves(struct dr_cmd_buffer *cmd);
uint64_t dr_a3xx_halves_iova(struct dr_cmd_buffer *cmd, struct dr_image *image);
void dr_a3xx_meta_halves(struct dr_cmd_buffer *cmd,
                         const struct dr_image_view *view, uint32_t layers,
                         bool to_image);
void dr_a3xx_meta_decode_etc2(struct dr_cmd_buffer *cmd,
                              const struct dr_image_view *view);

/* dr_a3xx_image.c */
uint32_t dr_a3xx_array_offset(const struct dr_image_view *view, uint32_t level);
uint32_t dr_a3xx_array_slice(const struct dr_image_view *view, uint32_t level);
uint32_t dr_a3xx_array_size(const struct dr_image_view *view);

/* dr_a3xx_nir.c */
bool dr_a3xx_nir_lower_global(struct nir_shader *nir);
bool dr_a3xx_nir_check_ubos(struct nir_shader *nir, uint32_t size_dword);
bool dr_a3xx_nir_lower_ssbos(struct nir_shader *nir, uint32_t table_vec4);
bool dr_a3xx_nir_lower_images(struct nir_shader *nir, uint32_t table_dword);
bool dr_a3xx_nir_lower_instance_id(struct nir_shader *nir);
bool dr_a3xx_nir_lower_gather(struct nir_shader *nir);
bool dr_a3xx_nir_lower_tex_ms(struct nir_shader *nir, uint32_t size_dword);
bool dr_a3xx_nir_has_tex_ms(struct nir_shader *nir);
/* the constants of the last level of each texture, and of A3XX_TEX_SAMP_0 and
 * A3XX_TEX_SAMP_1 of each sampler
 */
struct dr_a3xx_lod_consts {
   uint32_t tex_dword;
   uint32_t samp_dword;
};
bool dr_a3xx_nir_lower_fetch_sampler(struct nir_shader *nir, uint32_t sampler);
bool dr_a3xx_nir_has_tex_lod(struct nir_shader *nir);
bool dr_a3xx_nir_lower_tex_lod(struct nir_shader *nir,
                               const struct dr_a3xx_lod_consts *consts);

struct dr_a3xx_sample_options {
   /* of a pipeline with samples */
   bool msaa;
   /* run for each of them */
   bool per_sample;
   /* where in the constants the window is, dr_render_state::window, and the
    * mask of the samples of the pipeline
    */
   uint32_t window_dword;
   /* and the sample: its number, and its place off the center */
   uint32_t sample_dword;
};

void dr_a3xx_sample_offset(uint32_t sample, float offset[2]);
bool dr_a3xx_nir_lower_samples(struct nir_shader *nir,
                               const struct dr_a3xx_sample_options *options);
bool dr_a3xx_nir_per_sample(struct nir_shader *nir);
void dr_a3xx_nir_write_clip(struct nir_shader *nir, uint32_t clips,
                            uint32_t culls);
void dr_a3xx_nir_snap_position(struct nir_shader *nir);
void dr_a3xx_nir_clip(struct nir_shader *nir, uint32_t clips, uint32_t culls);

/* What the depth is made of where it is clamped: that of the viewport, then of
 * the depth bias
 */
enum {
   DR_A3XX_CLAMP_SCALE,
   DR_A3XX_CLAMP_OFFSET,
   DR_A3XX_CLAMP_MIN,
   DR_A3XX_CLAMP_MAX,
   DR_A3XX_CLAMP_BIAS,
   DR_A3XX_CLAMP_SLOPE,
   DR_A3XX_CLAMP_DW,
};

bool dr_a3xx_nir_drop_early_depth(struct nir_shader *nir);

/* The color targets with samples of which the format is not what the shader
 * writes, see dr_a3xx_ms_output()
 */
struct dr_a3xx_ms_targets {
   uint8_t split32; /* two channels of 16 bits for each of 32 */
   uint8_t unorm10;
   /* of 128 bits: the target of the second half, see dr_a3xx_half_targets() */
   uint8_t split128;
   uint8_t half[DR_A3XX_MAX_RTS];
};

/* The targets of the second halves of the colour attachments of 128 bits with
 * samples, see struct dr_image: those no attachment has, in their order.  Of
 * those with no room DR_A3XX_MAX_RTS on: the shader writes them to outputs
 * there, which the draws repeated for them have the targets of the attachments
 * take, see dr_a3xx_next_half().  DR_A3XX_NO_HALF for the other attachments.
 * Returns the attachments of 128 bits.
 */
#define DR_A3XX_NO_HALF 0xff

static inline uint32_t
dr_a3xx_half_targets(const VkFormat *formats, uint32_t count,
                     uint8_t half[DR_A3XX_MAX_RTS])
{
   uint32_t split = 0, t = 0;

   memset(half, DR_A3XX_NO_HALF, DR_A3XX_MAX_RTS);
   for (uint32_t i = 0; i < MIN2(count, DR_A3XX_MAX_RTS); i++) {
      if (formats[i] == VK_FORMAT_UNDEFINED ||
          vk_format_get_blocksize(formats[i]) != 16)
         continue;
      split |= BITFIELD_BIT(i);
      while (t < DR_A3XX_MAX_RTS &&
             t < count && formats[t] != VK_FORMAT_UNDEFINED)
         t++;
      half[i] = t++;
   }
   /* after the targets */
   uint32_t spill = DR_A3XX_MAX_RTS;
   for (uint32_t i = 0; i < DR_A3XX_MAX_RTS; i++) {
      if (half[i] != DR_A3XX_NO_HALF && half[i] >= DR_A3XX_MAX_RTS)
         half[i] = spill++;
   }
   return split;
}
bool dr_a3xx_nir_ms_outputs(struct nir_shader *nir,
                            const struct dr_a3xx_ms_targets *targets);
void dr_a3xx_nir_write_z(struct nir_shader *nir);
void dr_a3xx_nir_clamp_depth(struct nir_shader *nir, uint32_t dword);
bool dr_a3xx_nir_lower_tex_buf(struct nir_shader *nir);
bool dr_a3xx_nir_has_shared_atomics(struct nir_shader *nir);
/* the memory of a workgroup in the hardware: addresses past it wrap */
#define DR_A3XX_LOCAL_MEM_SIZE 8192
/* the workgroups that have their own memory otherwise, a power of two */
#define DR_A3XX_BIG_SHARED_SLOTS 256
bool dr_a3xx_nir_lower_big_shared(struct nir_shader *nir, uint32_t iova,
                                  uint32_t size);

/* Of a workgroup: 2x2 invocations each, the ones at an odd edge not full */
static inline uint32_t
dr_a3xx_wg_quads(const uint16_t size[3])
{
   return DIV_ROUND_UP(size[0], 2) * DIV_ROUND_UP(size[1], 2) * size[2];
}

bool dr_a3xx_nir_fold_workgroup(struct nir_shader *nir);

/* A vertex shader with robust vertex inputs: the attributes of the vertices
 * it loads itself, past the buffer zero, as the hardware has the whole vertex
 * zero and of the index 0 past VFD_INDEX_MAX.  DR_A3XX_PULL_DW dwords for each
 * location it has: the address, the stride, how many are in the buffer, the
 * format, its size in bytes, and the scales of the normalized ones.
 */
#define DR_A3XX_PULL_DW 8
/* the format: the components, what each is, how it converts, whether the
 * shader loads it
 */
#define DR_A3XX_PULL_KIND_SHIFT 3 /* 8, 16, 32 bits, 10_10_10_2 */
#define DR_A3XX_PULL_TYPE_SHIFT 5
#define DR_A3XX_PULL_BGRA (1u << 8)
#define DR_A3XX_PULL_ON (1u << 9)
enum dr_a3xx_pull_type {
   DR_A3XX_PULL_UNORM,
   DR_A3XX_PULL_SNORM,
   DR_A3XX_PULL_USCALED,
   DR_A3XX_PULL_SSCALED,
   DR_A3XX_PULL_UINT,
   DR_A3XX_PULL_SINT,
   DR_A3XX_PULL_FLOAT,
};
uint32_t dr_a3xx_pull_format(enum pipe_format format, float *scale,
                             float *scale_a);
uint32_t dr_a3xx_nir_vertex_locs(struct nir_shader *nir);
bool dr_a3xx_nir_pull_vertices(struct nir_shader *nir, uint32_t locs,
                               uint32_t dword);

/* dr_a3xx_cmd_descriptors.c: the constants of a shader but the driver params */
void dr_a3xx_emit_consts(struct dr_cs *cs, mesa_shader_stage stage,
                         uint32_t vec4, uint32_t dwords,
                         const uint32_t *values);
bool dr_a3xx_update_arrays(struct dr_cmd_buffer *cmd,
                           const struct dr_shader *shader);
void dr_a3xx_emit_textures(struct dr_cmd_buffer *cmd,
                           const struct dr_shader *shader);
void dr_a3xx_emit_shader_consts(struct dr_cmd_buffer *cmd,
                                const struct dr_shader *shader);

#endif /* DR_A3XX_H */
