/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_CMD_BUFFER_H
#define DR_CMD_BUFFER_H

#include "dr_common.h"

#include "vk_command_buffer.h"
#include "vk_graphics_state.h"

#include "dr_cs.h"
#include "dr_shader.h"

struct dr_bcolor;
struct dr_descriptor_set;

/* the state of the draws and of the dispatches to be written out again */
enum dr_dirty {
   DR_DIRTY_PROGRAM = 1 << 0,
   DR_DIRTY_DESCRIPTORS = 1 << 1,
   DR_DIRTY_PUSH_CONSTANTS = 1 << 2,
   DR_DIRTY_VERTEX_BUFFERS = 1 << 3,
   DR_DIRTY_ALL = ~0u,
};

/* What the descriptors of a bind point are */
struct dr_descriptor_state {
   struct dr_descriptor_set *sets[DR_MAX_SETS];
   /* those of the dynamic buffers of each set */
   uint32_t dynamic_offsets[DR_MAX_SETS][DR_MAX_DYNAMIC];
};

#define DR_MAX_PUSH_CONSTANTS_SIZE 256
#define DR_MAX_RTS 8
#define DR_MAX_VBS 32

struct dr_image_view;

/* What vkCmdBeginRendering() draws to, all of it in system memory */
struct dr_render_state {
   bool active;
   /* the rendering of the primary a secondary is executed in, not one it
    * began itself
    */
   bool inherited;
   VkRect2D area;
   uint32_t layer_count;
   VkSampleCountFlagBits samples;
   /* nothing drawn to: the draws have the samples of the pipeline */
   bool no_attachments;

   /* multiview: the draws are repeated for each view, to its layer */
   uint32_t view_mask;
   uint32_t view;

   /* a3xx: the first pixel of the part of the targets the draws are to, see
    * dr_a3xx_next_window()
    */
   uint32_t window[2];
   /* a3xx: the sample the draws are for, see dr_a3xx_next_sample() */
   uint32_t sample;
   /* a3xx: the draws are for the second halves that had no target, see
    * dr_a3xx_next_half()
    */
   bool half_pass;

   /* the formats, which a secondary command buffer has too */
   uint32_t color_count;
   VkFormat color_format[DR_MAX_RTS];
   VkFormat depth_format;
   VkFormat stencil_format;

   /* the views, which only the primary has */
   struct dr_image_view *color[DR_MAX_RTS];
   struct dr_image_view *depth;
   struct dr_image_view *stencil;

   /* what in the render pass keeps it from GMEM, where its commands run
    * once for each tile: see dr_cmd_gmem.c
    */
   bool no_gmem;
   /* what keeps it from binning: the queries would count in the binning
    * pass too
    */
   bool no_binning;

   /* GMEM: the size of the tiles, which begin at 0,0, and where each
    * attachment is in a tile
    */
   struct {
      uint32_t bin_w, bin_h;
      uint32_t color_base[DR_MAX_RTS];
      uint32_t zs_base;
   } gmem;
   /* GMEM: whether a binning pass runs first */
   bool binning;

   /* a3xx: the draws so far, and whether one of them reads what is drawn to
    * (blended, or tested)
    */
   uint32_t draws;
   uint64_t vertices;
   bool gmem_reason;

   /* The clears of the load ops (dr_cmd_clear.c): those of the colour
    * attachments the resolve engine clears in memory too, left out of the
    * draws; the first clear_ibs of the commands are the draws of the others,
    * which GMEM leaves out for clears of its own when gmem_clears.
    */
   uint32_t fast_clear_color;
   uint32_t clear_ibs;
   bool gmem_clears;

   /* what vkCmdBeginRendering() had, for the resolves at the end */
   bool resolves;
   VkRenderingInfo info;
   VkRenderingAttachmentInfo color_att[DR_MAX_RTS];
   VkRenderingAttachmentInfo depth_att;
   VkRenderingAttachmentInfo stencil_att;
};

struct dr_vertex_buffer {
   uint64_t iova;
   uint64_t size;
};

#define DR_A3XX_MAX_FETCH 16

struct dr_a3xx_fetch {
   uint32_t instr_0; /* VFD_FETCH_INSTR_0 */
   uint32_t iova;
   uint32_t stride; /* of an instance, 0 if it does not move with them */
   uint32_t last; /* the last instance in the buffer */
};

struct dr_cmd_state {
   uint32_t dirty;

   /* the start of the occlusion query going on, 0 if none: what the meta
    * draws count is taken off it
    */
   uint64_t occlusion_start;

   /* whether shaders may have left what they stored in UCHE, which a render
    * pass flushes before it draws over the memory
    */
   bool uche_written;

   struct dr_shader *shaders[MESA_SHADER_COMPUTE + 1];

   /* graphics, compute */
   struct dr_descriptor_state descriptors[2];

   uint32_t push_constants[DR_MAX_PUSH_CONSTANTS_SIZE / 4];

   struct dr_render_state render;

   struct dr_vertex_buffer vb[DR_MAX_VBS];

   uint64_t index_iova;
   uint64_t index_size; /* bytes */
   uint32_t index_bytes; /* of one index */
   /* a3xx: the last vertex the bound buffers have all of */
   uint32_t max_vertex;
   /* a3xx: the VFD_FETCH, how many of them move with the instances, and the
    * instance these are set for: the hardware counts from zero in each draw
    */
   uint32_t fetch_count;
   uint32_t instanced;
   uint32_t fetch_instance;
   struct dr_a3xx_fetch fetch[DR_A3XX_MAX_FETCH];
   /* what the state of the draws was last written for */
   bool indexed;

   /* a3xx: the views whose copies are as their images are since the last
    * barrier, see dr_a3xx_update_arrays()
    */
   const struct dr_image_view *arrays[8];
   uint32_t array_count;

   /* a3xx: the queries going on, and the slot of the one there can be */
   uint32_t queries;
   uint32_t query_iova;
   uint32_t query_paused;

   /* what the dynamic graphics state points to */
   struct vk_vertex_input_state vi;
   struct vk_sample_locations_state sl;

   /* LRZ of the render pass, see dr_lrz.c */
   struct {
      /* the depth attachment the pass cleared, NULL for no LRZ */
      const struct dr_image_view *cleared;
      /* as long as the draws may use it: NULL once one did what it does
       * not know of
       */
      const struct dr_image_view *view;
      float clear_depth;
      /* 1 for LESS-like, 2 for GREATER-like, 0 until a draw decided */
      uint8_t dir;
      bool color_written;
      /* no more LRZ writes: they would hide what earlier draws show */
      bool nowrite;
   } lrz;
   /* GRAS_LRZ_CNTL as last written, ~0 for not in this stream */
   uint32_t lrz_cntl;

   /* the colour attachments drawn into copies, see dr_feedback.c */
   struct {
      uint32_t mask;
      /* a barrier in the render pass since: what was drawn is to be read */
      bool barrier;
      uint64_t iova[DR_MAX_RTS];
      uint32_t pitch[DR_MAX_RTS];
   } fb;
};

/* Memory for the state the command buffer writes for the GPU to read */
struct dr_cmd_upload {
   /* struct dr_bo *, the last one being used */
   struct util_dynarray bos;
   uint32_t offset;
};

struct dr_cmd_buffer {
   struct vk_command_buffer vk;

   struct dr_cs cs;

   /* The render pass of a primary being recorded, which vkCmdEndRendering()
    * runs in system memory or tile by tile in GMEM (see dr_cmd_gmem.c): its
    * commands go to rp_cs, swapped with cs meanwhile, as the IBs of rp_ibs
    * (struct dr_cs_ib), which the secondaries it executes are among.
    */
   bool rp_recording;
   struct dr_cs rp_cs;
   struct util_dynarray rp_ibs;
   /* a3xx: the dwords of it that depend on where it runs, uint32_t *, and
    * its draws in the binning pass, recorded too when rp_binning: the mode of
    * a draw is in its packet, in those of rp_draws.  rp_bin_pass while one is
    * written, with cs and bin_cs swapped.
    */
   struct util_dynarray rp_patches;
   bool rp_binning;
   bool rp_bin_pass;
   struct dr_cs bin_cs;
   struct util_dynarray bin_ibs;
   struct util_dynarray rp_draws;

   /* Of a secondary within a render pass: where in cs it has barriers
    * (struct dr_cs_mark), at which the primary executing it copies back what
    * was drawn into the copies of its attachments (see dr_feedback.c)
    */
   struct util_dynarray rp_barriers;

   struct dr_cmd_upload upload;

   struct dr_cmd_state state;

   /* the push descriptor sets, each push a copy of its own: malloc()ed,
    * freed with the command buffer
    */
   struct util_dynarray push_sets;
};

void dr_cmd_set_view(struct dr_cmd_buffer *cmd, uint32_t view);
void dr_cmd_set_layer(struct dr_cmd_buffer *cmd, uint32_t layer);
void dr_cmd_write_layer_bases(struct dr_cmd_buffer *cmd);

struct dr_image;
bool dr_clear_depth_stencil_fill(struct dr_cmd_buffer *cmd,
                                 struct dr_image *image,
                                 const VkClearDepthStencilValue *value,
                                 uint32_t range_count,
                                 const VkImageSubresourceRange *ranges);
bool dr_clear_color_fill(struct dr_cmd_buffer *cmd, struct dr_image *image,
                         VkFormat vk_format, const VkClearColorValue *value,
                         uint32_t range_count,
                         const VkImageSubresourceRange *ranges);

/* dr_cmd_gmem.c */
void dr_cmd_call_ib(struct dr_cmd_buffer *cmd, uint64_t iova, uint32_t size_dw);
void dr_cmd_render_begin(struct dr_cmd_buffer *cmd);
void dr_cmd_render_end(struct dr_cmd_buffer *cmd);
uint32_t dr_emit_mrt(struct dr_cmd_buffer *cmd, bool gmem);
void dr_clear_begin(struct dr_cmd_buffer *cmd, VkRenderingInfo *info,
                    VkRenderingAttachmentInfo *color_atts);
void dr_clear_sysmem(struct dr_cmd_buffer *cmd);
void dr_clear_gmem(struct dr_cmd_buffer *cmd, uint32_t x1, uint32_t y1,
                   uint32_t x2, uint32_t y2);
void dr_emit_zs(struct dr_cmd_buffer *cmd, bool gmem);
void dr_feedback_begin(struct dr_cmd_buffer *cmd);
void dr_feedback_end(struct dr_cmd_buffer *cmd);
void dr_blit_feedback(struct dr_cmd_buffer *cmd,
                      const struct dr_image_view *view, uint64_t iova,
                      uint32_t pitch, bool back);
void dr_lrz_begin(struct dr_cmd_buffer *cmd);
void dr_lrz_draw(struct dr_cmd_buffer *cmd, const struct ir3_shader_variant *fs);
bool dr_lrz_used(const struct dr_cmd_buffer *cmd);
void dr_lrz_emit_buffers(struct dr_cmd_buffer *cmd);
void dr_lrz_clear(struct dr_cmd_buffer *cmd);
void dr_lrz_flush(struct dr_cmd_buffer *cmd, bool fc);

void dr_emit_msaa(struct dr_cs *cs, VkSampleCountFlagBits vk_samples);
void dr_emit_msaa_lines(struct dr_cs *cs, VkSampleCountFlagBits vk_samples,
                        bool bresenham);
void dr_cmd_inherit_rendering(struct dr_cmd_buffer *cmd,
                              const VkCommandBufferBeginInfo *info);

/* size bytes the GPU reads after the CPU wrote them: NULL after a failure,
 * which the command buffer then returns
 */
void *dr_cmd_alloc(struct dr_cmd_buffer *cmd, uint32_t size, uint32_t alignment,
                   uint64_t *iova);

/* dr_query.c: the samples the draws between them pass not counted in the
 * occlusion query going on, at the scratch of dr_query_pause()
 */
uint64_t dr_event_iova(VkEvent event);
uint64_t dr_query_pause(struct dr_cmd_buffer *cmd);
void dr_query_resume(struct dr_cmd_buffer *cmd, uint64_t scratch);

/* dr_cmd_dispatch.c */
void dr_emit_shader_obj(struct dr_cs *cs, const struct dr_shader *shader,
                        uint32_t reg);
void dr_emit_shader_load(struct dr_cs *cs, const struct dr_shader *shader,
                         enum a4xx_state_block sb);

static inline struct dr_descriptor_state *
dr_cmd_descriptors(struct dr_cmd_buffer *cmd, mesa_shader_stage stage)
{
   return &cmd->state.descriptors[stage == MESA_SHADER_COMPUTE];
}

/* dr_cmd_draw.c */
void dr_emit_render_targets(struct dr_cmd_buffer *cmd);
enum pc_di_primtype dr_primtype(VkPrimitiveTopology topology);
enum adreno_rb_blend_factor dr_blend_factor(VkBlendFactor factor);
enum a3xx_rop_code dr_rop(VkLogicOp op);
bool dr_rop_reads_dst(VkLogicOp op);

/* dr_cmd_meta.c */
/* What the draws of vk_meta write over */
struct dr_meta_save {
   struct vk_dynamic_graphics_state dynamic;
   struct vk_vertex_input_state vi;
   struct vk_sample_locations_state sl;
   struct dr_shader *shaders[MESA_SHADER_COMPUTE + 1];
   struct dr_vertex_buffer vb0;
   struct dr_descriptor_set *set0;
   uint32_t push_constants[DR_MAX_PUSH_CONSTANTS_SIZE / 4];
   uint64_t query_scratch;
};

void dr_meta_begin(struct dr_cmd_buffer *cmd, struct dr_meta_save *save);
void dr_meta_end(struct dr_cmd_buffer *cmd, const struct dr_meta_save *save);
void dr_meta_clear_rendering(struct dr_cmd_buffer *cmd,
                             const VkRenderingInfo *info);
void dr_meta_resolve_rendering(struct dr_cmd_buffer *cmd,
                               const VkRenderingInfo *info);
void dr_meta_copy_buffer_to_image(struct dr_cmd_buffer *cmd,
                                  const VkCopyBufferToImageInfo2 *info);
void dr_meta_copy_image(struct dr_cmd_buffer *cmd,
                        const VkCopyImageInfo2 *info);
void dr_meta_blit_image(struct dr_cmd_buffer *cmd,
                        const VkBlitImageInfo2 *info);

/* dr_cmd_descriptors.c: the state of a shader, its program aside, the
 * border colours of its samplers into bcolor, which is to be at
 * bcolor_first in the table of the stage
 */
void dr_emit_shader_state(struct dr_cmd_buffer *cmd,
                          const struct dr_shader *shader,
                          struct dr_bcolor *bcolor, uint32_t bcolor_first);
const void *dr_slot_desc(const struct dr_descriptor_state *ds,
                         const struct dr_slot *slot);
uint64_t dr_slot_buffer(struct dr_cmd_buffer *cmd,
                        const struct dr_descriptor_state *ds,
                        const struct dr_slot *slot, uint32_t *size);

VK_DEFINE_HANDLE_CASTS(dr_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops dr_cmd_buffer_ops;

#endif /* DR_CMD_BUFFER_H */
