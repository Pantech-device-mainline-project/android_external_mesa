/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The render passes of a3xx tile by tile in GMEM, as the Gallium driver does
 * (fd3_gmem.c): what is blended or tested is read and written there, in place
 * of the memory.
 *
 * The commands of a render pass are recorded apart (rp_cs), and at its end are
 * called once, in memory, or once for each tile, between the draws that load
 * the attachments into GMEM and those that store them: a3xx has no events for
 * it.  The tiles begin at the render area, of which the whole units of 32
 * pixels are loaded and stored.
 *
 * What cannot be repeated for each tile, or needs IBs of its own, takes the
 * render pass out of it: dr_a3xx_render_sysmem() calls what there is of it and
 * the rest follows in the command stream.
 *
 * Those with a depth attachment, the 3D ones, have a binning pass before the
 * tiles, which finds what each of them sees of each draw.  Its draws are
 * recorded besides the others, without a fragment shader.
 */

#include "dr_a3xx.h"

#include "nir.h"
#include "nir_builder.h"

#include "util/format/u_format.h"
#include "util/u_debug.h"
#include "vk_format.h"
#include "vk_meta.h"
#include "vk_render_pass.h"

#include "dr_bo.h"
#include "dr_descriptor_set.h"
#include "dr_device.h"
#include "dr_image.h"
#include "dr_physical_device.h"

DEBUG_GET_ONCE_BOOL_OPTION(sysmem, "DORAJI_SYSMEM", false)
DEBUG_GET_ONCE_BOOL_OPTION(gmem, "DORAJI_GMEM", false)
DEBUG_GET_ONCE_BOOL_OPTION(nobin, "DORAJI_NOBIN", false)

/* The pipes of the binning pass, and the bytes of the stream of each */
#define DR_A3XX_VSC_PIPES     8
#define DR_A3XX_VSC_PIPE_SIZE 0x40000

/* RB_COPY_CONTROL has the address in GMEM in units of it */
#define DR_A3XX_GMEM_ALIGN 0x4000

/* The draws that a render pass which reads nothing of what it draws to is to
 * have for GMEM, as Gallium (fd_autotune)
 */
#define DR_A3XX_GMEM_MIN_DRAWS 6

/* The vertices that all the tiles draw again without a binning pass, for which
 * GMEM still takes less time than the memory: 64 draws over 1080x1920 with a
 * depth buffer take as long in both with about 100000
 */
#define DR_A3XX_GMEM_MAX_VERTICES 65536

static void
dr_a3xx_rp_swap(struct dr_cmd_buffer *cmd)
{
   struct dr_cs cs = cmd->cs;
   cmd->cs = cmd->rp_cs;
   cmd->rp_cs = cs;
}

static void
dr_a3xx_call_ibs(struct dr_cs *cs, const struct util_dynarray *ibs)
{
   util_dynarray_foreach(ibs, struct dr_cs_ib, ib) {
      dr_cs_pkt3(cs, CP_INDIRECT_BUFFER_PFD, 2);
      dr_cs_emit(cs, ib->iova);
      dr_cs_emit(cs, ib->size_dw);
      dr_cs_reserve(cs, 1);
      dr_cs_emit(cs, CP_TYPE2_PKT);
   }
}

/* What the draws recorded have of where they are drawn to */
static void
dr_a3xx_patch_rp(struct dr_cmd_buffer *cmd, uint32_t render_control)
{
   util_dynarray_foreach(&cmd->rp_patches, uint32_t *, dw)
      **dw |= render_control;
   util_dynarray_clear(&cmd->rp_patches);
}

void
dr_a3xx_emit_render_control(struct dr_cmd_buffer *cmd, uint32_t value,
                            uint32_t pitch)
{
   struct dr_cs *cs = &cmd->cs;

   dr_cs_pkt0(cs, REG_A3XX_RB_RENDER_CONTROL, 1);
   if (cmd->rp_recording && cs->cur < cs->end)
      util_dynarray_append(&cmd->rp_patches, cs->cur);
   else
      value |= A3XX_RB_RENDER_CONTROL_BIN_WIDTH(pitch);
   dr_cs_emit(cs, value);
}

/* in texels, of any of the attachments: they are all of one in memory */
static uint32_t
dr_a3xx_sysmem_pitch(const struct dr_render_state *r)
{
   const struct dr_image_view *view = r->depth ? r->depth : r->stencil;

   for (uint32_t i = 0; i < r->color_count; i++)
      view = r->color[i] ? r->color[i] : view;
   if (!view)
      return 0;

   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   const struct fdl_layout *layout =
      &image->layout[dr_image_view_plane(view)];
   return fdl_pitch(layout, view->vk.base_mip_level) / layout->cpp;
}

/* Of an attachment in GMEM; 0 for what is not there */
static uint32_t
dr_a3xx_gmem_cpp(const struct dr_image_view *view)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);

   if (image->vk.samples != VK_SAMPLE_COUNT_1_BIT || image->plane_count != 1 ||
       dr_a3xx_pipe2color(view->format) == RB_NONE ||
       util_format_is_compressed(view->format))
      return 0;
   return image->layout[0].cpp;
}

/* The render passes recorded apart: those of a primary that are whole, of one
 * layer and sample, read no attachment of theirs, and are not within a query
 */
void
dr_a3xx_render_begin(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;
   const struct vk_render_pass *pass = cmd->vk.render_pass;

   if (debug_get_option_sysmem() ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || r->view_mask ||
       r->layer_count != 1 || r->samples != VK_SAMPLE_COUNT_1_BIT ||
       r->no_attachments || r->resolves || cmd->state.queries ||
       (r->info.flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       (pass && pass->subpasses[cmd->vk.subpass_idx].input_count))
      return;

   for (uint32_t i = 0; i < r->color_count; i++) {
      if (r->color[i] && !dr_a3xx_gmem_cpp(r->color[i]))
         return;
   }
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   if (zs && !dr_a3xx_gmem_cpp(zs))
      return;

   util_dynarray_clear(&cmd->rp_ibs);
   util_dynarray_clear(&cmd->rp_patches);
   dr_a3xx_rp_swap(cmd);
   cmd->rp_recording = true;
   dr_cs_ib_begin(&cmd->cs, &cmd->rp_ibs);

   if (r->depth && !debug_get_option_nobin()) {
      util_dynarray_clear(&cmd->bin_ibs);
      util_dynarray_clear(&cmd->rp_draws);
      cmd->rp_binning = true;
      dr_cs_ib_begin(&cmd->bin_cs, &cmd->bin_ibs);
   }
}

static void
dr_a3xx_end_binning(struct dr_cmd_buffer *cmd)
{
   if (cmd->rp_binning)
      dr_cs_ib_end(&cmd->bin_cs);
   cmd->rp_binning = false;
}

/* What there is of the render pass, in memory, and the rest too */
void
dr_a3xx_render_sysmem(struct dr_cmd_buffer *cmd)
{
   if (!cmd->rp_recording)
      return;

   dr_a3xx_end_binning(cmd);
   dr_cs_ib_end(&cmd->cs);
   dr_a3xx_rp_swap(cmd);
   cmd->rp_recording = false;

   dr_a3xx_patch_rp(cmd, A3XX_RB_RENDER_CONTROL_BIN_WIDTH(
                            dr_a3xx_sysmem_pitch(&cmd->state.render)));
   dr_a3xx_emit_render_targets(cmd);
   dr_a3xx_call_ibs(&cmd->cs, &cmd->rp_ibs);
}

struct dr_a3xx_tiles {
   uint32_t x, y, x2, y2;
   uint32_t nx, ny;
};

/* The size of the tiles, and where the attachments are in them: false when
 * they do not fit (fd_gmem.c)
 */
static bool
dr_a3xx_layout_tiles(struct dr_cmd_buffer *cmd, struct dr_a3xx_tiles *t)
{
   const struct dr_physical_device *pdev = cmd->cs.dev->pdev;
   const struct fd_dev_info *info = pdev->info;
   struct dr_render_state *r = &cmd->state.render;
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;

   t->x = r->area.offset.x & ~(info->tile_align_w - 1);
   t->y = r->area.offset.y & ~(info->tile_align_h - 1);
   t->x2 = align(r->area.offset.x + r->area.extent.width, info->tile_align_w);
   t->y2 = align(r->area.offset.y + r->area.extent.height, info->tile_align_h);
   for (uint32_t i = 0; i <= r->color_count; i++) {
      const struct dr_image_view *view = i < r->color_count ? r->color[i] : zs;
      if (view) {
         t->x2 = MIN2(t->x2, view->vk.extent.width);
         t->y2 = MIN2(t->y2, view->vk.extent.height);
      }
   }

   for (t->nx = t->ny = 1; t->nx <= 64 && t->ny <= 64;) {
      const uint32_t w =
         align(DIV_ROUND_UP(t->x2 - t->x, t->nx), info->tile_align_w);
      const uint32_t h =
         align(DIV_ROUND_UP(t->y2 - t->y, t->ny), info->tile_align_h);
      uint32_t total = 0;

      if (w > info->tile_max_w) {
         t->nx++;
         continue;
      }
      if (h > info->tile_max_h) {
         t->ny++;
         continue;
      }

      for (uint32_t i = 0; i < r->color_count; i++) {
         if (!r->color[i])
            continue;
         r->gmem.color_base[i] = align(total, DR_A3XX_GMEM_ALIGN);
         total = r->gmem.color_base[i] + dr_a3xx_gmem_cpp(r->color[i]) * w * h;
      }
      if (zs) {
         r->gmem.zs_base = align(total, DR_A3XX_GMEM_ALIGN);
         total = r->gmem.zs_base + dr_a3xx_gmem_cpp(zs) * w * h;
      }
      if (total <= pdev->gmem_size) {
         r->gmem.bin_w = w;
         r->gmem.bin_h = h;
         t->nx = DIV_ROUND_UP(t->x2 - t->x, w);
         t->ny = DIV_ROUND_UP(t->y2 - t->y, h);
         return true;
      }
      if (w >= h)
         t->nx++;
      else
         t->ny++;
   }

   return false;
}

/*
 * The loads and the stores
 */

static bool
dr_a3xx_loads(VkAttachmentLoadOp op)
{
   return op == VK_ATTACHMENT_LOAD_OP_LOAD ||
          op == VK_ATTACHMENT_LOAD_OP_NONE_KHR;
}

/* the stores are of whole tiles: what is around the render area is loaded */
static bool
dr_a3xx_whole_area(const struct dr_render_state *r,
                   const struct dr_image_view *view)
{
   const uint32_t x2 = r->area.offset.x + r->area.extent.width;
   const uint32_t y2 = r->area.offset.y + r->area.extent.height;

   return r->area.offset.x % 32 == 0 && r->area.offset.y % 32 == 0 &&
          (x2 % 32 == 0 || x2 >= view->vk.extent.width) &&
          (y2 % 32 == 0 || y2 >= view->vk.extent.height);
}

static bool
dr_a3xx_color_stores(const struct dr_render_state *r, uint32_t i)
{
   return r->color[i] &&
          r->color_att[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE;
}

static bool
dr_a3xx_color_loads(const struct dr_render_state *r, uint32_t i)
{
   return r->color[i] && (dr_a3xx_loads(r->color_att[i].loadOp) ||
                          (dr_a3xx_color_stores(r, i) &&
                           !dr_a3xx_whole_area(r, r->color[i])));
}

static bool
dr_a3xx_zs_stores(const struct dr_render_state *r)
{
   return (r->depth && r->depth_att.storeOp == VK_ATTACHMENT_STORE_OP_STORE) ||
          (r->stencil &&
           r->stencil_att.storeOp == VK_ATTACHMENT_STORE_OP_STORE);
}

/* also when one of depth and stencil is not of the render pass, or not stored
 * or not cleared while the other is
 */
static bool
dr_a3xx_zs_loads(const struct dr_render_state *r)
{
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;

   if (!zs)
      return false;

   const VkFormat format = zs->vk.image->format;
   if (dr_a3xx_zs_stores(r) &&
       (!dr_a3xx_whole_area(r, zs) ||
        (vk_format_has_depth(format) && !r->depth) ||
        (vk_format_has_stencil(format) && !r->stencil)))
      return true;
   return (r->depth && dr_a3xx_loads(r->depth_att.loadOp)) ||
          (r->stencil && dr_a3xx_loads(r->stencil_att.loadOp));
}

/* the texels as they are */
static VkFormat
dr_a3xx_raw_format(uint32_t cpp)
{
   switch (cpp) {
   case 1:
      return VK_FORMAT_R8_UNORM;
   case 2:
      return VK_FORMAT_R8G8_UNORM;
   case 4:
      return VK_FORMAT_R8G8B8A8_UNORM;
   case 8:
      return VK_FORMAT_R16G16B16A16_UINT;
   default:
      return VK_FORMAT_R32G32B32A32_UINT;
   }
}

static nir_shader *
build_load(bool is_int)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "dr-a3xx-gmem-load");
   nir_builder *b = &builder;
   const enum glsl_base_type type = is_int ? GLSL_TYPE_UINT : GLSL_TYPE_FLOAT;

   nir_variable *tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, type), "tex");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_out,
                                           glsl_vector_type(type, 4), "out");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *pos = nir_f2i32(b, nir_trim_vector(b, nir_load_frag_coord(b), 2));
   nir_def *texel = nir_txf(b, pos, .texture_deref = nir_build_deref_var(b, tex),
                            .lod = nir_imm_int(b, 0));
   nir_store_var(b, out, texel, 0xf);

   return b->shader;
}

struct dr_a3xx_gmem_key {
   enum vk_meta_object_key_type type;
   uint32_t store;
   VkFormat format;
};

/* A pipeline of a rectangle: that of the stores draws nothing */
static VkResult
dr_a3xx_gmem_pipeline(struct dr_device *dev, VkFormat format,
                      VkPipelineLayout *layout, VkPipeline *pipeline)
{
   const struct dr_a3xx_gmem_key key = {
      .type = VK_META_OBJECT_KEY_DRIVER_OFFSET,
      .store = format == VK_FORMAT_UNDEFINED,
      .format = format,
   };
   const enum vk_meta_object_key_type layout_key =
      VK_META_OBJECT_KEY_DRIVER_OFFSET;
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo desc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };

   VkResult result =
      vk_meta_get_pipeline_layout(&dev->vk, &dev->meta, &desc_info, NULL,
                                  &layout_key, sizeof(layout_key), layout);
   if (result != VK_SUCCESS)
      return result;

   *pipeline = vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
   if (*pipeline != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = key.store ? NULL : build_load(vk_format_is_int(format)),
   };
   const VkPipelineShaderStageCreateInfo fs_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &nir_info,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = key.store ? 0 : 1,
      .pStages = &fs_info,
      .layout = *layout,
   };
   const struct vk_meta_rendering_info render = {
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .color_attachment_count = key.store ? 0 : 1,
      .color_attachment_formats = { format },
      .color_attachment_write_masks = { 0xf },
   };
   result = vk_meta_create_graphics_pipeline(&dev->vk, &dev->meta, &info,
                                             &render, &key, sizeof(key),
                                             pipeline);
   ralloc_free(nir_info.nir);

   return result;
}

static void
dr_a3xx_emit_gmem_mrt(struct dr_cs *cs, const struct dr_render_state *r,
                      uint32_t mrt, enum pipe_format format, uint32_t base)
{
   dr_cs_pkt0(cs, REG_A3XX_RB_MRT_BUF_INFO(mrt), 2);
   dr_cs_emit(cs,
              A3XX_RB_MRT_BUF_INFO_COLOR_FORMAT(dr_a3xx_pipe2color(format)) |
              A3XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE_32X32) |
              A3XX_RB_MRT_BUF_INFO_COLOR_BUF_PITCH(
                 r->gmem.bin_w * util_format_get_blocksize(format)) |
              A3XX_RB_MRT_BUF_INFO_COLOR_SWAP(dr_a3xx_pipe2swap(format)) |
              COND(util_format_is_srgb(format), A3XX_RB_MRT_BUF_INFO_COLOR_SRGB));
   dr_cs_emit(cs, A3XX_RB_MRT_BUF_BASE_COLOR_BUF_BASE(base));
   dr_cs_reg0(cs, REG_A3XX_SP_FS_IMAGE_OUTPUT_REG(mrt),
              A3XX_SP_FS_IMAGE_OUTPUT_REG_MRTFORMAT(
                 dr_a3xx_fs_output_format(format)));
}

static void
dr_a3xx_emit_modes(struct dr_cs *cs, enum a3xx_render_mode mode, uint32_t mrts)
{
   dr_cs_reg0(cs, REG_A3XX_GRAS_SC_CONTROL,
              A3XX_GRAS_SC_CONTROL_RENDER_MODE(mode) |
              A3XX_GRAS_SC_CONTROL_MSAA_SAMPLES(MSAA_ONE) |
              A3XX_GRAS_SC_CONTROL_RASTER_MODE(mode == RB_RESOLVE_PASS));
   dr_cs_reg0(cs, REG_A3XX_RB_MODE_CONTROL,
              A3XX_RB_MODE_CONTROL_RENDER_MODE(mode) |
              A3XX_RB_MODE_CONTROL_MARB_CACHE_SPLIT_MODE |
              A3XX_RB_MODE_CONTROL_MRT(MAX2(1, mrts) - 1));
}

/* The state of the rectangle over all of the render area, see
 * vk_meta_draw_rects_vs_nir()
 */
static bool
dr_a3xx_bind_rect(struct dr_cmd_buffer *cmd, VkPipeline pipeline,
                  uint32_t width, uint32_t height)
{
   const struct vk_device_dispatch_table *disp =
      &cmd->vk.base.device->dispatch_table;
   const VkCommandBuffer handle = dr_cmd_buffer_to_handle(cmd);
   const struct {
      float x, y, z;
      uint32_t layer;
   } rect[] = { { -1, -1 }, { 1, 1 } };
   uint64_t iova;

   void *map = dr_cmd_alloc(cmd, sizeof(rect), 16, &iova);
   if (!map)
      return false;
   memcpy(map, rect, sizeof(rect));

   const VkViewport viewport = { 0, 0, width, height, 0, 1 };
   const VkRect2D scissor = { .extent = { width, height } };

   disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   disp->CmdSetViewport(handle, 0, 1, &viewport);
   disp->CmdSetScissor(handle, 0, 1, &scissor);
   cmd->state.vb[0].iova = iova;
   cmd->state.vb[0].size = sizeof(rect);
   cmd->state.dirty = DR_DIRTY_ALL;

   return true;
}

static void
dr_a3xx_load(struct dr_cmd_buffer *cmd, const struct dr_render_state *r,
             const struct dr_image_view *view, uint32_t base)
{
   struct dr_device *dev = cmd->cs.dev;
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const VkFormat format = dr_a3xx_raw_format(dr_a3xx_gmem_cpp(view));
   VkPipelineLayout layout;
   VkPipeline pipeline;

   const VkImageViewUsageCreateInfo usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &usage,
      .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
      .image = vk_image_to_handle(view->vk.image),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = view->vk.base_mip_level,
         .levelCount = 1,
         .baseArrayLayer = view->vk.base_array_layer,
         .layerCount = 1,
      },
   };
   VkImageView handle;
   VkResult result =
      vk_meta_create_image_view(&cmd->vk, &dev->meta, &info, &handle);
   if (result == VK_SUCCESS)
      result = dr_a3xx_gmem_pipeline(dev, format, &layout, &pipeline);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct dr_render_state *to = &cmd->state.render;
   to->color_count = 1;
   to->color[0] = dr_image_view_from_handle(handle);
   to->color_format[0] = format;
   to->depth = to->stencil = NULL;
   to->depth_format = to->stencil_format = VK_FORMAT_UNDEFINED;

   dr_a3xx_emit_gmem_mrt(&cmd->cs, r, 0, to->color[0]->format, base);

   const VkDescriptorImageInfo image = { .imageView = handle };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .pImageInfo = &image,
   };
   disp->CmdPushDescriptorSetKHR(dr_cmd_buffer_to_handle(cmd),
                                 VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                                 &write);

   if (dr_a3xx_bind_rect(cmd, pipeline,
                         to->area.extent.width, to->area.extent.height))
      disp->CmdDraw(dr_cmd_buffer_to_handle(cmd), 2, 1, 0, 0);
}

static void
dr_a3xx_store(struct dr_cmd_buffer *cmd, const struct dr_image_view *view,
              uint32_t base, bool zs)
{
   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   const struct fdl_layout *layout = &image->layout[0];
   const uint32_t level = view->vk.base_mip_level;
   struct dr_cs *cs = &cmd->cs;

   dr_cs_pkt0(cs, REG_A3XX_RB_COPY_CONTROL, 4);
   dr_cs_emit(cs, A3XX_RB_COPY_CONTROL_MSAA_RESOLVE(MSAA_ONE) |
                  A3XX_RB_COPY_CONTROL_MODE(zs ? RB_COPY_DEPTH_STENCIL
                                               : RB_COPY_RESOLVE) |
                  A3XX_RB_COPY_CONTROL_GMEM_BASE(base) |
                  COND(layout->format == PIPE_FORMAT_Z32_FLOAT,
                       A3XX_RB_COPY_CONTROL_DEPTH32_RESOLVE));
   dr_cs_emit(cs, A3XX_RB_COPY_DEST_BASE_BASE(
                     dr_image_iova(image, level, view->vk.base_array_layer)));
   /* that of the tiles is of a row of them, of 4 rows of texels */
   dr_cs_emit(cs, A3XX_RB_COPY_DEST_PITCH_PITCH(
                     fdl_pitch(layout, level) * (layout->tile_mode ? 4 : 1)));
   dr_cs_emit(cs, A3XX_RB_COPY_DEST_INFO_TILE(layout->tile_mode) |
                  A3XX_RB_COPY_DEST_INFO_FORMAT(
                     dr_a3xx_pipe2color(view->format)) |
                  A3XX_RB_COPY_DEST_INFO_COMPONENT_ENABLE(0xf) |
                  A3XX_RB_COPY_DEST_INFO_ENDIAN(ENDIAN_NONE) |
                  A3XX_RB_COPY_DEST_INFO_SWAP(
                     dr_a3xx_pipe2swap(view->format)));

   cmd->vk.base.device->dispatch_table.CmdDraw(dr_cmd_buffer_to_handle(cmd), 2,
                                               1, 0, 0);
}

/* Before the commands of the render pass, for each tile: the loads, and what
 * is drawn to
 */
static void
dr_a3xx_record_loads(struct dr_cmd_buffer *cmd, const struct dr_render_state *r)
{
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;
   struct dr_cs *cs = &cmd->cs;

   dr_a3xx_emit_modes(cs, RB_RENDERING_PASS, 1);
   dr_cs_pkt0(cs, REG_A3XX_RB_DEPTH_INFO, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   for (uint32_t i = 0; i < r->color_count; i++) {
      if (dr_a3xx_color_loads(r, i))
         dr_a3xx_load(cmd, r, r->color[i], r->gmem.color_base[i]);
   }
   if (dr_a3xx_zs_loads(r))
      dr_a3xx_load(cmd, r, zs, r->gmem.zs_base);

   dr_a3xx_wfi(cs);
   dr_a3xx_emit_modes(cs, RB_RENDERING_PASS, r->color_count);
   for (uint32_t i = 0; i < DR_A3XX_MAX_RTS; i++) {
      if (i < r->color_count && r->color[i]) {
         dr_a3xx_emit_gmem_mrt(cs, r, i, r->color[i]->format,
                               r->gmem.color_base[i]);
         continue;
      }
      if (i == 1 && r->color_count == 1 && r->color[0]) {
         /* the second colour of the blending is of the format of the first */
         dr_a3xx_emit_gmem_mrt(cs, r, i, r->color[0]->format,
                               r->gmem.color_base[0]);
         continue;
      }
      dr_cs_pkt0(cs, REG_A3XX_RB_MRT_BUF_INFO(i), 2);
      dr_cs_emit(cs, A3XX_RB_MRT_BUF_INFO_COLOR_FORMAT(RB_R5G6B5_UNORM));
      dr_cs_emit(cs, 0);
      dr_cs_reg0(cs, REG_A3XX_SP_FS_IMAGE_OUTPUT_REG(i), 0);
   }

   dr_cs_pkt0(cs, REG_A3XX_RB_DEPTH_INFO, 2);
   if (zs) {
      const struct dr_image *image =
         container_of(zs->vk.image, struct dr_image, vk);
      dr_cs_emit(cs, A3XX_RB_DEPTH_INFO_DEPTH_FORMAT(
                        dr_a3xx_depth_format(image->layout[0].format)) |
                     A3XX_RB_DEPTH_INFO_DEPTH_BASE(r->gmem.zs_base));
      dr_cs_emit(cs, A3XX_RB_DEPTH_PITCH(r->gmem.bin_w *
                                         image->layout[0].cpp));
   } else {
      dr_cs_emit(cs, 0);
      dr_cs_emit(cs, 0);
   }
}

static void
dr_a3xx_record_stores(struct dr_cmd_buffer *cmd, const struct dr_render_state *r)
{
   struct dr_render_state *to = &cmd->state.render;
   VkPipelineLayout layout;
   VkPipeline pipeline;

   const VkResult result = dr_a3xx_gmem_pipeline(
      cmd->cs.dev, VK_FORMAT_UNDEFINED, &layout, &pipeline);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   to->color_count = 0;
   to->depth = to->stencil = NULL;
   to->depth_format = to->stencil_format = VK_FORMAT_UNDEFINED;

   dr_a3xx_wfi(&cmd->cs);
   dr_a3xx_emit_modes(&cmd->cs, RB_RESOLVE_PASS, 1);
   if (!dr_a3xx_bind_rect(cmd, pipeline,
                          to->area.extent.width, to->area.extent.height))
      return;

   if (dr_a3xx_zs_stores(r))
      dr_a3xx_store(cmd, r->depth ? r->depth : r->stencil, r->gmem.zs_base,
                    true);
   for (uint32_t i = 0; i < r->color_count; i++) {
      if (dr_a3xx_color_stores(r, i))
         dr_a3xx_store(cmd, r->color[i], r->gmem.color_base[i], false);
   }
}

static bool
dr_a3xx_use_gmem(const struct dr_render_state *r, bool binning)
{
   const struct dr_image_view *zs = r->depth ? r->depth : r->stencil;

   /* the depth of 32 bits is another one in GMEM: only the draws write it */
   if (zs && zs->vk.image->format == VK_FORMAT_D32_SFLOAT &&
       dr_a3xx_zs_loads(r))
      return false;

   if (debug_get_option_gmem())
      return true;
   if (!binning && r->vertices > DR_A3XX_GMEM_MAX_VERTICES)
      return false;
   return r->gmem_reason || r->draws >= DR_A3XX_GMEM_MIN_DRAWS;
}

/*
 * The binning
 */

/* how many tiles across and down each pipe has (fd_gmem.c) */
struct dr_a3xx_vsc {
   uint32_t tpx, tpy;
};

static struct dr_bo *
dr_a3xx_vsc_bo(struct dr_device *dev)
{
   struct dr_bo *bo;

   simple_mtx_lock(&dev->vsc_mutex);
   /* the streams, then the size of each */
   if (!dev->vsc_bo && !dev->vsc_failed &&
       dr_bo_create(dev, DR_A3XX_VSC_PIPES * DR_A3XX_VSC_PIPE_SIZE + 4096,
                    "vsc", &dev->vsc_bo) != VK_SUCCESS) {
      dev->vsc_bo = NULL;
      dev->vsc_failed = true;
   }
   bo = dev->vsc_bo;
   simple_mtx_unlock(&dev->vsc_mutex);

   return bo;
}

/* Whether the tiles are binned: they are to begin at 0,0 for it, as Gallium */
static bool
dr_a3xx_use_binning(struct dr_cmd_buffer *cmd, const struct dr_a3xx_tiles *t,
                    struct dr_a3xx_vsc *v)
{
   if (!cmd->rp_binning || t->x || t->y || t->nx * t->ny <= 2)
      return false;

   v->tpx = v->tpy = 1;
   while (DIV_ROUND_UP(t->ny, v->tpy) > DR_A3XX_VSC_PIPES)
      v->tpy += 2;
   while (DIV_ROUND_UP(t->ny, v->tpy) * DIV_ROUND_UP(t->nx, v->tpx) >
          DR_A3XX_VSC_PIPES)
      v->tpx++;

   return v->tpx * v->tpy <= 32 && v->tpx <= 15 && v->tpy <= 15 &&
          dr_a3xx_vsc_bo(cmd->cs.dev);
}

static void
dr_a3xx_binning_pass(struct dr_cmd_buffer *cmd, const struct dr_render_state *r,
                     const struct dr_a3xx_tiles *t, const struct dr_a3xx_vsc *v)
{
   const uint32_t iova = cmd->cs.dev->vsc_bo->iova;
   struct dr_cs *cs = &cmd->cs;

   dr_cs_reg0(cs, REG_A3XX_VSC_SIZE_ADDRESS,
              iova + DR_A3XX_VSC_PIPES * DR_A3XX_VSC_PIPE_SIZE);
   for (uint32_t i = 0; i < DR_A3XX_VSC_PIPES; i++) {
      const uint32_t px = DIV_ROUND_UP(t->nx, v->tpx);
      const uint32_t x = (i % px) * v->tpx, y = (i / px) * v->tpy;

      dr_cs_pkt0(cs, REG_A3XX_VSC_PIPE(i), 3);
      dr_cs_emit(cs, y >= t->ny ? 0 :
                 A3XX_VSC_PIPE_CONFIG_X(x) | A3XX_VSC_PIPE_CONFIG_Y(y) |
                 A3XX_VSC_PIPE_CONFIG_W(MIN2(v->tpx, t->nx - x)) |
                 A3XX_VSC_PIPE_CONFIG_H(MIN2(v->tpy, t->ny - y)));
      dr_cs_emit(cs, iova + i * DR_A3XX_VSC_PIPE_SIZE);
      dr_cs_emit(cs, DR_A3XX_VSC_PIPE_SIZE - 32);
   }

   dr_cs_reg0(cs, REG_A3XX_VSC_BIN_CONTROL,
              A3XX_VSC_BIN_CONTROL_BINNING_ENABLE);
   dr_a3xx_emit_modes(cs, RB_TILING_PASS, 1);
   dr_cs_reg0(cs, REG_A3XX_RB_RENDER_CONTROL,
              A3XX_RB_RENDER_CONTROL_DISABLE_COLOR_PIPE |
              A3XX_RB_RENDER_CONTROL_BIN_WIDTH(r->gmem.bin_w));
   dr_cs_reg0(cs, REG_A3XX_RB_MSAA_CONTROL,
              A3XX_RB_MSAA_CONTROL_DISABLE |
              A3XX_RB_MSAA_CONTROL_SAMPLES(MSAA_ONE) |
              A3XX_RB_MSAA_CONTROL_SAMPLE_MASK(0xffff));
   dr_cs_reg0(cs, REG_A3XX_RB_DEPTH_CONTROL, 0);
   dr_cs_reg0(cs, REG_A3XX_RB_STENCIL_CONTROL, 0);
   dr_cs_reg0(cs, REG_A3XX_RB_WINDOW_OFFSET, 0);
   dr_cs_reg0(cs, REG_A3XX_RB_LRZ_VSC_CONTROL,
              A3XX_RB_LRZ_VSC_CONTROL_BINNING_ENABLE);
   dr_cs_pkt0(cs, REG_A3XX_GRAS_SC_SCREEN_SCISSOR_TL, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, A3XX_GRAS_SC_SCREEN_SCISSOR_BR_X(t->x2 - 1) |
                  A3XX_GRAS_SC_SCREEN_SCISSOR_BR_Y(t->y2 - 1));
   for (uint32_t i = 0; i < DR_A3XX_MAX_RTS; i++)
      dr_cs_reg0(cs, REG_A3XX_RB_MRT_CONTROL(i), 0);
   dr_cs_reg0(cs, REG_A3XX_PC_VSTREAM_CONTROL,
              A3XX_PC_VSTREAM_CONTROL_SIZE(1) | A3XX_PC_VSTREAM_CONTROL_N(0));

   dr_a3xx_call_ibs(cs, &cmd->bin_ibs);

   dr_a3xx_wfi(cs);
   dr_cs_reg0(cs, REG_A3XX_VSC_BIN_CONTROL, 0);
   dr_cs_reg0(cs, REG_A3XX_RB_LRZ_VSC_CONTROL, 0);
   dr_a3xx_emit_modes(cs, RB_RENDERING_PASS, r->color_count);
   dr_cs_pkt3(cs, CP_EVENT_WRITE, 1);
   dr_cs_emit(cs, CACHE_FLUSH);
   dr_a3xx_wfi(cs);
   /* the CP reads the sizes ahead otherwise, as Gallium */
   dr_cs_pkt3(cs, CP_NOP, 4);
   for (uint32_t i = 0; i < 4; i++)
      dr_cs_emit(cs, 0);
   dr_a3xx_wfi(cs);
}

/* The stream that the draws in the tile read */
static void
dr_a3xx_emit_tile_stream(struct dr_cmd_buffer *cmd,
                         const struct dr_a3xx_tiles *t,
                         const struct dr_a3xx_vsc *v, uint32_t tx, uint32_t ty)
{
   const uint32_t iova = cmd->cs.dev->vsc_bo->iova;
   const uint32_t px = tx / v->tpx, py = ty / v->tpy;
   const uint32_t pipe = py * DIV_ROUND_UP(t->nx, v->tpx) + px;
   const uint32_t w = MIN2(v->tpx, t->nx - px * v->tpx);
   const uint32_t h = MIN2(v->tpy, t->ny - py * v->tpy);
   struct dr_cs *cs = &cmd->cs;

   dr_cs_pkt3(cs, CP_EVENT_WRITE, 1);
   dr_cs_emit(cs, HLSQ_FLUSH);
   dr_a3xx_wfi(cs);
   dr_cs_reg0(cs, REG_A3XX_PC_VSTREAM_CONTROL,
              A3XX_PC_VSTREAM_CONTROL_SIZE(w * h) |
              A3XX_PC_VSTREAM_CONTROL_N((ty % v->tpy) * w + tx % v->tpx));
   dr_cs_pkt3(cs, CP_SET_BIN_DATA, 2);
   dr_cs_emit(cs, iova + pipe * DR_A3XX_VSC_PIPE_SIZE);
   dr_cs_emit(cs, iova + DR_A3XX_VSC_PIPES * DR_A3XX_VSC_PIPE_SIZE + pipe * 4);
}

/* The render pass recorded apart, in memory or in GMEM */
void
dr_a3xx_render_end(struct dr_cmd_buffer *cmd)
{
   struct dr_a3xx_tiles t;

   if (!cmd->rp_recording)
      return;

   struct dr_a3xx_vsc vsc;
   const bool fits = dr_a3xx_layout_tiles(cmd, &t);
   const bool binning = fits && dr_a3xx_use_binning(cmd, &t, &vsc);
   if (!fits ||
       !dr_a3xx_use_gmem(&cmd->state.render,
                         binning || t.nx * t.ny <= 2)) {
      dr_a3xx_render_sysmem(cmd);
      return;
   }

   /* what the render pass was, while the state is that of the others */
   const struct dr_render_state r = cmd->state.render;
   const uint32_t control = A3XX_RB_RENDER_CONTROL_ENABLE_GMEM |
                            A3XX_RB_RENDER_CONTROL_BIN_WIDTH(r.gmem.bin_w);
   struct util_dynarray loads = { 0 }, stores = { 0 };
   struct dr_meta_save save;

   dr_a3xx_end_binning(cmd);
   if (binning) {
      util_dynarray_foreach(&cmd->rp_draws, uint32_t *, dw)
         **dw |= USE_VISIBILITY << 9;
   }

   dr_cs_ib_end(&cmd->cs);
   dr_a3xx_patch_rp(cmd, control);

   dr_meta_begin(cmd, &save);
   cmd->state.render.area = (VkRect2D) { { 0, 0 }, { t.x2, t.y2 } };
   dr_cs_ib_begin(&cmd->cs, &loads);
   dr_a3xx_record_loads(cmd, &r);
   dr_cs_ib_end(&cmd->cs);
   dr_a3xx_patch_rp(cmd, control);

   dr_cs_ib_begin(&cmd->cs, &stores);
   dr_a3xx_record_stores(cmd, &r);
   dr_cs_ib_end(&cmd->cs);
   dr_a3xx_patch_rp(cmd, control | A3XX_RB_RENDER_CONTROL_DISABLE_COLOR_PIPE);
   cmd->state.render = r;
   dr_meta_end(cmd, &save);

   dr_a3xx_rp_swap(cmd);
   cmd->rp_recording = false;

   struct dr_cs *cs = &cmd->cs;
   dr_a3xx_wfi(cs);
   dr_cs_reg0(cs, REG_A3XX_RB_FRAME_BUFFER_DIMENSION,
              A3XX_RB_FRAME_BUFFER_DIMENSION_WIDTH(t.x2) |
              A3XX_RB_FRAME_BUFFER_DIMENSION_HEIGHT(t.y2));
   dr_cs_reg0(cs, REG_A3XX_VSC_BIN_SIZE,
              A3XX_VSC_BIN_SIZE_WIDTH(r.gmem.bin_w) |
              A3XX_VSC_BIN_SIZE_HEIGHT(r.gmem.bin_h));
   dr_cs_pkt0(cs, REG_A3XX_RB_STENCIL_INFO, 2);
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   if (binning)
      dr_a3xx_binning_pass(cmd, &r, &t, &vsc);

   for (uint32_t ty = 0; ty < t.ny; ty++) {
      for (uint32_t tx = 0; tx < t.nx; tx++) {
         const uint32_t x1 = t.x + tx * r.gmem.bin_w;
         const uint32_t y1 = t.y + ty * r.gmem.bin_h;
         const uint32_t x2 = MIN2(x1 + r.gmem.bin_w, t.x2) - 1;
         const uint32_t y2 = MIN2(y1 + r.gmem.bin_h, t.y2) - 1;

         dr_a3xx_wfi(cs);
         dr_cs_reg0(cs, REG_A3XX_RB_WINDOW_OFFSET,
                    A3XX_RB_WINDOW_OFFSET_X(x1) | A3XX_RB_WINDOW_OFFSET_Y(y1));
         dr_cs_pkt0(cs, REG_A3XX_GRAS_SC_SCREEN_SCISSOR_TL, 2);
         dr_cs_emit(cs, A3XX_GRAS_SC_SCREEN_SCISSOR_TL_X(x1) |
                        A3XX_GRAS_SC_SCREEN_SCISSOR_TL_Y(y1));
         dr_cs_emit(cs, A3XX_GRAS_SC_SCREEN_SCISSOR_BR_X(x2) |
                        A3XX_GRAS_SC_SCREEN_SCISSOR_BR_Y(y2));

         dr_a3xx_call_ibs(cs, &loads);
         if (binning) {
            dr_a3xx_emit_tile_stream(cmd, &t, &vsc, tx, ty);
            dr_cs_pkt3(cs, CP_SET_BIN, 3);
            dr_cs_emit(cs, 0);
            dr_cs_emit(cs, CP_SET_BIN_1_X1(x1) | CP_SET_BIN_1_Y1(y1));
            dr_cs_emit(cs, CP_SET_BIN_2_X2(x2) | CP_SET_BIN_2_Y2(y2));
         }
         dr_a3xx_call_ibs(cs, &cmd->rp_ibs);
         dr_a3xx_call_ibs(cs, &stores);
      }
   }

   if (binning) {
      dr_a3xx_wfi(cs);
      dr_cs_reg0(cs, REG_A3XX_PC_VSTREAM_CONTROL, 0);
   }

   util_dynarray_fini(&loads);
   util_dynarray_fini(&stores);
   cmd->state.dirty = DR_DIRTY_ALL;
}
