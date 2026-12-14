/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What is drawn for the commands with no hardware of their own (the clears
 * for now): by the draws of vk_meta, around which the state of the command
 * buffer is kept.
 */

#include "vk_meta.h"

#include "dr_buffer.h"
#include "dr_cmd_buffer.h"
#include "dr_device.h"
#include "dr_image.h"

/* The vertices of the rectangles, in the memory of the command buffer */
static VkResult
dr_cmd_bind_map_buffer(struct vk_command_buffer *vk_cmd,
                       struct vk_meta_device *meta, VkBuffer _buffer,
                       void **map_out)
{
   struct dr_cmd_buffer *cmd = container_of(vk_cmd, struct dr_cmd_buffer, vk);
   VK_FROM_HANDLE(dr_buffer, buffer, _buffer);

   assert(buffer->vk.size <= meta->max_bind_map_buffer_size_B);
   void *map = dr_cmd_alloc(cmd, buffer->vk.size, 16, &buffer->iova);
   if (!map)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   *map_out = map;
   return VK_SUCCESS;
}

/* A rendering of layers, whose draws of vk_meta go layer by layer: the
 * layer the VS writes reaches the FS (the shaders of the resolves read
 * theirs from it) but not where it draws, the targets moved to it instead
 */
static bool
dr_meta_layered(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;
   /* of a secondary, which knows not how many layers there are */
   return r->active && !r->view_mask &&
          (r->layer_count > 1 || r->inherited);
}

static void
dr_meta_draw_rects(struct vk_command_buffer *vk_cmd,
                   struct vk_meta_device *meta, uint32_t rect_count,
                   const struct vk_meta_rect *rects)
{
   struct dr_cmd_buffer *cmd = container_of(vk_cmd, struct dr_cmd_buffer, vk);

   if (!dr_meta_layered(cmd)) {
      vk_meta_draw_rects(vk_cmd, meta, rect_count, rects);
      return;
   }

   struct vk_meta_rect *layer_rects =
      malloc(rect_count * sizeof(*layer_rects));
   if (!layer_rects) {
      vk_command_buffer_set_error(vk_cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   /* a draw for each layer, of its rectangles, to the layer */
   uint64_t done[4] = { 0 };
   for (uint32_t i = 0; i < rect_count; i++) {
      const uint32_t layer = rects[i].layer;
      if (layer < 256 && (done[layer / 64] & BITFIELD64_BIT(layer % 64)))
         continue;
      uint32_t n = 0;
      for (uint32_t j = i; j < rect_count; j++) {
         if (rects[j].layer == layer) {
            layer_rects[n++] = rects[j];
         }
      }
      if (layer < 256)
         done[layer / 64] |= BITFIELD64_BIT(layer % 64);
      dr_cmd_set_layer(cmd, layer);
      vk_meta_draw_rects(vk_cmd, meta, n, layer_rects);
   }
   dr_cmd_set_layer(cmd, 0);
   free(layer_rects);
}

static void
dr_meta_draw_volume(struct vk_command_buffer *vk_cmd,
                    struct vk_meta_device *meta,
                    const struct vk_meta_rect *rect, uint32_t layer_count)
{
   struct dr_cmd_buffer *cmd = container_of(vk_cmd, struct dr_cmd_buffer, vk);

   if (!dr_meta_layered(cmd)) {
      vk_meta_draw_volume(vk_cmd, meta, rect, layer_count);
      return;
   }

   struct vk_meta_rect one = *rect;
   for (uint32_t l = 0; l < layer_count; l++) {
      one.layer = rect->layer + l;
      dr_cmd_set_layer(cmd, one.layer);
      vk_meta_draw_volume(vk_cmd, meta, &one, 1);
   }
   dr_cmd_set_layer(cmd, 0);
}

VkResult
dr_device_init_meta(struct dr_device *dev)
{
   VkResult result = vk_meta_device_init(&dev->vk, &dev->meta);
   if (result != VK_SUCCESS)
      return result;

   dev->meta.use_rect_list_pipeline = true;
   dev->meta.cmd_bind_map_buffer = dr_cmd_bind_map_buffer;
   dev->meta.cmd_draw_rects = dr_meta_draw_rects;
   dev->meta.cmd_draw_volume = dr_meta_draw_volume;
   /* within an upload buffer of the command buffer */
   dev->meta.max_bind_map_buffer_size_B = 32 * 1024;

   for (uint32_t i = 0; i < VK_META_BUFFER_CHUNK_SIZE_COUNT; i++)
      dev->meta.buffer_access.optimal_wg_size[i] = 64;

   return VK_SUCCESS;
}

void
dr_device_finish_meta(struct dr_device *dev)
{
   vk_meta_device_finish(&dev->vk, &dev->meta);
}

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

static void
dr_meta_begin(struct dr_cmd_buffer *cmd, struct dr_meta_save *save)
{
   save->dynamic = cmd->vk.dynamic_graphics_state;
   save->vi = cmd->state.vi;
   save->sl = cmd->state.sl;
   memcpy(save->shaders, cmd->state.shaders, sizeof(save->shaders));
   save->vb0 = cmd->state.vb[0];
   save->set0 = cmd->state.descriptors[0].sets[0];
   memcpy(save->push_constants, cmd->state.push_constants,
          sizeof(save->push_constants));
   save->query_scratch = dr_query_pause(cmd);
}

static void
dr_meta_end(struct dr_cmd_buffer *cmd, const struct dr_meta_save *save)
{
   cmd->vk.dynamic_graphics_state = save->dynamic;
   cmd->state.vi = save->vi;
   cmd->state.sl = save->sl;
   /* all of it written out again */
   memcpy(cmd->vk.dynamic_graphics_state.dirty,
          cmd->vk.dynamic_graphics_state.set,
          sizeof(cmd->vk.dynamic_graphics_state.set));

   memcpy(cmd->state.shaders, save->shaders, sizeof(save->shaders));
   cmd->state.vb[0] = save->vb0;
   cmd->state.descriptors[0].sets[0] = save->set0;
   memcpy(cmd->state.push_constants, save->push_constants,
          sizeof(save->push_constants));

   cmd->state.dirty = DR_DIRTY_ALL;
   dr_query_resume(cmd, save->query_scratch);
}

/* What the render pass draws to, for the pipelines of vk_meta */
static void
dr_meta_rendering_info(const struct dr_cmd_buffer *cmd,
                       struct vk_meta_rendering_info *info)
{
   const struct dr_render_state *r = &cmd->state.render;

   *info = (struct vk_meta_rendering_info) {
      .samples = r->samples,
      .color_attachment_count = r->color_count,
      .depth_attachment_format = r->depth_format,
      .stencil_attachment_format = r->stencil_format,
   };
   for (uint32_t i = 0; i < r->color_count; i++) {
      if (r->color_format[i] == VK_FORMAT_UNDEFINED)
         continue;
      info->color_attachment_formats[i] = r->color_format[i];
      info->color_attachment_write_masks[i] =
         VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
   }
}

/* The clears of the load ops of vkCmdBeginRendering() */
void
dr_meta_clear_rendering(struct dr_cmd_buffer *cmd,
                        const VkRenderingInfo *info)
{
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   dr_meta_begin(cmd, &save);
   vk_meta_clear_rendering(&dev->meta, &cmd->vk, info);
   dr_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_device *dev = cmd->cs.dev;
   struct vk_meta_rendering_info render;
   struct dr_meta_save save;

   dr_meta_rendering_info(cmd, &render);

   dr_meta_begin(cmd, &save);
   vk_meta_clear_attachments(&cmd->vk, &dev->meta, &render, attachmentCount,
                             pAttachments, rectCount, pRects);
   dr_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                      VkImageLayout imageLayout,
                      const VkClearColorValue *pColor, uint32_t rangeCount,
                      const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, image, _image);
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   if (dr_clear_color_fill(cmd, image, image->vk.format, pColor, rangeCount,
                           pRanges))
      return;

   dr_meta_begin(cmd, &save);
   vk_meta_clear_color_image(&cmd->vk, &dev->meta, &image->vk, imageLayout,
                             image->vk.format, pColor, rangeCount, pRanges);
   dr_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage _image,
                             VkImageLayout imageLayout,
                             const VkClearDepthStencilValue *pDepthStencil,
                             uint32_t rangeCount,
                             const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, image, _image);
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   if (dr_clear_depth_stencil_fill(cmd, image, pDepthStencil, rangeCount,
                                   pRanges))
      return;

   dr_meta_begin(cmd, &save);
   vk_meta_clear_depth_stencil_image(&cmd->vk, &dev->meta, &image->vk,
                                     imageLayout, pDepthStencil, rangeCount,
                                     pRanges);
   dr_meta_end(cmd, &save);
}

/* The resolves of vkCmdEndRendering(), after the render pass */
void
dr_meta_resolve_rendering(struct dr_cmd_buffer *cmd,
                          const VkRenderingInfo *info)
{
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   dr_meta_begin(cmd, &save);
   vk_meta_resolve_rendering(&cmd->vk, &dev->meta, info);
   dr_meta_end(cmd, &save);
}

/* The blits the 2D engine does not do: scaled, mirrored or converted */
void
dr_meta_blit_image(struct dr_cmd_buffer *cmd, const VkBlitImageInfo2 *info)
{
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   dr_meta_begin(cmd, &save);
   vk_meta_blit_image2(&cmd->vk, &dev->meta, info);
   dr_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a5xx_CmdResolveImage2(VkCommandBuffer commandBuffer,
                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   dr_meta_begin(cmd, &save);
   vk_meta_resolve_image2(&cmd->vk, &dev->meta, pResolveImageInfo);
   dr_meta_end(cmd, &save);
}

/* What of a Z24S8 image the 2D engine does not copy, which writes the whole
 * of each texel: one of its aspects, drawn to it as RGBA8 with the bytes of
 * the other masked off
 */
static const struct vk_meta_copy_image_properties dr_z24s8_copy_props = {
   .depth = {
      .view_format = VK_FORMAT_R8G8B8A8_UINT,
      .component_mask = BITFIELD_MASK(3),
   },
   .stencil = {
      .view_format = VK_FORMAT_R8G8B8A8_UINT,
      .component_mask = BITFIELD_BIT(3),
   },
   .tile_size = { 32, 32, 1 },
};

void
dr_meta_copy_buffer_to_image(struct dr_cmd_buffer *cmd,
                             const VkCopyBufferToImageInfo2 *info)
{
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   dr_meta_begin(cmd, &save);
   vk_meta_copy_buffer_to_image(&cmd->vk, &dev->meta, info,
                                &dr_z24s8_copy_props,
                                VK_PIPELINE_BIND_POINT_GRAPHICS);
   dr_meta_end(cmd, &save);
}

void
dr_meta_copy_image(struct dr_cmd_buffer *cmd, const VkCopyImageInfo2 *info)
{
   struct dr_device *dev = cmd->cs.dev;
   struct dr_meta_save save;

   dr_meta_begin(cmd, &save);
   vk_meta_copy_image(&cmd->vk, &dev->meta, info, &dr_z24s8_copy_props,
                      &dr_z24s8_copy_props, VK_PIPELINE_BIND_POINT_GRAPHICS);
   dr_meta_end(cmd, &save);
}
