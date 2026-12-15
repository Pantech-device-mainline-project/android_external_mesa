/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* What a3xx has no packets for, done by dispatches of the driver: the copies
 * of buffers and images, the large fills, and the commands that take their parameters
 * from a buffer, which are written to the command stream ahead of the CP
 */

#include "dr_a3xx.h"

#include "nir.h"
#include "nir_builder.h"

#include "util/format/u_format.h"
#include "vk_format.h"
#include "vk_meta.h"

#include "dr_buffer.h"
#include "dr_device.h"
#include "dr_image.h"

/* The fills the CP writes itself */
#define DR_A3XX_CP_FILL_MAX 1024

enum dr_a3xx_meta_key {
   DR_A3XX_META_PATCH_DISPATCH = VK_META_OBJECT_KEY_DRIVER_OFFSET,
   /* of units of 1 << n bytes, n up to 4 */
   DR_A3XX_META_COPY_RECT,
   DR_A3XX_META_FILL_RECT = DR_A3XX_META_COPY_RECT + 5,
};

/* Rows of bytes in memory, as all the images are, of slices */
struct dr_a3xx_rect {
   uint32_t iova;
   uint32_t pitch;
   uint32_t slice;
};

struct dr_a3xx_copy_rect {
   struct dr_a3xx_rect dst;
   struct dr_a3xx_rect src;
   /* in units */
   uint32_t width;
   uint32_t height;
};

struct dr_a3xx_fill_rect {
   struct dr_a3xx_rect dst;
   uint32_t width;
   uint32_t height;
   uint32_t value[4];
};

/* the workgroups of the copies and of the fills */
#define DR_A3XX_RECT_WG_WIDTH  16
#define DR_A3XX_RECT_WG_HEIGHT 4

struct dr_a3xx_patch_dispatch {
   uint32_t src;
   uint32_t ib;
   uint32_t local[3];
};

/* What the dispatches of the driver write over */
struct dr_a3xx_meta_save {
   struct dr_shader *shader;
   uint32_t push_constants[DR_MAX_PUSH_CONSTANTS_SIZE / 4];
};

static void
dr_a3xx_meta_begin(struct dr_cmd_buffer *cmd, struct dr_a3xx_meta_save *save)
{
   save->shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   memcpy(save->push_constants, cmd->state.push_constants,
          sizeof(save->push_constants));
}

static void
dr_a3xx_meta_end(struct dr_cmd_buffer *cmd,
                 const struct dr_a3xx_meta_save *save)
{
   cmd->state.shaders[MESA_SHADER_COMPUTE] = save->shader;
   memcpy(cmd->state.push_constants, save->push_constants,
          sizeof(save->push_constants));
   cmd->state.dirty = DR_DIRTY_ALL;
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                       const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   vk_meta_copy_buffer(&cmd->vk, &cmd->cs.dev->meta, pCopyBufferInfo);
   dr_a3xx_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                      VkDeviceSize dstOffset, VkDeviceSize fillSize,
                      uint32_t data)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, dst, dstBuffer);
   const VkDeviceAddressRangeKHR range = {
      .address = dst->iova + dstOffset,
      .size = vk_buffer_range(&dst->vk, dstOffset, fillSize) & ~3ull,
   };

   if (range.size <= DR_A3XX_CP_FILL_MAX) {
      dr_a3xx_mem_write(&cmd->cs, range.address, &data, range.size / 4, true);
      return;
   }

   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   vk_meta_fill_memory(&cmd->vk, &cmd->cs.dev->meta, &range, 0, data);
   dr_a3xx_meta_end(cmd, &save);
}

/* An invocation that reads the groups of a VkDispatchIndirectCommand and
 * writes them to the packets of dr_a3xx_dispatch_ib
 */
static nir_shader *
build_patch_dispatch(void)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dr-a3xx-patch-dispatch");
   nir_builder *b = &builder;

   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *push[5];
   for (uint32_t i = 0; i < ARRAY_SIZE(push); i++)
      push[i] = nir_load_push_constant(b, 1, 32, nir_imm_int(b, i * 4),
                                       .range = sizeof(uint32_t) * 5);

   nir_def *groups =
      nir_load_global(b, 3, 32, push[0], .align_mul = 4);
   nir_def *none = nir_imm_false(b);

   for (uint32_t i = 0; i < 3; i++) {
      nir_def *n = nir_channel(b, groups, i);

      none = nir_ior(b, none, nir_ieq_imm(b, n, 0));
      nir_store_global(
         b, nir_imul(b, n, push[2 + i]),
         nir_iadd_imm(b, push[1],
                      offsetof(struct dr_a3xx_dispatch_ib, size[i].global)),
         .align_mul = 4);
   }
   nir_store_global(
      b, groups,
      nir_iadd_imm(b, push[1], offsetof(struct dr_a3xx_dispatch_ib, groups)),
      .align_mul = 4);
   nir_store_global(
      b,
      nir_bcsel(b, none, nir_imm_int(b, pm4_pkt3_hdr(CP_NOP, 1)),
                nir_imm_int(b, pm4_pkt3_hdr(CP_RUN_OPENCL, 1))),
      nir_iadd_imm(b, push[1], offsetof(struct dr_a3xx_dispatch_ib, run_hdr)),
      .align_mul = 4);

   return b->shader;
}

#define rect_push(b, type, field)                                              \
   nir_load_push_constant(b, 1, 32, nir_imm_int(b, offsetof(type, field)),    \
                          .range = sizeof(type))

/* Where the unit of the invocation is, of a rectangle of push constants */
#define rect_addr(b, type, rect, id, unit_shift)                              \
   nir_iadd(b, nir_iadd(b, rect_push(b, type, rect.iova),                     \
                        nir_ishl_imm(b, nir_channel(b, id, 0), unit_shift)),  \
            nir_iadd(b, nir_imul(b, nir_channel(b, id, 1),                    \
                                 rect_push(b, type, rect.pitch)),             \
                     nir_imul(b, nir_channel(b, id, 2),                       \
                              rect_push(b, type, rect.slice))))

static nir_shader *
build_rect(const char *name, bool copy, uint32_t unit_shift)
{
   nir_builder builder =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "%s", name);
   nir_builder *b = &builder;
   const uint32_t unit = 1u << unit_shift;
   const uint32_t bits = MIN2(unit, 4) * 8;
   const uint32_t comps = unit / (bits / 8);

   b->shader->info.workgroup_size[0] = DR_A3XX_RECT_WG_WIDTH;
   b->shader->info.workgroup_size[1] = DR_A3XX_RECT_WG_HEIGHT;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *id = nir_load_global_invocation_id(b, 32);
   nir_def *width = copy ? rect_push(b, struct dr_a3xx_copy_rect, width)
                         : rect_push(b, struct dr_a3xx_fill_rect, width);
   nir_def *height = copy ? rect_push(b, struct dr_a3xx_copy_rect, height)
                          : rect_push(b, struct dr_a3xx_fill_rect, height);

   nir_push_if(b, nir_iand(b, nir_ult(b, nir_channel(b, id, 0), width),
                           nir_ult(b, nir_channel(b, id, 1), height)));
   if (copy) {
      nir_def *texel = nir_load_global(
         b, comps, bits,
         rect_addr(b, struct dr_a3xx_copy_rect, src, id, unit_shift),
         .align_mul = unit);
      nir_store_global(
         b, texel, rect_addr(b, struct dr_a3xx_copy_rect, dst, id, unit_shift),
         .align_mul = unit);
   } else {
      nir_def *value = nir_load_push_constant(
         b, 4, 32,
         nir_imm_int(b, offsetof(struct dr_a3xx_fill_rect, value)),
         .range = sizeof(struct dr_a3xx_fill_rect));
      nir_store_global(
         b, value, rect_addr(b, struct dr_a3xx_fill_rect, dst, id, unit_shift),
         .align_mul = unit);
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

static nir_shader *
build_meta(enum dr_a3xx_meta_key key)
{
   switch (key) {
   case DR_A3XX_META_PATCH_DISPATCH:
      return build_patch_dispatch();
   case DR_A3XX_META_FILL_RECT:
      return build_rect("dr-a3xx-fill-rect", false, 4);
   default:
      return build_rect("dr-a3xx-copy-rect", true,
                        key - DR_A3XX_META_COPY_RECT);
   }
}

/* The pipeline of a key, with push constants alone */
static VkResult
dr_a3xx_get_meta(struct dr_device *dev, enum dr_a3xx_meta_key key,
                 uint32_t push_size, VkPipelineLayout *layout,
                 VkPipeline *pipeline)
{
   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = push_size,
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &range, &key, sizeof(key), layout);
   if (result != VK_SUCCESS)
      return result;

   *pipeline = vk_meta_lookup_pipeline(&dev->meta, &key, sizeof(key));
   if (*pipeline != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_meta(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout,
   };

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, &key,
                                            sizeof(key), pipeline);
   ralloc_free(nir_info.nir);

   return result;
}

static void
dr_a3xx_meta_dispatch(struct dr_cmd_buffer *cmd, enum dr_a3xx_meta_key key,
                      const void *push, uint32_t push_size, uint32_t x,
                      uint32_t y, uint32_t z)
{
   struct dr_device *dev = cmd->cs.dev;
   const VkCommandBuffer handle = dr_cmd_buffer_to_handle(cmd);
   VkPipelineLayout layout;
   VkPipeline pipeline;

   VkResult result = dr_a3xx_get_meta(dev, key, push_size, &layout, &pipeline);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   dev->vk.dispatch_table.CmdBindPipeline(
      handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   dev->vk.dispatch_table.CmdPushConstants(
      handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
   dev->vk.dispatch_table.CmdDispatch(handle, x, y, z);
}

/* The groups at src to the packets at ib, which the CP is to call after */
void
dr_a3xx_meta_patch_dispatch(struct dr_cmd_buffer *cmd, uint32_t src,
                            uint32_t ib, const uint16_t local[3])
{
   const struct dr_a3xx_patch_dispatch args = {
      .src = src,
      .ib = ib,
      .local = { local[0], local[1], local[2] },
   };
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   dr_a3xx_meta_dispatch(cmd, DR_A3XX_META_PATCH_DISPATCH, &args, sizeof(args),
                         1, 1, 1);
   dr_a3xx_meta_end(cmd, &save);

   /* out of UCHE before the CP reads it */
   dr_a3xx_emit_flush_all(&cmd->cs);
}

/* bytes of each of the rows of each of the slices */
static void
dr_a3xx_copy_rect(struct dr_cmd_buffer *cmd, const struct dr_a3xx_rect *dst,
                  const struct dr_a3xx_rect *src, uint32_t bytes,
                  uint32_t rows, uint32_t slices)
{
   if (!bytes || !rows || !slices)
      return;

   /* the largest units all of it is aligned to */
   uint32_t all = bytes | dst->iova | src->iova | 16;
   if (rows > 1)
      all |= dst->pitch | src->pitch;
   if (slices > 1)
      all |= dst->slice | src->slice;
   const uint32_t unit_shift = ffs(all) - 1;

   const struct dr_a3xx_copy_rect args = {
      .dst = *dst,
      .src = *src,
      .width = bytes >> unit_shift,
      .height = rows,
   };
   dr_a3xx_meta_dispatch(cmd, DR_A3XX_META_COPY_RECT + unit_shift, &args,
                         sizeof(args),
                         DIV_ROUND_UP(args.width, DR_A3XX_RECT_WG_WIDTH),
                         DIV_ROUND_UP(rows, DR_A3XX_RECT_WG_HEIGHT), slices);
}

/* The rectangle of a copy of an image at an offset, and how many slices it
 * has: the layers, or the depth of 3D
 */
static struct dr_a3xx_rect
dr_a3xx_image_rect(const struct dr_image *image,
                   const VkImageSubresourceLayers *sub, VkOffset3D offset)
{
   const uint32_t plane = dr_image_aspect_plane(image, sub->aspectMask);
   const struct fdl_layout *layout = &image->layout[plane];
   const uint32_t pitch = fdl_pitch(layout, sub->mipLevel);

   return (struct dr_a3xx_rect) {
      .iova = dr_image_plane_iova(image, plane, sub->mipLevel,
                                  sub->baseArrayLayer + offset.z) +
              util_format_get_nblocksy(layout->format, offset.y) * pitch +
              util_format_get_nblocksx(layout->format, offset.x) * layout->cpp,
      .pitch = pitch,
      .slice = fdl_layer_stride(layout, sub->mipLevel),
   };
}

static uint32_t
dr_a3xx_copy_slices(const struct dr_image *image,
                    const VkImageSubresourceLayers *sub, VkExtent3D extent)
{
   return image->vk.image_type == VK_IMAGE_TYPE_3D
             ? extent.depth
             : vk_image_subresource_layer_count(&image->vk, sub);
}

static void
dr_a3xx_copy_buffer_image(struct dr_cmd_buffer *cmd,
                          const struct dr_buffer *buffer,
                          const struct dr_image *image,
                          const VkBufferImageCopy2 *region, bool to_image)
{
   const VkImageSubresourceLayers *sub = &region->imageSubresource;
   const struct fdl_layout *layout =
      &image->layout[dr_image_aspect_plane(image, sub->aspectMask)];
   const struct vk_image_buffer_layout mem =
      vk_image_buffer_copy_layout(&image->vk, region);
   const struct dr_a3xx_rect buf = {
      .iova = buffer->iova + region->bufferOffset,
      .pitch = mem.row_stride_B,
      .slice = mem.image_stride_B,
   };
   const struct dr_a3xx_rect img =
      dr_a3xx_image_rect(image, sub, region->imageOffset);

   dr_a3xx_copy_rect(
      cmd, to_image ? &img : &buf, to_image ? &buf : &img,
      util_format_get_nblocksx(layout->format, region->imageExtent.width) *
         layout->cpp,
      util_format_get_nblocksy(layout->format, region->imageExtent.height),
      dr_a3xx_copy_slices(image, sub, region->imageExtent));
}

/* TODO: an aspect of Z24S8 */
VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                              const VkCopyBufferToImageInfo2 *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_buffer, buffer, info->srcBuffer);
   VK_FROM_HANDLE(dr_image, image, info->dstImage);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < info->regionCount; i++)
      dr_a3xx_copy_buffer_image(cmd, buffer, image, &info->pRegions[i], true);
   dr_a3xx_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                              const VkCopyImageToBufferInfo2 *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, image, info->srcImage);
   VK_FROM_HANDLE(dr_buffer, buffer, info->dstBuffer);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < info->regionCount; i++)
      dr_a3xx_copy_buffer_image(cmd, buffer, image, &info->pRegions[i], false);
   dr_a3xx_meta_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdCopyImage2(VkCommandBuffer commandBuffer,
                      const VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, src, info->srcImage);
   VK_FROM_HANDLE(dr_image, dst, info->dstImage);
   struct dr_a3xx_meta_save save;

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *region = &info->pRegions[i];
      const struct fdl_layout *layout = &src->layout[dr_image_aspect_plane(
         src, region->srcSubresource.aspectMask)];
      const struct dr_a3xx_rect from =
         dr_a3xx_image_rect(src, &region->srcSubresource, region->srcOffset);
      const struct dr_a3xx_rect to =
         dr_a3xx_image_rect(dst, &region->dstSubresource, region->dstOffset);

      /* the extent is in the texels of the source, the slices of 3D may be
       * the layers of the other
       */
      dr_a3xx_copy_rect(
         cmd, &to, &from,
         util_format_get_nblocksx(layout->format, region->extent.width) *
            layout->cpp,
         util_format_get_nblocksy(layout->format, region->extent.height),
         MAX2(dr_a3xx_copy_slices(src, &region->srcSubresource,
                                  region->extent),
              dr_a3xx_copy_slices(dst, &region->dstSubresource,
                                  region->extent)));
   }
   dr_a3xx_meta_end(cmd, &save);
}

/* Filled, whatever the format: the rows are of a multiple of 32 bytes */
VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                           VkImageLayout imageLayout,
                           const VkClearColorValue *pColor,
                           uint32_t rangeCount,
                           const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, image, _image);
   const struct fdl_layout *layout = &image->layout[0];
   const bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   struct dr_a3xx_fill_rect args = { 0 };
   struct dr_a3xx_meta_save save;

   util_format_pack_rgba(layout->format, args.value, pColor->uint32, 1);
   for (uint32_t i = layout->cpp; i < sizeof(args.value); i++)
      ((uint8_t *)args.value)[i] = ((uint8_t *)args.value)[i - layout->cpp];

   dr_a3xx_meta_begin(cmd, &save);
   for (uint32_t i = 0; i < rangeCount; i++) {
      const VkImageSubresourceRange *range = &pRanges[i];
      const uint32_t levels =
         vk_image_subresource_level_count(&image->vk, range);

      for (uint32_t l = 0; l < levels; l++) {
         const uint32_t level = range->baseMipLevel + l;

         args.dst = (struct dr_a3xx_rect) {
            .iova = dr_image_iova(image, level, range->baseArrayLayer),
            .pitch = fdl_pitch(layout, level),
            .slice = fdl_layer_stride(layout, level),
         };
         args.width = DIV_ROUND_UP(
            u_minify(layout->width0, level) * layout->cpp, 16);
         args.height = u_minify(layout->height0, level);
         dr_a3xx_meta_dispatch(
            cmd, DR_A3XX_META_FILL_RECT, &args, sizeof(args),
            DIV_ROUND_UP(args.width, DR_A3XX_RECT_WG_WIDTH),
            DIV_ROUND_UP(args.height, DR_A3XX_RECT_WG_HEIGHT),
            is_3d ? u_minify(layout->depth0, level)
                  : vk_image_subresource_layer_count(&image->vk, range));
      }
   }
   dr_a3xx_meta_end(cmd, &save);
}

/* The draws of vk_meta */
VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdClearAttachments(VkCommandBuffer commandBuffer,
                            uint32_t attachmentCount,
                            const VkClearAttachment *pAttachments,
                            uint32_t rectCount, const VkClearRect *pRects)
{
   dr_a5xx_CmdClearAttachments(commandBuffer, attachmentCount, pAttachments,
                               rectCount, pRects);
}

VKAPI_ATTR void VKAPI_CALL
dr_a3xx_CmdBlitImage2(VkCommandBuffer commandBuffer,
                      const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(dr_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(dr_image, src, pBlitImageInfo->srcImage);

   if (!(src->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)) {
      dr_meta_blit_image(cmd, pBlitImageInfo);
      return;
   }

   /* layer by layer: those of a cube are not read as an array, see
    * dr_a3xx_view_descriptor()
    */
   for (uint32_t i = 0; i < pBlitImageInfo->regionCount; i++) {
      VkImageBlit2 region = pBlitImageInfo->pRegions[i];
      VkBlitImageInfo2 info = *pBlitImageInfo;
      const uint32_t layers =
         vk_image_subresource_layer_count(&src->vk, &region.srcSubresource);

      info.regionCount = 1;
      info.pRegions = &region;
      region.srcSubresource.layerCount = 1;
      region.dstSubresource.layerCount = 1;
      for (uint32_t l = 0; l < layers; l++) {
         dr_meta_blit_image(cmd, &info);
         region.srcSubresource.baseArrayLayer++;
         region.dstSubresource.baseArrayLayer++;
      }
   }
}
