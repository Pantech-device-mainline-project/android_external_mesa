/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* Render feedback with UBWC.
 *
 * The colour targets that may be input attachments have UBWC too: Skia makes
 * all its render targets so, and without UBWC a blended draw costs 1.70 ns a
 * pixel instead of 0.70 on Adreno 505 (the fill is bound by the memory).
 *
 * But a render pass may read a colour attachment it draws into. The texture
 * units read an image with UBWC from its flags and its tiles in memory,
 * which the colour cache writes anew, compressed otherwise, as the draws go:
 * a read between the two writes of a block has the flags of one and the
 * texels of the other.
 *
 * So such an attachment is drawn into a copy without UBWC, from the first
 * draw that may read it on: copied there before it, and back into the image
 * at the end of the render pass, and at the barriers in it for what was
 * drawn to be read. The input attachment is the image, which nothing writes
 * meanwhile. The copies are in a scratch BO of the device: the GPU runs one
 * render pass at a time. In memory only: the passes of input attachments do
 * not run in GMEM (dr_cmd_gmem.c).
 */

#include "dr_cmd_buffer.h"

#include "dr_bo.h"
#include "dr_device.h"
#include "dr_hw.h"
#include "dr_image.h"

/* a BO of at least size bytes for the copies */
static struct dr_bo *
dr_feedback_scratch(struct dr_device *dev, uint64_t size)
{
   struct dr_bo *bo;

   simple_mtx_lock(&dev->scratch_mutex);
   if (!dev->scratch_bo || dev->scratch_bo->size < size) {
      if (dr_bo_create(dev, align64(size, 1 << 20), "scratch", &bo) ==
          VK_SUCCESS) {
         /* the command buffers recorded with it keep using it */
         if (dev->scratch_bo)
            util_dynarray_append(&dev->old_scratch_bos, dev->scratch_bo);
         dev->scratch_bo = bo;
      }
   }
   bo = dev->scratch_bo && dev->scratch_bo->size >= size ? dev->scratch_bo
                                                         : NULL;
   simple_mtx_unlock(&dev->scratch_mutex);

   return bo;
}

static bool
dr_feedback_attachment(const struct dr_cmd_buffer *cmd, uint32_t i)
{
   const struct dr_image_view *view = cmd->state.render.color[i];

   if (!view)
      return false;

   const struct dr_image *image =
      container_of(view->vk.image, struct dr_image, vk);
   return image->layout[0].ubwc &&
          (image->vk.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
}

static void
dr_feedback_copy(struct dr_cmd_buffer *cmd, uint32_t mask, bool back)
{
   const struct dr_render_state *r = &cmd->state.render;

   /* what was drawn is to be read as textures; the depth and stencil out of
    * CCU too, which binding the targets again drops
    * (dr_emit_render_targets())
    */
   dr_emit_flushes(&cmd->cs, cmd->cs.dev,
                   DR_FLUSH_CCU_COLOR | DR_FLUSH_CCU_DEPTH | DR_FLUSH_CACHE |
                      DR_WAIT_FOR_IDLE);
   u_foreach_bit (i, mask) {
      dr_blit_feedback(cmd, r->color[i], cmd->state.fb.iova[i],
                       cmd->state.fb.pitch[i], back);
   }
   /* and the copies, or the image, by what follows */
   dr_emit_flushes(&cmd->cs, cmd->cs.dev,
                   DR_FLUSH_CCU_COLOR | DR_FLUSH_CACHE | DR_WAIT_FOR_IDLE);
}

/* Before a draw that reads input attachments, or secondary command buffers
 * within the render pass
 */
void
dr_feedback_begin(struct dr_cmd_buffer *cmd)
{
   const struct dr_render_state *r = &cmd->state.render;
   uint64_t offset[DR_MAX_RTS + 1] = { 0 };
   uint32_t mask = 0;
   bool rebind = false;

   if (!r->active)
      return;

   /* a barrier since: what was drawn is to be read */
   if (cmd->state.fb.barrier) {
      cmd->state.fb.barrier = false;
      if (cmd->state.fb.mask) {
         dr_feedback_copy(cmd, cmd->state.fb.mask, true);
         rebind = true;
      }
   }

   for (uint32_t i = 0; i < r->color_count; i++) {
      const struct dr_image_view *view = r->color[i];

      offset[i + 1] = offset[i];
      if (!view)
         continue;

      /* every colour attachment has its place in the scratch BO, for those
       * taken later to be where the earlier ones are not
       */
      const uint32_t pitch = align(view->vk.extent.width * 4, 64);
      offset[i + 1] += align64((uint64_t)pitch * view->vk.extent.height, 4096);

      if (!(cmd->state.fb.mask & (1u << i)) && dr_feedback_attachment(cmd, i))
         mask |= 1u << i;
   }

   if (mask) {
      struct dr_bo *bo = dr_feedback_scratch(cmd->cs.dev, offset[r->color_count]);
      if (bo) {
         u_foreach_bit (i, mask) {
            cmd->state.fb.iova[i] = bo->iova + offset[i];
            cmd->state.fb.pitch[i] =
               align(r->color[i]->vk.extent.width * 4, 64);
         }
         dr_feedback_copy(cmd, mask, false);
         cmd->state.fb.mask |= mask;
         rebind = true;
      }
   }

   /* the targets of the pass again, after the copies */
   if (rebind)
      dr_emit_render_targets(cmd);
}

/* At the end of the render pass, or of a part of a suspended one */
void
dr_feedback_end(struct dr_cmd_buffer *cmd)
{
   cmd->state.fb.barrier = false;
   if (!cmd->state.fb.mask)
      return;

   dr_feedback_copy(cmd, cmd->state.fb.mask, true);
   cmd->state.fb.mask = 0;
}
