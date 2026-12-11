/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_SAMPLER_H
#define DR_SAMPLER_H

#include "dr_common.h"

#include "util/format/u_formats.h"
#include "vk_sampler.h"

/* The border colour of a sampler, in all the forms the texture units take
 * it in, whatever the format (0x80 bytes, see fd5_emit.c)
 */
struct PACKED dr_bcolor {
   uint32_t fp32[4];
   uint16_t ui16[4];
   int16_t si16[4];
   uint16_t fp16[4];
   uint16_t rgb565;
   uint16_t rgb5a1;
   uint16_t rgba4;
   uint8_t pad0[2];
   uint8_t ui8[4];
   int8_t si8[4];
   uint32_t rgb10a2;
   uint32_t z24;
   uint16_t srgb[4];
   uint8_t pad1[56];
};

/* What a sampler is in a descriptor set */
struct dr_sampler_desc {
   uint32_t samp[4];
   struct dr_bcolor bcolor;
   /* a custom border colour without format: put in the order of the format
    * of the texture at the draw (dr_emit_textures())
    */
   bool bcolor_formatless;
   bool bcolor_int;
   VkClearColorValue bcolor_value;
};

struct dr_sampler {
   struct vk_sampler vk;

   struct dr_sampler_desc desc;
};

void dr_bcolor_init(struct dr_bcolor *e, const VkClearColorValue *value,
                    bool is_int);

void dr_bcolor_order(VkClearColorValue *value, enum pipe_format format);

VK_DEFINE_NONDISP_HANDLE_CASTS(dr_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

void dr_sampler_desc_init(struct dr_sampler_desc *desc,
                          const struct vk_sampler_state *state);

#endif /* DR_SAMPLER_H */
