/*
 * Copyright © 2016 Rob Clark <robclark@freedesktop.org>
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 *
 * The samplers of a5xx, as fd5_texture.c and fd5_emit.c have them.
 */

#include "dr_sampler.h"

#include "util/half_float.h"
#include "util/u_math.h"
#include "util/format/u_format.h"
#include "vk_format.h"

#include "dr_cs.h"
#include "dr_device.h"

static enum a5xx_tex_clamp
dr_tex_clamp(VkSamplerAddressMode mode)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return A5XX_TEX_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return A5XX_TEX_MIRROR_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return A5XX_TEX_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return A5XX_TEX_CLAMP_TO_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      /* of the power of two sizes alone: not reported */
      return A5XX_TEX_MIRROR_CLAMP;
   default:
      UNREACHABLE("bad address mode");
   }
}

static enum a5xx_tex_filter
dr_tex_filter(VkFilter filter, bool aniso)
{
   if (filter == VK_FILTER_LINEAR)
      return aniso ? A5XX_TEX_ANISO : A5XX_TEX_LINEAR;
   return A5XX_TEX_NEAREST;
}

void
dr_bcolor_init(struct dr_bcolor *e, const VkClearColorValue *value, bool is_int)
{
   memset(e, 0, sizeof(*e));

   for (unsigned c = 0; c < 4; c++) {
      if (is_int) {
         e->fp32[c] = value->uint32[c];
         e->fp16[c] = CLAMP(value->int32[c], -32768, 65535);
         continue;
      }

      const float f = value->float32[c];
      const float f_u = CLAMP(f, 0.0f, 1.0f);
      const float f_s = CLAMP(f, -1.0f, 1.0f);

      e->fp32[c] = fui(f);
      e->fp16[c] = _mesa_float_to_half(f);
      e->srgb[c] = _mesa_float_to_half(f_u);
      e->ui16[c] = f_u * 0xffff;
      e->si16[c] = f_s * 0x7fff;
      e->ui8[c] = f_u * 0xff;
      e->si8[c] = f_s * 0x7f;
      if (c == 1)
         e->rgb565 |= (int)(f_u * 0x3f) << 5;
      else if (c < 3)
         e->rgb565 |= (int)(f_u * 0x1f) << (c ? 11 : 0);
      if (c == 3)
         e->rgb5a1 |= (f_u > 0.5f) ? 0x8000 : 0;
      else
         e->rgb5a1 |= (int)(f_u * 0x1f) << (c * 5);
      if (c == 3)
         e->rgb10a2 |= (uint32_t)(f_u * 0x3) << 30;
      else
         e->rgb10a2 |= (uint32_t)(f_u * 0x3ff) << (c * 10);
      e->rgba4 |= (int)(f_u * 0xf) << (c * 4);
      if (c == 0)
         e->z24 = f_u * 0xffffff;
   }
}

/* The texture unit takes the border colour in the channels of the texture,
 * before the swizzle of the format (see dr_image_view_descriptor())
 */
void
dr_bcolor_order(VkClearColorValue *value, enum pipe_format format)
{
   if (format == PIPE_FORMAT_NONE || util_format_is_depth_or_stencil(format))
      return;

   const struct util_format_description *fdesc =
      util_format_description(format);
   const bool rev = fdesc->block.bits == 16 && fdesc->nr_channels == 4 &&
                    fdesc->swizzle[3] == PIPE_SWIZZLE_X;
   VkClearColorValue ordered = { 0 };
   for (unsigned j = 0; j < 4; j++) {
      const unsigned c = fdesc->swizzle[j];
      if (c <= PIPE_SWIZZLE_W)
         ordered.uint32[rev ? 3 - c : c] = value->uint32[j];
   }
   *value = ordered;
}

void
dr_sampler_desc_init(struct dr_sampler_desc *desc,
                     const struct vk_sampler_state *state)
{
   const bool aniso_on = state->anisotropy_enable && state->max_anisotropy > 1;
   const unsigned aniso =
      aniso_on ? util_last_bit(MIN2((unsigned)state->max_anisotropy >> 1, 8))
               : 0;
   /* 4.8 fixed point, which is cut rather than saturated */
   const float max_lod = 4095.0f / 256.0f;

   memset(desc, 0, sizeof(*desc));

   desc->samp[0] =
      COND(state->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR,
           A5XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) |
      A5XX_TEX_SAMP_0_XY_MAG(dr_tex_filter(state->mag_filter, aniso)) |
      A5XX_TEX_SAMP_0_XY_MIN(dr_tex_filter(state->min_filter, aniso)) |
      A5XX_TEX_SAMP_0_ANISO(aniso) |
      A5XX_TEX_SAMP_0_WRAP_S(dr_tex_clamp(state->address_mode_u)) |
      A5XX_TEX_SAMP_0_WRAP_T(dr_tex_clamp(state->address_mode_v)) |
      A5XX_TEX_SAMP_0_WRAP_R(dr_tex_clamp(state->address_mode_w)) |
      A5XX_TEX_SAMP_0_LOD_BIAS(CLAMP(state->mip_lod_bias, -16.0f, max_lod));

   desc->samp[1] =
      COND(state->unnormalized_coordinates, A5XX_TEX_SAMP_1_UNNORM_COORDS) |
      A5XX_TEX_SAMP_1_MIN_LOD(CLAMP(state->min_lod, 0.0f, max_lod)) |
      A5XX_TEX_SAMP_1_MAX_LOD(CLAMP(state->max_lod, 0.0f, max_lod));

   /* where the stock driver has it, as a6xx: VkSamplerReductionMode is in its
    * order
    */
   desc->samp[2] = A5XX_TEX_SAMP_2_REDUCTION_MODE(state->reduction_mode);

   /* VkCompareOp is in the order of adreno_compare_func */
   if (state->compare_enable)
      desc->samp[1] |= A5XX_TEX_SAMP_1_COMPARE_FUNC(state->compare_op);

   if (state->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT)
      desc->samp[1] |= A5XX_TEX_SAMP_1_CUBEMAPSEAMLESSFILTOFF;

   const bool is_int = state->border_color == VK_BORDER_COLOR_INT_TRANSPARENT_BLACK ||
                       state->border_color == VK_BORDER_COLOR_INT_OPAQUE_BLACK ||
                       state->border_color == VK_BORDER_COLOR_INT_OPAQUE_WHITE ||
                       state->border_color == VK_BORDER_COLOR_INT_CUSTOM_EXT;

   /* the texture unit swizzles the border colour as the texels, by the
    * swizzle of the view: of the one the sampler is said to be used with,
    * swizzled back
    */
   VkClearColorValue value = state->border_color_value;
   const VkComponentSwizzle swz[4] = {
      state->border_color_component_mapping.r,
      state->border_color_component_mapping.g,
      state->border_color_component_mapping.b,
      state->border_color_component_mapping.a,
   };
   for (unsigned c = 0; c < 4; c++) {
      const VkComponentSwizzle from =
         swz[c] == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_R + c
                                                 : swz[c];
      if (from >= VK_COMPONENT_SWIZZLE_R && from <= VK_COMPONENT_SWIZZLE_A &&
          from != VK_COMPONENT_SWIZZLE_R + c)
         value.uint32[from - VK_COMPONENT_SWIZZLE_R] =
            state->border_color_value.uint32[c];
   }

   if (vk_border_color_is_custom(state->border_color)) {
      if (state->format != VK_FORMAT_UNDEFINED) {
         dr_bcolor_order(&value, vk_format_to_pipe_format(state->format));
      } else {
         desc->bcolor_formatless = true;
         desc->bcolor_int = is_int;
         desc->bcolor_value = value;
      }
   }
   dr_bcolor_init(&desc->bcolor, &value, is_int);
}

VKAPI_ATTR VkResult VKAPI_CALL
dr_CreateSampler(VkDevice _device, const VkSamplerCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(dr_device, dev, _device);

   struct dr_sampler *sampler =
      vk_sampler_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_sampler_state state;
   vk_sampler_state_init(&state, pCreateInfo);
   dr_sampler_desc_init(&sampler->desc, &state);

   *pSampler = dr_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
dr_DestroySampler(VkDevice _device, VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dr_device, dev, _device);
   VK_FROM_HANDLE(dr_sampler, sampler, _sampler);

   if (!sampler)
      return;

   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}
