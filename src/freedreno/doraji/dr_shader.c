/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The shaders: SPIR-V to NIR by the runtime, NIR to the instructions of a5xx
 * by ir3
 */

#include "dr_shader.h"

#include "nir.h"
#include "nir_builder.h"
#include "spirv/nir_spirv.h"

#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"

#include "util/blob.h"
#include "util/mesa-blake3.h"
#include "vk_format.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"

#include "dr_a3xx.h"
#include "dr_bo.h"
#include "dr_cmd_buffer.h"
#include "dr_descriptor_set.h"
#include "dr_device.h"
#include "dr_physical_device.h"

static const struct nir_shader_compiler_options *
dr_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   const struct vk_pipeline_robustness_state *rs)
{
   struct dr_physical_device *pdev =
      container_of(vk_pdev, struct dr_physical_device, vk);

   return ir3_get_compiler_options(pdev->compiler);
}

static struct spirv_to_nir_options
dr_get_spirv_options(struct vk_physical_device *vk_pdev,
                     mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options) {
      /* what is of relaxed precision in the half registers */
      .mediump_16bit_alu = true,

      /* the slot of the buffer and the offset, see
       * dr_nir_lower_descriptors.c
       */
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_logical,
      .shared_addr_format = nir_address_format_32bit_offset,
      .global_addr_format = nir_address_format_64bit_global,
      .min_ubo_alignment = 64,
      .min_ssbo_alignment = 4,
   };
}

/* The fine derivatives as the plain ones: DSXPP and DSYPP give nonsense on
 * Adreno 505, whose DSX and DSY take each pixel's own neighbour
 */
static bool
lower_fine_derivative(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_ddx_fine:
      intr->intrinsic = nir_intrinsic_ddx;
      return true;
   case nir_intrinsic_ddy_fine:
      intr->intrinsic = nir_intrinsic_ddy;
      return true;
   default:
      return false;
   }
}


/* The uniform buffers read in branches as well as the others go to the
 * constants: ir3 moves there only the loads it may run ahead, and what is
 * past the buffer the draw loads as zero.  Not those of an index, of the buffer
 * or in it, which the branch may be there to check: a3xx hangs when one is read
 * far off.
 */
static bool
speculate_ubo_load(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if ((access & ACCESS_VOLATILE) || (access & ACCESS_CAN_SPECULATE) ||
       !nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]))
      return false;

   nir_intrinsic_set_access(intr, access | ACCESS_CAN_SPECULATE);
   return true;
}

static bool
dr_a3xx_terminate_to_demote(nir_builder *b, nir_intrinsic_instr *intr,
                            void *data)
{
   if (intr->intrinsic == nir_intrinsic_terminate)
      intr->intrinsic = nir_intrinsic_demote;
   else if (intr->intrinsic == nir_intrinsic_terminate_if)
      intr->intrinsic = nir_intrinsic_demote_if;
   else
      return false;
   return true;
}

static bool
dr_writes_memory(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_intrinsic_writes_external_memory(
                   nir_instr_as_intrinsic(instr)))
               return true;
         }
      }
   }
   return false;
}

static void
dr_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  const struct vk_pipeline_robustness_state *rs)
{
   struct dr_physical_device *pdev =
      container_of(vk_pdev, struct dr_physical_device, vk);

   /* a3xx hangs in a draw whose shader jumps past the rest after a kill: the
    * fragment goes on as a helper instead, with nothing after to tell, and
    * the kill out of the branch where it can be
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && pdev->info->chip == 3 &&
       !dr_writes_memory(nir)) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_shader_intrinsics_pass,
               dr_a3xx_terminate_to_demote, nir_metadata_control_flow, NULL);
      if (progress) {
         const nir_opt_peephole_select_options options = {
            .discard_ok = true,
         };
         NIR_PASS(_, nir, nir_opt_peephole_select, &options);
      }
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_lower_terminate_to_demote);
      if (progress) {
         NIR_PASS(_, nir, nir_lower_halt_to_return);
         NIR_PASS(_, nir, nir_lower_returns);
      }
   }

   /* ir3 counts the bindful buffers in these, which the descriptor lowering
    * sets
    */
   nir->info.num_ubos = 0;
   nir->info.num_ssbos = 0;

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* ir3 has gl_PrimitiveID and gl_PointCoord in varyings */
      const nir_lower_sysvals_to_varyings_options sysval_options = {
         .primitive_id = true,
         .point_coord = true,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysval_options);
   }

   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_mediump_vars,
            nir_var_function_temp | nir_var_shader_temp | nir_var_mem_shared);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_is_helper_invocation);
   if (!debug_get_bool_option("DORAJI_DSXPP", false))
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_fine_derivative,
               nir_metadata_all, NULL);

   struct ir3_optimize_options optimize_options = { 0 };
   ir3_optimize_loop(pdev->compiler, &optimize_options, nir);
}

/* What of the state of a graphics pipeline its shaders are compiled for */
struct dr_compile_state {
   bool multiview;
   /* the FS run for each sample */
   bool sample_shading;
   /* more than a sample: the sample and centroid inputs not those of the
    * pixel
    */
   bool msaa;
   /* a3xx: the clip and the cull distances of the vertex shader, and whether
    * there is a fragment shader with it
    */
   uint8_t clip_count, cull_count;
   bool depth_clamp;
   bool has_fs;
   struct dr_a3xx_ms_targets ms_targets;
};

static struct dr_compile_state
dr_compile_state(const struct vk_graphics_pipeline_state *state)
{
   struct dr_a3xx_ms_targets ms_targets = { 0 };

   if (state && state->ms && state->ms->rasterization_samples != 1 &&
       state->rp) {
      ms_targets.split128 = dr_a3xx_half_targets(
         state->rp->color_attachment_formats,
         state->rp->color_attachment_count, ms_targets.half);
      for (uint32_t i = 0; i < MIN2(state->rp->color_attachment_count, 8);
           i++) {
         const enum pipe_format format =
            vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);

         if (dr_a3xx_ms_output(format) == format)
            continue;
         if (util_format_get_max_channel_size(format) == 32)
            ms_targets.split32 |= BITFIELD_BIT(i);
         else
            ms_targets.unorm10 |= BITFIELD_BIT(i);
      }
   }

   return (struct dr_compile_state) {
      .multiview = state && state->mv && state->mv->view_mask,
      .sample_shading = state && state->ms && state->ms->sample_shading_enable,
      .msaa = state && state->ms && state->ms->rasterization_samples != 1,
      .depth_clamp = state && state->rs && state->rs->depth_clamp_enable,
      .ms_targets = ms_targets,
   };
}

static void
dr_hash_state(struct vk_physical_device *vk_pdev,
              const struct vk_graphics_pipeline_state *state,
              const struct vk_features *enabled_features,
              VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct mesa_blake3 blake3;
   const struct dr_compile_state cstate = dr_compile_state(state);

   _mesa_blake3_init(&blake3);
   _mesa_blake3_update(&blake3, &cstate, sizeof(cstate));
   _mesa_blake3_final(&blake3, blake3_out);
}

static void
shared_type_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   unsigned comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

/* The push constants to the constants of the shader, at push_vec4 */
static bool
lower_push_constant(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint32_t *push_vec4 = data;

   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   uint32_t base = nir_intrinsic_base(intr);
   assert(base % 4 == 0);

   nir_def *load =
      nir_load_const_ir3(b, intr->num_components, intr->def.bit_size,
                         nir_ushr_imm(b, intr->src[0].ssa, 2),
                         .base = *push_vec4 * 4 + base / 4);
   nir_def_replace(&intr->def, load);
   return true;
}

static const struct vk_shader_ops dr_shader_ops;

static void
dr_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                  const VkAllocationCallbacks *alloc)
{
   struct dr_device *dev = container_of(vk_dev, struct dr_device, vk);
   struct dr_shader *shader = container_of(vk_shader, struct dr_shader, vk);

   if (shader->bo) {
      dr_bo_destroy(dev, shader->bo);
      simple_mtx_destroy(&shader->bake_mutex);
   }
   if (shader->pvtmem.bo)
      dr_bo_destroy(dev, shader->pvtmem.bo);
   if (shader->shared_bo)
      dr_bo_destroy(dev, shader->shared_bo);
   if (shader->clip_fs)
      dr_shader_destroy(vk_dev, &shader->clip_fs->vk, alloc);
   ralloc_free(shader->variant);
   vk_shader_free(vk_dev, alloc, vk_shader);
}

/* size bytes, of whole pages, for the shader: of the BO the shaders share,
 * which lives until the last of them, or of its own if it is large
 */
static VkResult
dr_shader_alloc(struct dr_device *dev, struct dr_shader *shader, uint32_t size)
{
   VkResult result = VK_SUCCESS;
   uint32_t offset = 0;

   if (size > DR_SHADER_BO_SIZE / 4) {
      result = dr_bo_create(dev, size, "shader", &shader->bo);
      if (result != VK_SUCCESS)
         return result;
      result = dr_bo_map(dev, shader->bo);
      if (result != VK_SUCCESS) {
         dr_bo_destroy(dev, shader->bo);
         shader->bo = NULL;
         return result;
      }
   } else {
      simple_mtx_lock(&dev->shader_mutex);
      if (!dev->shader_bo ||
          dev->shader_bo_offset + size > dev->shader_bo->size) {
         struct dr_bo *bo;
         result = dr_bo_create(dev, DR_SHADER_BO_SIZE, "shaders", &bo);
         if (result == VK_SUCCESS) {
            result = dr_bo_map(dev, bo);
            if (result != VK_SUCCESS)
               dr_bo_destroy(dev, bo);
         }
         if (result != VK_SUCCESS) {
            simple_mtx_unlock(&dev->shader_mutex);
            return result;
         }
         dr_bo_destroy(dev, dev->shader_bo);
         dev->shader_bo = bo;
         dev->shader_bo_offset = 0;
      }
      shader->bo = dev->shader_bo;
      dr_bo_ref(dev, shader->bo);
      offset = dev->shader_bo_offset;
      dev->shader_bo_offset += size;
      simple_mtx_unlock(&dev->shader_mutex);
   }

   shader->iova = shader->bo->iova + offset;
   shader->map = (uint8_t *)shader->bo->map + offset;
   return VK_SUCCESS;
}

/* The instructions and the constant data where the GPU reads them, and the
 * private memory
 */
static VkResult
dr_shader_upload(struct dr_device *dev, struct dr_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   VkResult result;

   /* the programs of a fragment shader after its instructions */
   const bool bakes = shader->vk.stage == MESA_SHADER_FRAGMENT;
   shader->baked_offset = align(v->info.size, 64);
   const uint32_t size =
      shader->baked_offset +
      (bakes ? DR_BAKED_PROGRAMS * DR_BAKED_PROGRAM_DW * 4 : 0);

   shader->serial = p_atomic_inc_return(&dev->shader_serial);
   result = dr_shader_alloc(dev, shader, align(size, 4096));
   if (result != VK_SUCCESS)
      return result;
   simple_mtx_init(&shader->bake_mutex, mtx_plain);
   memcpy(shader->map, v->bin, v->info.size);

   if (v->pvtmem_size) {
      const struct fd_dev_info *info = dev->pdev->info;

      shader->pvtmem.per_fiber_size = v->pvtmem_size;
      shader->pvtmem.per_sp_size =
         align(v->pvtmem_size * info->fibers_per_sp, 1 << 12);

      result = dr_bo_create(dev,
                            shader->pvtmem.per_sp_size * info->num_sp_cores,
                            "pvtmem", &shader->pvtmem.bo);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/* A vertex shader with no position hangs the GPU: it gets one of zeros */
static void
dr_nir_write_position(nir_shader *nir)
{
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == VARYING_SLOT_POS)
         return;
   }

   nir_variable *pos = nir_variable_create(nir, nir_var_shader_out,
                                           glsl_vec4_type(), "dr_pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_store_var(&b, pos, nir_imm_zero(&b, 4, 32), 0xf);
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* The view index of multiview, which a5xx has not: the VS reads it from its
 * driver params (ir3's sw_multiview) and passes it to the FS in a varying
 * the API leaves to the driver
 */
#define DR_VARYING_SLOT_VIEW_INDEX VARYING_SLOT_VAR31

struct dr_view_index_state {
   bool multiview;
   nir_variable *var;
};

static bool
lower_fs_view_index(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct dr_view_index_state *state = data;

   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   /* of a render pass of no multiview: 0 */
   if (!state->multiview) {
      nir_def_replace(&intr->def, nir_imm_int(b, 0));
      return true;
   }

   if (!state->var) {
      state->var = nir_variable_create(b->shader, nir_var_shader_in,
                                       glsl_uint_type(), "dr_view_index");
      state->var->data.location = DR_VARYING_SLOT_VIEW_INDEX;
      state->var->data.interpolation = INTERP_MODE_FLAT;
   }

   nir_def_replace(&intr->def, nir_load_var(b, state->var));
   return true;
}

static void
dr_nir_lower_view_index(nir_shader *nir, bool multiview)
{
   if (nir->info.stage == MESA_SHADER_VERTEX && multiview) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_variable *out =
         nir_variable_create(nir, nir_var_shader_out, glsl_uint_type(),
                             "dr_view_index");
      out->data.location = DR_VARYING_SLOT_VIEW_INDEX;
      out->data.interpolation = INTERP_MODE_FLAT;

      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_store_var(&b, out, nir_load_view_index(&b), 0x1);
      nir_progress(true, impl, nir_metadata_control_flow);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT || !multiview) {
      /* of a render pass of no multiview, 0 in every stage */
      struct dr_view_index_state state = { .multiview = multiview };
      nir_shader_intrinsics_pass(nir, lower_fs_view_index,
                                 nir_metadata_control_flow, &state);
   }
}

/* the conversion from Y'CbCr of an immutable sampler of the layout */
static const struct vk_ycbcr_conversion_state *
dr_ycbcr_lookup(const void *data, uint32_t set, uint32_t binding,
                uint32_t array_index)
{
   const struct vk_shader_compile_info *info = data;

   if (set >= info->set_layout_count || !info->set_layouts[set])
      return NULL;

   const struct dr_descriptor_set_layout *layout =
      dr_descriptor_set_layout(info->set_layouts[set]);
   if (binding >= layout->binding_count)
      return NULL;

   const struct dr_descriptor_set_binding_layout *bl = &layout->binding[binding];
   if (!bl->ycbcr || array_index >= bl->array_size)
      return NULL;

   return &bl->ycbcr[array_index];
}

static VkResult
dr_compile_shader(struct dr_device *dev, struct vk_shader_compile_info *info,
                  const struct dr_compile_state *cstate,
                  const VkAllocationCallbacks *alloc,
                  struct vk_shader **shader_out);

/* The fragment shader of a pipeline that has none, for the clip distances and
 * the depth
 */
static VkResult
dr_a3xx_compile_clip_fs(struct dr_device *dev, struct dr_shader *vs,
                        const struct dr_compile_state *cstate,
                        const VkAllocationCallbacks *alloc)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, ir3_get_compiler_options(dev->pdev->compiler),
      "dr_clip_fs");
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   struct vk_shader *shader;
   VkResult result = dr_compile_shader(dev, &info, cstate, alloc, &shader);

   if (result == VK_SUCCESS)
      vs->clip_fs = container_of(shader, struct dr_shader, vk);
   return result;
}

static VkResult
dr_compile_shader(struct dr_device *dev, struct vk_shader_compile_info *info,
                  const struct dr_compile_state *cstate,
                  const VkAllocationCallbacks *alloc,
                  struct vk_shader **shader_out)
{
   struct ir3_compiler *compiler = dev->pdev->compiler;
   nir_shader *nir = info->nir;

   struct dr_shader *shader =
      vk_shader_zalloc(&dev->vk, &dr_shader_ops, info->stage, alloc,
                       sizeof(*shader));
   if (!shader) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (nir->info.stage == MESA_SHADER_VERTEX)
      dr_nir_write_position(nir);
   /* fetches from the texels under the fragment, of the layer of its view:
    * without layered rendering the only layers there are
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_foreach_variable_with_modes(var, nir,
                                      nir_var_uniform | nir_var_image) {
         const struct glsl_type *type = glsl_without_array(var->type);
         if (glsl_type_is_image(type) &&
             (glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_SUBPASS ||
              glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_SUBPASS_MS))
            shader->reads_input_attachments = true;
      }
      const nir_input_attachment_options ia_options = {
         .use_view_id_for_layer = true,
      };
      NIR_PASS(_, nir, nir_lower_input_attachments, &ia_options);
   }
   dr_nir_lower_view_index(nir, cstate->multiview);

   const bool a3xx = dev->pdev->info->chip == 3;
   const bool clips = a3xx && cstate->clip_count + cstate->cull_count;
   if (clips && info->stage == MESA_SHADER_VERTEX)
      dr_a3xx_nir_write_clip(nir, cstate->clip_count, cstate->cull_count);
   else if (clips && info->stage == MESA_SHADER_FRAGMENT)
      dr_a3xx_nir_clip(nir, cstate->clip_count, cstate->cull_count);
   if (a3xx && info->stage == MESA_SHADER_VERTEX)
      dr_a3xx_nir_snap_position(nir);
   const bool clamp = a3xx && cstate->depth_clamp;
   if (clamp && info->stage == MESA_SHADER_VERTEX)
      dr_a3xx_nir_write_z(nir);
   shader->clamps_depth = clamp && info->stage == MESA_SHADER_FRAGMENT;

   /* sampleShadingEnable: the inputs at the samples, which have the shader
    * run for each
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && cstate->sample_shading) {
      nir->info.fs.uses_sample_shading = true;
      nir_foreach_shader_in_variable(var, nir) {
         if (!var->data.centroid)
            var->data.sample = true;
      }
   }

   /* an input of the sample qualifier: the shader run for each sample too,
    * which a5xx does when the shader has the sample id
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_foreach_shader_in_variable(var, nir) {
         if (var->data.sample)
            nir->info.fs.uses_sample_shading = true;
      }
   }

   /* the push constants of all the stages, from 0 */
   uint32_t push_size = 0;
   for (uint32_t i = 0; i < info->push_constant_range_count; i++) {
      const VkPushConstantRange *range = &info->push_constant_ranges[i];
      push_size = MAX2(push_size, range->offset + range->size);
   }
   shader->push_dwords = DIV_ROUND_UP(push_size, 4);

   struct ir3_const_allocations const_allocs = { 0 };
   uint32_t push_vec4 = 0;
   if (shader->push_dwords) {
      ir3_const_alloc(&const_allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                      align(DIV_ROUND_UP(shader->push_dwords, 4),
                            compiler->const_upload_unit),
                      compiler->const_upload_unit);
      push_vec4 =
         const_allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4;
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, dr_ycbcr_lookup, info);
   NIR_PASS(_, nir, dr_nir_lower_descriptors, info, &shader->slots);

   /* a3xx: the addresses of the storage buffers in the constants, and the
    * sizes of the buffers
    */
   const uint32_t ssbos = shader->slots.count[DR_SLOT_SSBO];
   const uint32_t images = shader->slots.count[DR_SLOT_IMAGE];
   const uint32_t storage_dw =
      ssbos * DR_A3XX_SSBO_DW + images * DR_A3XX_IMAGE_DW;
   const bool check_ubos =
      a3xx && shader->slots.count[DR_SLOT_UBO] && info->robustness &&
      info->robustness->uniform_buffers !=
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
   shader->ms_window =
      a3xx && info->stage == MESA_SHADER_FRAGMENT && cstate->msaa;
   shader->ms_sample =
      shader->ms_window &&
      (cstate->sample_shading || shader->clamps_depth ||
       dr_a3xx_nir_per_sample(nir));
   shader->ms_sizes = a3xx && dr_a3xx_nir_has_tex_ms(nir);
   shader->tex_lods = a3xx && dr_a3xx_nir_has_tex_lod(nir);
   const uint32_t ms_draw_dw =
      (shader->ms_window ? 3 : 0) + (shader->ms_sample ? 3 : 0) +
      (shader->clamps_depth ? DR_A3XX_CLAMP_DW : 0);
   const uint32_t lods_dw = ms_draw_dw +
      (shader->ms_sizes ? shader->slots.count[DR_SLOT_TEX] : 0);
   const uint32_t ms_dw =
      lods_dw + (shader->tex_lods ? shader->slots.count[DR_SLOT_TEX] +
                                    shader->slots.count[DR_SLOT_SAMP] * 2 : 0);
   if (a3xx && (storage_dw || ms_dw || check_ubos)) {
      const uint32_t ubos = check_ubos ? shader->slots.count[DR_SLOT_UBO] : 0;
      ir3_const_alloc(&const_allocs, IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET,
                      DIV_ROUND_UP(storage_dw + ms_dw + ubos, 4), 1);
   }

   /* a3xx zeroes the whole vertex past VFD_INDEX_MAX: with robust vertex
    * inputs the shader loads the attributes of the vertices itself, in the
    * constants GL has those of the transform feedback in
    */
   shader->pull_locs =
      a3xx && info->stage == MESA_SHADER_VERTEX && info->robustness &&
            info->robustness->vertex_inputs !=
               VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
         ? dr_a3xx_nir_vertex_locs(nir)
         : 0;
   if (shader->pull_locs) {
      ir3_const_alloc(&const_allocs, IR3_CONST_ALLOC_TFBO,
                      util_bitcount(shader->pull_locs) * DR_A3XX_PULL_DW / 4,
                      1);
   }

   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   if (a3xx && ssbos) {
      NIR_PASS(_, nir, dr_a3xx_nir_lower_ssbos,
               const_allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET]
                  .offset_vec4);
      nir->info.num_ssbos = 0;
   }
   if (a3xx && images) {
      NIR_PASS(_, nir, dr_a3xx_nir_lower_images,
               const_allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET]
                        .offset_vec4 * 4 + ssbos * DR_A3XX_SSBO_DW);
      nir->info.num_images = 0;
   }
   if (check_ubos) {
      NIR_PASS(_, nir, dr_a3xx_nir_check_ubos,
               const_allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET]
                        .offset_vec4 * 4 + storage_dw + ms_dw);
   }
   if (a3xx) {
      if (shader->ms_sizes) {
         NIR_PASS(_, nir, dr_a3xx_nir_lower_tex_ms,
                  const_allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET]
                           .offset_vec4 * 4 + storage_dw + ms_draw_dw);
      }
      if (shader->tex_lods) {
         const uint32_t dword =
            const_allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET]
                  .offset_vec4 * 4 + storage_dw + lods_dw;
         const struct dr_a3xx_lod_consts consts = {
            .tex_dword = dword,
            .samp_dword = dword + shader->slots.count[DR_SLOT_TEX],
         };
         NIR_PASS(_, nir, dr_a3xx_nir_lower_tex_lod, &consts);
      }
      NIR_PASS(_, nir, dr_a3xx_nir_lower_gather);
      NIR_PASS(_, nir, dr_a3xx_nir_lower_tex_buf);
      /* after those of the shader, see dr_a3xx_emit_textures() */
      if (shader->slots.count[DR_SLOT_SAMP] < DR_A3XX_MAX_TEX) {
         NIR_PASS(_, nir, dr_a3xx_nir_lower_fetch_sampler,
                  shader->slots.count[DR_SLOT_SAMP]);
      }
      if (info->stage == MESA_SHADER_VERTEX)
         NIR_PASS(_, nir, dr_a3xx_nir_lower_instance_id);
   }
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, speculate_ubo_load,
            nir_metadata_all, NULL);
   /* the base and the offset apart, as the global loads of ir3 take them */
   NIR_PASS(_, nir, nir_convert_address_format, nir_var_mem_global,
            nir_address_format_64bit_global,
            nir_address_format_64bit_global_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global_32bit_offset);
   if (a3xx)
      NIR_PASS(_, nir, dr_a3xx_nir_lower_global);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               shared_type_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);

      if (nir->info.zero_initialize_shared_memory &&
          nir->info.shared_size > 0) {
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory,
                  align(nir->info.shared_size, 16), 16);
      }

      if (a3xx && nir->info.shared_size > DR_A3XX_LOCAL_MEM_SIZE &&
          !dr_a3xx_nir_has_shared_atomics(nir)) {
         const uint32_t size = align(nir->info.shared_size, 64);

         const VkResult bo_result =
            dr_bo_create(dev, size * DR_A3XX_BIG_SHARED_SLOTS, "shared",
                         &shader->shared_bo);
         if (bo_result != VK_SUCCESS) {
            ralloc_free(nir);
            dr_shader_destroy(&dev->vk, &shader->vk, alloc);
            return bo_result;
         }
         NIR_PASS(_, nir, dr_a3xx_nir_lower_big_shared,
                  shader->shared_bo->iova, size);
      }

      const struct nir_lower_compute_system_values_options cs_options = {
         .has_base_workgroup_id = true,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_options);
      if (a3xx)
         NIR_PASS(_, nir, dr_a3xx_nir_fold_workgroup);

      shader->shared_atomics = a3xx && dr_a3xx_nir_has_shared_atomics(nir);
   }

   if (a3xx && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, dr_a3xx_nir_drop_early_depth);
   if (shader->clamps_depth) {
      dr_a3xx_nir_clamp_depth(
         nir, const_allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET]
                       .offset_vec4 * 4 + storage_dw + ms_draw_dw -
                 DR_A3XX_CLAMP_DW);
   }

   ir3_nir_lower_io_vars_to_temporaries(nir);

   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);

   /* the constants are loaded in whole dwords */
   const nir_lower_mem_access_bit_sizes_options mem_options = {
      .callback = ir3_mem_access_size_align,
      .modes = nir_var_mem_push_const | nir_var_mem_ubo,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &mem_options);

   ir3_nir_lower_io(nir);
   if (shader->pull_locs) {
      NIR_PASS(_, nir, dr_a3xx_nir_pull_vertices, shader->pull_locs,
               const_allocs.consts[IR3_CONST_ALLOC_TFBO].offset_vec4 * 4);
   }
   if (a3xx && info->stage == MESA_SHADER_FRAGMENT) {
      const uint32_t dword =
         const_allocs.consts[IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET]
               .offset_vec4 * 4 + storage_dw;
      const struct dr_a3xx_sample_options sample_options = {
         .msaa = shader->ms_window,
         .per_sample = shader->ms_sample,
         .window_dword = dword,
         .sample_dword = dword + 3,
      };
      NIR_PASS(_, nir, dr_a3xx_nir_lower_samples, &sample_options);
      NIR_PASS(_, nir, dr_a3xx_nir_ms_outputs, &cstate->ms_targets);
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_constant,
            nir_metadata_control_flow, &push_vec4);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   const struct ir3_shader_nir_options nir_options = { 0 };
   ir3_finalize_nir(compiler, &nir_options, nir);

   VkResult result;

   /* ir3 would exit(): only workgroups of an odd size can be so */
   if (a3xx && info->stage == MESA_SHADER_COMPUTE &&
       nir->info.uses_control_barrier &&
       dr_a3xx_wg_quads(nir->info.workgroup_size) >
          compiler->info->max_waves * 2) {
      ralloc_free(nir);
      result = vk_errorf(dev, VK_ERROR_UNKNOWN,
                         "too many threads for a barrier");
      goto fail;
   }

   const struct ir3_shader_options options = {
      .api_wavesize = IR3_SINGLE_OR_DOUBLE,
      /* the blob of a3xx has all the compute shaders of the smaller one */
      .real_wavesize = a3xx && info->stage == MESA_SHADER_COMPUTE
                          ? IR3_SINGLE_ONLY : IR3_SINGLE_OR_DOUBLE,
      .push_consts_type = shader->push_dwords ? IR3_PUSH_CONSTS_PER_STAGE
                                              : IR3_PUSH_CONSTS_NONE,
      .push_consts_base = 0,
      .push_consts_dwords = shader->push_dwords,
      .const_allocs = const_allocs,
      .min_num_textures = shader->slots.count[DR_SLOT_TEX],
      .nir_options = nir_options,
   };

   /* takes the NIR */
   struct ir3_shader *ir3 = ir3_shader_from_nir(compiler, nir, &options);
   const struct ir3_shader_key key = {
      .sw_multiview = cstate->multiview && info->stage == MESA_SHADER_VERTEX,
      /* see dr_a3xx_nir_lower_samples() */
      .msaa = cstate->msaa && info->stage == MESA_SHADER_FRAGMENT && !a3xx,
      /* a3xx has the constants of both stages in one file of 512 vec4 */
      .safe_constlen = a3xx && info->stage != MESA_SHADER_COMPUTE,
   };

   shader->variant = ir3_shader_create_variant(ir3, &key, false);
   ir3_shader_destroy(ir3);

   if (!shader->variant) {
      result = vk_errorf(dev, VK_ERROR_UNKNOWN, "ir3 failed to compile");
      goto fail;
   }

   result = dr_shader_upload(dev, shader);
   if (result != VK_SUCCESS)
      goto fail;

   if ((clips || clamp) && info->stage == MESA_SHADER_VERTEX &&
       !cstate->has_fs) {
      result = dr_a3xx_compile_clip_fs(dev, shader, cstate, alloc);
      if (result != VK_SUCCESS)
         goto fail;
   }

   *shader_out = &shader->vk;
   return VK_SUCCESS;

fail:
   dr_shader_destroy(&dev->vk, &shader->vk, alloc);
   return result;
}

static VkResult
dr_compile(struct vk_device *vk_dev, uint32_t shader_count,
           struct vk_shader_compile_info *infos,
           const struct vk_graphics_pipeline_state *state,
           const struct vk_features *enabled_features,
           const VkAllocationCallbacks *alloc,
           struct vk_shader **shaders_out)
{
   struct dr_device *dev = container_of(vk_dev, struct dr_device, vk);
   VkResult result = VK_SUCCESS;
   struct dr_compile_state cstate = dr_compile_state(state);

   for (uint32_t i = 0; i < shader_count; i++) {
      const struct shader_info *info = &infos[i].nir->info;
      if (infos[i].stage == MESA_SHADER_VERTEX) {
         cstate.clip_count = info->clip_distance_array_size;
         cstate.cull_count = info->cull_distance_array_size;
      }
      cstate.has_fs |= infos[i].stage == MESA_SHADER_FRAGMENT;
   }

   for (uint32_t i = 0; i < shader_count; i++) {
      if (result == VK_SUCCESS) {
         result = dr_compile_shader(dev, &infos[i], &cstate, alloc,
                                    &shaders_out[i]);
      } else {
         /* the NIR is ours whatever happens */
         ralloc_free(infos[i].nir);
         shaders_out[i] = NULL;
      }
   }

   if (result != VK_SUCCESS) {
      for (uint32_t i = 0; i < shader_count; i++) {
         if (shaders_out[i])
            dr_shader_destroy(vk_dev, shaders_out[i], alloc);
         shaders_out[i] = NULL;
      }
   }

   return result;
}

/* What a shader is besides its variant, then the variant: for the pipeline
 * caches
 */
static bool
dr_shader_serialize(struct vk_device *vk_dev, const struct vk_shader *vk_shader,
                    struct blob *blob)
{
   const struct dr_shader *shader =
      container_of(vk_shader, struct dr_shader, vk);

   /* its address is in the instructions */
   if (shader->shared_bo)
      return false;

   blob_write_uint32(blob, vk_shader->stage);
   blob_write_bytes(blob, &shader->slots, sizeof(shader->slots));
   blob_write_uint32(blob, shader->push_dwords);
   blob_write_uint8(blob, shader->reads_input_attachments);
   blob_write_uint8(blob, shader->shared_atomics);
   blob_write_uint8(blob, shader->ms_window);
   blob_write_uint8(blob, shader->ms_sample);
   blob_write_uint8(blob, shader->clamps_depth);
   blob_write_uint8(blob, shader->ms_sizes);
   blob_write_uint8(blob, shader->tex_lods);
   blob_write_uint32(blob, shader->pull_locs);
   dr_variant_write(blob, shader->variant);
   blob_write_uint8(blob, shader->clip_fs != NULL);
   if (shader->clip_fs)
      dr_shader_serialize(vk_dev, &shader->clip_fs->vk, blob);

   return !blob->out_of_memory;
}

static VkResult
dr_shader_deserialize(struct vk_device *vk_dev, struct blob_reader *blob,
                      uint32_t binary_version,
                      const VkAllocationCallbacks *alloc,
                      struct vk_shader **shader_out)
{
   struct dr_device *dev = container_of(vk_dev, struct dr_device, vk);
   const mesa_shader_stage stage = blob_read_uint32(blob);

   if (blob->overrun || stage >= MESA_SHADER_STAGES)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct dr_shader *shader =
      vk_shader_zalloc(vk_dev, &dr_shader_ops, stage, alloc, sizeof(*shader));
   if (!shader)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   blob_copy_bytes(blob, &shader->slots, sizeof(shader->slots));
   shader->push_dwords = blob_read_uint32(blob);
   shader->reads_input_attachments = blob_read_uint8(blob);
   shader->shared_atomics = blob_read_uint8(blob);
   shader->ms_window = blob_read_uint8(blob);
   shader->ms_sample = blob_read_uint8(blob);
   shader->clamps_depth = blob_read_uint8(blob);
   shader->ms_sizes = blob_read_uint8(blob);
   shader->tex_lods = blob_read_uint8(blob);
   shader->pull_locs = blob_read_uint32(blob);
   if (!blob->overrun)
      shader->variant = dr_variant_read(blob, dev->pdev->compiler);

   VkResult result;
   if (blob->overrun || !shader->variant) {
      result = vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      goto fail;
   }

   result = dr_shader_upload(dev, shader);
   if (result != VK_SUCCESS)
      goto fail;

   if (blob_read_uint8(blob)) {
      struct vk_shader *clip_fs;
      result = dr_shader_deserialize(vk_dev, blob, binary_version, alloc,
                                     &clip_fs);
      if (result != VK_SUCCESS)
         goto fail;
      shader->clip_fs = container_of(clip_fs, struct dr_shader, vk);
   }

   *shader_out = &shader->vk;
   return VK_SUCCESS;

fail:
   dr_shader_destroy(vk_dev, &shader->vk, alloc);
   return result;
}

static VkResult
dr_shader_get_executable_properties(
   struct vk_device *vk_dev, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   struct dr_shader *shader = container_of(vk_shader, struct dr_shader, vk);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props) {
      props->stages = mesa_to_vk_shader_stage(vk_shader->stage);
      VK_COPY_STR(props->name, _mesa_shader_stage_to_abbrev(vk_shader->stage));
      VK_PRINT_STR(props->description, "%s shader",
                   _mesa_shader_stage_to_string(vk_shader->stage));
      props->subgroupSize = shader->variant->info.subgroup_size;
   }

   return vk_outarray_status(&out);
}

static VkResult
dr_shader_get_executable_statistics(
   struct vk_device *vk_dev, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   *statistic_count = 0;
   return VK_SUCCESS;
}

static VkResult
dr_shader_get_executable_internal_representations(
   struct vk_device *vk_dev, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *ir_count,
   VkPipelineExecutableInternalRepresentationKHR *irs)
{
   *ir_count = 0;
   return VK_SUCCESS;
}

static const struct vk_shader_ops dr_shader_ops = {
   .destroy = dr_shader_destroy,
   .serialize = dr_shader_serialize,
   .get_executable_properties = dr_shader_get_executable_properties,
   .get_executable_statistics = dr_shader_get_executable_statistics,
   .get_executable_internal_representations =
      dr_shader_get_executable_internal_representations,
};

static void
dr_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct dr_cmd_buffer *cmd = container_of(vk_cmd, struct dr_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct dr_shader *shader =
         shaders[i] ? container_of(shaders[i], struct dr_shader, vk) : NULL;

      if (stages[i] >= ARRAY_SIZE(cmd->state.shaders))
         continue;
      cmd->state.shaders[stages[i]] = shader;
   }

   cmd->state.dirty |= DR_DIRTY_PROGRAM;
}

const struct vk_device_shader_ops dr_device_shader_ops = {
   .get_nir_options = dr_get_nir_options,
   .get_spirv_options = dr_get_spirv_options,
   .preprocess_nir = dr_preprocess_nir,
   .hash_state = dr_hash_state,
   .compile = dr_compile,
   .deserialize = dr_shader_deserialize,
   .cmd_bind_shaders = dr_cmd_bind_shaders,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
};

VkResult
dr_device_init_shaders(struct dr_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, ir3_get_compiler_options(dev->pdev->compiler),
      "dr_empty_fs");
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   struct vk_shader *shader;

   const struct dr_compile_state none = { 0 };
   VkResult result =
      dr_compile_shader(dev, &info, &none, &dev->vk.alloc, &shader);
   if (result != VK_SUCCESS)
      return result;

   dev->empty_fs = container_of(shader, struct dr_shader, vk);
   return VK_SUCCESS;
}

void
dr_device_finish_shaders(struct dr_device *dev)
{
   if (dev->empty_fs)
      dr_shader_destroy(&dev->vk, &dev->empty_fs->vk, &dev->vk.alloc);
}
