/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#include "dr_physical_device.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <stdio.h>
#include <unistd.h>
#include <xf86drm.h>

#include "common/freedreno_uuid.h"
#include "git_sha1.h"
#include "ir3/ir3_compiler.h"
#include "util/os_misc.h"
#include "util/u_atomic.h"

#include "vk_memory.h"
#include "vk_shader_module.h"

#include "vk_drm_syncobj.h"
#include "util/detect_os.h"
#if DETECT_OS_ANDROID
#include "vk_android.h"
#endif

#include "dr_drm.h"
#include "dr_entrypoints.h"
#include "dr_instance.h"
#include "dr_cmd_buffer.h"
#include "dr_shader.h"

/* The counter of CP_ALWAYS_ON_COUNTER: 19.2 MHz */
#define DR_ALWAYS_ON_FREQUENCY 19200000

/* Adreno 3xx: Vulkan 1.2, the extensions promoted to it and the ones of the
 * window systems
 */
static void
dr_a3xx_get_device_extensions(const struct dr_physical_device *pdev,
                              struct vk_device_extension_table *ext)
{
   *ext = (struct vk_device_extension_table) {
      .KHR_bind_memory2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_driver_properties = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_global_priority = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_16bit_storage = true,
      .KHR_multiview = true,
      .KHR_relaxed_block_layout = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_shader_draw_parameters = true,
      .KHR_storage_buffer_storage_class = true,
      .KHR_variable_pointers = true,

      /* promoted to 1.2 */
      .KHR_8bit_storage = true,
      .KHR_buffer_device_address = true,
      .KHR_create_renderpass2 = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_float16_int8 = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_spirv_1_4 = true,
      .KHR_timeline_semaphore = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_vulkan_memory_model = true,
      .EXT_host_query_reset = true,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,

      /* promoted to 1.3, of the runtime: the CTS asks for it without a look */
      .EXT_pipeline_creation_cache_control = true,

      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .EXT_external_memory_dma_buf = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_queue_family_foreign = true,
      .EXT_physical_device_drm = true,
#if DETECT_OS_ANDROID
      .ANDROID_native_buffer = vk_android_get_ugralloc() != NULL,
      .ANDROID_external_memory_android_hardware_buffer =
         vk_android_get_ugralloc() != NULL,
#endif
   };
}

static void
dr_get_device_extensions(const struct dr_physical_device *pdev,
                         struct vk_device_extension_table *ext)
{
   if (pdev->info->chip == 3) {
      dr_a3xx_get_device_extensions(pdev, ext);
      return;
   }

   *ext = (struct vk_device_extension_table) {
      /* what apps such as DevCheck read the driver from */
      /* promoted to 1.1 and 1.2 */
      .KHR_8bit_storage = true,
      .KHR_16bit_storage = true,
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = true,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_driver_properties = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_multiview = true,
      .KHR_relaxed_block_layout = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_draw_parameters = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_shader_float16_int8 = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
      .KHR_timeline_semaphore = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_variable_pointers = true,
      .KHR_vulkan_memory_model = true,
      .EXT_host_query_reset = true,
      .EXT_scalar_block_layout = true,
      .EXT_sampler_filter_minmax = true,
      .EXT_separate_stencil_usage = true,

      .KHR_push_descriptor = true,

      /* promoted to 1.3, and of the runtime */
      .KHR_copy_commands2 = true,
      .KHR_dynamic_rendering = true,
      .KHR_format_feature_flags2 = true,
      .KHR_maintenance4 = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_synchronization2 = true,
      .EXT_image_robustness = true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_creation_feedback = true,
      .EXT_private_data = true,
      .EXT_subgroup_size_control = true,
      .EXT_texel_buffer_alignment = true,
      .EXT_tooling_info = true,

      /* of NIR and ir3 */
      .KHR_shader_expect_assume = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_replicated_composites = true,

      /* the state the draws emit again when it changes */
      .KHR_line_rasterization = true,
      .EXT_color_write_enable = true,
      .EXT_depth_clamp_zero_one = true,
      .EXT_depth_clip_control = true,
      .EXT_depth_clip_enable = true,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_line_rasterization = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_provoking_vertex = true,
      .EXT_vertex_input_dynamic_state = true,

      .EXT_inline_uniform_block = true,
      .KHR_global_priority = true,
      .KHR_dynamic_rendering_local_read = true,
      .KHR_pipeline_executable_properties = true,
      .EXT_device_address_binding_report = true,
      .EXT_device_memory_report = true,
      .EXT_map_memory_placed = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .KHR_index_type_uint8 = true,
      .EXT_index_type_uint8 = true,
      .KHR_vertex_attribute_divisor = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_border_color_swizzle = true,
      .EXT_custom_border_color = true,
      .EXT_non_seamless_cube_map = true,

      .KHR_device_group = true,
      .KHR_load_store_op_none = true,
      .KHR_map_memory2 = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .EXT_memory_budget = true,
      .EXT_multi_draw = true,
      .EXT_physical_device_drm = true,
      .EXT_shader_module_identifier = true,
      .AMD_buffer_marker = true,
      .GOOGLE_decorate_string = true,
      .GOOGLE_hlsl_functionality1 = true,
      .QCOM_render_pass_store_ops = true,

      /* shared as dma-bufs and sync files: for the window systems */
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .EXT_external_memory_dma_buf = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .EXT_queue_family_foreign = true,
#if DETECT_OS_ANDROID
      .ANDROID_native_buffer = vk_android_get_ugralloc() != NULL,
      .ANDROID_external_memory_android_hardware_buffer =
         vk_android_get_ugralloc() != NULL,
#endif
   };
}

/* whether all of the formats from first to last can be sampled */
static bool
dr_formats_sampled(VkFormat first, VkFormat last)
{
   for (VkFormat f = first; f <= last; f++) {
      VkFormatProperties3 props3 = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
      };
      VkFormatProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
         .pNext = &props3,
      };
      dr_GetPhysicalDeviceFormatProperties2(VK_NULL_HANDLE, f, &props);
      if (!(props3.optimalTilingFeatures &
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
         return false;
   }
   return true;
}

/* Adreno 3xx: the features Vulkan 1.2 requires, and what else it can do */
static void
dr_a3xx_get_features(const struct dr_physical_device *pdev,
                     struct vk_features *features)
{
   *features = (struct vk_features) {
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .independentBlend = true,
      .sampleRateShading = true,
      .dualSrcBlend = true,
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = true,
      .fillModeNonSolid = true,
      .wideLines = true,
      .largePoints = true,
      .alphaToOne = true,
      .samplerAnisotropy = true,
      .textureCompressionETC2 = true,
      .occlusionQueryPrecise = true,
      .vertexPipelineStoresAndAtomics = true,
      .fragmentStoresAndAtomics = true,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderInt16 = true,
      .inheritedQueries = true,

      /* Vulkan 1.1: of multiview, the draws repeated for each view */
      .multiview = true,
      .storageBuffer16BitAccess = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .samplerYcbcrConversion = true,
      .shaderDrawParameters = true,
      .variablePointersStorageBuffer = true,
      .variablePointers = true,

      /* Vulkan 1.2 */
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .scalarBlockLayout = true,
      .storageBuffer8BitAccess = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .shaderInt8 = true,
      .bufferDeviceAddress = true,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .vulkanMemoryModelAvailabilityVisibilityChains = true,
      .uniformBufferStandardLayout = true,
      .shaderSubgroupExtendedTypes = true,
      .separateDepthStencilLayouts = true,
      .hostQueryReset = true,
      .imagelessFramebuffer = true,
      .timelineSemaphore = true,
      .subgroupBroadcastDynamicId = true,

      .globalPriorityQuery = true,

      /* Vulkan 1.3 */
      .pipelineCreationCacheControl = true,
   };
}

static void
dr_get_features(const struct dr_physical_device *pdev,
                struct vk_features *features)
{
   if (pdev->info->chip == 3) {
      dr_a3xx_get_features(pdev, features);
      return;
   }

   *features = (struct vk_features) {
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .sampleRateShading = true,
      .dualSrcBlend = true,
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = true,
      .depthBiasClamp = true,
      .fillModeNonSolid = true,
      .largePoints = true,
      .alphaToOne = true,
      .samplerAnisotropy = true,
      .textureCompressionETC2 =
         dr_formats_sampled(VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
                            VK_FORMAT_EAC_R11G11_SNORM_BLOCK),
      .textureCompressionASTC_LDR =
         dr_formats_sampled(VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                            VK_FORMAT_ASTC_12x12_SRGB_BLOCK),
      .textureCompressionBC =
         dr_formats_sampled(VK_FORMAT_BC1_RGB_UNORM_BLOCK,
                            VK_FORMAT_BC7_SRGB_BLOCK),
      .occlusionQueryPrecise = true,
      .vertexPipelineStoresAndAtomics = true,
      .fragmentStoresAndAtomics = true,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderInt16 = true,
      .inheritedQueries = true,

      /* Vulkan 1.1: of multiview, the draws repeated for each view */
      .multiview = true,
      .shaderDrawParameters = true,
      /* the 8- and 16-bit accesses of ir3 for a5xx: 32-bit ones, the stores
       * atomics on the dword
       */
      .storageBuffer16BitAccess = true,
      /* the planes as textures of their own, converted by the shader */
      .samplerYcbcrConversion = true,
      .variablePointersStorageBuffer = true,
      .variablePointers = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .samplerFilterMinmax = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .scalarBlockLayout = true,
      .storageBuffer8BitAccess = true,
      .shaderInt8 = true,
      .bufferDeviceAddress = true,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .vulkanMemoryModelAvailabilityVisibilityChains = true,
      .uniformBufferStandardLayout = true,
      .shaderSubgroupExtendedTypes = true,
      .separateDepthStencilLayouts = true,
      .hostQueryReset = true,
      .imagelessFramebuffer = true,
      .timelineSemaphore = true,
      .subgroupBroadcastDynamicId = true,

      /* Vulkan 1.3 */
      .robustImageAccess = true,
      .pipelineCreationCacheControl = true,
      .privateData = true,
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,
      .synchronization2 = true,
      .dynamicRendering = true,
      .maintenance4 = true,

      .inlineUniformBlock = true,

      .globalPriorityQuery = true,
      .pipelineRobustness = true,
      .dynamicRenderingLocalRead = true,
      .pipelineExecutableInfo = true,
      .reportAddressBinding = true,
      .deviceMemoryReport = true,
      .memoryMapPlaced = true,
      .memoryUnmapReserve = true,
      .maintenance5 = true,
      .maintenance6 = true,
      .pushDescriptor = true,
      .indexTypeUint8 = true,
      .vertexAttributeInstanceRateDivisor = true,

      .borderColorSwizzle = true,
      .customBorderColors = true,
      .customBorderColorWithoutFormat = true,
      .nonSeamlessCubeMap = true,

      .shaderDemoteToHelperInvocation = true,
      .shaderTerminateInvocation = true,
      .shaderZeroInitializeWorkgroupMemory = true,
      .shaderIntegerDotProduct = true,

      /* Vulkan 1.4 */
      .shaderSubgroupRotate = true,
      .shaderRelaxedExtendedInstruction = true,
      .shaderSubgroupRotateClustered = true,
      .shaderFloatControls2 = true,
      .shaderExpectAssume = true,

      .rectangularLines = true,
      .bresenhamLines = true,

      .shaderReplicatedComposites = true,
      .colorWriteEnable = true,
      .depthClampZeroOne = true,
      .depthClipControl = true,
      .depthClipEnable = true,
      .extendedDynamicState = true,
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3DepthClampEnable = true,
      .extendedDynamicState3DepthClipEnable = true,
      .extendedDynamicState3LogicOpEnable = true,
      .extendedDynamicState3SampleMask = true,
      .extendedDynamicState3RasterizationSamples = true,
      .extendedDynamicState3AlphaToCoverageEnable = true,
      .extendedDynamicState3AlphaToOneEnable = true,
      .extendedDynamicState3DepthClipNegativeOneToOne = true,
      .extendedDynamicState3LineRasterizationMode = true,
      .extendedDynamicState3ProvokingVertexMode = true,
      .extendedDynamicState3ColorBlendEnable = true,
      .extendedDynamicState3ColorBlendEquation = true,
      .extendedDynamicState3ColorWriteMask = true,
      .primitiveTopologyListRestart = true,
      .provokingVertexLast = true,
      .vertexInputDynamicState = true,

      .multiDraw = true,
      .shaderModuleIdentifier = true,
      .texelBufferAlignment = true,
   };
}

static uint64_t
dr_system_heap_size(void)
{
   uint64_t total = 0;

   os_get_total_physical_memory(&total);

   /* as the other Mesa drivers of shared memory: leave the system some */
   return total <= 4ull * 1024 * 1024 * 1024 ? total / 2 : total / 4 * 3;
}

static void
dr_get_properties(const struct dr_physical_device *pdev,
                  struct vk_properties *props)
{
   const VkSampleCountFlags samples =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;

   *props = (struct vk_properties) {
      .apiVersion = dr_api_version(pdev->info->chip),
      .driverVersion = vk_get_driver_version(),
      .vendorID = 0x5143, /* Qualcomm */
      .deviceID = pdev->dev_id.gpu_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,

      /* Vulkan 1.0 limits, of the a5xx hardware */
      .maxImageDimension1D = 1 << 14,
      .maxImageDimension2D = 1 << 14,
      .maxImageDimension3D = 1 << 11,
      .maxImageDimensionCube = 1 << 14,
      .maxImageArrayLayers = 1 << 11,
      /* the texel coordinates of a buffer are of 16 bits */
      .maxTexelBufferElements = 1 << 16,
      .maxUniformBufferRange = 1 << 16,
      .maxStorageBufferRange = 1 << 27,
      .maxPushConstantsSize = DR_MAX_PUSH_CONSTANTS_SIZE,
      .maxMemoryAllocationCount = UINT32_MAX,
      .maxSamplerAllocationCount = 64 * 1024,
      .bufferImageGranularity = 64, /* a cache line */
      .maxBoundDescriptorSets = DR_MAX_SETS,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = DR_MAX_UBOS - DR_MAX_INLINE_UBOS,
      .maxPerStageDescriptorStorageBuffers = 4,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = 4,
      .maxPerStageDescriptorInputAttachments = 4,
      /* as the Vulkan 1.4 minimums of a pipeline layout: a shader uses
       * fewer than these of a stage (as the turnip of a5xx)
       */
      .maxPerStageResources = 200,
      .maxDescriptorSetSamplers = 96,
      .maxDescriptorSetUniformBuffers = 90,
      .maxDescriptorSetUniformBuffersDynamic = 8,
      .maxDescriptorSetStorageBuffers = 96,
      .maxDescriptorSetStorageBuffersDynamic = 4,
      .maxDescriptorSetSampledImages = 96,
      .maxDescriptorSetStorageImages = 144,
      .maxDescriptorSetInputAttachments = 4,
      .maxVertexInputAttributes = 32,
      .maxVertexInputBindings = 32,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 124, /* VAR31 is the view index */
      /* as the stock driver: 31 vec4 inputs of the fragment shader hang
       * the GPU (dEQP-VK.pipeline.*.max_varyings.*)
       */
      .maxFragmentInputComponents = 112,
      .maxFragmentOutputAttachments = 8,
      .maxFragmentDualSrcAttachments = 1,
      .maxFragmentCombinedOutputResources = 8 + 4 + 4,
      .maxComputeSharedMemorySize = pdev->info->cs_shared_mem_size,
      .maxComputeWorkGroupCount = { 65535, 65535, 65535 },
      /* as the stock driver: more do not fit */
      .maxComputeWorkGroupInvocations = 512,
      .maxComputeWorkGroupSize = { 512, 512, 64 },
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = UINT32_MAX,
      .maxSamplerLodBias = 4095.0f / 256.0f,
      .maxSamplerAnisotropy = 16,
      .maxViewports = 1,
      .maxViewportDimensions = { 1 << 14, 1 << 14 },
      .viewportBoundsRange = { INT16_MIN, INT16_MAX },
      .viewportSubPixelBits = 8,
      .minMemoryMapAlignment = 4096, /* a page */
      .minTexelBufferOffsetAlignment = 64,
      .minUniformBufferOffsetAlignment = 64,
      .minStorageBufferOffsetAlignment = 64,
      .minTexelOffset = -16,
      .maxTexelOffset = 15,
      .minTexelGatherOffset = -32,
      .maxTexelGatherOffset = 31,
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.4375f,
      .subPixelInterpolationOffsetBits = 4,
      .maxFramebufferWidth = 1 << 14,
      .maxFramebufferHeight = 1 << 14,
      .maxFramebufferLayers = 2048,
      .framebufferColorSampleCounts = samples,
      .framebufferDepthSampleCounts = samples,
      .framebufferStencilSampleCounts = samples,
      .framebufferNoAttachmentsSampleCounts = samples,
      .maxColorAttachments = 8,
      .sampledImageColorSampleCounts = samples,
      .sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageDepthSampleCounts = samples,
      .sampledImageStencilSampleCounts = samples,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxSampleMaskWords = 1,
      .timestampComputeAndGraphics = true,
      .timestampPeriod = 1000000000.0f / DR_ALWAYS_ON_FREQUENCY,
      .maxClipDistances = 8,
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      .discreteQueuePriorities = 2,
      .pointSizeRange = { 1.0f, 4092.0f },
      .lineWidthRange = { 1.0f, 1.0f },
      /* GRAS_SU_POINT_SIZE: fixed point of 4 fractional bits */
      .pointSizeGranularity = 0.0625f,
      .lineWidthGranularity = 0.0f,
      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 64,
      .optimalBufferCopyRowPitchAlignment = 64,
      .nonCoherentAtomSize = 64,

      /* Vulkan 1.1: each invocation a subgroup of its own, as ir3 has a5xx */
      .subgroupSize = 1,
      .subgroupSupportedStages = VK_SHADER_STAGE_VERTEX_BIT |
                                 VK_SHADER_STAGE_FRAGMENT_BIT |
                                 VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                     VK_SUBGROUP_FEATURE_VOTE_BIT |
                                     VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                     VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .subgroupQuadOperationsInAllStages = false,

      .maxMultiviewViewCount = 6,
      .maxMultiviewInstanceIndex = (1u << 27) - 1,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES,
      .protectedNoFault = false,
      .maxPerSetDescriptors = 1024,
      .maxMemoryAllocationSize = MIN2(pdev->heap_size, 1ull << 31),

      /* Vulkan 1.2: the resolves of vk_meta */
      .supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .independentResolveNone = false,
      .independentResolve = false,
      .filterMinmaxSingleComponentFormats = false,
      .filterMinmaxImageComponentMapping = false,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT,

      /* Vulkan 1.3 */
      .minSubgroupSize = 1,
      .maxSubgroupSize = 1,
      .maxComputeWorkgroupSubgroups = 512,
      .requiredSubgroupSizeStages = 0,
      /* the texture units take the base of a buffer 64 aligned */
      .storageTexelBufferOffsetAlignmentBytes = 64,
      .storageTexelBufferOffsetSingleTexelAlignment = false,
      .uniformTexelBufferOffsetAlignmentBytes = 64,
      .uniformTexelBufferOffsetSingleTexelAlignment = false,
      /* the address space of msm is of 4 GiB */
      .maxBufferSize = 1ull << 32,

      /* copied out of the sets as uniform buffers at the draws */
      .maxInlineUniformBlockSize = DR_MAX_INLINE_UBO_SIZE,
      .maxPerStageDescriptorInlineUniformBlocks = DR_MAX_INLINE_UBOS,
      .maxDescriptorSetInlineUniformBlocks = DR_MAX_INLINE_UBOS,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks =
         DR_MAX_INLINE_UBOS,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = DR_MAX_INLINE_UBOS,
      .maxInlineUniformTotalSize = DR_MAX_INLINE_UBOS * DR_MAX_INLINE_UBO_SIZE,

      /* VK_KHR_dynamic_rendering_local_read */
      .dynamicRenderingLocalReadDepthStencilAttachments = true,
      .dynamicRenderingLocalReadMultisampledAttachments = true,

      /* VK_EXT_map_memory_placed: of mmap */
      .minPlacedMemoryMapAlignment = 4096,

      /* VK_EXT_pipeline_robustness: what the hardware always does, the
       * sizes of the descriptors bounding the accesses
       */
      .defaultRobustnessStorageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .defaultRobustnessImages =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS,

      /* VK_KHR_maintenance5 */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = true,
      .depthStencilSwizzleOneSupport = true,
      .polygonModePointSize = true,
      .nonStrictWideLinesUseParallelogram = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,

      /* VK_KHR_maintenance6: the planes of Y'CbCr in one descriptor */
      .blockTexelViewCompatibleMultipleLayers = true,
      .maxCombinedImageSamplerDescriptorCount = 3,
      .fragmentShadingRateClampCombinerInputs = false,

      /* VK_KHR_vertex_attribute_divisor: of VFD_FETCH_INSTR_STEP_RATE */
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,

      /* VK_EXT_custom_border_color: each sampler has its own */
      .maxCustomBorderColorSamplers = 4096,

      /* VK_KHR_push_descriptor */
      .maxPushDescriptors = 32,

      /* VK_KHR_line_rasterization */
      .lineSubPixelPrecisionBits = 8,

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = true,

      /* VK_EXT_multi_draw */
      .maxMultiDrawCount = 2048,

      /* VK_EXT_physical_device_drm */
      .drmHasPrimary = pdev->has_primary,
      .drmPrimaryMajor = major(pdev->primary_devid),
      .drmPrimaryMinor = minor(pdev->primary_devid),
      .drmHasRender = true,
      .drmRenderMajor = major(pdev->render_devid),
      .drmRenderMinor = minor(pdev->render_devid),

      /* VK_KHR_driver_properties */
      .driverID = VK_DRIVER_ID_MESA_DORAJI,
      .conformanceVersion = dr_conformance_version(pdev->info->chip),
   };

   snprintf(props->deviceName, sizeof(props->deviceName), "%s", pdev->name);
   snprintf(props->driverName, sizeof(props->driverName), "doraji");
   snprintf(props->driverInfo, sizeof(props->driverInfo),
            "Mesa " PACKAGE_VERSION MESA_GIT_SHA1);

   fd_get_driver_uuid(props->driverUUID);
   fd_get_device_uuid(props->deviceUUID, &pdev->dev_id);
   /* the shaders are of this build of the driver for this GPU */
   memcpy(props->pipelineCacheUUID, props->deviceUUID, VK_UUID_SIZE);
   for (unsigned i = 0; i < VK_UUID_SIZE; i++)
      props->pipelineCacheUUID[i] ^= props->driverUUID[i];

   memcpy(props->shaderModuleIdentifierAlgorithmUUID,
          vk_shaderModuleIdentifierAlgorithmUUID, VK_UUID_SIZE);
}

/* the limits of Adreno 3xx (gallium fd3), as far as Vulkan 1.1 allows */
static void
dr_a3xx_limit_properties(struct vk_properties *props)
{
   props->maxImageDimension1D = 1 << 13;
   props->maxImageDimension2D = 1 << 13;
   props->maxImageDimension3D = 1 << 10;
   props->maxImageDimensionCube = 1 << 13;
   props->maxImageArrayLayers = 256;
   /* not larger than the images */
   props->maxFramebufferWidth = 1 << 13;
   props->maxFramebufferHeight = 1 << 13;
   props->maxViewportDimensions[0] = 1 << 13;
   props->maxViewportDimensions[1] = 1 << 13;
   props->maxColorAttachments = 4;
   props->maxFragmentOutputAttachments = 4;
   props->maxFragmentDualSrcAttachments = 1;
   props->maxFragmentCombinedOutputResources = 4 + 4 + 4;
   /* 16 varyings */
   props->maxVertexOutputComponents = 64;
   props->maxFragmentInputComponents = 64;
   props->maxVertexInputAttributes = 16;
   props->maxVertexInputBindings = 16;
   props->framebufferColorSampleCounts =
   props->framebufferDepthSampleCounts =
   props->framebufferStencilSampleCounts =
   props->framebufferNoAttachmentsSampleCounts =
   props->sampledImageColorSampleCounts =
   props->sampledImageDepthSampleCounts =
   props->sampledImageStencilSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
   props->sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   props->storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   props->timestampComputeAndGraphics = false;
   /* GRAS_SU_POINT_MINMAX and the half width of GRAS_SU_MODE_CONTROL */
   props->lineWidthRange[0] = 1.0f;
   props->lineWidthRange[1] = 8.0f;
   props->lineWidthGranularity = 0.5f;
   /* the rasterizer has 4 bits below a pixel */
   props->subPixelPrecisionBits = 4;
   /* turned the other way */
   props->standardSampleLocations = false;
   /* as the OpenCL blob with a barrier */
   props->maxComputeWorkGroupInvocations = 256;
   for (uint32_t i = 0; i < 3; i++) {
      props->maxComputeWorkGroupSize[i] =
         MIN2(props->maxComputeWorkGroupSize[i], 256);
   }
}

static VkResult
dr_physical_device_init_kernel(struct dr_physical_device *pdev)
{
   struct vk_instance *instance = pdev->vk.instance;
   uint64_t val;

   if (dr_drm_get_param(pdev->fd, MSM_PARAM_GPU_ID, &val))
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                               "could not get the GPU ID");
   pdev->dev_id.gpu_id = val;

   if (dr_drm_get_param(pdev->fd, MSM_PARAM_CHIP_ID, &val))
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                               "could not get the chip ID");
   pdev->dev_id.chip_id = val;

   pdev->info = fd_dev_info_raw(&pdev->dev_id);
   /* doraji is for Adreno 3xx to 5xx (turnip has the later ones), the
    * generations it has a version of the API for
    */
   if (!pdev->info || !dr_api_version(pdev->info->chip))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   if (dr_drm_get_param(pdev->fd, MSM_PARAM_GMEM_SIZE, &val))
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                               "could not get the GMEM size");
   pdev->gmem_size = val;
   fd_dev_check_gmem_size(&pdev->dev_id, pdev->gmem_size);

   if (dr_drm_get_param(pdev->fd, MSM_PARAM_GMEM_BASE, &val))
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                               "could not get the GMEM base");
   pdev->gmem_base = val;

   pdev->priority_count =
      dr_drm_get_param(pdev->fd, MSM_PARAM_PRIORITIES, &val) ? 1 : MAX2(val, 1);

   /* 15 when the kernel does not say, as a5xx always had */
   if (dr_drm_get_param(pdev->fd, MSM_PARAM_HIGHEST_BANK_BIT, &val) ||
       val < 13 || val > 16)
      val = 15;
   pdev->highest_bank_bit = val;

   const char *fd_name = fd_dev_name(&pdev->dev_id);
   if (!strncmp(fd_name, "FD", 2))
      snprintf(pdev->name, sizeof(pdev->name), "Adreno (TM) %s",
               &fd_name[2]);
   else
      snprintf(pdev->name, sizeof(pdev->name), "%s", fd_name);

   pdev->heap_size = dr_system_heap_size();

   pdev->syncobj_type = vk_drm_syncobj_get_type(pdev->fd);
   pdev->sync_types[0] = &pdev->syncobj_type;
   if (!(pdev->syncobj_type.features & VK_SYNC_FEATURE_TIMELINE)) {
      pdev->timeline_type = vk_sync_timeline_get_type(&pdev->syncobj_type);
      pdev->sync_types[1] = &pdev->timeline_type.sync;
   }
   pdev->vk.supported_sync_types = pdev->sync_types;

   return VK_SUCCESS;
}

VkResult
dr_physical_device_try_create(struct vk_instance *vk_instance,
                              struct _drmDevice *drm_device,
                              struct vk_physical_device **out)
{
   struct dr_instance *instance =
      container_of(vk_instance, struct dr_instance, vk);
   VkResult result;

   if (!(drm_device->available_nodes & (1 << DRM_NODE_RENDER)))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   const char *path = drm_device->nodes[DRM_NODE_RENDER];
   int fd = open(path, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   drmVersionPtr version = drmGetVersion(fd);
   if (!version) {
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   /* 1.6 brought the syncobjs */
   bool supported = !strcmp(version->name, "msm") &&
                    version->version_major == 1 &&
                    version->version_minor >= 6;
   drmFreeVersion(version);
   if (!supported) {
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   struct dr_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      close(fd);
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pdev->fd = fd;
   snprintf(pdev->path, sizeof(pdev->path), "%s", path);

   struct stat st;
   if (!stat(path, &st))
      pdev->render_devid = st.st_rdev;
   if ((drm_device->available_nodes & (1 << DRM_NODE_PRIMARY)) &&
       !stat(drm_device->nodes[DRM_NODE_PRIMARY], &st)) {
      pdev->has_primary = true;
      pdev->primary_devid = st.st_rdev;
   }
   /* for the errors before vk_physical_device_init() */
   pdev->vk.instance = &instance->vk;

   result = dr_physical_device_init_kernel(pdev);
   if (result != VK_SUCCESS)
      goto fail;

   pdev->budget = vk_memory_budget_acquire(pdev->render_devid);
   if (!pdev->budget) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail;
   }

   const struct ir3_compiler_options ir3_options = {
      .disable_cache = true,
      .bindless_fb_read_descriptor = -1,
      .bindless_fb_read_slot = -1,
   };
   pdev->compiler =
      ir3_compiler_create(NULL, &pdev->dev_id, pdev->info, &ir3_options);
   if (!pdev->compiler) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "ir3 does not know the GPU");
      goto fail;
   }

   struct vk_device_extension_table extensions;
   struct vk_features features;
   struct vk_properties properties;

   dr_get_device_extensions(pdev, &extensions);
   dr_get_features(pdev, &features);
   dr_get_properties(pdev, &properties);
   if (pdev->info->chip == 3)
      dr_a3xx_limit_properties(&properties);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &dr_physical_device_entrypoints, true);

   const struct vk_sync_type *const *sync_types = pdev->vk.supported_sync_types;
   result = vk_physical_device_init(&pdev->vk, &instance->vk, &extensions,
                                    &features, &properties, &dispatch_table);
   if (result != VK_SUCCESS)
      goto fail;
   pdev->vk.supported_sync_types = sync_types;

   *out = &pdev->vk;
   return VK_SUCCESS;

fail:
   if (pdev->budget)
      vk_memory_budget_release(pdev->budget);
   if (pdev->compiler)
      ir3_compiler_destroy(pdev->compiler);
   close(fd);
   vk_free(&instance->vk.alloc, pdev);
   return result;
}

void
dr_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct dr_physical_device *pdev =
      container_of(vk_pdev, struct dr_physical_device, vk);

   vk_physical_device_finish(&pdev->vk);
   vk_memory_budget_release(pdev->budget);
   ir3_compiler_destroy(pdev->compiler);
   close(pdev->fd);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

/* the global priorities of the submit queues of the kernel, as turnip */
void
dr_physical_device_get_global_priorities(
   const struct dr_physical_device *pdev,
   VkQueueFamilyGlobalPriorityPropertiesKHR *props)
{
   static const VkQueueGlobalPriorityKHR prios[4][4] = {
      { VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR },
      { VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR, VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR },
      { VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR, VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR,
        VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR },
      { VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR, VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR,
        VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR,
        VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR },
   };
   const uint32_t count = CLAMP(pdev->priority_count, 1, 3);

   props->priorityCount = count;
   memcpy(props->priorities, prios[count - 1], count * sizeof(prios[0][0]));
}

VKAPI_ATTR void VKAPI_CALL
dr_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(dr_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties, pQueueFamilyPropertyCount);

   /* the second, of dispatches and transfers, which Vulkan 1.4 asks for
    * without hostImageCopy: of the one ring as well (as the turnip of a5xx)
    */
   static const VkQueueFlags flags[] = {
      VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
   };
   for (uint32_t i = 0; i < ARRAY_SIZE(flags); i++) {
      vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
         p->queueFamilyProperties = (VkQueueFamilyProperties) {
            .queueFlags = flags[i],
            .queueCount = i == 0 ? DR_GRAPHICS_QUEUES : 1,
            .timestampValidBits = pdev->info->chip == 3 ? 0 : 48,
            .minImageTransferGranularity = { 1, 1, 1 },
         };

         VkQueueFamilyGlobalPriorityPropertiesKHR *prio = vk_find_struct(
            p->pNext, QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR);
         if (prio)
            dr_physical_device_get_global_priorities(pdev, prio);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
dr_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(dr_physical_device, pdev, physicalDevice);
   VkPhysicalDeviceMemoryProperties *props =
      &pMemoryProperties->memoryProperties;

   /* the GPU shares the memory of the system: one heap, written combined */
   *props = (VkPhysicalDeviceMemoryProperties) {
      .memoryHeapCount = 1,
      .memoryHeaps[0] = {
         .size = pdev->heap_size,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      },
      .memoryTypeCount = 1,
      .memoryTypes[0] = {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = 0,
      },
   };

   VkPhysicalDeviceMemoryBudgetPropertiesEXT *budget =
      vk_find_struct(pMemoryProperties->pNext,
                     PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
   if (budget) {
      const uint64_t used = vk_memory_budget_used(pdev->budget, 0);
      /* at most 90% of what the system has free, as turnip */
      budget->heapBudget[0] = vk_physical_device_heap_budget_from_system(
         &pdev->vk, 0.9f, pdev->heap_size, used);
      budget->heapUsage[0] = used;
      for (unsigned i = 1; i < VK_MAX_MEMORY_HEAPS; i++)
         budget->heapBudget[i] = budget->heapUsage[i] = 0;
   }
}
