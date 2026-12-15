# Copyright © 2026 hiru
# SPDX-License-Identifier: MIT

dr_entrypoints = custom_target(
  'dr_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['dr_entrypoints.h', 'dr_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'dr',
    '--device-prefix', 'dr_a3xx', '--device-prefix', 'dr_a4xx',
    '--device-prefix', 'dr_a5xx',
    vulkan_gen_beta_arg,
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

libdr_files = files(
  'dr_a3xx_cmd_buffer.c',
  'dr_a3xx_cmd_descriptors.c',
  'dr_a3xx_cmd_dispatch.c',
  'dr_a3xx_cmd_draw.c',
  'dr_a3xx_cmd_gmem.c',
  'dr_a3xx_cmd_meta.c',
  'dr_a3xx_formats.c',
  'dr_a3xx_image.c',
  'dr_a3xx_nir.c',
  'dr_a3xx_query.c',
  'dr_blit.c',
  'dr_bo.c',
  'dr_buffer.c',
  'dr_cmd_buffer.c',
  'dr_cmd_descriptors.c',
  'dr_cmd_dispatch.c',
  'dr_cmd_draw.c',
  'dr_cmd_gmem.c',
  'dr_lrz.c',
  'dr_cmd_clear.c',
  'dr_feedback.c',
  'dr_cmd_meta.c',
  'dr_cs.c',
  'dr_descriptor_set.c',
  'dr_device.c',
  'dr_drm.c',
  'dr_formats.c',
  'dr_hw.c',
  'dr_image.c',
  'dr_instance.c',
  'dr_memory.c',
  'dr_nir_lower_descriptors.c',
  'dr_physical_device.c',
  'dr_query.c',
  'dr_queue.c',
  'dr_sampler.c',
  'dr_shader.c',
  'dr_shader_blob.cpp',
)

libvulkan_doraji = shared_library(
  'vulkan_doraji',
  [libdr_files, dr_entrypoints, freedreno_xml_header_files, sha1_h],
  include_directories : [inc_include, inc_src, inc_freedreno],
  link_with : [libfreedreno_ir3, libfreedreno_layout],
  dependencies : [
    idep_libfreedreno_common,
    dep_libdrm,
    dep_dl,
    dep_m,
    dep_thread,
    dep_valgrind,
    idep_nir,
    idep_mesautil,
    idep_vulkan_util,
    idep_vulkan_runtime,
  ],
  c_args : [no_override_init_args, soong_compat_c_args],
  cpp_args : [soong_compat_c_args],
  gnu_symbol_visibility : 'hidden',
  link_args : [vulkan_icd_link_args, ld_args_bsymbolic, ld_args_gc_sections, ld_args_build_id],
  link_depends : vulkan_icd_link_depends,
  install : true,
)

if with_symbols_check
  test(
    'doraji symbols check',
    symbols_check,
    args : [
      '--lib', libvulkan_doraji,
      '--symbols-file', vulkan_icd_symbols,
      symbols_check_args,
    ],
    suite : ['freedreno'],
  )
endif

dr_icd_file_name = libname_prefix + 'vulkan_doraji.' + libname_suffix

doraji_icd = custom_target(
  'doraji_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'doraji_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.0', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', dr_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

_dr_dev_icdname = 'doraji_devenv_icd.@0@.json'.format(host_machine.cpu())
_dr_dev_icd = custom_target(
  'doraji_devenv_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : _dr_dev_icdname,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.0', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', dr_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', _dr_dev_icd.full_path())
