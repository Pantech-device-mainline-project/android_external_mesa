/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

/* The variants of ir3 in blobs, which only its C++ reads and writes */

#include "ir3/ir3_compiler.h"
#include "ir3/ir3_shader.h"

/* as dr_shader.h has them */
extern "C" {
void dr_variant_write(struct blob *blob, const struct ir3_shader_variant *v);
struct ir3_shader_variant *dr_variant_read(struct blob_reader *blob,
                                           struct ir3_compiler *compiler);

void
dr_variant_write(struct blob *blob, const struct ir3_shader_variant *v)
{
   ir3_blob_write writer(blob);
   writer.variant(v);
}

struct ir3_shader_variant *
dr_variant_read(struct blob_reader *blob, struct ir3_compiler *compiler)
{
   ir3_blob_read reader(blob, compiler);
   const struct ir3_shader_variant *v = NULL;
   reader.variant(v);
   return (struct ir3_shader_variant *)v;
}

} /* extern "C" */
