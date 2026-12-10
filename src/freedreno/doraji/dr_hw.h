/*
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 */

#ifndef DR_HW_H
#define DR_HW_H

#include "dr_common.h"

#include "dr_cs.h"

/* What is to be written out of the caches or dropped from them */
enum dr_flush {
   /* what the colour and depth caches (CCU) hold, written out */
   DR_FLUSH_CCU_COLOR = 1 << 0,
   DR_FLUSH_CCU_DEPTH = 1 << 1,
   /* and dropped, for another format in the same memory */
   DR_INVALIDATE_CCU_COLOR = 1 << 2,
   DR_INVALIDATE_CCU_DEPTH = 1 << 3,
   /* what the shaders wrote through UCHE written out */
   DR_FLUSH_CACHE = 1 << 4,
   /* UCHE dropped, for what the CP or the CCUs wrote */
   DR_INVALIDATE_CACHE = 1 << 5,
   DR_WAIT_FOR_IDLE = 1 << 6,
   DR_WAIT_FOR_ME = 1 << 7,

   DR_FLUSH_ALL = 0xff,
};

void dr_emit_event(struct dr_cs *cs, const struct dr_device *dev,
                   enum vgt_event_type event, bool timestamp);

void dr_emit_flushes(struct dr_cs *cs, const struct dr_device *dev,
                     enum dr_flush flushes);

void dr_emit_render_mode(struct dr_cs *cs, enum render_mode_cmd mode);

/* What a command stream begins with: nothing of the state of the GPU is
 * kept between the submits
 */
void dr_emit_init_hw(struct dr_cs *cs, const struct dr_device *dev);

/* The registers the 2D engine shares with the draws, back as
 * dr_emit_init_hw() has them
 */
void dr_emit_mode_cntl(struct dr_cs *cs, const struct dr_device *dev);

#endif /* DR_HW_H */
