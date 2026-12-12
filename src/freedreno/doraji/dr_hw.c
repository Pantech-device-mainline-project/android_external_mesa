/*
 * Copyright © 2016 Rob Clark <robclark@freedesktop.org>
 * Copyright © 2026 hiru
 * SPDX-License-Identifier: MIT
 *
 * The state of a5xx a command stream starts from, as the gallium driver
 * (fd5_emit_restore()) sets it up.
 */

#include "dr_hw.h"

#include "util/u_math.h"

#include "dr_bo.h"
#include "dr_device.h"
#include "dr_physical_device.h"

void
dr_emit_event(struct dr_cs *cs, const struct dr_device *dev,
              enum vgt_event_type event, bool timestamp)
{
   dr_cs_pkt7(cs, CP_EVENT_WRITE, timestamp ? 4 : 1);
   dr_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(event));
   if (timestamp) {
      dr_cs_emit_qw(cs, dr_global_iova(dev, event_dummy));
      dr_cs_emit(cs, 0);
   }
}

static void
dr_emit_cache_invalidate(struct dr_cs *cs)
{
   dr_cs_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN, 5);
   dr_cs_emit(cs, 0); /* UCHE_CACHE_INVALIDATE_MIN_LO */
   dr_cs_emit(cs, 0); /* UCHE_CACHE_INVALIDATE_MIN_HI */
   dr_cs_emit(cs, 0); /* UCHE_CACHE_INVALIDATE_MAX_LO */
   dr_cs_emit(cs, 0); /* UCHE_CACHE_INVALIDATE_MAX_HI */
   dr_cs_emit(cs, 0x12); /* UCHE_CACHE_INVALIDATE: all of it */
   dr_cs_wfi(cs);
}

void
dr_emit_flushes(struct dr_cs *cs, const struct dr_device *dev,
                enum dr_flush flushes)
{
   if (flushes & (DR_FLUSH_CCU_COLOR | DR_INVALIDATE_CCU_COLOR))
      dr_emit_event(cs, dev, PC_CCU_FLUSH_COLOR_TS, true);
   if (flushes & (DR_FLUSH_CCU_DEPTH | DR_INVALIDATE_CCU_DEPTH))
      dr_emit_event(cs, dev, PC_CCU_FLUSH_DEPTH_TS, true);
   if (flushes & DR_INVALIDATE_CCU_COLOR)
      dr_emit_event(cs, dev, PC_CCU_INVALIDATE_COLOR, false);
   if (flushes & DR_INVALIDATE_CCU_DEPTH)
      dr_emit_event(cs, dev, PC_CCU_INVALIDATE_DEPTH, false);
   /* UCHE_CACHE_INVALIDATE drops what the shaders wrote: it goes out first */
   if (flushes & DR_FLUSH_CACHE)
      dr_emit_event(cs, dev, CACHE_FLUSH_TS, true);
   if (flushes & (DR_FLUSH_CACHE | DR_INVALIDATE_CACHE))
      dr_emit_cache_invalidate(cs);
   else if (flushes & DR_WAIT_FOR_IDLE)
      dr_cs_wfi(cs);
   if (flushes & DR_WAIT_FOR_ME)
      dr_cs_pkt7(cs, CP_WAIT_FOR_ME, 0);
}

void
dr_emit_render_mode(struct dr_cs *cs, enum render_mode_cmd mode)
{
   dr_cs_pkt7(cs, CP_SET_RENDER_MODE, 5);
   dr_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(mode));
   dr_cs_emit(cs, 0); /* ADDR_LO */
   dr_cs_emit(cs, 0); /* ADDR_HI */
   dr_cs_emit(cs, COND(mode == GMEM, CP_SET_RENDER_MODE_3_GMEM_ENABLE) |
                     COND(mode == BINNING, CP_SET_RENDER_MODE_3_VSC_ENABLE));
   dr_cs_emit(cs, 0);
}

static uint32_t
dr_hbb(const struct dr_device *dev)
{
   return dev->pdev->highest_bank_bit - 13;
}

void
dr_emit_mode_cntl(struct dr_cs *cs, const struct dr_device *dev)
{
   const uint32_t hbb = dr_hbb(dev);

   dr_cs_reg(cs, REG_A5XX_RB_MODE_CNTL,
             0x40 | A5XX_RB_MODE_CNTL_HIGHESTBANKBIT(hbb));
   /* SSBO_CONSTS_ENABLE: the image descriptors to the shaders at c448 */
   dr_cs_reg(cs, REG_A5XX_SP_MODE_CNTL,
             A5XX_SP_MODE_CNTL_SSBO_CONSTS_ENABLE |
             A5XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE | 0x8);
   dr_cs_reg(cs, REG_A5XX_TPL1_MODE_CNTL,
             0x444 | A5XX_TPL1_MODE_CNTL_HIGHESTBANKBIT(hbb));
   dr_cs_reg(cs, REG_A5XX_HLSQ_MODE_CNTL,
             A5XX_HLSQ_MODE_CNTL_SSBO_CONSTS_ENABLE);
}

/* the workarounds the kernel sets in its hw_init, which these registers
 * would write over
 */
static bool
dr_rb_dp2_clock_gating_disabled(uint32_t gpu_id)
{
   switch (gpu_id) {
   case 505:
   case 506:
   case 508:
   case 509:
   case 512:
      return true;
   default:
      return false;
   }
}

static bool
dr_lm_load_kill_disabled(uint32_t gpu_id)
{
   return dr_rb_dp2_clock_gating_disabled(gpu_id) || gpu_id == 540;
}

static uint32_t
dr_sp_dbg_eco_cntl(uint32_t gpu_id)
{
   return gpu_id == 510 || gpu_id == 530 ? 0x40000800 : 0x00000800;
}

static void
dr_emit_zeros(struct dr_cs *cs, uint32_t reg, uint32_t count)
{
   dr_cs_pkt4(cs, reg, count);
   for (uint32_t i = 0; i < count; i++)
      dr_cs_emit(cs, 0);
}

void
dr_emit_init_hw(struct dr_cs *cs, const struct dr_device *dev)
{
   const uint32_t gpu_id = dev->pdev->dev_id.gpu_id;

   dr_emit_render_mode(cs, BYPASS);

   /* nothing of what the caches hold is of this stream */
   dr_emit_flushes(cs, dev, DR_FLUSH_ALL & ~DR_WAIT_FOR_ME);

   /* the CCU as the copies and what is drawn in memory have it: another
    * context may have left it as it is for GMEM, and the 2D engine writes
    * other texels than it was given then
    */
   dr_cs_reg(cs, REG_A5XX_RB_CCU_CNTL,
             A5XX_RB_CCU_CNTL_COLOR_OFFSET(32 * dev->pdev->info->num_sp_cores));

   dr_cs_reg(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 0xfffff);
   dr_cs_reg(cs, REG_A5XX_PC_RESTART_INDEX, 0xffffffff);
   dr_cs_reg(cs, REG_A5XX_PC_RASTER_CNTL, 0x12);

   dr_cs_pkt4(cs, REG_A5XX_GRAS_SU_POINT_MINMAX, 2);
   dr_cs_emit(cs, A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
                     A5XX_GRAS_SU_POINT_MINMAX_MAX(4092.0f));
   dr_cs_emit(cs, A5XX_GRAS_SU_POINT_SIZE(0.5f));

   dr_cs_reg(cs, REG_A5XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_SP_VS_CONFIG_MAX_CONST, 0);
   dr_cs_reg(cs, REG_A5XX_SP_FS_CONFIG_MAX_CONST, 0);
   dr_emit_zeros(cs, REG_A5XX_UNKNOWN_E292, 2);

   dr_cs_reg(cs, REG_A5XX_RB_DBG_ECO_CNTL,
             0x00100000 | COND(dr_rb_dp2_clock_gating_disabled(gpu_id), BIT(9)));
   dr_cs_reg(cs, REG_A5XX_VFD_MODE_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_PC_MODE_CNTL, 0x1f);

   dr_emit_mode_cntl(cs, dev);

   dr_cs_reg(cs, REG_A5XX_SP_DBG_ECO_CNTL, dr_sp_dbg_eco_cntl(gpu_id));
   if (gpu_id == 540)
      dr_cs_reg(cs, REG_A5XX_HLSQ_DBG_ECO_CNTL, 0);

   dr_cs_pkt4(cs, REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, 2);
   dr_cs_emit(cs, 0x80);
   dr_cs_emit(cs, 0);

   /* LMLOADKILLDIS in kgsl */
   dr_cs_reg(cs, REG_A5XX_VPC_DBG_ECO_CNTL,
             A5XX_VPC_DBG_ECO_CNTL_ALLFLATOPTDIS |
             COND(dr_lm_load_kill_disabled(gpu_id), BIT(23)));
   dr_cs_reg(cs, REG_A5XX_VPC_MODE_CNTL, 0);

   dr_cs_pkt7(cs, CP_SET_DRAW_STATE, 3);
   dr_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                     CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                     CP_SET_DRAW_STATE__0_GROUP_ID(0));
   dr_cs_emit(cs, 0);
   dr_cs_emit(cs, 0);

   dr_cs_reg(cs, REG_A5XX_GRAS_SC_BIN_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_VPC_FS_PRIMITIVEID_CNTL, 0xff);
   dr_cs_reg(cs, REG_A5XX_VPC_SO_OVERRIDE, A5XX_VPC_SO_OVERRIDE_SO_DISABLE);
   dr_emit_zeros(cs, REG_A5XX_VPC_SO_BUFFER_BASE(0), 3);
   dr_emit_zeros(cs, REG_A5XX_VPC_SO_FLUSH_BASE(0), 2);
   dr_cs_reg(cs, REG_A5XX_PC_GS_PARAM, 0);
   dr_cs_reg(cs, REG_A5XX_PC_HS_PARAM, 0);
   dr_cs_reg(cs, REG_A5XX_TPL1_TP_FS_ROTATION_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_GRAS_CL_ARRAY_SIZE, 0);
   dr_cs_reg(cs, REG_A5XX_GRAS_SU_LAYERED, 0);
   dr_cs_reg(cs, REG_A5XX_VPC_SO_BUF_CNTL, 0);
   dr_cs_reg(cs, REG_A5XX_VPC_SO_BUFFER_OFFSET(0), 0);
   dr_cs_reg(cs, REG_A5XX_PC_GS_LAYERED, 0);
   dr_cs_reg(cs, REG_A5XX_UNKNOWN_E5AB, 0);
   dr_cs_reg(cs, REG_A5XX_UNKNOWN_E5C2, 0);
   dr_emit_zeros(cs, REG_A5XX_VPC_SO_BUFFER_BASE(1), 3);
   dr_emit_zeros(cs, REG_A5XX_VPC_SO_BUFFER_OFFSET(1), 6);
   dr_emit_zeros(cs, REG_A5XX_VPC_SO_BUFFER_OFFSET(2), 6);
   dr_emit_zeros(cs, REG_A5XX_VPC_SO_BUFFER_OFFSET(3), 3);
   dr_cs_reg(cs, REG_A5XX_UNKNOWN_E5DB, 0);
   dr_cs_reg(cs, REG_A5XX_SP_HS_CTRL_REG0, 0);
   dr_cs_reg(cs, REG_A5XX_SP_GS_CTRL_REG0, 0);
   dr_emit_zeros(cs, REG_A5XX_TPL1_VS_TEX_COUNT, 4);
   dr_emit_zeros(cs, REG_A5XX_TPL1_FS_TEX_COUNT, 2);
   dr_emit_zeros(cs, REG_A5XX_UNKNOWN_E7C0, 3);
   dr_emit_zeros(cs, REG_A5XX_UNKNOWN_E7C5, 3);
   dr_emit_zeros(cs, REG_A5XX_UNKNOWN_E7CA, 3);
   dr_emit_zeros(cs, REG_A5XX_UNKNOWN_E7CF, 3);
   dr_emit_zeros(cs, REG_A5XX_UNKNOWN_E7D4, 3);
   dr_emit_zeros(cs, REG_A5XX_UNKNOWN_E7D9, 3);
   dr_cs_reg(cs, REG_A5XX_RB_CLEAR_CNTL, 0);
}
