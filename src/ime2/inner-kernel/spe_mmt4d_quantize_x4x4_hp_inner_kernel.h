// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x4x4_hp_asm.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_x4x4_hp_m32n32k32_kloop(const void * lhs,
                                                                    const void * rhs,
                                                                    const void * group_dequant_multiplier,
                                                                    void *       accumulator,
                                                                    int64_t      kc,
                                                                    int64_t      scale_k_stride) {
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_HP_PREPROCESS_M32N32K32 MMT4D_QUANTIZE_X4X4_HP_COMPUTE_K32_LOOP("smt.vmadot.hp")
                         MMT4D_QUANTIZE_X4X4_HP_STORE_ACC_M32N32

                     :
                     : [a] "r"(lhs), [b] "r"(rhs), [scale] "r"(group_dequant_multiplier), [acc] "r"(accumulator),
                       [kc] "r"(kc), [scale_ks] "r"(scale_k_stride)
                     : "memory", "cc", "t0", "t2", "a1", "a2", "a3", "a4", "s1");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_x4x4_hp_m32n32k32_full(const void * lhs,
                                                                   const void * rhs,
                                                                   const void * group_dequant_multiplier,
                                                                   const void * bias,
                                                                   void *       out,
                                                                   int64_t      out_row_stride,
                                                                   int64_t      kc,
                                                                   int64_t      scale_k_stride,
                                                                   float        rq_multiplier,
                                                                   int32_t      output_zero_point,
                                                                   float        clip_min,
                                                                   float        clip_max) {
    constexpr int32_t x4_min = -8;
    constexpr int32_t x4_max = 7;
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_HP_PREPROCESS_M32N32K32 MMT4D_QUANTIZE_X4X4_HP_COMPUTE_K32_LOOP("smt.vmadot.hp")
                         MMT4D_QUANTIZE_X4X4_HP_FULL_TILE_EPILOGUE_STORE
                     :
                     : [a] "r"(lhs), [b] "r"(rhs), [scale] "r"(group_dequant_multiplier), [bias] "r"(bias),
                       [out] "r"(out), [out_rs] "r"(out_row_stride), [kc] "r"(kc), [scale_ks] "r"(scale_k_stride),
                       [rq] "f"(rq_multiplier), [out_zp] "r"(output_zero_point), [clip_min] "f"(clip_min),
                       [clip_max] "f"(clip_max), [x4_min] "r"(x4_min), [x4_max] "r"(x4_max)
                     : "memory", "cc", "t0", "t2", "a1", "a2", "a3", "a4", "s1", "s2");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_x4x4_hp_n32_m32_loop(const void * lhs,
                                                                 const void * rhs,
                                                                 const void * group_dequant_multiplier,
                                                                 const void * bias,
                                                                 void *       out,
                                                                 int64_t      lhs_block_stride,
                                                                 int64_t      out_block_stride,
                                                                 int64_t      out_row_stride,
                                                                 int64_t      m_blocks,
                                                                 int64_t      kc,
                                                                 int64_t      scale_k_stride,
                                                                 float        rq_multiplier,
                                                                 int32_t      output_zero_point,
                                                                 float        clip_min,
                                                                 float        clip_max) {
    constexpr int32_t x4_min = -8;
    constexpr int32_t x4_max = 7;
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_HP_MLOOP_PREPROCESS MMT4D_QUANTIZE_X4X4_HP_COMPUTE_K32_LOOP("smt.vmadot.hp")
                         MMT4D_QUANTIZE_X4X4_HP_MLOOP_EPILOGUE_STORE
                     :
                     : [a] "r"(lhs), [b] "r"(rhs), [scale] "r"(group_dequant_multiplier), [bias] "r"(bias),
                       [out] "r"(out), [lhs_bs] "r"(lhs_block_stride), [out_bs] "r"(out_block_stride),
                       [out_rs] "r"(out_row_stride), [mc] "r"(m_blocks), [kc] "r"(kc), [scale_ks] "r"(scale_k_stride),
                       [rq] "f"(rq_multiplier), [out_zp] "r"(output_zero_point), [clip_min] "f"(clip_min),
                       [clip_max] "f"(clip_max), [x4_min] "r"(x4_min), [x4_max] "r"(x4_max)
                     : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "a4", "s1", "s2");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u4s4u4_hp_m32n32k32_kloop(const void * lhs,
                                                                      const void * rhs,
                                                                      const void * group_dequant_multiplier,
                                                                      void *       accumulator,
                                                                      int64_t      kc,
                                                                      int64_t      scale_k_stride) {
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_HP_PREPROCESS_M32N32K32 MMT4D_QUANTIZE_X4X4_HP_COMPUTE_K32_LOOP("smt.vmadotus.hp")
                         MMT4D_QUANTIZE_X4X4_HP_STORE_ACC_M32N32

                     :
                     : [a] "r"(lhs), [b] "r"(rhs), [scale] "r"(group_dequant_multiplier), [acc] "r"(accumulator),
                       [kc] "r"(kc), [scale_ks] "r"(scale_k_stride)
                     : "memory", "cc", "t0", "t2", "a1", "a2", "a3", "a4", "s1");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u4s4u4_hp_m32n32k32_full(const void * lhs,
                                                                     const void * rhs,
                                                                     const void * group_dequant_multiplier,
                                                                     const void * bias,
                                                                     void *       out,
                                                                     int64_t      out_row_stride,
                                                                     int64_t      kc,
                                                                     int64_t      scale_k_stride,
                                                                     float        rq_multiplier,
                                                                     int32_t      output_zero_point,
                                                                     float        clip_min,
                                                                     float        clip_max) {
    constexpr int32_t x4_min = 0;
    constexpr int32_t x4_max = 15;
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_HP_PREPROCESS_M32N32K32 MMT4D_QUANTIZE_X4X4_HP_COMPUTE_K32_LOOP("smt.vmadotus.hp")
                         MMT4D_QUANTIZE_X4X4_HP_FULL_TILE_EPILOGUE_STORE
                     :
                     : [a] "r"(lhs), [b] "r"(rhs), [scale] "r"(group_dequant_multiplier), [bias] "r"(bias),
                       [out] "r"(out), [out_rs] "r"(out_row_stride), [kc] "r"(kc), [scale_ks] "r"(scale_k_stride),
                       [rq] "f"(rq_multiplier), [out_zp] "r"(output_zero_point), [clip_min] "f"(clip_min),
                       [clip_max] "f"(clip_max), [x4_min] "r"(x4_min), [x4_max] "r"(x4_max)
                     : "memory", "cc", "t0", "t2", "a1", "a2", "a3", "a4", "s1", "s2");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u4s4u4_hp_n32_m32_loop(const void * lhs,
                                                                   const void * rhs,
                                                                   const void * group_dequant_multiplier,
                                                                   const void * bias,
                                                                   void *       out,
                                                                   int64_t      lhs_block_stride,
                                                                   int64_t      out_block_stride,
                                                                   int64_t      out_row_stride,
                                                                   int64_t      m_blocks,
                                                                   int64_t      kc,
                                                                   int64_t      scale_k_stride,
                                                                   float        rq_multiplier,
                                                                   int32_t      output_zero_point,
                                                                   float        clip_min,
                                                                   float        clip_max) {
    constexpr int32_t x4_min = 0;
    constexpr int32_t x4_max = 15;
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_HP_MLOOP_PREPROCESS MMT4D_QUANTIZE_X4X4_HP_COMPUTE_K32_LOOP("smt.vmadotus.hp")
                         MMT4D_QUANTIZE_X4X4_HP_MLOOP_EPILOGUE_STORE
                     :
                     : [a] "r"(lhs), [b] "r"(rhs), [scale] "r"(group_dequant_multiplier), [bias] "r"(bias),
                       [out] "r"(out), [lhs_bs] "r"(lhs_block_stride), [out_bs] "r"(out_block_stride),
                       [out_rs] "r"(out_row_stride), [mc] "r"(m_blocks), [kc] "r"(kc), [scale_ks] "r"(scale_k_stride),
                       [rq] "f"(rq_multiplier), [out_zp] "r"(output_zero_point), [clip_min] "f"(clip_min),
                       [clip_max] "f"(clip_max), [x4_min] "r"(x4_min), [x4_max] "r"(x4_max)
                     : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "a4", "s1", "s2");
}

}  // namespace mlir::speir::spekernel::ime2
