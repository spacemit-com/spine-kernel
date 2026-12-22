// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x8x4_asm.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s4s8_m16n32k16_dq_col_sum_bias_clip_rq(
    const void * lhs,
    const void * rhs,
    const void * col_sum,
    const void * bias,
    const void * scale,
    void *       out,
    int64_t      out_stride,
    int64_t      kc,
    int64_t      mr,
    int64_t      nr,
    int32_t      out_zp,
    float        min_f,
    float        max_f,
    float        rq_multiplier) {
    constexpr int32_t min_s8 = -128;
    constexpr int32_t max_s8 = 127;

    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_X8X4_S16x32x16_STAGE_PREPROCESS

        MMT4D_QUANTIZE_X8X4_S16x32x16_STAGE_COMPUTE

        MMT4D_QUANTIZE_X8X4_S16x32x16_STAGE_POSTPROCESS_RQ

        MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32
        : [mr] "+r"(mr)
        : [a] "r"(lhs), [b] "r"(rhs), [col_sum] "r"(col_sum), [bias] "r"(bias), [scale] "r"(scale), [out] "r"(out),
          [os0] "r"(out_stride), [kc] "r"(kc), [nr] "r"(nr), [zp] "r"(out_zp), [min] "r"(min_s8), [max] "r"(max_s8),
          [min_f] "f"(min_f), [max_f] "f"(max_f), [out_scale] "f"(rq_multiplier)
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "s1", "s2", "s3");
    // clang-format on
}

}  // namespace mlir::speir::spekernel::ime2
