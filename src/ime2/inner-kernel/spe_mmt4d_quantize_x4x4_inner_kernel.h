// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x4x4_asm.h"

namespace mlir::speir::spekernel::ime2 {

struct alignas(8) mmt4d_quantize_x4x4_i32_params_t {
    const void * lhs;
    const void * rhs;
    const void * group_dequant_multiplier;
    const void * cols_sum;
    const void * rows_sum;
    const void * bias;
    void *       out;
    int64_t      kc;
    int64_t      lhs_k_stride;
    int64_t      rhs_k_stride;
    int64_t      scale_k_stride;
    int64_t      cols_k_stride;
    int64_t      rows_k_stride;
    int64_t      out_row_stride;
    int32_t      output_zero_point;
    int32_t      output_min;
    int32_t      output_max;
};

static_assert(offsetof(mmt4d_quantize_x4x4_i32_params_t, lhs) == 0);
static_assert(offsetof(mmt4d_quantize_x4x4_i32_params_t, out) == 48);
static_assert(offsetof(mmt4d_quantize_x4x4_i32_params_t, kc) == 56);
static_assert(offsetof(mmt4d_quantize_x4x4_i32_params_t, out_row_stride) == 104);
static_assert(offsetof(mmt4d_quantize_x4x4_i32_params_t, output_zero_point) == 112);
static_assert(sizeof(mmt4d_quantize_x4x4_i32_params_t) == 128);

// s1-s3 hold K strides in the loop and are reused for output quantization
// parameters in the epilogue; all asm-written scalar registers are clobbered.
#define MMT4D_QUANTIZE_X4X4_I32_CLOBBERS                                                                            \
    "memory", "cc", "t0", "t1", "t2", "t3", "t6", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2",             \
        "s3", "s4", "s5", "s6"

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s4s4s32_m16n16k32_full(const mmt4d_quantize_x4x4_i32_params_t * params,
                                                                   float rq_multiplier,
                                                                   float clip_min,
                                                                   float clip_max) {
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_I32_PREPROCESS_M16N16K32 MMT4D_QUANTIZE_X4X4_I32_KLOOP("smt.vmadot")
                         MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE_M16N16
                     :
                     : [params] "r"(params), [rq] "f"(rq_multiplier), [clip_min] "f"(clip_min), [clip_max] "f"(clip_max)
                     : MMT4D_QUANTIZE_X4X4_I32_CLOBBERS);
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u4s4s32_m16n16k32_full(const mmt4d_quantize_x4x4_i32_params_t * params,
                                                                   float rq_multiplier,
                                                                   float clip_min,
                                                                   float clip_max) {
    __asm__ volatile(MMT4D_QUANTIZE_X4X4_I32_PREPROCESS_M16N16K32 MMT4D_QUANTIZE_X4X4_I32_KLOOP("smt.vmadotus")
                         MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE_M16N16
                     :
                     : [params] "r"(params), [rq] "f"(rq_multiplier), [clip_min] "f"(clip_min), [clip_max] "f"(clip_max)
                     : MMT4D_QUANTIZE_X4X4_I32_CLOBBERS);
}

#undef MMT4D_QUANTIZE_X4X4_I32_CLOBBERS

}  // namespace mlir::speir::spekernel::ime2
