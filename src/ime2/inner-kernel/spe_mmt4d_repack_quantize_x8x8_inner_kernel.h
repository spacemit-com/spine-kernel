// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_asm.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_mmt4d_repack_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_inplaceadd_clip(
    const void * lhs,
    const void * rhs,
    const void * col_sum,
    const void * bias,
    const void * row_sum,
    const void * scale,
    void *       out,
    int64_t      out_stride_0,
    int64_t      kc,
    int64_t      mr,
    int64_t      nr,
    float        min_f,
    float        max_f,
    float        rhs_scale_mul_out_scale,
    float        f32_tail_zp,
    float        out_scale) {

    __asm__ volatile(
      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE

      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_INPLACEADD_REPACK

      MMT4D_REPACK_QUANTIZE_X8X8_STORE_S8_M16N32_TWO_ROWS
        : [mr] "+r"(mr)
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [scale] "r"(scale), [out] "r"(out), [os0] "r"(out_stride_0),
          [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [min_f] "f"(min_f), [max_f] "f"(max_f),
          [nr] "r"(nr), [tail_zp] "f"(f32_tail_zp), [out_scale] "f"(out_scale),
          [rhs_out_scale] "f"(rhs_scale_mul_out_scale)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_mmt4d_repack_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip(const void * lhs,
                                                                                             const void * rhs,
                                                                                             const void * col_sum,
                                                                                             const void * bias,
                                                                                             const void * row_sum,
                                                                                             const void * scale,
                                                                                             void *       out,
                                                                                             int64_t      out_stride_0,
                                                                                             int64_t      out_stride_1,
                                                                                             int64_t      kc,
                                                                                             int64_t      mr,
                                                                                             int64_t      nr,
                                                                                             int16_t      out_zp,
                                                                                             int32_t      min,
                                                                                             int32_t      max) {
    (void)out_stride_1;

    __asm__ volatile(
      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE

      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_RQ_REPACK

      MMT4D_REPACK_QUANTIZE_X8X8_STORE_S8_M16N32_TWO_ROWS
        : [mr] "+r"(mr)
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [zp] "r"(out_zp), [scale] "r"(scale), [out] "r"(out),
          [os0] "r"(out_stride_0), [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [min] "r"(min),
          [max] "r"(max), [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_mmt4d_repack_quantize_s8s8f32_m16n32k16_dq_col_row_sum_bias_clip(const void * lhs,
                                                                                              const void * rhs,
                                                                                              const void * col_sum,
                                                                                              const void * bias,
                                                                                              const void * row_sum,
                                                                                              const void * scale,
                                                                                              void *       out,
                                                                                              int64_t      out_stride_0,
                                                                                              int64_t      out_stride_1,
                                                                                              int64_t      kc,
                                                                                              int64_t      mr,
                                                                                              int64_t      nr,
                                                                                              float        min,
                                                                                              float        max) {
    (void)out_stride_1;

    __asm__ volatile(
      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE

      MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ_REPACK

      MMT4D_REPACK_QUANTIZE_X8X8_STORE_S32_M16N32_TWO_ROWS
        : [mr] "+r"(mr)
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [scale] "r"(scale), [out] "r"(out), [os0] "r"(out_stride_0),
          [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [min_f] "f"(min), [max_f] "f"(max),
          [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

}  // namespace mlir::speir::spekernel::ime2

