// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_asm.h"

namespace mlir::speir::spekernel::ime2 {

// ==================================================================
// Function implementations (four-stage pattern)
// ==================================================================

SPINE_FORCE_INLINE void _spe_mmt4d_repack_quantize_s8s8s8_m32n32k16_hp_rq_bias_clip(const void * lhs,
                                                                                    const void * rhs,
                                                                                    const void * bias,
                                                                                    const void * scale,
                                                                                    void *       out,
                                                                                    int64_t      out_stride_0,
                                                                                    int64_t      out_stride_1,
                                                                                    int64_t      kc,
                                                                                    int64_t      mr,
                                                                                    int64_t      nr,
                                                                                    int32_t      min,
                                                                                    int32_t      max) {
    __asm__ volatile(
        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PREPROCESS

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_COMPUTE

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_RQ

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_RQ

        : [out] "+r"(out)
        : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [scale] "r"(scale), [bias] "r"(bias),
          [min] "r"((int16_t) min), [max] "r"((int16_t) max), [nr] "r"(nr), [ldc] "r"(out_stride_1),
          [os0] "r"(out_stride_0)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_mmt4d_repack_quantize_s8s8s8_m32n32k16_hp_rq_bias_clip_inplaceadd(const void * lhs,
                                                                                               const void * rhs,
                                                                                               const void * bias,
                                                                                               const void * scale,
                                                                                               void *       out,
                                                                                               int64_t    out_stride_0,
                                                                                               int64_t    out_stride_1,
                                                                                               int64_t    kc,
                                                                                               int64_t    mr,
                                                                                               int64_t    nr,
                                                                                               _spe_fp16_ in_zp,
                                                                                               _spe_fp16_ in_scale,
                                                                                               _spe_fp16_ out_zp,
                                                                                               _spe_fp16_ out_scale,
                                                                                               _spe_fp16_ min_f,
                                                                                               _spe_fp16_ max_f) {
    __asm__ volatile(
        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PREPROCESS

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_COMPUTE

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_INPLACEADD

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_INPLACEADD

        : [out] "+r"(out)
        : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [out_zp] "f"(out_zp), [in_zp] "f"(in_zp),
          [out_scale] "f"(out_scale), [in_scale] "f"(in_scale), [scale] "r"(scale), [bias] "r"(bias),
          [min_f] "f"((_spe_fp16_) min_f), [max_f] "f"((_spe_fp16_) max_f), [nr] "r"(nr), [os0] "r"(out_stride_0)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_mmt4d_repack_s8s8f16_m32n32k16_hp(const void * lhs,
                                                               const void * rhs,
                                                               const void * bias,
                                                               const void * scale,
                                                               void *       out,
                                                               int64_t      kc,
                                                               int64_t      mr,
                                                               int64_t      nr) {
    __asm__ volatile(
        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PREPROCESS

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_COMPUTE

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_F16

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_F16

        : [out] "+r"(out)
        : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [scale] "r"(scale), [bias] "r"(bias), [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_mmt4d_repack_s8s8f16_m32n32k16_hp_inplaceadd(const void * lhs,
                                                                          const void * rhs,
                                                                          const void * bias,
                                                                          const void * scale,
                                                                          void *       out,
                                                                          int64_t      kc,
                                                                          int64_t      mr,
                                                                          int64_t      nr) {
    __asm__ volatile(
        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PREPROCESS

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_COMPUTE

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_F16_INPLACEADD

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_F16_INPLACEADD

        : [out] "+r"(out)
        : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [scale] "r"(scale), [bias] "r"(bias), [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_mmt4d_repack_s8s8f16_m32n32k16_hp_bias_clip(const void * lhs,
                                                                         const void * rhs,
                                                                         const void * bias,
                                                                         const void * scale,
                                                                         void *       out,
                                                                         int64_t      out_stride_0,
                                                                         int64_t      out_stride_1,
                                                                         int64_t      kc,
                                                                         int64_t      mr,
                                                                         int64_t      nr,
                                                                         _spe_fp16_   min_f,
                                                                         _spe_fp16_   max_f) {
    __asm__ volatile(
        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PREPROCESS

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_COMPUTE

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_BIAS_CLIP

        MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_BIAS_CLIP

        : [out] "+r"(out)
        : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [scale] "r"(scale), [bias] "r"(bias), [nr] "r"(nr),
          [ldc] "r"(out_stride_1), [os0] "r"(out_stride_0), [min_f] "f"(min_f), [max_f] "f"(max_f)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}
}  // namespace mlir::speir::spekernel::ime2
