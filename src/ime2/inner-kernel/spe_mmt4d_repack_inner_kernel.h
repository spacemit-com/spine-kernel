// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_repack_asm.h"

SPINE_FORCE_INLINE void _spe_mmt4d_repack_f16f16f16_m16n32k8_bias_clip(const void * lhs,
                                                                       const void * rhs,
                                                                       const void * bias,
                                                                       void *       out,
                                                                       int64_t      out_stride_0,
                                                                       int64_t      out_stride_1,
                                                                       int64_t      kc,
                                                                       int64_t      mr,
                                                                       int64_t      nr,
                                                                       float        min_f,
                                                                       float        max_f) {
    __asm__ volatile(
        // clang-format off
            MMT4D_REPACK_F16_M16N32K8_PREPROCESS

            MMT4D_REPACK_F16_M16N32K8_COMPUTE

            MMT4D_REPACK_F16_M16N32K8_ADD_BIAS_MINMAXCLIP

            MMT4D_REPACK_F16_M16N32K8_STORE
        // clang-format on
        : [out] "+r"(out), [kc] "+r"(kc)
        : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [bias] "r"(bias), [min_f] "f"(min_f), [max_f] "f"(max_f),
          [nr] "r"(nr), [os1] "r"(out_stride_1), [os0] "r"(out_stride_0)
        : "memory", "cc", "t0", "t1", "s1", "s2", "s3", "s4", "s5", "s6");
}

SPINE_FORCE_INLINE void _spe_mmt4d_repack_f16f16f16_m16n32k8_bias_clip_inplaceadd(const void * lhs,
                                                                                   const void * rhs,
                                                                                   const void * bias,
                                                                                   void *       out,
                                                                                   int64_t      out_stride_0,
                                                                                   int64_t      out_stride_1,
                                                                                   int64_t      kc,
                                                                                   int64_t      mr,
                                                                                   int64_t      nr,
                                                                                   float        min_f,
                                                                                   float        max_f) {
    __asm__ volatile(
        // clang-format off
            MMT4D_REPACK_F16_M16N32K8_PREPROCESS

            MMT4D_REPACK_F16_M16N32K8_COMPUTE

            MMT4D_REPACK_F16_M16N32K8_ADD_BIAS_MINMAXCLIP_INPLACE_ADD

            MMT4D_REPACK_F16_M16N32K8_STORE
        // clang-format on
        : [out] "+r"(out), [kc] "+r"(kc)
        : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [bias] "r"(bias), [min_f] "f"(min_f), [max_f] "f"(max_f),
          [nr] "r"(nr), [os1] "r"(out_stride_1), [os0] "r"(out_stride_0)
        : "memory", "cc", "t0", "t1", "s1", "s2", "s3", "s4", "s5", "s6");
}
