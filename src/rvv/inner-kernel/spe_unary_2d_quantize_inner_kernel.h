// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void spe_unary_2d_quantize_prelu_s8s8_generic(int8_t *&      in_ptr,
                                                                 int8_t *&      out_ptr,
                                                                 const float *& alpha,
                                                                 int64_t &      n,
                                                                 int64_t &      c,
                                                                 int32_t        in_zero_point,
                                                                 int32_t        out_zero_point,
                                                                 float          in_scale,
                                                                 float          out_scale,
                                                                 int64_t        in_stride0,
                                                                 int64_t        out_stride0) {
    __asm__ volatile(
        "LOOP_C%=:                                                   \n\t"
        "mv                     t3, %[n]                             \n\t"
        "mv                     a1, %[src]                           \n\t"
        "mv                     s1, %[dst]                           \n\t"

        "vsetvli                t1, %[channels], e32, m4, tu, mu 		 \n\t"
        "sub                    %[channels], %[channels], t1 				 \n\t"
        "vle32.v                v4, (%[alpha])                       \n\t"
        "sh2add                 %[alpha], t1, %[alpha]               \n\t"

        "add                    %[src], %[src], t1                   \n\t"
        "add                    %[dst], %[dst], t1                   \n\t"

        "LOOP_N%=:                                                   \n\t"

        "vsetvli                t0, t1, e8, m1, tu, mu               \n\t"
        "vle8.v                 v8, (a1)                             \n\t"
        "add                    a1, a1, %[is0]                       \n\t"
        "vwsub.vx               v16, v8, %[izp]                      \n\t"

        "vsetvli                t0, t1, e16, m2, tu, mu              \n\t"
        "vfwcvt.f.x.v           v24, v16                             \n\t"

        "vsetvli                t0, t1, e32, m4, tu, mu              \n\t"
        "vfmul.vf               v24, v24, %[iscale]                  \n\t"
        "vmflt.vf               v0, v24, %[zero]                     \n\t"
        "vfmul.vv               v24, v24, v4, v0.t                   \n\t"
        "vfmul.vf               v24, v24, %[oscale]                  \n\t"

        "vsetvli                t0, t1, e16, m2, tu, mu              \n\t"
        "vfncvt.x.f.w           v24, v24                             \n\t"
        "vsadd.vx               v24, v24, %[ozp]                     \n\t"

        "vsetvli                t0, t1, e8, m1, tu, mu               \n\t"
        "vnclip.wx              v24, v24, zero                       \n\t"
        "vse8.v                 v24, (s1)                            \n\t"
        "add                    s1, s1, %[os0]                       \n\t"

        "addi                   t3, t3, -1                           \n\t"
        "bnez                   t3, LOOP_N%=                         \n\t"
        "bnez                   %[channels], LOOP_C%=                \n\t"

        : [src] "+r"(in_ptr), [dst] "+r"(out_ptr), [alpha] "+r"(alpha), [channels] "+r"(c)
        : [izp] "r"(in_zero_point), [ozp] "r"(out_zero_point), [iscale] "f"(in_scale),
          [oscale] "f"(1.0f / out_scale), [is0] "r"(in_stride0), [os0] "r"(out_stride0), [n] "r"(n),
          [zero] "f"(0.0f)
        : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "s1");
}

}  // namespace mlir::speir::spekernel::rvv
