// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_reduce_avg_nc_f32_f32_clip(const void * in,
                                                        void *       out,
                                                        int64_t      channels,
                                                        int64_t      kernel_elements,
                                                        int64_t      in_stride,
                                                        float        scale,
                                                        float        min,
                                                        float        max) {
    __asm__ volatile(
        "L_CHANNEL%=:                                         \n\t"
        "addi                   t2, %[ksize], 0               \n\t"
        "vsetvli                t0, %[csize], e32, m4, tu, mu \n\t"
        "vxor.vv                v24, v24, v24                 \n\t"
        "addi                   a1, %[in], 0                  \n\t"

        "L_ELEMENTS%=:                                        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "vle32.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[is0]                \n\t"
        "vfadd.vv               v24, v24, v0                  \n\t"
        "bnez                   t2, L_ELEMENTS%=              \n\t"

        "SAVING%=:                                            \n\t"
        "vsetvli                t0, %[csize], e32, m4, tu, mu \n\t"
        "sub                    %[csize], %[csize], t0        \n\t"
        "vfmul.vf               v24, v24, %[scale]            \n\t"
        "vfmax.vf               v24, v24, %[min]              \n\t"
        "vfmin.vf               v24, v24, %[max]              \n\t"
        "vse32.v                v24, (%[out])                 \n\t"
        "sh2add                 %[out], t0, %[out]            \n\t"
        "sh2add                 %[in], t0, %[in]              \n\t"
        "bnez                   %[csize], L_CHANNEL%=         \n\t"

        "END%=:                                               \n\t"

        : [in] "+r"(in), [out] "+r"(out), [csize] "+r"(channels)
        : [ksize] "r"(kernel_elements), [is0] "r"(in_stride), [scale] "f"(scale), [min] "f"(min), [max] "f"(max)
        : "cc", "t0", "t2", "a1");
}

SPINE_FORCE_INLINE void _spe_reduce_avg_nc_f16_f16_clip(const void * in,
                                                        void *       out,
                                                        int64_t      channels,
                                                        int64_t      kernel_elements,
                                                        int64_t      in_stride,
                                                        float        scale,
                                                        float        min,
                                                        float        max) {
    __asm__ volatile(
        "L_CHANNEL%=:                                         \n\t"
        "addi                   t2, %[ksize], 0               \n\t"
        "vsetvli                t0, %[csize], e32, m8, tu, mu \n\t"
        "vxor.vv                v24, v24, v24                 \n\t"
        "vsetvli                t0, %[csize], e16, m4, tu, mu \n\t"
        "addi                   a1, %[in], 0                  \n\t"

        "L_ELEMENTS%=:                                        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "vle16.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[is0]                \n\t"
        "vfwadd.wv              v24, v24, v0                  \n\t"
        "bnez                   t2, L_ELEMENTS%=              \n\t"

        "SAVING%=:                                            \n\t"
        "vsetvli                t0, %[csize], e32, m8, tu, mu \n\t"
        "vfmul.vf               v24, v24, %[scale]            \n\t"
        "vfmax.vf               v24, v24, %[min]              \n\t"
        "vfmin.vf               v24, v24, %[max]              \n\t"
        "vsetvli                t0, %[csize], e16, m4, tu, mu \n\t"
        "sub                    %[csize], %[csize], t0        \n\t"
        "vfncvt.f.f.w           v16, v24                      \n\t"
        "vse16.v                v16, (%[out])                 \n\t"
        "sh1add                 %[out], t0, %[out]            \n\t"
        "sh1add                 %[in], t0, %[in]              \n\t"
        "bnez                   %[csize], L_CHANNEL%=         \n\t"

        "END%=:                                               \n\t"

        : [in] "+r"(in), [out] "+r"(out), [csize] "+r"(channels)
        : [ksize] "r"(kernel_elements), [is0] "r"(in_stride), [scale] "f"(scale), [min] "f"(min), [max] "f"(max)
        : "cc", "t0", "t2", "a1");
}

}  // namespace mlir::speir::spekernel::rvv
