// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

// CN layout: input [C, N] with contiguous N. Vectorize along N, reduce along C.
// Writes n_size outputs: out[n] = max over reduce_channels rows.
SPINE_FORCE_INLINE void _spe_reduce_max_cn_f32_f32_none(const void * in,
                                                        void *       out,
                                                        int64_t      n_size,
                                                        int64_t      reduce_channels,
                                                        int64_t      channel_stride) {
    __asm__ volatile(
        //
        "L_N%=:                                               \n\t"
        "addi                   t2, %[csize], 0               \n\t"
        "vsetvli                t0, %[nsize], e32, m8, tu, mu \n\t"
        "addi                   a1, %[in], 0                  \n\t"
        "sub                    %[nsize], %[nsize], t0        \n\t"
        "vle32.v                v24, (a1)                     \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, SAVING%=                  \n\t"
        "add                    a1, a1, %[cs0]                \n\t"

        "L_CHANNELS%=:                                        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "vle32.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[cs0]                \n\t"
        "vfmax.vv               v24, v24, v0                  \n\t"
        "bnez                   t2, L_CHANNELS%=              \n\t"

        "SAVING%=:                                            \n\t"
        "vse32.v                v24, (%[out])                 \n\t"
        "sh2add                 %[out], t0, %[out]            \n\t"
        "sh2add                 %[in], t0, %[in]              \n\t"
        "bnez                   %[nsize], L_N%=               \n\t"

        "END%=:                                               \n\t"

        : [in] "+r"(in), [out] "+r"(out), [nsize] "+r"(n_size)
        : [csize] "r"(reduce_channels), [cs0] "r"(channel_stride)
        : "cc", "t0", "t2", "a1");
}

SPINE_FORCE_INLINE void _spe_reduce_max_cn_f16_f16_none(const void * in,
                                                        void *       out,
                                                        int64_t      n_size,
                                                        int64_t      reduce_channels,
                                                        int64_t      channel_stride) {
    __asm__ volatile(
        "L_N%=:                                               \n\t"
        "addi                   t2, %[csize], 0               \n\t"
        "vsetvli                t0, %[nsize], e16, m8, tu, mu \n\t"
        "addi                   a1, %[in], 0                  \n\t"
        "sub                    %[nsize], %[nsize], t0        \n\t"
        "vle16.v                v24, (a1)                     \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, SAVING%=                  \n\t"
        "add                    a1, a1, %[cs0]                \n\t"

        "L_CHANNELS%=:                                        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "vle16.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[cs0]                \n\t"
        "vfmax.vv               v24, v24, v0                  \n\t"
        "bnez                   t2, L_CHANNELS%=              \n\t"

        "SAVING%=:                                            \n\t"
        "vse16.v                v24, (%[out])                 \n\t"
        "sh1add                 %[out], t0, %[out]            \n\t"
        "sh1add                 %[in], t0, %[in]              \n\t"
        "bnez                   %[nsize], L_N%=               \n\t"

        "END%=:                                               \n\t"

        : [in] "+r"(in), [out] "+r"(out), [nsize] "+r"(n_size)
        : [csize] "r"(reduce_channels), [cs0] "r"(channel_stride)
        : "cc", "t0", "t2", "a1");
}

}  // namespace mlir::speir::spekernel::rvv
