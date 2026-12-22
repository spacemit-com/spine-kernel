// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

// e32,m8 and e16,m4 have the same VLMAX. Reuse the granted VL when
// narrowing so the remaining count can be updated before conversion.
SPINE_FORCE_INLINE void _spe_cast_f32_f16(int64_t n, const void * in, void * out) {
    __asm__ volatile(
        "LOOP%=:                                                \n\t"
        "vsetvli        t0, %[n], e32, m8, tu, mu               \n\t"
        "vle32.v        v0, (%[in])                             \n\t"
        "sh2add         %[in], t0, %[in]                        \n\t"
        "sub            %[n], %[n], t0                          \n\t"
        "vsetvli        zero, t0, e16, m4, tu, mu               \n\t"
        "vfncvt.f.f.w   v8, v0                                  \n\t"
        "vse16.v        v8, (%[out])                            \n\t"
        "sh1add         %[out], t0, %[out]                      \n\t"
        "bnez           %[n], LOOP%=                            \n\t"
        : [in] "+&r"(in), [out] "+&r"(out), [n] "+&r"(n)
        :
        : "cc", "memory", "t0");
}

// Widen under e16,m4, then store the m8 result with the same granted VL.
SPINE_FORCE_INLINE void _spe_cast_f16_f32(int64_t n, const void * in, void * out) {
    __asm__ volatile(
        "LOOP%=:                                                \n\t"
        "vsetvli        t0, %[n], e16, m4, tu, mu               \n\t"
        "vle16.v        v0, (%[in])                             \n\t"
        "sh1add         %[in], t0, %[in]                        \n\t"
        "sub            %[n], %[n], t0                          \n\t"
        "vfwcvt.f.f.v   v8, v0                                  \n\t"
        "vsetvli        zero, t0, e32, m8, tu, mu               \n\t"
        "vse32.v        v8, (%[out])                            \n\t"
        "sh2add         %[out], t0, %[out]                      \n\t"
        "bnez           %[n], LOOP%=                            \n\t"
        : [in] "+&r"(in), [out] "+&r"(out), [n] "+&r"(n)
        :
        : "cc", "memory", "t0");
}

}  // namespace mlir::speir::spekernel::rvv
