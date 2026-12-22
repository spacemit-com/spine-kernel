// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

// Shared by the contiguous copy and the remaining rows of the 2D copy.
SPINE_FORCE_INLINE void _spe_memcpy_quantize_s8(const int8_t * in,
                                                int8_t *       out,
                                                int64_t        size,
                                                float          scale,
                                                int8_t         in_zp,
                                                int8_t         out_zp) {
    __asm__ volatile(
        "LOOP%=:                                             \n\t"
        "vsetvli              t0, %[size], e8, m2, tu, mu    \n\t"
        "vle8.v               v0, (%[in])                    \n\t"
        "sub                  %[size], %[size], t0           \n\t"
        "add                  %[in], %[in], t0               \n\t"
        "vwsub.vx             v4, v0, %[in_zp]               \n\t"
        "vsetvli              zero, t0, e16, m4, tu, mu      \n\t"
        "vfwcvt.f.x.v         v8, v4                         \n\t"
        "vsetvli              zero, t0, e32, m8, tu, mu      \n\t"
        "vfmul.vf             v8, v8, %[scale]               \n\t"
        "vsetvli              zero, t0, e16, m4, tu, mu      \n\t"
        "vfncvt.x.f.w         v4, v8                         \n\t"
        "vsadd.vx             v4, v4, %[out_zp]              \n\t"
        "vsetvli              zero, t0, e8, m2, tu, mu       \n\t"
        "vnclip.wx            v0, v4, zero                   \n\t"
        "vse8.v               v0, (%[out])                   \n\t"
        "add                  %[out], %[out], t0             \n\t"
        "bnez                 %[size], LOOP%=                \n\t"
        : [in] "+&r"(in), [out] "+&r"(out), [size] "+&r"(size)
        : [scale] "f"(scale), [in_zp] "r"(in_zp), [out_zp] "r"(static_cast<int16_t>(out_zp))
        : "memory", "cc", "t0");
}

}  // namespace mlir::speir::spekernel::rvv
