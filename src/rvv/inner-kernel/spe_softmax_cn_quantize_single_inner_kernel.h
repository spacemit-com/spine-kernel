// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void _spe_softmax_cn_quantize_single_s8(const void * in,
                                                           void *       out,
                                                           int64_t      n,
                                                           int64_t      c,
                                                           void *       scale,
                                                           int32_t      out_zp,
                                                           float        out_scale) {
    const size_t nb = __riscv_vsetvlmax_e32m8();
    for (size_t ni = 0; ni < n; ni += nb) {
        size_t       n_remain = (n - ni) > nb ? nb : (n - ni);
        const auto * src = reinterpret_cast<const float *>(reinterpret_cast<const int8_t *>(in) + ni * sizeof(float));
        auto *       dst = reinterpret_cast<int8_t *>(out) + ni * sizeof(int8_t);

        __asm__ volatile(
            //
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vxor.vv          v24, v24, v24               \n\t"
            "addi             a1, %[src], 0               \n\t"
            "addi             t2, %[k], 0                 \n\t"
            "loop%=:                                      \n\t"
            "addi             t2, t2, -1                  \n\t"
            "vle32.v          v0, (a1)                    \n\t"
            "add              a1, a1, %[is]               \n\t"
            "vfadd.vv         v24, v24, v0                \n\t"
            "bnez             t2, loop%=                  \n\t"
            "vfrdiv.vf        v24, v24, %[fone]           \n\t"
            "vfmul.vf         v24, v24, %[output_scale]   \n\t"
            "vse32.v          v24, (%[dst])               \n\t"

            : [src] "+r"(src)
            : [n] "r"(n_remain), [is] "r"(n * sizeof(float)), [dst] "r"(scale), [k] "r"(c), [fone] "f"(1.0f),
              [output_scale] "f"(out_scale)
            : "cc", "t0", "t2", "a1");

        __asm__ volatile(
            //
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vle32.v          v0, (%[scale])              \n\t"
            "addi             t2, %[k], 0                 \n\t"
            "loop%=:                                      \n\t"
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "addi             t2, t2, -1                  \n\t"
            "vle32.v          v8, (%[src])                \n\t"
            "add              %[src], %[src], %[is]       \n\t"
            "vfmul.vv         v16, v8, v0                 \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vfncvt.x.f.w     v24, v16                    \n\t"
            "vadd.vx          v24, v24, %[zp]             \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wx        v24, v24, zero              \n\t"
            "vse8.v           v24, (%[dst])               \n\t"
            "add              %[dst], %[dst], %[os]       \n\t"
            "bnez             t2, loop%=                  \n\t"

            : [src] "+r"(src), [dst] "+r"(dst)
            : [scale] "r"(scale), [k] "r"(c), [is] "r"(n * sizeof(float)), [os] "r"(n), [n] "r"(n_remain),
              [zp] "r"(out_zp)
            : "cc", "t0", "t2");
    }
}
}  // namespace mlir::speir::spekernel::rvv
