// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void _spe_avgpool_nc_quantize_single_s8s8k9_clip(const void * i0,
                                                                    const void * i1,
                                                                    const void * i2,
                                                                    const void * i3,
                                                                    const void * i4,
                                                                    const void * i5,
                                                                    const void * i6,
                                                                    const void * i7,
                                                                    const void * i8,
                                                                    void *       buffer,
                                                                    void *       out,
                                                                    int64_t      channels,
                                                                    int64_t      kernel_elements_idx,
                                                                    int64_t      flag,
                                                                    float        scale,
                                                                    float        in_zero_point,
                                                                    float        out_zero_point,
                                                                    int32_t      min,
                                                                    int32_t      max) {
    __asm__ volatile(
        //
        "mv               t6, %[buffer]               \n\t"
        "mv               s1, %[buffer]               \n\t"
        "mv               t1, %[c]                    \n\t"
        "blez             t1, first_end%=             \n\t"
        "mv               t2, %[eStart]               \n\t"
        "mv               t3, %[o]                    \n\t"
        "add              t4, t2, 9                   \n\t"
        "first_c_loop%=:                              \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu      \n\t"
        "vle8.v           v0, (%[i0])                 \n\t"
        "add              %[i0], %[i0], t0            \n\t"
        "vle8.v           v1, (%[i1])                 \n\t"
        "add              %[i1], %[i1], t0            \n\t"
        "vle8.v           v2, (%[i2])                 \n\t"
        "add              %[i2], %[i2], t0            \n\t"
        "vle8.v           v3, (%[i3])                 \n\t"
        "add              %[i3], %[i3], t0            \n\t"
        "vle8.v           v4, (%[i4])                 \n\t"
        "add              %[i4], %[i4], t0            \n\t"
        "vle8.v           v5, (%[i5])                 \n\t"
        "add              %[i5], %[i5], t0            \n\t"
        "vle8.v           v6, (%[i6])                 \n\t"
        "add              %[i6], %[i6], t0            \n\t"
        "vle8.v           v7, (%[i7])                 \n\t"
        "add              %[i7], %[i7], t0            \n\t"
        "vle8.v           v8, (%[i8])                 \n\t"
        "add              %[i8], %[i8], t0            \n\t"

        "vwadd.vv         v10, v0, v1                 \n\t"
        "vwadd.vv         v12, v2, v3                 \n\t"
        "vwadd.vv         v14, v4, v5                 \n\t"
        "vwadd.vv         v16, v6, v7                 \n\t"
        "vwadd.vx         v18, v8, zero               \n\t"

        "vsetvli          t0, t1,  e16, m2, tu, mu    \n\t"
        "vwadd.vv         v0, v12, v10                \n\t"
        "vwadd.vv         v4, v16, v14                \n\t"
        "vwadd.vx         v8, v18, zero               \n\t"

        "vsetvli          t0, t1, e32, m4, tu, mu     \n\t"

        "vadd.vv          v0, v0, v4                  \n\t"
        "vadd.vv          v0, v0, v8                  \n\t"

        "vfcvt.f.x.v      v4, v0                      \n\t"

        "slli             t4, t0, 2                   \n\t"
        "blez             t2, save_result%=           \n\t"
        "vle32.v          v8, (s1)                    \n\t"
        "add              s1, s1, t4                  \n\t"
        "vfadd.vv         v4, v4, v8                  \n\t"

        "save_result%=:                               \n\t"
        "mv               t5, %[flag]                 \n\t"
        "blez             t5, save2buffer%=           \n\t"

        "vfadd.vf         v4, v4, %[in_zp_sum]        \n\t"
        "vfmul.vf         v8, v4, %[out_scale]        \n\t"
        "vfadd.vf         v8, v8, %[out_zp]           \n\t"
        "vsetvli          t0, t1, e16, m2, tu, mu     \n\t"
        "vfncvt.x.f.w     v0, v8                      \n\t"

        "vsetvli          t0, t1, e8, m1, tu, mu      \n\t"
        "vnclip.wx        v8, v0, zero                \n\t"
        "vmax.vx          v0, v8, %[min]              \n\t"
        "vmin.vx          v0, v0, %[max]              \n\t"
        "vse8.v           v0, (t3)                    \n\t"
        "add              t3, t3, t0                  \n\t"

        "save2buffer%=:                               \n\t"
        "vsetvli          t0, t1, e32, m4, tu, mu     \n\t"
        "vse32.v          v4, (t6)                    \n\t"
        "add              t6, t6, t4                  \n\t"

        "sub              t1, t1, t0                  \n\t"
        "bnez             t1, first_c_loop%=          \n\t"
        "first_end%=:                                 \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8)
        : [c] "r"(channels), [min] "r"(min), [max] "r"(max), [eStart] "r"(kernel_elements_idx), [flag] "r"(flag),
          [out_scale] "f"(scale), [out_zp] "f"(out_zero_point), [in_zp_sum] "f"(in_zero_point), [o] "r"(out),
          [buffer] "r"(buffer)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1");
}

SPINE_FORCE_INLINE void _spe_avgpool_nc_quantize_single_u8u8k9_clip(const void * i0,
                                                                    const void * i1,
                                                                    const void * i2,
                                                                    const void * i3,
                                                                    const void * i4,
                                                                    const void * i5,
                                                                    const void * i6,
                                                                    const void * i7,
                                                                    const void * i8,
                                                                    void *       buffer,
                                                                    void *       out,
                                                                    int64_t      channels,
                                                                    int64_t      kernel_elements_idx,
                                                                    int64_t      flag,
                                                                    float        scale,
                                                                    float        in_zero_point,
                                                                    float        out_zero_point,
                                                                    int32_t      min,
                                                                    int32_t      max) {
    __asm__ volatile(
        //
        "mv               t1, %[c]                    \n\t"
        "blez             t1, first_end%=             \n\t"
        "mv               t2, %[eStart]               \n\t"
        "mv               t3, %[o]                    \n\t"
        "add              t4, t2, 9                   \n\t"
        "mv               s1, %[buffer]               \n\t"
        "mv               t6, %[buffer]               \n\t"
        "first_c_loop%=:                              \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu      \n\t"
        "vle8.v           v0, (%[i0])                 \n\t"
        "add              %[i0], %[i0], t0            \n\t"
        "vle8.v           v1, (%[i1])                 \n\t"
        "add              %[i1], %[i1], t0            \n\t"
        "vle8.v           v2, (%[i2])                 \n\t"
        "add              %[i2], %[i2], t0            \n\t"
        "vle8.v           v3, (%[i3])                 \n\t"
        "add              %[i3], %[i3], t0            \n\t"
        "vle8.v           v4, (%[i4])                 \n\t"
        "add              %[i4], %[i4], t0            \n\t"
        "vle8.v           v5, (%[i5])                 \n\t"
        "add              %[i5], %[i5], t0            \n\t"
        "vle8.v           v6, (%[i6])                 \n\t"
        "add              %[i6], %[i6], t0            \n\t"
        "vle8.v           v7, (%[i7])                 \n\t"
        "add              %[i7], %[i7], t0            \n\t"
        "vle8.v           v8, (%[i8])                 \n\t"
        "add              %[i8], %[i8], t0            \n\t"

        "vwaddu.vv        v10, v0, v1                 \n\t"
        "vwaddu.vv        v12, v2, v3                 \n\t"
        "vwaddu.vv        v14, v4, v5                 \n\t"
        "vwaddu.vv        v16, v6, v7                 \n\t"
        "vwaddu.vx        v18, v8, zero               \n\t"

        "vsetvli          t0, t1,  e16, m2, tu, mu    \n\t"
        "vwaddu.vv        v0, v12, v10                \n\t"
        "vwaddu.vv        v4, v16, v14                \n\t"
        "vwaddu.vx        v8, v18, zero               \n\t"

        "vsetvli          t0, t1, e32, m4, tu, mu     \n\t"

        "vadd.vv          v0, v0, v4                  \n\t"
        "vadd.vv          v0, v0, v8                  \n\t"

        "vfcvt.f.x.v      v4, v0                      \n\t"

        "slli             t4, t0, 2                   \n\t"
        "blez             t2, save_result%=           \n\t"
        "vle32.v          v8, (s1)                    \n\t"
        "add              s1, s1, t4                  \n\t"
        "vfadd.vv         v4, v4, v8                  \n\t"

        "save_result%=:                               \n\t"
        "mv               t5, %[flag]                 \n\t"
        "blez             t5, save2buffer%=           \n\t"

        "vfadd.vf         v4, v4, %[in_zp_sum]        \n\t"
        "vfmul.vf         v8,v4, %[out_scale]         \n\t"
        "vfadd.vf         v8,v8, %[out_zp]            \n\t"
        "vsetvli          t0, t1, e16, m2, tu, mu     \n\t"
        "vfncvt.xu.f.w    v0, v8                      \n\t"

        "vsetvli          t0, t1, e8, m1, tu, mu      \n\t"
        "vnclipu.wx       v8, v0, zero                \n\t"
        "vmaxu.vx         v0, v8, %[min]              \n\t"
        "vminu.vx         v0, v0, %[max]              \n\t"
        "vse8.v           v0, (t3)                    \n\t"
        "add              t3, t3, t0                  \n\t"

        "save2buffer%=:                               \n\t"
        "vse32.v          v4, (t6)                    \n\t"
        "add              t6, t6, t4                  \n\t"

        "sub              t1, t1, t0                  \n\t"
        "bnez             t1, first_c_loop%=          \n\t"
        "first_end%=:                                 \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8)
        : [c] "r"(channels), [min] "r"(min), [max] "r"(max), [eStart] "r"(kernel_elements_idx), [flag] "r"(flag),
          [out_scale] "f"(scale), [out_zp] "f"(out_zero_point), [in_zp_sum] "f"(in_zero_point), [o] "r"(out),
          [buffer] "r"(buffer)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1");
}

}  // namespace mlir::speir::spekernel::rvv
