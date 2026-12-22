// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_resize_linear_nc_2d_f32(const float * q11_ptr,
                                                     const float * q12_ptr,
                                                     const float * q21_ptr,
                                                     const float * q22_ptr,
                                                     float *       out_ptr,
                                                     int64_t       channels,
                                                     float         wx,
                                                     float         wy) {
    const float one_minus_wx = 1.0f - wx;
    const float one_minus_wy = 1.0f - wy;

    for (int64_t c = 0; c < channels;) {
        size_t vl;
        __asm__ volatile(
            "vsetvli    %[vl], %[cblock], e32, m1, ta, ma  \n\t"
            "vle32.v    v0, (%[q11])                       \n\t"
            "vle32.v    v1, (%[q12])                       \n\t"
            "vfmul.vf   v0, v0, %[one_minus_wx]            \n\t"
            "vfmul.vf   v1, v1, %[wx]                      \n\t"
            "vfadd.vv   v0, v0, v1                         \n\t"
            "vle32.v    v2, (%[q21])                       \n\t"
            "vle32.v    v3, (%[q22])                       \n\t"
            "vfmul.vf   v2, v2, %[one_minus_wx]            \n\t"
            "vfmul.vf   v3, v3, %[wx]                      \n\t"
            "vfadd.vv   v2, v2, v3                         \n\t"
            "vfmul.vf   v0, v0, %[one_minus_wy]            \n\t"
            "vfmul.vf   v2, v2, %[wy]                      \n\t"
            "vfadd.vv   v0, v0, v2                         \n\t"
            "vse32.v    v0, (%[out])                       \n\t"
            : [vl] "=&r"(vl)
            : [cblock] "r"(channels - c), [q11] "r"(q11_ptr + c), [q12] "r"(q12_ptr + c), [q21] "r"(q21_ptr + c),
              [q22] "r"(q22_ptr + c), [out] "r"(out_ptr + c), [wx] "f"(wx), [one_minus_wx] "f"(one_minus_wx),
              [wy] "f"(wy), [one_minus_wy] "f"(one_minus_wy)
            : "v0", "v1", "v2", "v3", "memory");
        c += vl;
    }
}

SPINE_FORCE_INLINE void _spe_resize_linear_nc_1d_f32(const float * val0_ptr,
                                                     const float * val1_ptr,
                                                     float *       out_ptr,
                                                     int64_t       channels,
                                                     float         wx) {
    const float one_minus_wx = 1.0f - wx;

    for (int64_t c = 0; c < channels;) {
        size_t vl;
        __asm__ volatile(
            "vsetvli    %[vl], %[cblock], e32, m1, ta, ma  \n\t"
            "vle32.v    v0, (%[val0])                      \n\t"
            "vle32.v    v1, (%[val1])                      \n\t"
            "vfmul.vf   v0, v0, %[one_minus_wx]            \n\t"
            "vfmul.vf   v1, v1, %[wx]                      \n\t"
            "vfadd.vv   v0, v0, v1                         \n\t"
            "vse32.v    v0, (%[out])                       \n\t"
            : [vl] "=&r"(vl)
            : [cblock] "r"(channels - c), [val0] "r"(val0_ptr + c), [val1] "r"(val1_ptr + c), [out] "r"(out_ptr + c),
              [wx] "f"(wx), [one_minus_wx] "f"(one_minus_wx)
            : "v0", "v1", "memory");
        c += vl;
    }
}

SPINE_FORCE_INLINE void _spe_resize_linear_nc_2d_s8(const int8_t * q11_ptr,
                                                    const int8_t * q12_ptr,
                                                    const int8_t * q21_ptr,
                                                    const int8_t * q22_ptr,
                                                    int8_t *       out_ptr,
                                                    int64_t        channels,
                                                    float          wx,
                                                    float          wy) {
    const float one_minus_wx = 1.0f - wx;
    const float one_minus_wy = 1.0f - wy;

    for (int64_t c = 0; c < channels;) {
        size_t vl;
        __asm__ volatile(
            "vsetvli    %[vl], %[cblock], e8, m1, ta, ma   \n\t"
            "vle8.v     v0, (%[q11])                       \n\t"
            "vwcvt.x.x.v v4, v0                            \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfwcvt.f.x.v v8, v4                           \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vfmul.vf   v8, v8, %[one_minus_wx]            \n\t"
            "vsetvli    zero, %[cblock], e8, m1, ta, ma    \n\t"
            "vle8.v     v0, (%[q12])                       \n\t"
            "vwcvt.x.x.v v4, v0                            \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfwcvt.f.x.v v12, v4                          \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vfmul.vf   v12, v12, %[wx]                    \n\t"
            "vfadd.vv   v8, v8, v12                        \n\t"
            "vmflt.vf   v0, v8, %[zero]                    \n\t"
            "vfadd.vf   v8, v8, %[half]                    \n\t"
            "vfadd.vf   v8, v8, %[minus_one], v0.t         \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfncvt.rtz.x.f.w v4, v8                       \n\t"
            "vfwcvt.f.x.v v8, v4                           \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vsetvli    zero, %[cblock], e8, m1, ta, ma    \n\t"
            "vle8.v     v0, (%[q21])                       \n\t"
            "vwcvt.x.x.v v4, v0                            \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfwcvt.f.x.v v12, v4                          \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vfmul.vf   v12, v12, %[one_minus_wx]          \n\t"
            "vsetvli    zero, %[cblock], e8, m1, ta, ma    \n\t"
            "vle8.v     v0, (%[q22])                       \n\t"
            "vwcvt.x.x.v v4, v0                            \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfwcvt.f.x.v v16, v4                          \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vfmul.vf   v16, v16, %[wx]                    \n\t"
            "vfadd.vv   v12, v12, v16                      \n\t"
            "vmflt.vf   v0, v12, %[zero]                   \n\t"
            "vfadd.vf   v12, v12, %[half]                  \n\t"
            "vfadd.vf   v12, v12, %[minus_one], v0.t       \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfncvt.rtz.x.f.w v4, v12                      \n\t"
            "vfwcvt.f.x.v v12, v4                          \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vfmul.vf   v8, v8, %[one_minus_wy]            \n\t"
            "vfmul.vf   v12, v12, %[wy]                    \n\t"
            "vfadd.vv   v8, v8, v12                        \n\t"
            "vmflt.vf   v0, v8, %[zero]                    \n\t"
            "vfadd.vf   v8, v8, %[half]                    \n\t"
            "vfadd.vf   v8, v8, %[minus_one], v0.t         \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfncvt.rtz.x.f.w v4, v8                       \n\t"
            "vsetvli    zero, %[cblock], e8, m1, ta, ma    \n\t"
            "vnclip.wi  v0, v4, 0                          \n\t"
            "vse8.v     v0, (%[out])                       \n\t"
            : [vl] "=&r"(vl)
            : [cblock] "r"(channels - c), [q11] "r"(q11_ptr + c), [q12] "r"(q12_ptr + c), [q21] "r"(q21_ptr + c),
              [q22] "r"(q22_ptr + c), [out] "r"(out_ptr + c), [wx] "f"(wx), [one_minus_wx] "f"(one_minus_wx),
              [wy] "f"(wy), [one_minus_wy] "f"(one_minus_wy), [zero] "f"(0.0f), [half] "f"(0.5f), [minus_one] "f"(-1.0f)
            : "v0", "v4", "v5", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
              "memory");
        c += vl;
    }
}

SPINE_FORCE_INLINE void _spe_resize_linear_nc_1d_s8(const int8_t * val0_ptr,
                                                    const int8_t * val1_ptr,
                                                    int8_t *       out_ptr,
                                                    int64_t        channels,
                                                    float          wx) {
    const float one_minus_wx = 1.0f - wx;

    for (int64_t c = 0; c < channels;) {
        size_t vl;
        __asm__ volatile(
            "vsetvli    %[vl], %[cblock], e8, m1, ta, ma   \n\t"
            "vle8.v     v0, (%[val0])                      \n\t"
            "vwcvt.x.x.v v4, v0                            \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfwcvt.f.x.v v8, v4                           \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vfmul.vf   v8, v8, %[one_minus_wx]            \n\t"
            "vsetvli    zero, %[cblock], e8, m1, ta, ma    \n\t"
            "vle8.v     v0, (%[val1])                      \n\t"
            "vwcvt.x.x.v v4, v0                            \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfwcvt.f.x.v v12, v4                          \n\t"
            "vsetvli    zero, %[cblock], e32, m4, ta, ma   \n\t"
            "vfmul.vf   v12, v12, %[wx]                    \n\t"
            "vfadd.vv   v8, v8, v12                        \n\t"
            "vmflt.vf   v0, v8, %[zero]                    \n\t"
            "vfadd.vf   v8, v8, %[half]                    \n\t"
            "vfadd.vf   v8, v8, %[minus_one], v0.t         \n\t"
            "vsetvli    zero, %[cblock], e16, m2, ta, ma   \n\t"
            "vfncvt.rtz.x.f.w v4, v8                       \n\t"
            "vsetvli    zero, %[cblock], e8, m1, ta, ma    \n\t"
            "vnclip.wi  v0, v4, 0                          \n\t"
            "vse8.v     v0, (%[out])                       \n\t"
            : [vl] "=&r"(vl)
            : [cblock] "r"(channels - c), [val0] "r"(val0_ptr + c), [val1] "r"(val1_ptr + c), [out] "r"(out_ptr + c),
              [wx] "f"(wx), [one_minus_wx] "f"(one_minus_wx), [zero] "f"(0.0f), [half] "f"(0.5f), [minus_one] "f"(-1.0f)
            : "v0", "v4", "v5", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
        c += vl;
    }
}

SPINE_FORCE_INLINE void _spe_resize_linear_nc_2d_f16(const _spe_fp16_ * q11_ptr,
                                                     const _spe_fp16_ * q12_ptr,
                                                     const _spe_fp16_ * q21_ptr,
                                                     const _spe_fp16_ * q22_ptr,
                                                     _spe_fp16_ *       out_ptr,
                                                     int64_t            channels,
                                                     float              wx,
                                                     float              wy) {
    const float one_minus_wx = 1.0f - wx;
    const float one_minus_wy = 1.0f - wy;

    for (int64_t c = 0; c < channels;) {
        size_t vl;
        __asm__ volatile(
            "vsetvli    %[vl], %[cblock], e16, mf2, ta, ma \n\t"
            "vle16.v    v0, (%[q11])                       \n\t"
            "vfwcvt.f.f.v v1, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vfmul.vf   v1, v1, %[one_minus_wx]            \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vle16.v    v0, (%[q12])                       \n\t"
            "vfwcvt.f.f.v v2, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vfmul.vf   v2, v2, %[wx]                      \n\t"
            "vfadd.vv   v1, v1, v2                         \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vfncvt.f.f.w v0, v1                           \n\t"
            "vfwcvt.f.f.v v1, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vle16.v    v0, (%[q21])                       \n\t"
            "vfwcvt.f.f.v v2, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vfmul.vf   v2, v2, %[one_minus_wx]            \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vle16.v    v0, (%[q22])                       \n\t"
            "vfwcvt.f.f.v v3, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vfmul.vf   v3, v3, %[wx]                      \n\t"
            "vfadd.vv   v2, v2, v3                         \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vfncvt.f.f.w v0, v2                           \n\t"
            "vfwcvt.f.f.v v2, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vfmul.vf   v1, v1, %[one_minus_wy]            \n\t"
            "vfmul.vf   v2, v2, %[wy]                      \n\t"
            "vfadd.vv   v1, v1, v2                         \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vfncvt.f.f.w v0, v1                           \n\t"
            "vse16.v    v0, (%[out])                       \n\t"
            : [vl] "=&r"(vl)
            : [cblock] "r"(channels - c), [q11] "r"(q11_ptr + c), [q12] "r"(q12_ptr + c), [q21] "r"(q21_ptr + c),
              [q22] "r"(q22_ptr + c), [out] "r"(out_ptr + c), [wx] "f"(wx), [one_minus_wx] "f"(one_minus_wx),
              [wy] "f"(wy), [one_minus_wy] "f"(one_minus_wy)
            : "v0", "v1", "v2", "v3", "memory");
        c += vl;
    }
}

SPINE_FORCE_INLINE void _spe_resize_linear_nc_1d_f16(const _spe_fp16_ * val0_ptr,
                                                     const _spe_fp16_ * val1_ptr,
                                                     _spe_fp16_ *       out_ptr,
                                                     int64_t            channels,
                                                     float              wx) {
    const float one_minus_wx = 1.0f - wx;

    for (int64_t c = 0; c < channels;) {
        size_t vl;
        __asm__ volatile(
            "vsetvli    %[vl], %[cblock], e16, mf2, ta, ma \n\t"
            "vle16.v    v0, (%[val0])                      \n\t"
            "vfwcvt.f.f.v v1, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vfmul.vf   v1, v1, %[one_minus_wx]            \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vle16.v    v0, (%[val1])                      \n\t"
            "vfwcvt.f.f.v v2, v0                           \n\t"
            "vsetvli    zero, %[cblock], e32, m1, ta, ma   \n\t"
            "vfmul.vf   v2, v2, %[wx]                      \n\t"
            "vfadd.vv   v1, v1, v2                         \n\t"
            "vsetvli    zero, %[cblock], e16, mf2, ta, ma  \n\t"
            "vfncvt.f.f.w v0, v1                           \n\t"
            "vse16.v    v0, (%[out])                       \n\t"
            : [vl] "=&r"(vl)
            : [cblock] "r"(channels - c), [val0] "r"(val0_ptr + c), [val1] "r"(val1_ptr + c), [out] "r"(out_ptr + c),
              [wx] "f"(wx), [one_minus_wx] "f"(one_minus_wx)
            : "v0", "v1", "v2", "memory");
        c += vl;
    }
}

}  // namespace mlir::speir::spekernel::rvv
