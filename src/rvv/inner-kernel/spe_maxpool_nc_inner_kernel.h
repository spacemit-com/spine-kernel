// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_maxpool_nc_s8s8_k9_clip_s1_z0(const void * i0,
                                                           const void * i1,
                                                           const void * i2,
                                                           const void * i3,
                                                           const void * i4,
                                                           const void * i5,
                                                           const void * i6,
                                                           const void * i7,
                                                           const void * i8,
                                                           void *       out,
                                                           int8_t       min,
                                                           int8_t       max,
                                                           int64_t      channels,
                                                           int64_t      kernel_elements_idx

) {
    __asm__ volatile(  //
        "addi             t1, %[c], 0             \n\t"
        "blez             t1, first_end%=         \n\t"
        "mv               t2, %[eStart]           \n\t"
        "mv               t3, %[o]                \n\t"
        "first_c_loop%=:                          \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu  \n\t"
        "sub              t1, t1, t0              \n\t"
        "vle8.v           v0, (%[i0])             \n\t"
        "add              %[i0], %[i0], t0        \n\t"
        "vle8.v           v1, (%[i1])             \n\t"
        "add              %[i1], %[i1], t0        \n\t"
        "vle8.v           v2, (%[i2])             \n\t"
        "add              %[i2], %[i2], t0        \n\t"
        "vle8.v           v3, (%[i3])             \n\t"
        "add              %[i3], %[i3], t0        \n\t"
        "vle8.v           v4, (%[i4])             \n\t"
        "add              %[i4], %[i4], t0        \n\t"
        "vle8.v           v5, (%[i5])             \n\t"
        "add              %[i5], %[i5], t0        \n\t"
        "vle8.v           v6, (%[i6])             \n\t"
        "add              %[i6], %[i6], t0        \n\t"
        "vle8.v           v7, (%[i7])             \n\t"
        "add              %[i7], %[i7], t0        \n\t"
        "vle8.v           v8, (%[i8])             \n\t"
        "add              %[i8], %[i8], t0        \n\t"

        "vmax.vv          v0, v0, v1              \n\t"
        "vmax.vv          v1, v2, v3              \n\t"
        "vmax.vv          v2, v4, v5              \n\t"
        "vmax.vv          v3, v6, v7              \n\t"

        "vmax.vv          v0, v0, v1              \n\t"
        "vmax.vv          v1, v2, v3              \n\t"

        "vmax.vv          v0, v0, v1              \n\t"

        "vmax.vv          v0, v0, v8              \n\t"

        "blez             t2, finish_mark%=       \n\t"
        "vle8.v           v9, (t3)                \n\t"
        "vmax.vv          v0, v0, v9              \n\t"

        "finish_mark%=:                           \n\t"
        "vmax.vx          v0, v0, %[min]          \n\t"
        "vmin.vx          v0, v0, %[max]          \n\t"
        "vse8.v           v0, (t3)                \n\t"
        "add              t3, t3, t0              \n\t"
        "bnez             t1, first_c_loop%=      \n\t"
        "first_end%=:                             \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8), [o] "+r"(out)
        : [c] "r"(channels), [min] "r"(min), [max] "r"(max), [eStart] "r"(kernel_elements_idx)
        : "cc", "t0", "t1", "t2", "t3");
}

SPINE_FORCE_INLINE void _spe_maxpool_nc_s8s8_k9_clip(const void * i0,
                                                     const void * i1,
                                                     const void * i2,
                                                     const void * i3,
                                                     const void * i4,
                                                     const void * i5,
                                                     const void * i6,
                                                     const void * i7,
                                                     const void * i8,
                                                     void *       out,
                                                     int8_t       min,
                                                     int8_t       max,
                                                     float        scale,
                                                     float        zero_point,
                                                     int64_t      channels,
                                                     int64_t      kernel_elements_idx,
                                                     int64_t      kernel_elements

) {
    __asm__ volatile(  //
        "addi             t1, %[c], 0             \n\t"
        "blez             t1, first_end%=         \n\t"
        "mv               t2, %[eStart]           \n\t"
        "mv               t3, %[o]                \n\t"
        "first_c_loop%=:                          \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu  \n\t"
        "vle8.v           v0, (%[i0])             \n\t"
        "add              %[i0], %[i0], t0        \n\t"
        "vle8.v           v1, (%[i1])             \n\t"
        "add              %[i1], %[i1], t0        \n\t"
        "vle8.v           v2, (%[i2])             \n\t"
        "add              %[i2], %[i2], t0        \n\t"
        "vle8.v           v3, (%[i3])             \n\t"
        "add              %[i3], %[i3], t0        \n\t"
        "vle8.v           v4, (%[i4])             \n\t"
        "add              %[i4], %[i4], t0        \n\t"
        "vle8.v           v5, (%[i5])             \n\t"
        "add              %[i5], %[i5], t0        \n\t"
        "vle8.v           v6, (%[i6])             \n\t"
        "add              %[i6], %[i6], t0        \n\t"
        "vle8.v           v7, (%[i7])             \n\t"
        "add              %[i7], %[i7], t0        \n\t"
        "vle8.v           v8, (%[i8])             \n\t"
        "add              %[i8], %[i8], t0        \n\t"

        "vmax.vv          v0, v0, v1              \n\t"
        "vmax.vv          v1, v2, v3              \n\t"
        "vmax.vv          v2, v4, v5              \n\t"
        "vmax.vv          v3, v6, v7              \n\t"

        "vmax.vv          v0, v0, v1              \n\t"
        "vmax.vv          v1, v2, v3              \n\t"

        "vmax.vv          v0, v0, v1              \n\t"

        "vmax.vv          v0, v0, v8              \n\t"

        "blez             t2, quantize_mark%=     \n\t"
        "vle8.v           v9, (t3)                \n\t"
        "vmax.vv          v0, v0, v9              \n\t"

        "quantize_mark%=:                         \n\t"
        "blez             %[eEnd], finish_mark%=  \n\t"
        "vwadd.vx         v8,v0,zero              \n\t"
        "vsetvli          t0, zero, e16, m2, tu, mu   \n\t"
        "vfwcvt.f.x.v     v0, v8                  \n\t"
        "vsetvli          t0, zero, e32, m4, tu, mu   \n\t"
        "vfmul.vf         v0, v0, %[out_scale_f32]\n\t"
        "vfadd.vf         v0, v0, %[zp_f32]       \n\t"
        "vsetvli          t0, zero, e16, m2, tu, mu   \n\t"
        "vfncvt.x.f.w     v8, v0                  \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu\n\t"
        "vnclip.wx        v0, v8, zero            \n\t"
        "vmax.vx          v0, v0, %[min]          \n\t"
        "vmin.vx          v0, v0, %[max]          \n\t"

        "finish_mark%=:                           \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu  \n\t"
        "vse8.v           v0, (t3)                \n\t"
        "add              t3, t3, t0              \n\t"
        "sub              t1, t1, t0              \n\t"
        "bnez             t1, first_c_loop%=      \n\t"
        "first_end%=:                             \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8), [o] "+r"(out)
        : [c] "r"(channels), [min] "r"(min), [max] "r"(max), [eStart] "r"(kernel_elements_idx),
          [eEnd] "r"(kernel_elements_idx + 9 >= kernel_elements), [out_scale_f32] "f"(scale), [zp_f32] "f"(zero_point)
        : "cc", "t0", "t1", "t2", "t3");
}

SPINE_FORCE_INLINE void _spe_maxpool_nc_u8u8_k9_clip_s1_z0(const void * i0,
                                                           const void * i1,
                                                           const void * i2,
                                                           const void * i3,
                                                           const void * i4,
                                                           const void * i5,
                                                           const void * i6,
                                                           const void * i7,
                                                           const void * i8,
                                                           void *       out,
                                                           uint8_t      min,
                                                           uint8_t      max,
                                                           int64_t      channels,
                                                           int64_t      kernel_elements_idx

) {
    __asm__ volatile(  //
        "addi             t1, %[c], 0             \n\t"
        "blez             t1, first_end%=         \n\t"
        "mv               t2, %[eStart]           \n\t"
        "mv               t3, %[o]                \n\t"
        "first_c_loop%=:                          \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu  \n\t"
        "sub              t1, t1, t0              \n\t"
        "vle8.v           v0, (%[i0])             \n\t"
        "add              %[i0], %[i0], t0        \n\t"
        "vle8.v           v1, (%[i1])             \n\t"
        "add              %[i1], %[i1], t0        \n\t"
        "vle8.v           v2, (%[i2])             \n\t"
        "add              %[i2], %[i2], t0        \n\t"
        "vle8.v           v3, (%[i3])             \n\t"
        "add              %[i3], %[i3], t0        \n\t"
        "vle8.v           v4, (%[i4])             \n\t"
        "add              %[i4], %[i4], t0        \n\t"
        "vle8.v           v5, (%[i5])             \n\t"
        "add              %[i5], %[i5], t0        \n\t"
        "vle8.v           v6, (%[i6])             \n\t"
        "add              %[i6], %[i6], t0        \n\t"
        "vle8.v           v7, (%[i7])             \n\t"
        "add              %[i7], %[i7], t0        \n\t"
        "vle8.v           v8, (%[i8])             \n\t"
        "add              %[i8], %[i8], t0        \n\t"

        "vmaxu.vv         v0, v0, v1              \n\t"
        "vmaxu.vv         v1, v2, v3              \n\t"
        "vmaxu.vv         v2, v4, v5              \n\t"
        "vmaxu.vv         v3, v6, v7              \n\t"

        "vmaxu.vv         v0, v0, v1              \n\t"
        "vmaxu.vv         v1, v2, v3              \n\t"

        "vmaxu.vv         v0, v0, v1              \n\t"

        "vmaxu.vv         v0, v0, v8              \n\t"

        "blez             t2, finish_mark%=       \n\t"
        "vle8.v           v9, (t3)                \n\t"
        "vmaxu.vv         v0, v0, v9              \n\t"

        "finish_mark%=:                           \n\t"
        "vmaxu.vx         v0, v0, %[min]          \n\t"
        "vminu.vx         v0, v0, %[max]          \n\t"
        "vse8.v           v0, (t3)                \n\t"
        "add              t3, t3, t0              \n\t"
        "bnez             t1, first_c_loop%=      \n\t"
        "first_end%=:                             \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8), [o] "+r"(out)
        : [c] "r"(channels), [min] "r"(min), [max] "r"(max), [eStart] "r"(kernel_elements_idx)
        : "cc", "t0", "t1", "t2", "t3");
}

SPINE_FORCE_INLINE void _spe_maxpool_nc_u8u8_k9_clip(const void * i0,
                                                     const void * i1,
                                                     const void * i2,
                                                     const void * i3,
                                                     const void * i4,
                                                     const void * i5,
                                                     const void * i6,
                                                     const void * i7,
                                                     const void * i8,
                                                     void *       out,
                                                     uint8_t      min,
                                                     uint8_t      max,
                                                     float        scale,
                                                     float        zero_point,
                                                     int64_t      channels,
                                                     int64_t      kernel_elements_idx,
                                                     int64_t      kernel_elements

) {
    __asm__ volatile(  //
        "addi             t1, %[c], 0             \n\t"
        "blez             t1, first_end%=         \n\t"
        "mv               t2, %[eStart]           \n\t"
        "mv               t3, %[o]                \n\t"
        "first_c_loop%=:                          \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu  \n\t"
        "vle8.v           v0, (%[i0])             \n\t"
        "add              %[i0], %[i0], t0        \n\t"
        "vle8.v           v1, (%[i1])             \n\t"
        "add              %[i1], %[i1], t0        \n\t"
        "vle8.v           v2, (%[i2])             \n\t"
        "add              %[i2], %[i2], t0        \n\t"
        "vle8.v           v3, (%[i3])             \n\t"
        "add              %[i3], %[i3], t0        \n\t"
        "vle8.v           v4, (%[i4])             \n\t"
        "add              %[i4], %[i4], t0        \n\t"
        "vle8.v           v5, (%[i5])             \n\t"
        "add              %[i5], %[i5], t0        \n\t"
        "vle8.v           v6, (%[i6])             \n\t"
        "add              %[i6], %[i6], t0        \n\t"
        "vle8.v           v7, (%[i7])             \n\t"
        "add              %[i7], %[i7], t0        \n\t"
        "vle8.v           v8, (%[i8])             \n\t"
        "add              %[i8], %[i8], t0        \n\t"

        "vmaxu.vv         v0, v0, v1              \n\t"
        "vmaxu.vv         v1, v2, v3              \n\t"
        "vmaxu.vv         v2, v4, v5              \n\t"
        "vmaxu.vv         v3, v6, v7              \n\t"

        "vmaxu.vv         v0, v0, v1              \n\t"
        "vmaxu.vv         v1, v2, v3              \n\t"

        "vmaxu.vv         v0, v0, v1              \n\t"

        "vmaxu.vv         v0, v0, v8              \n\t"

        "blez             t2, quantize_mark%=     \n\t"
        "vle8.v           v9, (t3)                \n\t"
        "vmaxu.vv         v0, v0, v9              \n\t"

        "quantize_mark%=:                         \n\t"
        "blez             %[eEnd], finish_mark%=  \n\t"
        "vwaddu.vx        v8,v0,zero              \n\t"
        "vsetvli          t0, zero, e16, m2, tu, mu   \n\t"
        "vfwcvt.f.xu.v    v0, v8                  \n\t"
        "vsetvli          t0, zero, e32, m4, tu, mu   \n\t"
        "vfmul.vf         v0, v0, %[out_scale_f32]\n\t"
        "vfadd.vf         v0, v0, %[zp_f32]       \n\t"
        "vsetvli          t0, zero, e16, m2, tu, mu   \n\t"
        "vfncvt.xu.f.w    v8, v0                  \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu\n\t"
        "vnclipu.wx       v0, v8, zero            \n\t"
        "vmaxu.vx         v0, v0, %[min]          \n\t"
        "vminu.vx         v0, v0, %[max]          \n\t"

        "finish_mark%=:                           \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu  \n\t"
        "vse8.v           v0, (t3)                \n\t"
        "add              t3, t3, t0              \n\t"
        "sub              t1, t1, t0              \n\t"
        "bnez             t1, first_c_loop%=      \n\t"
        "first_end%=:                             \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8), [o] "+r"(out)
        : [c] "r"(channels), [min] "r"(min), [max] "r"(max), [eStart] "r"(kernel_elements_idx),
          [eEnd] "r"(kernel_elements_idx + 9 >= kernel_elements), [out_scale_f32] "f"(scale), [zp_f32] "f"(zero_point)
        : "cc", "t0", "t1", "t2", "t3");
}

SPINE_FORCE_INLINE void _spe_maxpool_nc_f16f16_k9_clip(const void * i0,
                                                       const void * i1,
                                                       const void * i2,
                                                       const void * i3,
                                                       const void * i4,
                                                       const void * i5,
                                                       const void * i6,
                                                       const void * i7,
                                                       const void * i8,
                                                       void *       out,
                                                       _spe_fp16_   min,
                                                       _spe_fp16_   max,
                                                       int64_t      channels,
                                                       int64_t      kernel_elements_idx

) {
    __asm__ volatile(  //
        "addi             t1, %[c], 0             \n\t"
        "blez             t1, first_end%=         \n\t"
        "mv               t2, %[eStart]           \n\t"
        "mv               t3, %[o]                \n\t"
        "first_c_loop%=:                          \n\t"
        "vsetvli          t0, t1, e16, m1, tu, mu \n\t"
        "sub              t1, t1, t0              \n\t"
        "slli             t0, t0, 1               \n\t"
        "vle16.v          v0, (%[i0])             \n\t"
        "add              %[i0], %[i0], t0        \n\t"
        "vle16.v          v1, (%[i1])             \n\t"
        "add              %[i1], %[i1], t0        \n\t"
        "vle16.v          v2, (%[i2])             \n\t"
        "add              %[i2], %[i2], t0        \n\t"
        "vle16.v          v3, (%[i3])             \n\t"
        "add              %[i3], %[i3], t0        \n\t"
        "vle16.v          v4, (%[i4])             \n\t"
        "add              %[i4], %[i4], t0        \n\t"
        "vle16.v          v5, (%[i5])             \n\t"
        "add              %[i5], %[i5], t0        \n\t"
        "vle16.v          v6, (%[i6])             \n\t"
        "add              %[i6], %[i6], t0        \n\t"
        "vle16.v          v7, (%[i7])             \n\t"
        "add              %[i7], %[i7], t0        \n\t"
        "vle16.v          v8, (%[i8])             \n\t"
        "add              %[i8], %[i8], t0        \n\t"

        "vfmax.vv         v0, v0, v1              \n\t"
        "vfmax.vv         v1, v2, v3              \n\t"
        "vfmax.vv         v2, v4, v5              \n\t"
        "vfmax.vv         v3, v6, v7              \n\t"

        "vfmax.vv         v0, v0, v1              \n\t"
        "vfmax.vv         v1, v2, v3              \n\t"

        "vfmax.vv         v0, v0, v1              \n\t"

        "vfmax.vv         v0, v0, v8              \n\t"

        "blez             t2, finish_mark%=       \n\t"
        "vle16.v          v9, (t3)                \n\t"
        "vfmax.vv         v0, v0, v9              \n\t"

        "finish_mark%=:                           \n\t"
        "vfmax.vf         v0, v0, %[min]          \n\t"
        "vfmin.vf         v0, v0, %[max]          \n\t"
        "vse16.v          v0, (t3)                \n\t"
        "add              t3, t3, t0              \n\t"
        "bnez             t1, first_c_loop%=      \n\t"
        "first_end%=:                             \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8)
        : [c] "r"(channels), [min] "f"(min), [max] "f"(max), [eStart] "r"(kernel_elements_idx), [o] "r"(out)
        : "cc", "t0", "t1", "t2", "t3");
}

SPINE_FORCE_INLINE void _spe_maxpool_nc_f32f32_k9_clip(const void * i0,
                                                       const void * i1,
                                                       const void * i2,
                                                       const void * i3,
                                                       const void * i4,
                                                       const void * i5,
                                                       const void * i6,
                                                       const void * i7,
                                                       const void * i8,
                                                       void *       out,
                                                       float        min,
                                                       float        max,
                                                       int64_t      channels,
                                                       int64_t      kernel_elements_idx) {
    __asm__ volatile(  //
        "addi             t1, %[c], 0             \n\t"
        "blez             t1, first_end%=         \n\t"
        "mv               t2, %[eStart]           \n\t"
        "mv               t3, %[o]                \n\t"
        "first_c_loop%=:                          \n\t"
        "vsetvli          t0, t1, e32, m1, tu, mu \n\t"
        "sub              t1, t1, t0              \n\t"
        "slli             t0, t0, 2               \n\t"
        "vle32.v          v0, (%[i0])             \n\t"
        "add              %[i0], %[i0], t0        \n\t"
        "vle32.v          v1, (%[i1])             \n\t"
        "add              %[i1], %[i1], t0        \n\t"
        "vle32.v          v2, (%[i2])             \n\t"
        "add              %[i2], %[i2], t0        \n\t"
        "vle32.v          v3, (%[i3])             \n\t"
        "add              %[i3], %[i3], t0        \n\t"
        "vle32.v          v4, (%[i4])             \n\t"
        "add              %[i4], %[i4], t0        \n\t"
        "vle32.v          v5, (%[i5])             \n\t"
        "add              %[i5], %[i5], t0        \n\t"
        "vle32.v          v6, (%[i6])             \n\t"
        "add              %[i6], %[i6], t0        \n\t"
        "vle32.v          v7, (%[i7])             \n\t"
        "add              %[i7], %[i7], t0        \n\t"
        "vle32.v          v8, (%[i8])             \n\t"
        "add              %[i8], %[i8], t0        \n\t"

        "vfmax.vv         v0, v0, v1              \n\t"
        "vfmax.vv         v1, v2, v3              \n\t"
        "vfmax.vv         v2, v4, v5              \n\t"
        "vfmax.vv         v3, v6, v7              \n\t"

        "vfmax.vv         v0, v0, v1              \n\t"
        "vfmax.vv         v1, v2, v3              \n\t"

        "vfmax.vv         v0, v0, v1              \n\t"

        "vfmax.vv         v0, v0, v8              \n\t"

        "blez             t2, finish_mark%=       \n\t"
        "vle32.v          v9, (t3)                \n\t"
        "vfmax.vv         v0, v0, v9              \n\t"

        "finish_mark%=:                           \n\t"
        "vfmax.vf         v0, v0, %[min]          \n\t"
        "vfmin.vf         v0, v0, %[max]          \n\t"
        "vse32.v          v0, (t3)                \n\t"
        "add              t3, t3, t0              \n\t"
        "bnez             t1, first_c_loop%=      \n\t"
        "first_end%=:                             \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8)
        : [c] "r"(channels), [min] "f"(min), [max] "f"(max), [eStart] "r"(kernel_elements_idx), [o] "r"(out)
        : "cc", "t0", "t1", "t2", "t3");
}

}  // namespace mlir::speir::spekernel::rvv
