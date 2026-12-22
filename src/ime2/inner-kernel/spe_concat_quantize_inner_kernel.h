// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_concat_quantize_x8_single_input(const int8_t * __restrict src,
                                                             int64_t src_stride_row,
                                                             int64_t rows,
                                                             int64_t cols,
                                                             float   input_scale,
                                                             int32_t input_zp,
                                                             float   output_scale,
                                                             int32_t output_zp,
                                                             int8_t * __restrict dst,
                                                             int64_t dst_stride_row) {
#if 1
    float scale_ratio = input_scale / output_scale;
    __asm__ volatile(
        "LOOP_ROW%=:                                                            \n\t"

        "mv                         a1, %[src]                                  \n\t"
        "mv                         s1, %[dst]                                  \n\t"
        "mv                         t2, %[col]                                  \n\t"

        "LOOP_COL%=:                                                            \n\t"

        "vsetvli                    t0, t2, e8, m1, tu, mu                      \n\t"
        "sub                        t2, t2, t0                                  \n\t"
        "vle8.v                     v1, (a1)                                    \n\t"
        "add                        a1, a1, t0                                  \n\t"
        "vwsub.vx                   v0, v1, %[in_zp]                            \n\t"

        "vsetvli                    t0, t0, e16, m2, tu, mu                     \n\t"
        "vfwcvt.f.x.v               v4, v0                                      \n\t"

        "vsetvli                    t0, t0, e32, m4, tu, mu                     \n\t"
        "vfmul.vf                   v4, v4, %[in_scale]                         \n\t"

        "vsetvli                    t0, t0, e16, m2, tu, mu                     \n\t"
        "vfncvt.x.f.w               v0, v4                                      \n\t"
        "vsadd.vx                   v0, v0, %[out_zp]                           \n\t"

        "vsetvli                    t0, t0, e8, m1, tu, mu                      \n\t"
        "vnclip.wx                  v0, v0, zero                                \n\t"
        "vse8.v                     v0, (s1)                                    \n\t"
        "add                        s1, s1, t0                                  \n\t"

        "bnez                       t2, LOOP_COL%=                              \n\t"

        "add                        %[src], %[src], %[in_stride]                \n\t"
        "add                        %[dst], %[dst], %[dst_stride]               \n\t"

        "addi                       %[row], %[row], -1                          \n\t"

        "bnez                       %[row], LOOP_ROW%=                          \n\t"
        : [row] "+r"(rows)
        : [col] "r"(cols), [src] "r"(src), [dst] "r"(dst), [in_scale] "f"(scale_ratio), [in_zp] "r"(input_zp),
          [out_scale] "f"(output_scale), [out_zp] "r"(output_zp), [in_stride] "r"(src_stride_row),
          [dst_stride] "r"(dst_stride_row)
        : "memory", "cc", "t0", "t2", "a1", "s1");

#else
    _spe_fp16_ scale_ratio = static_cast<_spe_fp16_>(input_scale / output_scale);

    __asm__ volatile(
        "LOOP_ROW%=:                                                            \n\t"

        "mv                         a1, %[src]                                  \n\t"
        "mv                         s1, %[dst]                                  \n\t"
        "mv                         t2, %[col]                                  \n\t"

        "LOOP_COL%=:                                                            \n\t"

        "vsetvli                    t0, t2, e8, m1, tu, mu                      \n\t"
        "sub                        t2, t2, t0                                  \n\t"
        "vle8.v                     v1, (a1)                                    \n\t"
        "add                        a1, a1, t0                                  \n\t"
        "vwsub.vx                   v0, v1, %[in_zp]                            \n\t"

        "vsetvli                    t0, t0, e16, m2, tu, mu                     \n\t"
        "vfcvt.f.x.v                v4, v0                                      \n\t"

        "vfmul.vf                   v4, v4, %[io_scale]                         \n\t"

        "vfcvt.x.f.v                v0, v4                                      \n\t"
        "vsadd.vx                   v0, v0, %[out_zp]                           \n\t"

        "vsetvli                    t0, t0, e8, m1, tu, mu                      \n\t"
        "vnclip.wx                  v0, v0, zero                                \n\t"
        "vse8.v                     v0, (s1)                                    \n\t"
        "add                        s1, s1, t0                                  \n\t"

        "bnez                       t2, LOOP_COL%=                              \n\t"

        "add                        %[src], %[src], %[in_stride]                \n\t"
        "add                        %[dst], %[dst], %[dst_stride]               \n\t"
        "addi                       %[row], %[row], -1                          \n\t"

        "bnez                       %[row], LOOP_ROW%=                          \n\t"
        : [row] "+r"(rows)
        : [col] "r"(cols), [src] "r"(src), [dst] "r"(dst), [io_scale] "f"(scale_ratio),
          [in_zp] "r"(input_zp), [out_zp] "r"(output_zp), [in_stride] "r"(src_stride_row),
          [dst_stride] "r"(dst_stride_row)
        : "memory", "cc", "t0", "t2", "a1", "s1");
#endif
}

}  // namespace mlir::speir::spekernel::ime2
