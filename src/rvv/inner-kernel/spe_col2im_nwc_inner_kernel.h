// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE bool _spe_col2im_nwc_i32_i8_requant_overlap(
    const int32_t * data_col,
    int8_t *        data_im,
    int64_t         group_channels,
    int64_t         input_h,
    int64_t         input_w,
    int64_t         dkernel_h,
    int64_t         dkernel_w,
    int64_t         stride_h,
    int64_t         stride_w,
    int64_t         col_hw_stride,
    int64_t         ih,
    int64_t         iw,
    int64_t         ikh,
    int64_t         ikw,
    const float *   scale,
    const float *   bias,
    int32_t         zero_point,
    int32_t         min_value,
    int32_t         max_value
) {
    constexpr int64_t kMaxOverlapSources = 64;
    const int32_t *   sources[kMaxOverlapSources];
    int64_t           source_count = 0;

    int64_t cur_ih = ih;
    for (int64_t ikh_t = ikh; ikh_t < dkernel_h; ikh_t += stride_h, --cur_ih) {
        int64_t cur_iw = iw;
        for (int64_t ikw_t = ikw; ikw_t < dkernel_w; ikw_t += stride_w, --cur_iw) {
            if (cur_iw < 0 || cur_ih < 0 || cur_iw >= input_w || cur_ih >= input_h) {
                continue;
            }
            if (source_count == kMaxOverlapSources) {
                return false;
            }
            sources[source_count++] =
                data_col + (cur_ih * input_w + cur_iw) * col_hw_stride + (ikh_t * dkernel_w + ikw_t) * group_channels;
        }
    }

    if (group_channels <= 0) {
        return true;
    }

    const int32_t ** source_ptrs = sources;
    int64_t          channels    = group_channels;

    __asm__ volatile(
        // clang-format off
        "mv                  a0, %[DST]                         \n\t"
        "mv                  a1, %[SCALE]                       \n\t"
        "mv                  a2, %[SOURCE_PTRS]                 \n\t"
        "mv                  a3, %[CHANNELS]                    \n\t"
        "li                  t5, 0                              \n\t"
        "beqz                a3, DONE%=                         \n\t"

        "CHANNEL_LOOP%=:                                        \n\t"
        "vsetvli            t0, a3, e32, m2, tu, mu             \n\t"
        "vmv.v.i             v0, 0                              \n\t"
        "mv                  t1, a2                             \n\t"
        "mv                  t2, %[SOURCE_COUNT]                \n\t"
        "beqz                t2, POST_ACC%=                     \n\t"

        "SOURCE_LOOP%=:                                         \n\t"
        "ld                  t3, 0(t1)                          \n\t"
        "add                 t3, t3, t5                         \n\t"
        "vle32.v             v2, (t3)                           \n\t"
        "vfcvt.f.x.v         v4, v2                             \n\t"
        "vfadd.vv            v0, v0, v4                         \n\t"
        "addi                t1, t1, 8                          \n\t"
        "addi                t2, t2, -1                         \n\t"
        "bnez                t2, SOURCE_LOOP%=                  \n\t"

        "POST_ACC%=:                                            \n\t"
        "vle32.v             v6, (a1)                           \n\t"
        "vfmul.vv            v0, v0, v6                         \n\t"
        "beqz                %[BIAS], NO_BIAS%=                 \n\t"
        "add                 t3, %[BIAS], t5                    \n\t"
        "vle32.v             v6, (t3)                           \n\t"
        "vfadd.vv            v0, v0, v6                         \n\t"

        "NO_BIAS%=:                                             \n\t"
        "vsetvli             zero, t0, e16, m1, tu, mu          \n\t"
        "vfncvt.x.f.w        v8, v0                             \n\t"
        "vadd.vx             v8, v8, %[ZERO_POINT]              \n\t"
        "vmax.vx             v8, v8, %[MIN_VALUE]               \n\t"
        "vmin.vx             v8, v8, %[MAX_VALUE]               \n\t"
        "vsetvli             zero, t0, e8, mf2, tu, mu          \n\t"
        "vnclip.wx           v10, v8, zero                      \n\t"
        "vse8.v              v10, (a0)                          \n\t"
        "add                 a0, a0, t0                         \n\t"
        "slli                t4, t0, 2                          \n\t"
        "add                 a1, a1, t4                         \n\t"
        "add                 t5, t5, t4                         \n\t"
        "sub                 a3, a3, t0                         \n\t"
        "bnez                a3, CHANNEL_LOOP%=                 \n\t"

        "DONE%=:                                                \n\t"
        // clang-format on
        :
        : [DST] "r"(data_im), [SCALE] "r"(scale), [BIAS] "r"(bias), [SOURCE_PTRS] "r"(source_ptrs),
          [SOURCE_COUNT] "r"(source_count), [CHANNELS] "r"(channels), [ZERO_POINT] "r"(zero_point),
          [MIN_VALUE] "r"(min_value), [MAX_VALUE] "r"(max_value)
        : "memory", "cc", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5");

    return true;
}

}  // namespace mlir::speir::spekernel::rvv
