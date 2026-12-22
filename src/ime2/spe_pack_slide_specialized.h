// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_pack_slide_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {


static void _spe_pack_x8_n16_specialized_inner0_outer0(const int8_t * src_raw,
                                                       int8_t *       dst_raw,
                                                       int64_t        in_slide0,
                                                       int64_t        in_size0,
                                                       int64_t        out_size0,
                                                       int8_t         pad_val) {

    int64_t left_pad_cnt  = in_slide0 * 16;
    int64_t right_pad_cnt = (out_size0 * 16 - in_slide0 - in_size0) * 16;
    right_pad_cnt         = right_pad_cnt > 0 ? right_pad_cnt : 0;
    int64_t main_cnt      = in_size0 * 16;

    __asm__ volatile(
        "vsetvli          t0, zero, e8, m8, tu, mu          \n\t"
        "vmv.v.x          v24, %[pad_val]                   \n\t"
        "blez             %[ln], LOOP_MAIN%=                \n\t"

        "LOOP_LEFT%=:                                       \n\t"
        "vsetvli          t0, %[ln], e8, m1, tu, mu         \n\t"
        "sub              %[ln], %[ln], t0                  \n\t"
        "vse8.v           v24, (%[dst])                     \n\t"
        "add              %[dst], %[dst], t0                \n\t"
        "bnez             %[ln], LOOP_LEFT%=                \n\t"

        "LOOP_MAIN%=:                                       \n\t"
        "vsetvli          t0, %[mn], e8, m8, tu, mu         \n\t"
        "sub              %[mn], %[mn], t0                  \n\t"
        "vle8.v           v0, (%[src])                      \n\t"
        "add              %[src], %[src], t0                \n\t"
        "vse8.v           v0, (%[dst])                      \n\t"
        "add              %[dst], %[dst], t0                \n\t"
        "bnez             %[mn], LOOP_MAIN%=                \n\t"

        "blez             %[rn], END%=                      \n\t"
        "LOOP_RIGHT%=:                                      \n\t"
        "vsetvli          t0, %[rn], e8, m1, tu, mu         \n\t"
        "sub              %[rn], %[rn], t0                  \n\t"
        "vse8.v           v24, (%[dst])                     \n\t"
        "add              %[dst], %[dst], t0                \n\t"
        "bnez             %[rn], LOOP_RIGHT%=               \n\t"
        "END%=:                                             \n\t"

        : [ln] "+r"(left_pad_cnt), [rn] "+r"(right_pad_cnt), [mn] "+r"(main_cnt),
          [src] "+r"(src_raw), [dst] "+r"(dst_raw)
        : [pad_val] "r"(pad_val)
        : "cc", "t0");
}


} // namespace mlir::speir::spekernel::ime2
