// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

// Convert one aligned N32xK16 tile using full 128-byte vector registers.
// vlse64.v gathers the 16 even/odd N rows, then smt.vpack.vv interleaves the even/odd
// K results into the paired-N output order.
SPINE_FORCE_INLINE void _spe_shuffle_pack_x4_n32k16_vpack(const void * in, const int64_t in_stride_0, void * out) {
    __asm__ volatile(
        "addi              a1, %[src], 0                     \n\t"
        "add               a2, a1, %[is0]                    \n\t"
        "slli              t1, %[is0], 1                     \n\t"
        "vsetvli           t0, zero, e64, m1, tu, mu         \n\t"
        "vlse64.v          v0, (a1), t1                      \n\t"
        "vlse64.v          v1, (a2), t1                      \n\t"
        "vsetvli           t0, zero, e8, m1, tu, mu          \n\t"
        "vand.vi           v2, v0, 15                        \n\t"
        "vsll.vi           v3, v1, 4                         \n\t"
        "vor.vv            v2, v2, v3                        \n\t"
        "vsrl.vi           v4, v0, 4                         \n\t"
        "vand.vi           v5, v1, -16                       \n\t"
        "vor.vv            v4, v4, v5                        \n\t"
        "smt.vpack.vv      v16, v2, v4, 0                    \n\t"
        "vsetvli           t0, zero, e8, m2, tu, mu          \n\t"
        "vse8.v            v16, (%[dst])                     \n\t"
        :
        : [src] "r"(in), [dst] "r"(out), [is0] "r"(in_stride_0)
        : "cc", "memory", "t0", "t1", "a1", "a2", "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17");
}

// Convert one complete N32xK16 tile from adjacent-K packed x4 to paired-N
// packed x4 with short vectors. This path also supports unaligned input rows.
SPINE_FORCE_INLINE void _spe_shuffle_pack_x4_n32k16(const void * in, const int64_t in_stride_0, void * out) {
    __asm__ volatile(
        "addi              a1, %[src], 0                     \n\t"
        "addi              a2, %[dst], 0                     \n\t"
        "li                t1, 8                             \n\t"
        "vsetvli           t0, t1, e8, m1, tu, mu            \n\t"
        "li                t2, 2                             \n\t"
        "li                t3, 16                            \n\t"
        "SHUFFLE_PACK_X4_LOOP%=:                             \n\t"
        "vle8.v            v0, (a1)                          \n\t"
        "add               a1, a1, %[is0]                    \n\t"
        "vle8.v            v1, (a1)                          \n\t"
        "add               a1, a1, %[is0]                    \n\t"
        "vand.vi           v2, v0, 15                        \n\t"
        "vsll.vi           v3, v1, 4                         \n\t"
        "vor.vv            v2, v2, v3                        \n\t"
        "vsrl.vi           v4, v0, 4                         \n\t"
        "vand.vi           v5, v1, -16                       \n\t"
        "vor.vv            v4, v4, v5                        \n\t"
        "vsse8.v           v2, (a2), t2                      \n\t"
        "addi              a2, a2, 1                         \n\t"
        "vsse8.v           v4, (a2), t2                      \n\t"
        "addi              a2, a2, 15                        \n\t"
        "addi              t3, t3, -1                        \n\t"
        "bnez              t3, SHUFFLE_PACK_X4_LOOP%=        \n\t"
        :
        : [src] "r"(in), [dst] "r"(out), [is0] "r"(in_stride_0)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2");
}

}  // namespace mlir::speir::spekernel::ime2
