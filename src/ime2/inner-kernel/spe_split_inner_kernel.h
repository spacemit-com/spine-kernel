// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"
#include <cstring>

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_split_x8_c32(
    const int8_t * __restrict src,
    int64_t rows,
    int8_t * __restrict dst0,
    int8_t * __restrict dst1) {
    constexpr int64_t cols = 32;
    constexpr int64_t split_size = 16;

    __asm__ volatile(
      "srli                 t2, %[rows], 5                \n\t"
      "addi                 a1, %[lhs], 0                 \n\t"
      "addi                 a2, %[lhs], 128               \n\t"
      "addi                 a3, %[lhs], 128*2             \n\t"
      "addi                 a4, %[lhs], 128*3             \n\t"
      "addi                 s1, %[rhs], 0                 \n\t"
      "addi                 s2, %[rhs], 128               \n\t"
      "addi                 s3, %[rhs], 128*2             \n\t"
      "addi                 s4, %[rhs], 128*3             \n\t"

      "loop%=:                                            \n\t"
      "addi                 t2, t2, -1                    \n\t"
      "vsetvli              t0, zero, e8, m8, tu, mu      \n\t"
      "vle8.v               v0, (%[src])                  \n\t"
      "add                  %[src], %[src], t0            \n\t"
      "vsetvli              t0, zero, e8, m1, tu, mu      \n\t"
      "smt.vpack.vv         v8, v0, v1, 1                 \n\t"
      "smt.vpack.vv         v10, v2, v3, 1                \n\t"
      "smt.vpack.vv         v12, v4, v5, 1                \n\t"
      "smt.vpack.vv         v14, v6, v7, 1                \n\t"

      "smt.vpack.vv         v16, v8, v9, 1                \n\t"
      "smt.vpack.vv         v18, v10, v11, 1              \n\t"
      "smt.vpack.vv         v20, v12, v13, 1              \n\t"
      "smt.vpack.vv         v22, v14, v15, 1              \n\t"

      "smt.vpack.vv         v24, v16, v17, 1              \n\t"
      "smt.vpack.vv         v26, v18, v19, 1              \n\t"
      "smt.vpack.vv         v28, v20, v21, 1              \n\t"
      "smt.vpack.vv         v30, v22, v23, 1              \n\t"

      "vse8.v               v24, (a1)                     \n\t"
      "addi                 a1, a1, 128*4                 \n\t"
      "vse8.v               v26, (a2)                     \n\t"
      "addi                 a2, a2, 128*4                 \n\t"
      "vse8.v               v28, (a3)                     \n\t"
      "addi                 a3, a3, 128*4                 \n\t"
      "vse8.v               v30, (a4)                     \n\t"
      "addi                 a4, a4, 128*4                 \n\t"

      "vse8.v               v25, (s1)                     \n\t"
      "addi                 s1, s1, 128*4                 \n\t"
      "vse8.v               v27, (s2)                     \n\t"
      "addi                 s2, s2, 128*4                 \n\t"
      "vse8.v               v29, (s3)                     \n\t"
      "addi                 s3, s3, 128*4                 \n\t"
      "vse8.v               v31, (s4)                     \n\t"
      "addi                 s4, s4, 128*4                 \n\t"
      "bnez                 t2, loop%=                    \n\t"
      :[src] "+r"(src), [lhs] "+r"(dst0), [rhs] "+r"(dst1)
      :[rows] "r"(rows)
      : "cc", "t2", "t0",
        "a1", "a2", "a3", "a4",
        "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_split_x8_c64(
    const int8_t * __restrict src,
    int64_t rows,
    int8_t * __restrict dst0,
    int8_t * __restrict dst1) {
    constexpr int64_t cols = 64;
    constexpr int64_t split_size = 32;

    __asm__ volatile(
      "srli                 t2, %[rows], 4                \n\t"
      "addi                 a1, %[lhs], 0                 \n\t"
      "addi                 a2, %[lhs], 128               \n\t"
      "addi                 a3, %[lhs], 128*2             \n\t"
      "addi                 a4, %[lhs], 128*3             \n\t"
      "addi                 s1, %[rhs], 0                 \n\t"
      "addi                 s2, %[rhs], 128               \n\t"
      "addi                 s3, %[rhs], 128*2             \n\t"
      "addi                 s4, %[rhs], 128*3             \n\t"

      "loop%=:                                            \n\t"
      "addi                 t2, t2, -1                    \n\t"
      "vsetvli              t0, zero, e8, m8, tu, mu      \n\t"
      "vle8.v               v0, (%[src])                  \n\t"
      "add                  %[src], %[src], t0            \n\t"
      "vsetvli              t0, zero, e8, m1, tu, mu      \n\t"

      "smt.vpack.vv         v8, v0, v1, 2                 \n\t"
      "smt.vpack.vv         v10, v2, v3, 2                \n\t"
      "smt.vpack.vv         v12, v4, v5, 2                \n\t"
      "smt.vpack.vv         v14, v6, v7, 2                \n\t"

      "smt.vpack.vv         v16, v8, v9, 2                \n\t"
      "smt.vpack.vv         v18, v10, v11, 2              \n\t"
      "smt.vpack.vv         v20, v12, v13, 2              \n\t"
      "smt.vpack.vv         v22, v14, v15, 2              \n\t"

      "vse8.v               v16, (a1)                     \n\t"
      "addi                 a1, a1, 128*4                 \n\t"
      "vse8.v               v18, (a2)                     \n\t"
      "addi                 a2, a2, 128*4                 \n\t"
      "vse8.v               v20, (a3)                     \n\t"
      "addi                 a3, a3, 128*4                 \n\t"
      "vse8.v               v22, (a4)                     \n\t"
      "addi                 a4, a4, 128*4                 \n\t"

      "vse8.v               v17, (s1)                     \n\t"
      "addi                 s1, s1, 128*4                 \n\t"
      "vse8.v               v19, (s2)                     \n\t"
      "addi                 s2, s2, 128*4                 \n\t"
      "vse8.v               v21, (s3)                     \n\t"
      "addi                 s3, s3, 128*4                 \n\t"
      "vse8.v               v23, (s4)                     \n\t"
      "addi                 s4, s4, 128*4                 \n\t"

      "bnez                 t2, loop%=                    \n\t"
      :[src] "+r"(src), [lhs] "+r"(dst0), [rhs] "+r"(dst1)
      :[rows] "r"(rows)
      : "cc", "t2", "t0",
        "a1", "a2", "a3", "a4",
        "s1", "s2", "s3", "s4");
}

}  // namespace mlir::speir::spekernel::ime2
