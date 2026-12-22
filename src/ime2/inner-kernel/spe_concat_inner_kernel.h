// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel::ime2 {
SPINE_FORCE_INLINE void _spe_concat_x8_n3c32_n1c96_ime2(void **         inputs,
                                                        const int64_t * input_offsets,
                                                        void *          output,
                                                        int64_t         output_offset,
                                                        int64_t         rows) {
    const auto * src0 = reinterpret_cast<const uint8_t *>(inputs[0]) + input_offsets[0];
    const auto * src1 = reinterpret_cast<const uint8_t *>(inputs[1]) + input_offsets[1];
    const auto * src2 = reinterpret_cast<const uint8_t *>(inputs[2]) + input_offsets[2];
    auto *       dst  = reinterpret_cast<uint8_t *>(output) + output_offset;

    __asm__ volatile(
        "srli             t2, %[rows], 2                        \n\t"
        "beqz             t2, OUT%=                             \n\t"
        "addi             s1, %[dst], 0                         \n\t"
        "addi             a1, %[src0], 0                        \n\t"
        "addi             a2, %[src1], 0                        \n\t"
        "addi             a3, %[src2], 0                        \n\t"
        "LOOP%=:                                                \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"

        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v2, (a2)                              \n\t"
        "add              a2, a2, t0                            \n\t"
        "vle8.v           v4, (a3)                              \n\t"
        "add              a3, a3, t0                            \n\t"

        // b2n4c32 -> n4b2c32
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "smt.vpack.vv     v8, v0, v2, 2                         \n\t"
        "smt.vpack.vv     v10, v4, v6, 2                        \n\t"

        // b2n4c64 -> n4b2c64
        "smt.vpack.vv     v16, v8, v10, 3                       \n\t"
        "smt.vpack.vv     v18, v9, v11, 3                       \n\t"

        "li               t0, 96                                \n\t"
        "vsetvli          t0, t0, e8, m1, tu, mu                \n\t"
        "vse8.v           v16, (s1)                             \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v17, (s1)                             \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v18, (s1)                             \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v19, (s1)                             \n\t"
        "add              s1, s1, t0                            \n\t"
        "addi             t2, t2, -1                            \n\t"
        "bnez             t2, LOOP%=                            \n\t"
        "OUT%=:                                                 \n\t"

        :
        : [src0] "r"(src0), [src1] "r"(src1), [src2] "r"(src2), [dst] "r"(dst), [rows] "r"(rows)
        : "cc", "memory", "t0", "t2", "a1", "a2", "a3", "s1");
}

SPINE_FORCE_INLINE void _spe_concat_x8_n4c32_n1c128_ime2(void **         inputs,
                                                         const int64_t * input_offsets,
                                                         void *          output,
                                                         int64_t         output_offset,
                                                         int64_t         rows) {
    const auto * src0 = reinterpret_cast<const uint8_t *>(inputs[0]) + input_offsets[0];
    const auto * src1 = reinterpret_cast<const uint8_t *>(inputs[1]) + input_offsets[1];
    const auto * src2 = reinterpret_cast<const uint8_t *>(inputs[2]) + input_offsets[2];
    const auto * src3 = reinterpret_cast<const uint8_t *>(inputs[3]) + input_offsets[3];
    auto *       dst  = reinterpret_cast<uint8_t *>(output) + output_offset;

    __asm__ volatile(
        "srli             t2, %[rows], 2                        \n\t"
        "beqz             t2, OUT%=                             \n\t"
        "addi             s1, %[dst], 0                         \n\t"
        "addi             a1, %[src0], 0                        \n\t"
        "addi             a2, %[src1], 0                        \n\t"
        "addi             a3, %[src2], 0                        \n\t"
        "addi             a4, %[src3], 0                        \n\t"
        "LOOP%=:                                                \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"

        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v2, (a2)                              \n\t"
        "add              a2, a2, t0                            \n\t"
        "vle8.v           v4, (a3)                              \n\t"
        "add              a3, a3, t0                            \n\t"
        "vle8.v           v6, (a4)                              \n\t"
        "add              a4, a4, t0                            \n\t"

        // b2n4c32 -> n4b2c32
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "smt.vpack.vv     v8, v0, v2, 2                         \n\t"
        "smt.vpack.vv     v10, v4, v6, 2                        \n\t"

        // b2n4c64 -> n4b2c64
        "smt.vpack.vv     v16, v8, v10, 3                       \n\t"
        "smt.vpack.vv     v18, v9, v11, 3                       \n\t"

        "vsetvli          t0, zero, e8, m4, tu, mu              \n\t"
        "vse8.v           v16, (s1)                             \n\t"
        "add              s1, s1, t0                            \n\t"
        "addi             t2, t2, -1                            \n\t"
        "bnez             t2, LOOP%=                            \n\t"
        "OUT%=:                                                 \n\t"

        :
        : [src0] "r"(src0), [src1] "r"(src1), [src2] "r"(src2), [src3] "r"(src3), [dst] "r"(dst), [rows] "r"(rows)
        : "cc", "memory", "t0", "t2", "a1", "a2", "a3", "a4", "s1");
}

}  // namespace mlir::speir::spekernel::ime2
