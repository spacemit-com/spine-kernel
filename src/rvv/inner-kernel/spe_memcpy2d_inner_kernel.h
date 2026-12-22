// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_memcpy2d(const int8_t * in,
                                      int64_t        in_stride,
                                      int8_t *       out,
                                      int64_t        out_stride,
                                      int64_t        n,
                                      int64_t        bytes) {
    if (n <= 0 || bytes <= 0) {
        return;
    }

    const int64_t vector_bytes = __riscv_vlenb();
    if (bytes > vector_bytes && (vector_bytes != 128 || bytes > 2 * vector_bytes)) {
        for (int64_t row = 0; row < n; ++row) {
            spe_memcpy(out + row * out_stride, in + row * in_stride, bytes);
        }
        return;
    }

    // Both LMULs use even vector registers. Set up four row addresses before issuing
    // each group of loads or stores to keep the vector operations consecutive.
    __asm__ volatile(
        "ble            %[bytes], %[vector_bytes], memcpy2d_m1%= \n\t"
        "vsetvli        zero, %[bytes], e8, m2, ta, ma           \n\t"
        "j              memcpy2d_main%=                          \n\t"
        "memcpy2d_m1%=:                                          \n\t"
        "vsetvli        zero, %[bytes], e8, m1, ta, ma           \n\t"
        "memcpy2d_main%=:                                        \n\t"
        "srli           t0, %[rows], 3                           \n\t"
        "beqz           t0, memcpy2d_tail%=                      \n\t"
        "slli           t1, %[in_stride], 1                      \n\t"
        "slli           t2, %[out_stride], 1                     \n\t"
        "slli           t6, t1, 1                                \n\t"
        "slli           a0, t2, 1                                \n\t"
        "memcpy2d_main_loop%=:                                   \n\t"
        "add            t3, %[s], %[in_stride]                   \n\t"
        "add            t4, %[s], t1                             \n\t"
        "add            t5, t3, t1                               \n\t"
        "vle8.v         v0, (%[s])                               \n\t"
        "vle8.v         v2, (t3)                                 \n\t"
        "vle8.v         v4, (t4)                                 \n\t"
        "vle8.v         v6, (t5)                                 \n\t"
        "add            %[s], %[s], t6                           \n\t"
        "add            t3, t3, t6                               \n\t"
        "add            t4, t4, t6                               \n\t"
        "add            t5, t5, t6                               \n\t"
        "vle8.v         v8, (%[s])                               \n\t"
        "vle8.v         v10, (t3)                                \n\t"
        "vle8.v         v12, (t4)                                \n\t"
        "vle8.v         v14, (t5)                                \n\t"
        "add            %[s], %[s], t6                           \n\t"
        //
        "add            t3, %[d], %[out_stride]                  \n\t"
        "add            t4, %[d], t2                             \n\t"
        "add            t5, t3, t2                               \n\t"
        "vse8.v         v0, (%[d])                               \n\t"
        "vse8.v         v2, (t3)                                 \n\t"
        "vse8.v         v4, (t4)                                 \n\t"
        "vse8.v         v6, (t5)                                 \n\t"
        "add            %[d], %[d], a0                           \n\t"
        "add            t3, t3, a0                               \n\t"
        "add            t4, t4, a0                               \n\t"
        "add            t5, t5, a0                               \n\t"
        "vse8.v         v8, (%[d])                               \n\t"
        "vse8.v         v10, (t3)                                \n\t"
        "vse8.v         v12, (t4)                                \n\t"
        "vse8.v         v14, (t5)                                \n\t"
        "add            %[d], %[d], a0                           \n\t"
        //
        "addi           t0, t0, -1                               \n\t"
        "bnez           t0, memcpy2d_main_loop%=                 \n\t"
        "memcpy2d_tail%=:                                        \n\t"
        "andi           t0, %[rows], 7                           \n\t"
        "beqz           t0, memcpy2d_done%=                      \n\t"
        "memcpy2d_tail_loop%=:                                   \n\t"
        "vle8.v         v0, (%[s])                               \n\t"
        "add            %[s], %[s], %[in_stride]                 \n\t"
        "vse8.v         v0, (%[d])                               \n\t"
        "add            %[d], %[d], %[out_stride]                \n\t"
        "addi           t0, t0, -1                               \n\t"
        "bnez           t0, memcpy2d_tail_loop%=                 \n\t"
        "memcpy2d_done%=:                                        \n\t"
        : [s] "+&r"(in), [d] "+&r"(out)
        : [in_stride] "r"(in_stride), [out_stride] "r"(out_stride), [rows] "r"(n), [bytes] "r"(bytes),
          [vector_bytes] "r"(vector_bytes)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
}

}  // namespace mlir::speir::spekernel::rvv
