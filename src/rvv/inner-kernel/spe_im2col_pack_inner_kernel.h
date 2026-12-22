// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_im2col_pack_copy_8_f32(float * dst, const float * src) {
#if defined(__riscv_vector)
    asm volatile(
        "li               t0, 8                        \n\t"
        "mv               t1, %[src]                   \n\t"
        "mv               t2, %[dst]                   \n\t"
        "1:                                            \n\t"
        "vsetvli         t3, t0, e32, m1, ta, ma       \n\t"
        "vle32.v         v0, (t1)                      \n\t"
        "slli             t4, t3, 2                    \n\t"
        "vse32.v         v0, (t2)                      \n\t"
        "add              t1, t1, t4                   \n\t"
        "add              t2, t2, t4                   \n\t"
        "sub              t0, t0, t3                   \n\t"
        "bnez             t0, 1b                       \n\t"
        :
        : [src] "r"(src), [dst] "r"(dst)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "v0");
#else
    for (int64_t i = 0; i < 8; i++) {
        dst[i] = src[i];
    }
#endif
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_s8_m8k8_k3x4s2_ic4(int8_t *                       input_ptr,
                                                               int8_t *                       output_ptr,
                                                               const std::array<int64_t, 2> & in_stride,
                                                               const std::array<int64_t, 2> & out_stride) {
#if defined(__riscv_vector)
    const int64_t out_k_step = out_stride[1] * 2;

    // A complete same-row MB8 contains two 64B KC panels per KH.
    // Byte loads permit the caller's unaligned offsets and physical pitches.
    asm volatile(
        "mv             t0, %[in_ptr]                           \n\t"
        "mv             t1, %[out_ptr]                          \n\t"
        "li             t2, 3                                   \n\t"
        "KH_LPST%=:                                             \n\t"
        "mv             a0, t0                                  \n\t"
        "mv             a1, t1                                  \n\t"
        "addi           a2, t0, 8                               \n\t"
        "add            a3, t1, %[out_s1]                       \n\t"
        "li             t3, 64                                  \n\t"
        "COPY_LPST%=:                                           \n\t"
        "vsetvli        t4, t3, e8, m2, ta, ma                   \n\t"
        "vle8.v         v0, (a0)                                \n\t"
        "vle8.v         v2, (a2)                                \n\t"
        "vse8.v         v0, (a1)                                \n\t"
        "vse8.v         v2, (a3)                                \n\t"
        "add            a0, a0, t4                              \n\t"
        "add            a1, a1, t4                              \n\t"
        "add            a2, a2, t4                              \n\t"
        "add            a3, a3, t4                              \n\t"
        "sub            t3, t3, t4                              \n\t"
        "bnez           t3, COPY_LPST%=                         \n\t"
        "add            t0, t0, %[in_s0]                        \n\t"
        "add            t1, t1, %[out_k_step]                   \n\t"
        "addi           t2, t2, -1                              \n\t"
        "bnez           t2, KH_LPST%=                           \n\t"
        :
        : [in_ptr] "r"(input_ptr), [out_ptr] "r"(output_ptr), [in_s0] "r"(in_stride[0]), [out_s1] "r"(out_stride[1]),
          [out_k_step] "r"(out_k_step)
        : "memory", "t0", "t1", "t2", "t3", "t4", "a0", "a1", "a2", "a3", "v0", "v1", "v2", "v3");
#else
    SPE_UNUSED_PARAMETER(input_ptr);
    SPE_UNUSED_PARAMETER(output_ptr);
    SPE_UNUSED_PARAMETER(in_stride);
    SPE_UNUSED_PARAMETER(out_stride);
#endif
}

#if defined(__riscv_vector)
SPINE_FORCE_INLINE void _spe_im2col_pack_2d_s8_m8k8_k6x6s2_ic4(const int8_t *                 input_ptr,
                                                               int8_t *                       output_ptr,
                                                               const std::array<int64_t, 2> & in_stride,
                                                               const std::array<int64_t, 2> & out_stride) {
    // At C4 and stride two, the M step equals KB8. Each kernel row
    // contributes three 64-byte panels whose source spans overlap by 56 bytes.
    const int64_t out_k_row = 3 * out_stride[1];
    asm volatile(
        "mv             t0, %[in_ptr]                           \n\t"
        "mv             t1, %[out_ptr]                          \n\t"
        "li             t2, 6                                   \n\t"
        "KH_LPST%=:                                             \n\t"
        "mv             a0, t0                                  \n\t"
        "mv             a1, t1                                  \n\t"
        "add            a2, t1, %[out_s1]                       \n\t"
        "add            a3, a2, %[out_s1]                       \n\t"
        "li             t3, 64                                  \n\t"
        "COPY_LPST%=:                                           \n\t"
        "vsetvli        t4, t3, e8, m2, ta, ma                   \n\t"
        "addi           a4, a0, 8                               \n\t"
        "addi           a5, a0, 16                              \n\t"
        "vle8.v         v0, (a0)                                \n\t"
        "vle8.v         v2, (a4)                                \n\t"
        "vle8.v         v4, (a5)                                \n\t"
        "vse8.v         v0, (a1)                                \n\t"
        "vse8.v         v2, (a2)                                \n\t"
        "vse8.v         v4, (a3)                                \n\t"
        "add            a0, a0, t4                              \n\t"
        "add            a1, a1, t4                              \n\t"
        "add            a2, a2, t4                              \n\t"
        "add            a3, a3, t4                              \n\t"
        "sub            t3, t3, t4                              \n\t"
        "bnez           t3, COPY_LPST%=                         \n\t"
        "add            t0, t0, %[in_s0]                        \n\t"
        "add            t1, t1, %[out_k_row]                    \n\t"
        "addi           t2, t2, -1                              \n\t"
        "bnez           t2, KH_LPST%=                           \n\t"
        :
        : [in_ptr] "r"(input_ptr), [out_ptr] "r"(output_ptr), [in_s0] "r"(in_stride[0]), [out_s1] "r"(out_stride[1]),
          [out_k_row] "r"(out_k_row)
        : "memory", "t0", "t1", "t2", "t3", "t4", "a0", "a1", "a2", "a3", "a4", "a5", "v0", "v1", "v2", "v3", "v4",
          "v5");
}
#endif

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_s8_m8k8_k7x8s2_vlen256(int8_t *                       input_ptr,
                                                                   int8_t *                       output_ptr,
                                                                   const std::array<int64_t, 2> & in_stride,
                                                                   const std::array<int64_t, 2> & out_stride,
                                                                   const int64_t                  out_w,
                                                                   const int64_t                  oh_size,
                                                                   const int64_t                  wb_ic_divide) {
#if defined(__riscv_vector)
    const int64_t in_str0_x4    = in_stride[0] * 4;
    const int64_t in_str0_x2    = in_stride[0] * 2;
    const int64_t in_str1_x2    = in_stride[1] * 2;
    const int64_t out_k_step    = out_stride[1] * wb_ic_divide;
    const int64_t out_k_step_x2 = out_k_step * 2;
    const int64_t out_str1      = out_stride[1];

    asm volatile(
        "vsetvli        t0, zero, e64, m1, ta, ma               \n\t"
        "mv             t0, %[in_ptr]                           \n\t"
        "li             t1, 0                                   \n\t"

        // t2 = oh_size - 1: loop while t1 < t2 (i.e. rows t1 and t1+1 both valid)
        "addi           t2, %[oh_size], -1                      \n\t"
        "ble            t2, zero, OH_TAIL1_ENTRY%=              \n\t"

        "mv             t3, t0                                  \n\t"
        "li             t4, 0                                   \n\t"
        "OH_2ROW_LPST%=:                                        \n\t"
        "OW_2ROW_LPST%=:                                        \n\t"
        "mul            t5, t1, %[out_w]                        \n\t"
        "add            t5, t5, t4                              \n\t"
        "srli           t6, t5, 3                               \n\t"
        "andi           a0, t5, 7                               \n\t"
        "mul            t6, t6, %[out_s0]                       \n\t"
        "slli           a0, a0, 3                               \n\t"
        "add            a1, %[out_ptr], t6                      \n\t"
        "add            a1, a1, a0                              \n\t"

        "addi           a2, t1, 1                               \n\t"
        "mul            a2, a2, %[out_w]                        \n\t"
        "add            a2, a2, t4                              \n\t"
        "srli           a3, a2, 3                               \n\t"
        "andi           a4, a2, 7                               \n\t"
        "mul            a3, a3, %[out_s0]                       \n\t"
        "slli           a4, a4, 3                               \n\t"
        "add            a5, %[out_ptr], a3                      \n\t"
        "add            a5, a5, a4                              \n\t"

        "mv             a6, t3                                  \n\t"
        "add            a7, t3, %[in_s0]                        \n\t"
        "vle64.v        v0, (a6)                                \n\t"
        "add            a6, a6, %[in_str0_x2]                   \n\t"
        "vle64.v        v1, (a7)                                \n\t"
        "add            a7, a7, %[in_str0_x2]                   \n\t"
        "vle64.v        v2, (a6)                                \n\t"
        "add            a6, a6, %[in_str0_x2]                   \n\t"
        "vle64.v        v3, (a7)                                \n\t"
        "add            a7, a7, %[in_str0_x2]                   \n\t"
        "vle64.v        v4, (a6)                                \n\t"
        "add            a6, a6, %[in_str0_x2]                   \n\t"
        "vle64.v        v5, (a7)                                \n\t"
        "add            a7, a7, %[in_str0_x2]                   \n\t"
        "vle64.v        v6, (a6)                                \n\t"
        "add            a6, a6, %[in_str0_x2]                   \n\t"
        "vle64.v        v7, (a7)                                \n\t"
        "vle64.v        v8, (a6)                                \n\t"

        "mv             a6, a1                                  \n\t"
        "add            a7, a1, %[out_k_step]                   \n\t"
        "vsse64.v       v0, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v1, (a7), %[out_str1]                   \n\t"
        "add            a7, a7, %[out_k_step_x2]                \n\t"
        "vsse64.v       v2, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v3, (a7), %[out_str1]                   \n\t"
        "add            a7, a7, %[out_k_step_x2]                \n\t"
        "vsse64.v       v4, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v5, (a7), %[out_str1]                   \n\t"
        "vsse64.v       v6, (a6), %[out_str1]                   \n\t"

        "mv             a6, a5                                  \n\t"
        "add            a7, a5, %[out_k_step]                   \n\t"
        "vsse64.v       v2, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v3, (a7), %[out_str1]                   \n\t"
        "add            a7, a7, %[out_k_step_x2]                \n\t"
        "vsse64.v       v4, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v5, (a7), %[out_str1]                   \n\t"
        "add            a7, a7, %[out_k_step_x2]                \n\t"
        "vsse64.v       v6, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v7, (a7), %[out_str1]                   \n\t"
        "vsse64.v       v8, (a6), %[out_str1]                   \n\t"

        "add            t3, t3, %[in_str1_x2]                   \n\t"
        "addi           t4, t4, 1                               \n\t"
        "blt            t4, %[out_w], OW_2ROW_LPST%=            \n\t"

        "addi           t1, t1, 2                               \n\t"
        "add            t0, t0, %[in_str0_x4]                   \n\t"
        "bge            t1, t2, OH_TAIL1_ENTRY%=                \n\t"
        "mv             t3, t0                                  \n\t"
        "li             t4, 0                                   \n\t"
        "j              OH_2ROW_LPST%=                          \n\t"

        "OH_TAIL1_ENTRY%=:                                      \n\t"
        "bge            t1, %[oh_size], ALL_DONE%=              \n\t"

        "mv             t3, t0                                  \n\t"
        "li             t4, 0                                   \n\t"
        "OH_TAIL1_LPST%=:                                       \n\t"
        "OW_TAIL1_LPST%=:                                       \n\t"
        "mul            t5, t1, %[out_w]                        \n\t"
        "add            t5, t5, t4                              \n\t"
        "srli           t6, t5, 3                               \n\t"
        "andi           a0, t5, 7                               \n\t"
        "mul            t6, t6, %[out_s0]                       \n\t"
        "slli           a0, a0, 3                               \n\t"
        "add            a1, %[out_ptr], t6                      \n\t"
        "add            a1, a1, a0                              \n\t"

        "mv             a6, t3                                  \n\t"
        "add            a7, t3, %[in_s0]                        \n\t"
        "vle64.v        v0, (a6)                                \n\t"
        "add            a6, a6, %[in_str0_x2]                   \n\t"
        "vle64.v        v1, (a7)                                \n\t"
        "add            a7, a7, %[in_str0_x2]                   \n\t"
        "vle64.v        v2, (a6)                                \n\t"
        "add            a6, a6, %[in_str0_x2]                   \n\t"
        "vle64.v        v3, (a7)                                \n\t"
        "add            a7, a7, %[in_str0_x2]                   \n\t"
        "vle64.v        v4, (a6)                                \n\t"
        "add            a6, a6, %[in_str0_x2]                   \n\t"
        "vle64.v        v5, (a7)                                \n\t"
        "vle64.v        v6, (a6)                                \n\t"

        "mv             a6, a1                                  \n\t"
        "add            a7, a1, %[out_k_step]                   \n\t"
        "vsse64.v       v0, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v1, (a7), %[out_str1]                   \n\t"
        "add            a7, a7, %[out_k_step_x2]                \n\t"
        "vsse64.v       v2, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v3, (a7), %[out_str1]                   \n\t"
        "add            a7, a7, %[out_k_step_x2]                \n\t"
        "vsse64.v       v4, (a6), %[out_str1]                   \n\t"
        "add            a6, a6, %[out_k_step_x2]                \n\t"
        "vsse64.v       v5, (a7), %[out_str1]                   \n\t"
        "vsse64.v       v6, (a6), %[out_str1]                   \n\t"

        "add            t3, t3, %[in_str1_x2]                   \n\t"
        "addi           t4, t4, 1                               \n\t"
        "blt            t4, %[out_w], OW_TAIL1_LPST%=           \n\t"

        "addi           t1, t1, 1                               \n\t"
        "add            t0, t0, %[in_str0_x2]                   \n\t"
        "bge            t1, %[oh_size], ALL_DONE%=              \n\t"
        "mv             t3, t0                                  \n\t"
        "li             t4, 0                                   \n\t"
        "j              OH_TAIL1_LPST%=                         \n\t"

        "ALL_DONE%=:                                            \n\t"
        :
        : [in_ptr] "r"(input_ptr), [out_ptr] "r"(output_ptr), [in_s0] "r"(in_stride[0]), [out_s0] "r"(out_stride[0]),
          [out_str1] "r"(out_str1), [out_w] "r"(out_w), [oh_size] "r"(oh_size), [in_str0_x4] "r"(in_str0_x4),
          [in_str0_x2] "r"(in_str0_x2), [in_str1_x2] "r"(in_str1_x2), [out_k_step] "r"(out_k_step),
          [out_k_step_x2] "r"(out_k_step_x2)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "v0",
          "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8");
#else
    SPE_UNUSED_PARAMETER(input_ptr);
    SPE_UNUSED_PARAMETER(output_ptr);
    SPE_UNUSED_PARAMETER(in_stride);
    SPE_UNUSED_PARAMETER(out_stride);
    SPE_UNUSED_PARAMETER(out_w);
    SPE_UNUSED_PARAMETER(oh_size);
    SPE_UNUSED_PARAMETER(wb_ic_divide);
#endif
}

}  // namespace mlir::speir::spekernel::rvv
