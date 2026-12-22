// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

#include <array>
#include <cassert>
#include <cstdint>

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void spe_patch_embedding_pack_3d_v2_f16_m16k8_main_loop(const int8_t *   input_base,
                                                                           const uint32_t * token_offsets,
                                                                           int64_t          input_row_stride,
                                                                           int8_t *         output_ptr,
                                                                           int64_t          token_count) {
    __asm__ volatile(
        "li                     t0, 128                            \n\t"
        "vsetvli                t0, t0, e8, m1, tu, mu             \n\t"

        "TOKEN_BLOCK_LOOP%=:                                       \n\t"
        "lwu                    a0, 0(%[offsets])                  \n\t"
        "lwu                    a1, 4(%[offsets])                  \n\t"
        "lwu                    a2, 8(%[offsets])                  \n\t"
        "lwu                    a3, 12(%[offsets])                 \n\t"
        "lwu                    a4, 16(%[offsets])                 \n\t"
        "lwu                    a5, 20(%[offsets])                 \n\t"
        "lwu                    a6, 24(%[offsets])                 \n\t"
        "lwu                    a7, 28(%[offsets])                 \n\t"
        "lwu                    s0, 32(%[offsets])                 \n\t"
        "lwu                    s1, 36(%[offsets])                 \n\t"
        "lwu                    s2, 40(%[offsets])                 \n\t"
        "lwu                    s3, 44(%[offsets])                 \n\t"
        "lwu                    s4, 48(%[offsets])                 \n\t"
        "lwu                    s5, 52(%[offsets])                 \n\t"
        "lwu                    s6, 56(%[offsets])                 \n\t"
        "lwu                    s7, 60(%[offsets])                 \n\t"
        "add                    a0, a0, %[base]                    \n\t"
        "add                    a1, a1, %[base]                    \n\t"
        "add                    a2, a2, %[base]                    \n\t"
        "add                    a3, a3, %[base]                    \n\t"
        "add                    a4, a4, %[base]                    \n\t"
        "add                    a5, a5, %[base]                    \n\t"
        "add                    a6, a6, %[base]                    \n\t"
        "add                    a7, a7, %[base]                    \n\t"
        "add                    s0, s0, %[base]                    \n\t"
        "add                    s1, s1, %[base]                    \n\t"
        "add                    s2, s2, %[base]                    \n\t"
        "add                    s3, s3, %[base]                    \n\t"
        "add                    s4, s4, %[base]                    \n\t"
        "add                    s5, s5, %[base]                    \n\t"
        "add                    s6, s6, %[base]                    \n\t"
        "add                    s7, s7, %[base]                    \n\t"
        "li                     t1, 16                             \n\t"

        "KERNEL_ROW_LOOP%=:                                        \n\t"
        "vle8.v                 v0, (a0)                           \n\t"
        "add                    a0, a0, %[row_stride]              \n\t"
        "vle8.v                 v1, (a1)                           \n\t"
        "add                    a1, a1, %[row_stride]              \n\t"
        "vle8.v                 v2, (a2)                           \n\t"
        "add                    a2, a2, %[row_stride]              \n\t"
        "vle8.v                 v3, (a3)                           \n\t"
        "add                    a3, a3, %[row_stride]              \n\t"
        "smt.vpack.vv           v16, v0, v1, 1                     \n\t"

        "vle8.v                 v4, (a4)                           \n\t"
        "add                    a4, a4, %[row_stride]              \n\t"
        "vle8.v                 v5, (a5)                           \n\t"
        "add                    a5, a5, %[row_stride]              \n\t"
        "smt.vpack.vv           v18, v2, v3, 1                     \n\t"

        "vle8.v                 v6, (a6)                           \n\t"
        "add                    a6, a6, %[row_stride]              \n\t"
        "vle8.v                 v7, (a7)                           \n\t"
        "add                    a7, a7, %[row_stride]              \n\t"
        "smt.vpack.vv           v20, v4, v5, 1                     \n\t"

        "vle8.v                 v8, (s0)                           \n\t"
        "add                    s0, s0, %[row_stride]              \n\t"
        "vle8.v                 v9, (s1)                           \n\t"
        "add                    s1, s1, %[row_stride]              \n\t"
        "smt.vpack.vv           v22, v6, v7, 1                     \n\t"

        "vle8.v                 v10, (s2)                          \n\t"
        "add                    s2, s2, %[row_stride]              \n\t"
        "vle8.v                 v11, (s3)                          \n\t"
        "add                    s3, s3, %[row_stride]              \n\t"
        "smt.vpack.vv           v24, v8, v9, 1                     \n\t"

        "vle8.v                 v12, (s4)                          \n\t"
        "add                    s4, s4, %[row_stride]              \n\t"
        "vle8.v                 v13, (s5)                          \n\t"
        "add                    s5, s5, %[row_stride]              \n\t"
        "smt.vpack.vv           v26, v10, v11, 1                   \n\t"

        "vle8.v                 v14, (s6)                          \n\t"
        "add                    s6, s6, %[row_stride]              \n\t"
        "vle8.v                 v15, (s7)                          \n\t"
        "add                    s7, s7, %[row_stride]              \n\t"
        "smt.vpack.vv           v28, v12, v13, 1                   \n\t"

        "smt.vpack.vv           v0, v16, v18, 2                    \n\t"
        "smt.vpack.vv           v2, v17, v19, 2                    \n\t"
        "smt.vpack.vv           v4, v20, v22, 2                    \n\t"
        "smt.vpack.vv           v6, v21, v23, 2                    \n\t"

        "smt.vpack.vv           v16, v0, v4, 3                     \n\t"
        "smt.vpack.vv           v18, v1, v5, 3                     \n\t"
        "smt.vpack.vv           v20, v2, v6, 3                     \n\t"
        "smt.vpack.vv           v22, v3, v7, 3                     \n\t"

        "smt.vpack.vv           v30, v14, v15, 1                   \n\t"

        "smt.vpack.vv           v8, v24, v26, 2                    \n\t"
        "smt.vpack.vv           v10, v25, v27, 2                   \n\t"
        "smt.vpack.vv           v12, v28, v30, 2                   \n\t"
        "smt.vpack.vv           v14, v29, v31, 2                   \n\t"

        "smt.vpack.vv           v24, v8, v12, 3                    \n\t"
        "smt.vpack.vv           v26, v9, v13, 3                    \n\t"
        "smt.vpack.vv           v28, v10, v14, 3                   \n\t"
        "smt.vpack.vv           v30, v11, v15, 3                   \n\t"

        "mv                     t2, %[dst]                         \n\t"
        "vse8.v                 v16, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v24, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v17, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v25, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v18, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v26, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v19, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v27, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v20, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v28, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v21, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v29, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v22, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v30, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v23, (t2)                          \n\t"
        "addi                   t2, t2, 128                        \n\t"
        "vse8.v                 v31, (t2)                          \n\t"
        "addi                   %[dst], t2, 128                    \n\t"
        "addi                   t1, t1, -1                         \n\t"
        "bnez                   t1, KERNEL_ROW_LOOP%=              \n\t"
        "addi                   %[offsets], %[offsets], 64         \n\t"
        "addi                   %[tokens], %[tokens], -16          \n\t"
        "bnez                   %[tokens], TOKEN_BLOCK_LOOP%=      \n\t"
        : [offsets] "+&r"(token_offsets), [dst] "+&r"(output_ptr), [tokens] "+&r"(token_count)
        : [base] "r"(input_base), [row_stride] "r"(input_row_stride)
        : "cc", "memory", "t0", "t1", "t2", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s0", "s1", "s2", "s3",
          "s4", "s5", "s6", "s7");
}

SPINE_FORCE_INLINE void spe_patch_embedding_pack_3d_v2_f16_m16k8_tail_8(const int8_t *   input_base,
                                                                        const uint32_t * token_offsets,
                                                                        int64_t          input_row_stride,
                                                                        int8_t *         output_ptr,
                                                                        uint16_t         pad_val) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m1, tu, mu          \n\t"
        "vmv.v.x                v0, %[pad]                         \n\t"
        "addi                   t4, %[dst], 128                    \n\t"
        "li                     t0, 32                             \n\t"
        "PAD_KCX4_LOOP%=:                                          \n\t"
        "vse16.v                v0, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse16.v                v0, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse16.v                v0, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse16.v                v0, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "addi                   t0, t0, -1                         \n\t"
        "bnez                   t0, PAD_KCX4_LOOP%=                \n\t"
        "lwu                    a0, 0(%[offsets])                  \n\t"
        "lwu                    a1, 4(%[offsets])                  \n\t"
        "lwu                    a2, 8(%[offsets])                  \n\t"
        "lwu                    a3, 12(%[offsets])                 \n\t"
        "lwu                    a4, 16(%[offsets])                 \n\t"
        "lwu                    a5, 20(%[offsets])                 \n\t"
        "lwu                    a6, 24(%[offsets])                 \n\t"
        "lwu                    a7, 28(%[offsets])                 \n\t"
        "add                    a0, a0, %[base]                    \n\t"
        "add                    a1, a1, %[base]                    \n\t"
        "add                    a2, a2, %[base]                    \n\t"
        "add                    a3, a3, %[base]                    \n\t"
        "add                    a4, a4, %[base]                    \n\t"
        "add                    a5, a5, %[base]                    \n\t"
        "add                    a6, a6, %[base]                    \n\t"
        "add                    a7, a7, %[base]                    \n\t"
        "li                     t0, 128                            \n\t"
        "vsetvli                t1, t0, e8, m1, tu, mu             \n\t"
        "li                     t2, 16                             \n\t"

        "KERNEL_ROW_LOOP%=:                                        \n\t"
        "vle8.v                 v0, (a0)                           \n\t"
        "add                    a0, a0, %[row_stride]              \n\t"
        "vle8.v                 v1, (a1)                           \n\t"
        "add                    a1, a1, %[row_stride]              \n\t"
        "vle8.v                 v2, (a2)                           \n\t"
        "add                    a2, a2, %[row_stride]              \n\t"
        "vle8.v                 v3, (a3)                           \n\t"
        "add                    a3, a3, %[row_stride]              \n\t"
        "smt.vpack.vv           v16, v0, v1, 1                     \n\t"

        "vle8.v                 v4, (a4)                           \n\t"
        "add                    a4, a4, %[row_stride]              \n\t"
        "vle8.v                 v5, (a5)                           \n\t"
        "add                    a5, a5, %[row_stride]              \n\t"
        "smt.vpack.vv           v18, v2, v3, 1                     \n\t"

        "vle8.v                 v6, (a6)                           \n\t"
        "add                    a6, a6, %[row_stride]              \n\t"
        "vle8.v                 v7, (a7)                           \n\t"
        "add                    a7, a7, %[row_stride]              \n\t"
        "smt.vpack.vv           v20, v4, v5, 1                     \n\t"
        "smt.vpack.vv           v22, v6, v7, 1                     \n\t"

        "smt.vpack.vv           v0, v16, v18, 2                    \n\t"
        "smt.vpack.vv           v2, v17, v19, 2                    \n\t"
        "smt.vpack.vv           v4, v20, v22, 2                    \n\t"
        "smt.vpack.vv           v6, v21, v23, 2                    \n\t"

        "smt.vpack.vv           v16, v0, v4, 3                     \n\t"
        "smt.vpack.vv           v18, v1, v5, 3                     \n\t"
        "smt.vpack.vv           v20, v2, v6, 3                     \n\t"
        "smt.vpack.vv           v22, v3, v7, 3                     \n\t"

        "mv                     t4, %[dst]                         \n\t"
        "vse8.v                 v16, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v17, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v18, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v19, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v20, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v21, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v22, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v23, (t4)                          \n\t"
        "addi                   %[dst], t4, 256                    \n\t"
        "addi                   t2, t2, -1                         \n\t"
        "bnez                   t2, KERNEL_ROW_LOOP%=              \n\t"
        : [dst] "+&r"(output_ptr)
        : [base] "r"(input_base), [offsets] "r"(token_offsets), [row_stride] "r"(input_row_stride), [pad] "r"(pad_val)
        : "cc", "memory", "t0", "t1", "t2", "t4", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7");
}

SPINE_FORCE_INLINE void spe_patch_embedding_pack_3d_v2_f16_m16k8_tail_4(const int8_t *   input_base,
                                                                        const uint32_t * token_offsets,
                                                                        int64_t          input_row_stride,
                                                                        int8_t *         output_ptr,
                                                                        uint16_t         pad_val) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m1, tu, mu          \n\t"
        "vmv.v.x                v8, %[pad]                         \n\t"
        "vmv.v.x                v9, %[pad]                         \n\t"
        "vmv.v.x                v10, %[pad]                        \n\t"
        "vmv.v.x                v11, %[pad]                        \n\t"
        "addi                   t4, %[dst], 128                    \n\t"
        "li                     t0, 32                             \n\t"
        "PAD_KCX4_LOOP%=:                                          \n\t"
        "vse16.v                v8, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse16.v                v8, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse16.v                v8, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse16.v                v8, (t4)                           \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "addi                   t0, t0, -1                         \n\t"
        "bnez                   t0, PAD_KCX4_LOOP%=                \n\t"
        "lwu                    a0, 0(%[offsets])                  \n\t"
        "lwu                    a1, 4(%[offsets])                  \n\t"
        "lwu                    a2, 8(%[offsets])                  \n\t"
        "lwu                    a3, 12(%[offsets])                 \n\t"
        "add                    a0, a0, %[base]                    \n\t"
        "add                    a1, a1, %[base]                    \n\t"
        "add                    a2, a2, %[base]                    \n\t"
        "add                    a3, a3, %[base]                    \n\t"
        "li                     t0, 128                            \n\t"
        "vsetvli                t1, t0, e8, m1, tu, mu             \n\t"
        "li                     t2, 16                             \n\t"

        "KERNEL_ROW_LOOP%=:                                        \n\t"
        "vle8.v                 v0, (a0)                           \n\t"
        "add                    a0, a0, %[row_stride]              \n\t"
        "vle8.v                 v1, (a1)                           \n\t"
        "add                    a1, a1, %[row_stride]              \n\t"
        "vle8.v                 v2, (a2)                           \n\t"
        "add                    a2, a2, %[row_stride]              \n\t"
        "vle8.v                 v3, (a3)                           \n\t"
        "add                    a3, a3, %[row_stride]              \n\t"

        "smt.vpack.vv           v20, v8, v9, 1                     \n\t"
        "smt.vpack.vv           v22, v10, v11, 1                   \n\t"
        "smt.vpack.vv           v16, v0, v1, 1                     \n\t"
        "smt.vpack.vv           v18, v2, v3, 1                     \n\t"

        "smt.vpack.vv           v0, v16, v18, 2                    \n\t"
        "smt.vpack.vv           v2, v17, v19, 2                    \n\t"
        "smt.vpack.vv           v4, v20, v22, 2                    \n\t"
        "smt.vpack.vv           v6, v21, v23, 2                    \n\t"

        "smt.vpack.vv           v16, v0, v4, 3                     \n\t"
        "smt.vpack.vv           v18, v1, v5, 3                     \n\t"
        "smt.vpack.vv           v20, v2, v6, 3                     \n\t"
        "smt.vpack.vv           v22, v3, v7, 3                     \n\t"

        "mv                     t4, %[dst]                         \n\t"
        "vse8.v                 v16, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v17, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v18, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v19, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v20, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v21, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v22, (t4)                          \n\t"
        "addi                   t4, t4, 256                        \n\t"
        "vse8.v                 v23, (t4)                          \n\t"
        "addi                   %[dst], t4, 256                    \n\t"
        "addi                   t2, t2, -1                         \n\t"
        "bnez                   t2, KERNEL_ROW_LOOP%=              \n\t"
        : [dst] "+&r"(output_ptr)
        : [base] "r"(input_base), [offsets] "r"(token_offsets), [row_stride] "r"(input_row_stride), [pad] "r"(pad_val)
        : "cc", "memory", "t0", "t1", "t2", "t4", "a0", "a1", "a2", "a3");
}

template <typename data_type,
          int64_t mb,
          int64_t kb,
          int64_t channels,
          int64_t kernel_h,
          int64_t kernel_w,
          int64_t dilation_h,
          int64_t dilation_w>
SPINE_FORCE_INLINE void spe_patch_embedding_pack_3d_v2_fallback(void *                         in,
                                                                int64_t                        in_offset,
                                                                const std::array<int64_t, 3> & in_stride,
                                                                void *                         token_offsets,
                                                                int64_t                        token_offsets_offset,
                                                                const std::array<int64_t, 1> & token_offsets_stride,
                                                                void *                         out,
                                                                int64_t                        out_offset,
                                                                const std::array<int64_t, 4> & out_stride,
                                                                int64_t                        token_count,
                                                                void *                         pad_raw) {
    assert(token_count >= 0);
    if (token_count == 0) {
        return;
    }

    assert(in != nullptr);
    assert(token_offsets != nullptr);
    assert(out != nullptr);
    assert(pad_raw != nullptr);
    assert(token_offsets_stride[0] >= static_cast<int64_t>(sizeof(uint32_t)));

    constexpr int64_t patch_k       = kernel_h * kernel_w * channels;
    constexpr int64_t kc            = (patch_k + kb - 1) / kb;
    const auto *      input_base    = reinterpret_cast<const int8_t *>(in) + in_offset;
    const auto *      offsets_base  = reinterpret_cast<const int8_t *>(token_offsets) + token_offsets_offset;
    auto *            output_base   = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto        padding_value = *reinterpret_cast<const data_type *>(pad_raw);
    const int64_t     block_count   = (token_count + mb - 1) / mb;

    for (int64_t mc_i = 0; mc_i < block_count; ++mc_i) {
        for (int64_t mb_i = 0; mb_i < mb; ++mb_i) {
            const int64_t token_i           = mc_i * mb + mb_i;
            uint32_t      token_byte_offset = 0;
            if (token_i < token_count) {
                token_byte_offset =
                    *reinterpret_cast<const uint32_t *>(offsets_base + token_i * token_offsets_stride[0]);
            }

            for (int64_t kc_i = 0; kc_i < kc; ++kc_i) {
                for (int64_t kb_i = 0; kb_i < kb; ++kb_i) {
                    const int64_t k              = kc_i * kb + kb_i;
                    auto *        output_element = output_base + mc_i * out_stride[0] + kc_i * out_stride[1] +
                                            mb_i * out_stride[2] + kb_i * out_stride[3];
                    auto * output_value = reinterpret_cast<data_type *>(output_element);
                    if (token_i >= token_count || k >= patch_k) {
                        *output_value = padding_value;
                        continue;
                    }

                    constexpr int64_t kernel_row_elements = kernel_w * channels;
                    const int64_t     kernel_y            = k / kernel_row_elements;
                    const int64_t     kernel_xc           = k % kernel_row_elements;
                    const int64_t     kernel_x            = kernel_xc / channels;
                    const int64_t     channel             = kernel_xc % channels;
                    const auto *      input_element       = input_base + static_cast<uint64_t>(token_byte_offset) +
                                                 kernel_y * dilation_h * in_stride[0] +
                                                 kernel_x * dilation_w * in_stride[1] + channel * in_stride[2];
                    *output_value = *reinterpret_cast<const data_type *>(input_element);
                }
            }
        }
    }
}

}  // namespace mlir::speir::spekernel::ime2
