// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

template <typename data_type, int64_t mb, int64_t kb, int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
          int64_t stride_w>
SPINE_FORCE_INLINE void spe_patch16_pack_fallback(
    void *                         in,
    int64_t                        in_offset,
    const std::array<int64_t, 3> & in_stride,
    void *                         out,
    int64_t                        out_offset,
    const std::array<int64_t, 4> & out_stride,
    const int64_t *                input_shape,
    const int64_t *                output_shape,
    int64_t                        mc_start,
    int64_t                        mc_count,
    int64_t                        token_total,
    void *                         pad_raw
) {
    int8_t * input_ptr     = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * output_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;
    auto     padding_value = (reinterpret_cast<const data_type *>(pad_raw))[0];

    constexpr int64_t pad_top    = 0;
    constexpr int64_t pad_bottom = 0;
    constexpr int64_t pad_left   = 0;
    constexpr int64_t pad_right  = 0;

    const int64_t input_h      = input_shape[0];
    const int64_t input_w      = input_shape[1];
    const int64_t channels     = input_shape[2];
    const int64_t kc           = output_shape[1];
    const int64_t patch_k      = kernel_h * kernel_w * channels;
    const int64_t padded_w     = input_w + pad_left + pad_right;
    const int64_t patch_grid_w = (padded_w - kernel_w) / stride_w + 1;
    const int64_t token_begin  = mc_start * mb;
    const int64_t requested_token_end = token_begin + mc_count * mb;
    const int64_t token_end = requested_token_end < token_total ? requested_token_end : token_total;

    int64_t local_mc = mc_start;
    for (int64_t token_block_start = token_begin; token_block_start < token_end;
         token_block_start += mb, local_mc++) {
        for (int64_t mb_i = 0; mb_i < mb; mb_i++) {
            const int64_t token_index = token_block_start + mb_i;
            auto * packed_token = output_ptr + (local_mc - mc_start) * out_stride[0] + mb_i * out_stride[2];

            if (token_index >= token_end) {
                for (int64_t kc_i = 0; kc_i < kc; kc_i++) {
                    auto * packed_k_tile = reinterpret_cast<data_type *>(packed_token + kc_i * out_stride[1]);
                    for (int64_t kb_i = 0; kb_i < kb; kb_i++) {
                        packed_k_tile[kb_i] = padding_value;
                    }
                }
                continue;
            }

            const int64_t patch_y = token_index / patch_grid_w;
            const int64_t patch_x = token_index % patch_grid_w;
            const int64_t base_y  = patch_y * stride_h;
            const int64_t base_x  = patch_x * stride_w;

            for (int64_t kc_i = 0; kc_i < kc; kc_i++) {
                auto * packed_k_tile = reinterpret_cast<data_type *>(packed_token + kc_i * out_stride[1]);
                for (int64_t kb_i = 0; kb_i < kb; kb_i++) {
                    const int64_t k = kc_i * kb + kb_i;
                    if (k >= patch_k) {
                        packed_k_tile[kb_i] = padding_value;
                        continue;
                    }

                    const int64_t kernel_area = kernel_w * channels;
                    const int64_t kernel_y    = k / kernel_area;
                    const int64_t kernel_xc   = k % kernel_area;
                    const int64_t kernel_x    = kernel_xc / channels;
                    const int64_t channel     = kernel_xc % channels;
                    const int64_t input_y     = base_y + kernel_y - pad_top;
                    const int64_t input_x     = base_x + kernel_x - pad_left;

                    if (input_y < 0 || input_y >= input_h || input_x < 0 || input_x >= input_w) {
                        packed_k_tile[kb_i] = padding_value;
                    } else {
                        auto * input_element = input_ptr + input_y * in_stride[0] + input_x * in_stride[1] +
                                               channel * in_stride[2];
                        packed_k_tile[kb_i] = *reinterpret_cast<const data_type *>(input_element);
                    }
                }
            }
        }
    }
}

SPINE_FORCE_INLINE void spe_patch_embedding_pack_3d_f16_m16k8_fast_path_ime2(
    const int8_t *                 input_ptr,
    int8_t *                       output_ptr,
    const std::array<int64_t, 3> & in_stride,
    const std::array<int64_t, 4> & out_stride,
    int64_t                        mc_start,
    int64_t                        mc_count
) {
    const int8_t * src         = input_ptr;
    int8_t *       dst         = output_ptr;
    int64_t        group_index = mc_start * 2;
    int64_t        group_count = mc_count * 2;

    __asm__ volatile(
        "li                     t3, 5                              \n\t"
        "div                    t4, %[group_x], t3                 \n\t"
        "rem                    %[group_x], %[group_x], t3         \n\t"
        "slli                   t4, t4, 4                          \n\t"
        "mul                    t4, t4, %[is0]                     \n\t"
        "add                    %[SRC], %[SRC], t4                 \n\t"
        "li                     t5, 1024                           \n\t"
        "mul                    t4, %[group_x], t5                 \n\t"
        "add                    %[SRC], %[SRC], t4                 \n\t"
        "li                     t6, 0                              \n\t"
        "beqz                   %[groups], PATCH_DONE%=            \n\t"

        "GROUP_LOOP%=:                                             \n\t"
        "mv                     s3, %[SRC]                         \n\t"
        "mv                     s4, %[DST]                         \n\t"
        "beqz                   t6, MB_OFFSET_DONE%=               \n\t"
        "slli                   t4, %[os2], 3                      \n\t"
        "add                    s4, s4, t4                         \n\t"
        "MB_OFFSET_DONE%=:                                         \n\t"
        "li                     t2, 16                             \n\t"

        "KERNEL_ROW_LOOP%=:                                        \n\t"
        "li                     t3, 8                              \n\t"
        "KC_LOOP%=:                                                \n\t"
        "addi                   a1, s3, 128                        \n\t"
        "addi                   a2, s3, 256                        \n\t"
        "addi                   a3, s3, 384                        \n\t"
        "addi                   a4, s3, 512                        \n\t"
        "addi                   a5, s3, 640                        \n\t"
        "addi                   a6, s3, 768                        \n\t"
        "addi                   a7, s3, 896                        \n\t"
        "li                     t0, 8                              \n\t"
        "vsetvli                t1, t0, e16, m1, tu, mu            \n\t"
        "vle16.v                v0, (s3)                           \n\t"
        "vle16.v                v1, (a1)                           \n\t"
        "vle16.v                v2, (a2)                           \n\t"
        "vle16.v                v3, (a3)                           \n\t"
        "vle16.v                v4, (a4)                           \n\t"
        "vle16.v                v5, (a5)                           \n\t"
        "vle16.v                v6, (a6)                           \n\t"
        "vle16.v                v7, (a7)                           \n\t"
        "smt.vpack.vv           v16, v0, v1, 1                     \n\t"
        "smt.vpack.vv           v18, v2, v3, 1                     \n\t"
        "smt.vpack.vv           v20, v4, v5, 1                     \n\t"
        "smt.vpack.vv           v22, v6, v7, 1                     \n\t"
        "addi                   a1, s4, 32                         \n\t"
        "addi                   a2, s4, 64                         \n\t"
        "addi                   a3, s4, 96                         \n\t"
        "li                     t0, 16                             \n\t"
        "vsetvli                t1, t0, e16, m2, tu, mu            \n\t"
        "vse16.v                v16, (s4)                          \n\t"
        "vse16.v                v18, (a1)                          \n\t"
        "vse16.v                v20, (a2)                          \n\t"
        "vse16.v                v22, (a3)                          \n\t"
        "addi                   s3, s3, 16                         \n\t"
        "add                    s4, s4, %[os1]                     \n\t"
        "addi                   t3, t3, -1                         \n\t"
        "bnez                   t3, KC_LOOP%=                      \n\t"
        "addi                   s3, s3, -128                       \n\t"
        "add                    s3, s3, %[is0]                     \n\t"
        "addi                   t2, t2, -1                         \n\t"
        "bnez                   t2, KERNEL_ROW_LOOP%=              \n\t"

        "addi                   %[groups], %[groups], -1           \n\t"
        "beqz                   %[groups], PATCH_DONE%=            \n\t"
        "addi                   %[group_x], %[group_x], 1          \n\t"
        "li                     t4, 5                              \n\t"
        "blt                    %[group_x], t4, SAME_PATCH_ROW%=   \n\t"
        "li                     %[group_x], 0                      \n\t"
        "slli                   t4, %[is0], 4                      \n\t"
        "li                     t5, 4096                           \n\t"
        "sub                    t4, t4, t5                         \n\t"
        "add                    %[SRC], %[SRC], t4                 \n\t"
        "j                      GROUP_SRC_DONE%=                   \n\t"
        "SAME_PATCH_ROW%=:                                         \n\t"
        "addi                   %[SRC], %[SRC], 1024               \n\t"
        "GROUP_SRC_DONE%=:                                         \n\t"
        "xori                   t6, t6, 1                          \n\t"
        "bnez                   t6, GROUP_LOOP%=                   \n\t"
        "add                    %[DST], %[DST], %[os0]             \n\t"
        "j                      GROUP_LOOP%=                       \n\t"

        "PATCH_DONE%=:                                             \n\t"
        : [SRC] "+&r"(src), [DST] "+&r"(dst), [group_x] "+&r"(group_index),
          [groups] "+&r"(group_count)
        : [is0] "r"(in_stride[0]), [os0] "r"(out_stride[0]), [os1] "r"(out_stride[1]),
          [os2] "r"(out_stride[2])
        : "cc", "memory", 
          "t0", "t1", "t2", "t3", "t4", "t5", "t6", 
          "s3", "s4", 
          "a1", "a2", "a3", "a4", "a5", "a6", "a7");
}

SPINE_FORCE_INLINE void spe_patch_embedding_pack_3d_s8_m16k16_fast_path_ime2(
    const int8_t *                 input_ptr,
    int8_t *                       output_ptr,
    const std::array<int64_t, 3> & in_stride,
    const std::array<int64_t, 4> & out_stride,
    int64_t                        mc_start,
    int64_t                        mc_count
) {
    const int8_t * src         = input_ptr;
    int8_t *       dst         = output_ptr;
    int64_t        group_index = mc_start * 2;
    int64_t        group_count = mc_count * 2;

    __asm__ volatile(
        "li                     t3, 5                              \n\t"
        "div                    t4, %[group_x], t3                 \n\t"
        "rem                    %[group_x], %[group_x], t3         \n\t"
        "slli                   t4, t4, 4                          \n\t"
        "mul                    t4, t4, %[is0]                     \n\t"
        "add                    %[SRC], %[SRC], t4                 \n\t"
        "li                     t5, 512                            \n\t"
        "mul                    t4, %[group_x], t5                 \n\t"
        "add                    %[SRC], %[SRC], t4                 \n\t"
        "li                     t6, 0                              \n\t"
        "beqz                   %[groups], PATCH_DONE%=            \n\t"

        "GROUP_LOOP%=:                                             \n\t"
        "mv                     s3, %[SRC]                         \n\t"
        "mv                     s4, %[DST]                         \n\t"
        "beqz                   t6, MB_OFFSET_DONE%=               \n\t"
        "slli                   t4, %[os2], 3                      \n\t"
        "add                    s4, s4, t4                         \n\t"
        "MB_OFFSET_DONE%=:                                         \n\t"
        "li                     t2, 16                             \n\t"

        "KERNEL_ROW_LOOP%=:                                        \n\t"
        "li                     t3, 4                              \n\t"
        "KC_LOOP%=:                                                \n\t"
        "addi                   a1, s3, 64                         \n\t"
        "addi                   a2, s3, 128                        \n\t"
        "addi                   a3, s3, 192                        \n\t"
        "addi                   a4, s3, 256                        \n\t"
        "addi                   a5, s3, 320                        \n\t"
        "addi                   a6, s3, 384                        \n\t"
        "addi                   a7, s3, 448                        \n\t"
        "li                     t0, 16                             \n\t"
        "vsetvli                t1, t0, e8, m1, tu, mu             \n\t"
        "vle8.v                 v0, (s3)                           \n\t"
        "vle8.v                 v1, (a1)                           \n\t"
        "vle8.v                 v2, (a2)                           \n\t"
        "vle8.v                 v3, (a3)                           \n\t"
        "vle8.v                 v4, (a4)                           \n\t"
        "vle8.v                 v5, (a5)                           \n\t"
        "vle8.v                 v6, (a6)                           \n\t"
        "vle8.v                 v7, (a7)                           \n\t"
        "smt.vpack.vv           v16, v0, v1, 1                     \n\t"
        "smt.vpack.vv           v18, v2, v3, 1                     \n\t"
        "smt.vpack.vv           v20, v4, v5, 1                     \n\t"
        "smt.vpack.vv           v22, v6, v7, 1                     \n\t"
        "addi                   a1, s4, 32                         \n\t"
        "addi                   a2, s4, 64                         \n\t"
        "addi                   a3, s4, 96                         \n\t"
        "li                     t0, 32                             \n\t"
        "vsetvli                t1, t0, e8, m2, tu, mu             \n\t"
        "vse8.v                 v16, (s4)                          \n\t"
        "vse8.v                 v18, (a1)                          \n\t"
        "vse8.v                 v20, (a2)                          \n\t"
        "vse8.v                 v22, (a3)                          \n\t"
        "addi                   s3, s3, 16                         \n\t"
        "add                    s4, s4, %[os1]                     \n\t"
        "addi                   t3, t3, -1                         \n\t"
        "bnez                   t3, KC_LOOP%=                      \n\t"
        "addi                   s3, s3, -64                        \n\t"
        "add                    s3, s3, %[is0]                     \n\t"
        "addi                   t2, t2, -1                         \n\t"
        "bnez                   t2, KERNEL_ROW_LOOP%=              \n\t"

        "addi                   %[groups], %[groups], -1           \n\t"
        "beqz                   %[groups], PATCH_DONE%=            \n\t"
        "addi                   %[group_x], %[group_x], 1          \n\t"
        "li                     t4, 5                              \n\t"
        "blt                    %[group_x], t4, SAME_PATCH_ROW%=   \n\t"
        "li                     %[group_x], 0                      \n\t"
        "slli                   t4, %[is0], 4                      \n\t"
        "li                     t5, 2048                           \n\t"
        "sub                    t4, t4, t5                         \n\t"
        "add                    %[SRC], %[SRC], t4                 \n\t"
        "j                      GROUP_SRC_DONE%=                   \n\t"
        "SAME_PATCH_ROW%=:                                         \n\t"
        "addi                   %[SRC], %[SRC], 512                \n\t"
        "GROUP_SRC_DONE%=:                                         \n\t"
        "xori                   t6, t6, 1                          \n\t"
        "bnez                   t6, GROUP_LOOP%=                   \n\t"
        "add                    %[DST], %[DST], %[os0]             \n\t"
        "j                      GROUP_LOOP%=                       \n\t"

        "PATCH_DONE%=:                                             \n\t"
        : [SRC] "+&r"(src), [DST] "+&r"(dst), [group_x] "+&r"(group_index),
          [groups] "+&r"(group_count)
        : [is0] "r"(in_stride[0]), [os0] "r"(out_stride[0]), [os1] "r"(out_stride[1]),
          [os2] "r"(out_stride[2])
        : "cc", "memory", 
          "t0", "t1", "t2", "t3", "t4", "t5", "t6", 
          "s3", "s4", 
          "a1", "a2", "a3", "a4", "a5", "a6", "a7");
}

}  // namespace mlir::speir::spekernel::ime2
