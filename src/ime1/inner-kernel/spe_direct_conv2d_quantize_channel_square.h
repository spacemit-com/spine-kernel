// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_direct_conv2d_quantize_channel_x8x8_stride1_asm.h"
#include "spe_kernel_helper.h"

#include <algorithm>
#include <type_traits>

namespace mlir::speir::spekernel::ime1 {

// The 1x5 and 1x7 single-KC bodies already consume weights in [KW,16,8]
// order. Walk [KC,KH] around them to keep all taps in the same accumulators.
// s1..s4 advance by KW*128 bytes per input row. Reset the row pointer s5
// at each KC, since adjacent input channel blocks are just 8*8 bytes apart.
// clang-format off
#define IME1_SQUARE_ROWS                                                      \
    "beqz                 %[KC], POST_PROCESS%=            \n\t"             \
    "mv                   s1, %[W]                         \n\t"             \
    "addi                 s2, %[W], 32                     \n\t"             \
    "addi                 s3, %[W], 64                     \n\t"             \
    "addi                 s4, %[W], 96                     \n\t"             \
    "mv                   t2, %[KC]                        \n\t"             \
    "SQUARE_KC%=:                                          \n\t"             \
    "mv                   s5, %[A]                         \n\t"             \
    "li                   t3, %c[FW]                       \n\t"             \
    "SQUARE_KH%=:                                          \n\t"             \
    "mv                   a1, s5                           \n\t"             \
    ".if                  %c[FW] == 5                      \n\t"             \
    "addi                 a2, s5, 32                       \n\t"             \
    "add                  a3, s5, %[ATS]                   \n\t"             \
    CONV1x5_8x16c8_PRELOAD CONV1x5_8x16c8s3_T1                               \
    ".else                                                 \n\t"             \
    "add                  a2, s5, %[ATS]                   \n\t"             \
    CONV1x7_8x16c8_PRELOAD CONV1x7_8x16c8s3_T1                               \
    ".endif                                                \n\t"             \
    "add                  s5, s5, %[ARS]                   \n\t"             \
    "addi                 t3, t3, -1                       \n\t"             \
    "bnez                 t3, SQUARE_KH%=                  \n\t"             \
    "addi                 %[A], %[A], 64                   \n\t"             \
    "addi                 t2, t2, -1                       \n\t"             \
    "bnez                 t2, SQUARE_KC%=                  \n\t"

// clang-format on

// All widths use the original S1 / S2 store paths. S2 selects four even
// positions from each eight-position input panel before the masked store.
template <typename Out, size_t Stride, auto Kernel>
static inline void DirectSquare8x16(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                                    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                                    MEMREF_ARGDEF_STRIDEN_CXX(Out, out, 3),
                                    int64_t b,
                                    int64_t h,
                                    int64_t m,
                                    int64_t n,
                                    int64_t k,
                                    int64_t n_start,
                                    void *  epilogue) {
    constexpr int64_t        mr = 8 / Stride, nr = 16, kr = 8;
    const auto &             p           = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
    const auto &             clip        = p.MinMaxClip;
    const auto &             quant       = p.ReQuantAndDeQuant;
    const auto               kc          = (k + kr - 1) / kr;
    const auto *             feature_ptr = static_cast<const int8_t *>(feature) + feature_offset;
    const auto *             weight_ptr  = static_cast<const int8_t *>(weight) + weight_offset;
    auto *                   out_ptr     = static_cast<int8_t *>(out) + out_offset;
    static constexpr int32_t zero[nr]{};

    for (int64_t bi = 0; bi < b; ++bi) {
        for (int64_t hi = 0; hi < h; ++hi) {
            const auto * row = feature_ptr + bi * feature_stride[0] + hi * Stride * feature_stride[1];
            auto *       dst = out_ptr + bi * out_stride[0] + hi * out_stride[1];
            for (int64_t mi = 0; mi < m; mi += mr) {
                const auto * a    = row + (mi / mr) * feature_stride[2];
                const size_t rows = std::min(m - mi, mr);
                for (int64_t ni = 0; ni < n; ni += nr) {
                    const auto * w    = weight_ptr + (ni / nr) * weight_stride[0];
                    const size_t cols = std::min(n - ni, nr);
                    auto *       c    = reinterpret_cast<Out *>(dst + mi * out_stride[2]) + ni;
                    const auto   nc   = (n_start + ni) / nr;
                    const auto * bias = p.AddBias.bias ? reinterpret_cast<const int8_t *>(p.AddBias.bias) +
                                                             nc * p.AddBias.bias_stride_0 :
                                                         nullptr;
                    const auto * sum =
                        p.MMT4D.cols_sum ?
                            reinterpret_cast<const int32_t *>(reinterpret_cast<const int8_t *>(p.MMT4D.cols_sum) +
                                                              nc * p.MMT4D.cols_sum_stride_0) :
                            zero;
                    const auto * scale = reinterpret_cast<const float *>(reinterpret_cast<const int8_t *>(quant.scale) +
                                                                         nc * quant.scale_stride_0);
                    if constexpr (std::is_same_v<Out, int8_t>) {
                        Kernel(rows, cols, kc, a, w, bias, sum, scale, c, feature_stride[1], feature_stride[2],
                               out_stride[2], clip.min_value, clip.max_value, quant.zero_point);
                    } else {
                        Kernel(rows, cols, kc, a, w, bias, sum, scale, c, feature_stride[1], feature_stride[2],
                               out_stride[2], clip.f_min_value, clip.f_max_value);
                    }
                }
            }
        }
    }
}

#define DEFINE_IME1_SQUARE(OUT, FW, S, EPI, ...)                                                                   \
    template <>                                                                                                    \
    void                                                                                                           \
    spe_direct_conv2d_quantize_channel<int8_t, int8_t, OUT, spe_kernel_block_m8n16k8, 1, FW, FW, S, S, 1, 1, EPI>( \
        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4), MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),               \
        MEMREF_ARGDEF_STRIDEN_CXX(OUT, out, 3), int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,             \
        int64_t m_start, int64_t n_start, void * epilogue) {                                                       \
        (void) m_start;                                                                                            \
        DirectSquare8x16<OUT, S, __VA_ARGS__>(feature, feature_offset, feature_stride, weight, weight_offset,      \
                                              weight_stride, out, out_offset, out_stride, b, h, m, n, k, n_start,  \
                                              epilogue);                                                           \
    }

#define DEFINE_IME1_SQUARE_OUTPUTS(FW, S)                                                                     \
    DEFINE_IME1_SQUARE(int8_t, FW, S, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, RequantSquareS##S<FW>)       \
    DEFINE_IME1_SQUARE(float, FW, S, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, DequantSquareS##S<FW, float>) \
    DEFINE_IME1_SQUARE(_spe_fp16_, FW, S, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, DequantSquareS##S<FW, _spe_fp16_>)

}  // namespace mlir::speir::spekernel::ime1
