// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <limits>

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::scalar;

namespace {

static_assert(sizeof(int4x2_t) == 1, "packed x4 MMT4D requires one-byte int4x2_t storage");

int8_t load_s4_paired_n(const int8_t * tile, int64_t n, int64_t k) {
    constexpr int64_t kb     = 16;
    const auto        packed = static_cast<uint8_t>(tile[(n / 2) * kb + k]);
    const auto        nibble = static_cast<uint8_t>((packed >> ((n & 1) * 4)) & 0x0F);
    return static_cast<int8_t>((nibble & 0x08) ? (nibble | 0xF0) : nibble);
}

int64_t paired_n_parameter_index(int64_t n) {
    const int64_t group = (n / 16) * 2 + (n & 1);
    return group * 8 + (n % 16) / 2;
}

void mmt4d_quantize_x8x4(const int8_t *                 lhs_ptr,
                         const std::array<int64_t, 2> & lhs_stride,
                         const int8_t *                 rhs_ptr,
                         const std::array<int64_t, 2> & rhs_stride,
                         int8_t *                       out_ptr,
                         const std::array<int64_t, 2> & out_stride,
                         int64_t                        m,
                         int64_t                        n,
                         int64_t                        k,
                         int64_t                        m_start,
                         int64_t                        n_start,
                         spe_epilogue_params_t<float> * epilogue_params) {
    constexpr int64_t mb         = 16;
    constexpr int64_t nb         = 32;
    constexpr int64_t kb         = 16;
    constexpr float   output_min = static_cast<float>(std::numeric_limits<int8_t>::min());
    constexpr float   output_max = static_cast<float>(std::numeric_limits<int8_t>::max());

    SPE_ASSERT(epilogue_params != nullptr);
    SPE_ASSERT(epilogue_params->parameters.ReQuantAndDeQuant.scale != nullptr);
    (void) m_start;

    const int64_t kc  = (k + kb - 1) / kb;
    const int64_t nci = n_start / nb;

    const auto * scale = reinterpret_cast<const int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                         nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
    const auto * cols_sum = epilogue_params->parameters.MMT4D.cols_sum ?
                                reinterpret_cast<const int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0 :
                                nullptr;
    const auto * bias     = epilogue_params->parameters.AddBias.bias ?
                                reinterpret_cast<const int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                nullptr;

    const int64_t scale_n_stride = epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
    const int64_t scale_c_stride = epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_1;
    const int64_t cols_n_stride  = epilogue_params->parameters.MMT4D.cols_sum_stride_0;
    const int64_t cols_c_stride  = epilogue_params->parameters.MMT4D.cols_sum_stride_1;
    const int64_t bias_n_stride  = epilogue_params->parameters.AddBias.bias_stride_0;
    const int64_t bias_c_stride  = epilogue_params->parameters.AddBias.bias_stride_1;
    const float   rq_multiplier  = epilogue_params->parameters.MMT4DX4.rq_multiplier;
    const int32_t output_zp      = epilogue_params->parameters.MMT4DX4.output_zero_point;
    const float   clip_min       = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   clip_max       = epilogue_params->parameters.MinMaxClip.f_max_value;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, ++mc) {
        const int64_t mr       = std::min<int64_t>(m - mi, mb);
        const auto *  lhs_tile = lhs_ptr + mc * lhs_stride[0];
        auto *        out_tile = out_ptr + mc * out_stride[0];

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc) {
            const int64_t nr         = std::min<int64_t>(n - ni, nb);
            const auto *  rhs_tile   = rhs_ptr + nc * rhs_stride[0];
            const auto *  tile_scale = scale + nc * scale_n_stride;
            const auto *  tile_cols  = cols_sum ? cols_sum + nc * cols_n_stride : nullptr;
            const auto *  tile_bias  = bias ? bias + nc * bias_n_stride : nullptr;
            auto *        tile_out   = out_tile + nc * nb;

            for (int64_t mri = 0; mri < mr; ++mri) {
                auto * out_row = tile_out + mri * out_stride[1];
                for (int64_t nri = 0; nri < nr; ++nri) {
                    const int64_t parameter_nri = paired_n_parameter_index(nri);
                    int32_t       accumulator   = 0;
                    for (int64_t kci = 0; kci < kc; ++kci) {
                        const auto * lhs_row    = lhs_tile + kci * lhs_stride[1] + mri * kb;
                        const auto * rhs_k_tile = rhs_tile + kci * rhs_stride[1];
                        const auto   valid_k    = std::min<int64_t>(kb, k - kci * kb);
                        for (int64_t kri = 0; kri < valid_k; ++kri) {
                            accumulator += static_cast<int32_t>(lhs_row[kri]) *
                                           static_cast<int32_t>(load_s4_paired_n(rhs_k_tile, nri, kri));
                        }
                    }

                    if (tile_cols) {
                        accumulator += *reinterpret_cast<const int32_t *>(tile_cols + parameter_nri * cols_c_stride);
                    }

                    const float dequant_multiplier =
                        *reinterpret_cast<const float *>(tile_scale + parameter_nri * scale_c_stride);
                    float value = static_cast<float>(accumulator) * dequant_multiplier;
                    if (tile_bias) {
                        value += *reinterpret_cast<const float *>(tile_bias + parameter_nri * bias_c_stride);
                    }
                    value = std::max(value, clip_min);
                    value = std::min(value, clip_max);

                    float quantized = std::nearbyintf(value * rq_multiplier) + static_cast<float>(output_zp);
                    quantized       = std::max(quantized, output_min);
                    quantized       = std::min(quantized, output_max);
                    out_row[nri]    = static_cast<int8_t>(static_cast<int32_t>(quantized));
                }
            }
        }
    }
}

}  // namespace

template <>
void scalar_mmt4d_quantize<int8_t,
                           int4x2_t,
                           int8_t,
                           spe_kernel_block_m16n32k16,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                      int64_t m,
                                                                      int64_t n,
                                                                      int64_t k,
                                                                      int64_t m_start,
                                                                      int64_t n_start,
                                                                      void *  epilogue) {
    mmt4d_quantize_x8x4(reinterpret_cast<const int8_t *>(lhs) + lhs_offset, lhs_stride,
                        reinterpret_cast<const int8_t *>(rhs) + rhs_offset, rhs_stride,
                        reinterpret_cast<int8_t *>(out) + out_offset, out_stride, m, n, k, m_start, n_start,
                        reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue));
}

}  // namespace mlir::speir::spekernel::detail
