// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::scalar;

namespace {

static_assert(sizeof(int4x2_t) == 1, "packed x4 MMT4D requires one-byte int4x2_t storage");
static_assert(sizeof(uint4x2_t) == 1, "packed x4 MMT4D requires one-byte uint4x2_t storage");

int8_t sign_extend_x4(uint8_t nibble) {
    return static_cast<int8_t>((nibble & 0x08) ? (nibble | 0xF0) : nibble);
}

int8_t load_x4(const int8_t * row, int64_t index) {
    const auto packed = static_cast<uint8_t>(row[index / 2]);
    const auto nibble = static_cast<uint8_t>((packed >> ((index & 1) * 4)) & 0x0F);
    return sign_extend_x4(nibble);
}

uint8_t load_u4(const int8_t * row, int64_t index) {
    const auto packed = static_cast<uint8_t>(row[index / 2]);
    return static_cast<uint8_t>((packed >> ((index & 1) * 4)) & 0x0F);
}

void store_x4(int8_t * row, int64_t index, int32_t value) {
    auto &        byte   = row[index / 2];
    const uint8_t nibble = static_cast<uint8_t>(value) & 0x0F;
    if ((index & 1) == 0) {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0xF0) | nibble);
    } else {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0x0F) | (nibble << 4));
    }
}

template <bool lhs_unsigned>
void mmt4d_quantize_x4x4_non_hp(const int8_t *                 lhs_ptr,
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
                                spe_epilogue_params_t<float> * epilogue_params,
                                int32_t                        output_min,
                                int32_t                        output_max) {
    constexpr int64_t mb               = 16;
    constexpr int64_t nb               = 16;
    constexpr int64_t kb               = 32;
    constexpr int64_t packed_row_bytes = kb / 2;
    constexpr int64_t lhs_tile_bytes   = mb * packed_row_bytes;
    constexpr int64_t rhs_tile_bytes   = nb * packed_row_bytes;

    SPE_ASSERT(epilogue_params != nullptr);
    SPE_ASSERT(epilogue_params->parameters.MMT4DX4.group_dequant_multiplier != nullptr);

    const int64_t kc  = (k + kb - 1) / kb;
    const int64_t mci = m_start / mb;
    const int64_t nci = n_start / nb;

    auto * group_scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4DX4.group_dequant_multiplier) +
                         nci * epilogue_params->parameters.MMT4DX4.group_dequant_stride_0;
    auto * cols_sum = epilogue_params->parameters.MMT4D.cols_sum ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                              nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0 :
                          nullptr;
    auto * rows_sum = epilogue_params->parameters.MMT4D.rows_sum ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;
    auto * bias     = epilogue_params->parameters.AddBias.bias ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                          nullptr;

    const int64_t scale_n_stride = epilogue_params->parameters.MMT4DX4.group_dequant_stride_0;
    const int64_t scale_k_stride = epilogue_params->parameters.MMT4DX4.group_dequant_stride_1;
    const int64_t cols_n_stride  = epilogue_params->parameters.MMT4D.cols_sum_stride_0;
    const int64_t cols_k_stride  = epilogue_params->parameters.MMT4D.cols_sum_stride_1;
    const int64_t rows_m_stride  = epilogue_params->parameters.MMT4D.rows_sum_stride_0;
    const int64_t rows_k_stride  = epilogue_params->parameters.MMT4D.rows_sum_stride_1;
    const float   rq_multiplier  = epilogue_params->parameters.MMT4DX4.rq_multiplier;
    const int32_t output_zp      = epilogue_params->parameters.MMT4DX4.output_zero_point;
    const float   real_clip_min  = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   real_clip_max  = epilogue_params->parameters.MinMaxClip.f_max_value;

    for (int64_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        const int64_t mr        = std::min<int64_t>(m - mi, mb);
        auto *        temp_rhs  = rhs_ptr;
        auto *        temp_rows = rows_sum ? rows_sum + (mi / mb) * rows_m_stride : nullptr;

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc, temp_rhs += rhs_stride[0]) {
            const int64_t nr         = std::min<int64_t>(n - ni, nb);
            auto *        temp_scale = group_scale + nc * scale_n_stride;
            auto *        temp_cols  = cols_sum ? cols_sum + nc * cols_n_stride : nullptr;
            auto *        temp_bias =
                bias ? reinterpret_cast<float *>(bias + nc * epilogue_params->parameters.AddBias.bias_stride_0) :
                              nullptr;
            auto * temp_out = out_ptr + nc * (nb / 2);

            for (int64_t mri = 0; mri < mr; ++mri) {
                auto * out_row = temp_out + mri * out_stride[1];
                for (int64_t nri = 0; nri < nr; ++nri) {
                    float accumulator = 0.0f;
                    for (int64_t kci = 0; kci < kc; ++kci) {
                        const auto *  lhs_row = lhs_ptr + kci * lhs_tile_bytes + mri * packed_row_bytes;
                        const auto *  rhs_row = temp_rhs + kci * rhs_tile_bytes + nri * packed_row_bytes;
                        const int64_t valid_k = std::min<int64_t>(kb, k - kci * kb);
                        int32_t       dot     = 0;
                        for (int64_t kri = 0; kri < valid_k; ++kri) {
                            const int32_t lhs_value = lhs_unsigned ? static_cast<int32_t>(load_u4(lhs_row, kri)) :
                                                                     static_cast<int32_t>(load_x4(lhs_row, kri));
                            dot += lhs_value * static_cast<int32_t>(load_x4(rhs_row, kri));
                        }

                        if (temp_cols) {
                            const auto * group_cols =
                                reinterpret_cast<const int32_t *>(temp_cols + kci * cols_k_stride);
                            dot += group_cols[nri];
                        }
                        if (temp_rows) {
                            const auto * group_rows =
                                reinterpret_cast<const int32_t *>(temp_rows + kci * rows_k_stride);
                            dot += group_rows[mri];
                        }
                        const auto * group_multiplier =
                            reinterpret_cast<const float *>(temp_scale + kci * scale_k_stride);
                        accumulator += static_cast<float>(dot) * group_multiplier[nri];
                    }

                    if (temp_bias) {
                        accumulator += temp_bias[nri];
                    }
                    accumulator         = std::max(accumulator, real_clip_min);
                    accumulator         = std::min(accumulator, real_clip_max);
                    const float rounded = std::nearbyintf(accumulator * rq_multiplier) + static_cast<float>(output_zp);
                    const auto  quantized = std::clamp(static_cast<int32_t>(rounded), output_min, output_max);
                    store_x4(out_row, nri, quantized);
                }
            }
        }
    }
}

}  // namespace

template <>
void scalar_mmt4d_quantize<int4x2_t,
                           int4x2_t,
                           int4x2_t,
                           spe_kernel_block_m16n16k32,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, lhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, out, 2),
                                                                      int64_t m,
                                                                      int64_t n,
                                                                      int64_t k,
                                                                      int64_t m_start,
                                                                      int64_t n_start,
                                                                      void *  epilogue) {
    mmt4d_quantize_x4x4_non_hp<false>(reinterpret_cast<const int8_t *>(lhs) + lhs_offset, lhs_stride,
                                      reinterpret_cast<const int8_t *>(rhs) + rhs_offset, rhs_stride,
                                      reinterpret_cast<int8_t *>(out) + out_offset, out_stride, m, n, k, m_start,
                                      n_start, reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue), -8, 7);
}

template <>
void scalar_mmt4d_quantize<uint4x2_t,
                           int4x2_t,
                           uint4x2_t,
                           spe_kernel_block_m16n16k32,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, lhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, out, 2),
                                                                      int64_t m,
                                                                      int64_t n,
                                                                      int64_t k,
                                                                      int64_t m_start,
                                                                      int64_t n_start,
                                                                      void *  epilogue) {
    mmt4d_quantize_x4x4_non_hp<true>(reinterpret_cast<const int8_t *>(lhs) + lhs_offset, lhs_stride,
                                     reinterpret_cast<const int8_t *>(rhs) + rhs_offset, rhs_stride,
                                     reinterpret_cast<int8_t *>(out) + out_offset, out_stride, m, n, k, m_start,
                                     n_start, reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue), 0, 15);
}

}  // namespace mlir::speir::spekernel::detail
