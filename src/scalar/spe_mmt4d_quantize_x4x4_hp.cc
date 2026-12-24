// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::scalar;

namespace {

static_assert(sizeof(int4x2_t) == 1, "packed x4 MMT4D requires one-byte int4x2_t storage");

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

}  // namespace

template <>
void scalar_mmt4d_quantize<int4x2_t,
                           int4x2_t,
                           int4x2_t,
                           spe_kernel_block_m32n32k32,
                           false,
                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, lhs, 2),
                                                                         MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                         MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, out, 2),
                                                                         int64_t m,
                                                                         int64_t n,
                                                                         int64_t k,
                                                                         int64_t m_start,
                                                                         int64_t n_start,
                                                                         void *  epilogue) {
    constexpr int64_t mb                = 32;
    constexpr int64_t nb                = 32;
    constexpr int64_t kb                = 32;
    constexpr int64_t packed_row_bytes  = kb / 2;
    constexpr int64_t packed_tile_bytes = mb * packed_row_bytes;

    (void) m_start;
    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);
    SPE_ASSERT(epilogue_params != nullptr);
    SPE_ASSERT(epilogue_params->parameters.MMT4DX4.group_dequant_multiplier != nullptr);

    const int64_t kc  = (k + kb - 1) / kb;
    const int64_t nci = n_start / nb;

    auto * group_scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4DX4.group_dequant_multiplier);
    group_scale += nci * epilogue_params->parameters.MMT4DX4.group_dequant_stride_0;

    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                      nullptr;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    const float   rq_multiplier  = epilogue_params->parameters.MMT4DX4.rq_multiplier;
    const int32_t output_zp      = epilogue_params->parameters.MMT4DX4.output_zero_point;
    const float   real_clip_min  = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   real_clip_max  = epilogue_params->parameters.MinMaxClip.f_max_value;
    const int64_t scale_n_stride = epilogue_params->parameters.MMT4DX4.group_dequant_stride_0;
    const int64_t scale_k_stride = epilogue_params->parameters.MMT4DX4.group_dequant_stride_1;

    for (int64_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        const int64_t mr       = std::min<int64_t>(m - mi, mb);
        auto *        temp_rhs = rhs_ptr;

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc, temp_rhs += rhs_stride[0]) {
            const int64_t nr         = std::min<int64_t>(n - ni, nb);
            auto *        temp_scale = group_scale + nc * scale_n_stride;
            auto *        temp_bias =
                bias ? reinterpret_cast<_spe_fp16_ *>(bias + nc * epilogue_params->parameters.AddBias.bias_stride_0) :
                              nullptr;
            auto * temp_out = out_ptr + nc * (nb / 2);

            for (int64_t mri = 0; mri < mr; ++mri) {
                auto * out_row = temp_out + mri * out_stride[1];
                for (int64_t nri = 0; nri < nr; ++nri) {
                    _spe_fp16_ accumulator = static_cast<_spe_fp16_>(0.0f);
                    for (int64_t kci = 0; kci < kc; ++kci) {
                        const auto *  lhs_row = lhs_ptr + kci * packed_tile_bytes + mri * packed_row_bytes;
                        const auto *  rhs_row = temp_rhs + kci * packed_tile_bytes + nri * packed_row_bytes;
                        const int64_t valid_k = std::min<int64_t>(kb, k - kci * kb);
                        int32_t       dot     = 0;
                        for (int64_t kri = 0; kri < valid_k; ++kri) {
                            dot += static_cast<int32_t>(load_x4(lhs_row, kri)) *
                                   static_cast<int32_t>(load_x4(rhs_row, kri));
                        }

                        auto * scale_group = reinterpret_cast<_spe_fp16_ *>(temp_scale + kci * scale_k_stride);
                        accumulator =
                            static_cast<_spe_fp16_>(static_cast<float>(accumulator) +
                                                    static_cast<float>(dot) * static_cast<float>(scale_group[nri]));
                    }

                    float value = static_cast<float>(accumulator);
                    if (temp_bias) {
                        value += static_cast<float>(temp_bias[nri]);
                    }
                    value                = std::max(value, real_clip_min);
                    value                = std::min(value, real_clip_max);
                    value                = std::nearbyintf(value * rq_multiplier) + static_cast<float>(output_zp);
                    const auto quantized = std::clamp(static_cast<int32_t>(value), -8, 7);
                    store_x4(out_row, nri, quantized);
                }
            }
        }
    }
}

template <>
void scalar_mmt4d_quantize<uint4x2_t,
                           int4x2_t,
                           uint4x2_t,
                           spe_kernel_block_m32n32k32,
                           false,
                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, lhs, 2),
                                                                         MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                         MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, out, 2),
                                                                         int64_t m,
                                                                         int64_t n,
                                                                         int64_t k,
                                                                         int64_t m_start,
                                                                         int64_t n_start,
                                                                         void *  epilogue) {
    constexpr int64_t mb                = 32;
    constexpr int64_t nb                = 32;
    constexpr int64_t kb                = 32;
    constexpr int64_t packed_row_bytes  = kb / 2;
    constexpr int64_t packed_tile_bytes = mb * packed_row_bytes;

    (void) m_start;
    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);
    SPE_ASSERT(epilogue_params != nullptr);
    SPE_ASSERT(epilogue_params->parameters.MMT4DX4.group_dequant_multiplier != nullptr);

    const int64_t kc  = (k + kb - 1) / kb;
    const int64_t nci = n_start / nb;

    auto * group_scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4DX4.group_dequant_multiplier);
    group_scale += nci * epilogue_params->parameters.MMT4DX4.group_dequant_stride_0;

    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                      nullptr;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    const float   rq_multiplier  = epilogue_params->parameters.MMT4DX4.rq_multiplier;
    const int32_t output_zp      = epilogue_params->parameters.MMT4DX4.output_zero_point;
    const float   real_clip_min  = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   real_clip_max  = epilogue_params->parameters.MinMaxClip.f_max_value;
    const int64_t scale_n_stride = epilogue_params->parameters.MMT4DX4.group_dequant_stride_0;
    const int64_t scale_k_stride = epilogue_params->parameters.MMT4DX4.group_dequant_stride_1;

    for (int64_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        const int64_t mr       = std::min<int64_t>(m - mi, mb);
        auto *        temp_rhs = rhs_ptr;

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc, temp_rhs += rhs_stride[0]) {
            const int64_t nr         = std::min<int64_t>(n - ni, nb);
            auto *        temp_scale = group_scale + nc * scale_n_stride;
            auto *        temp_bias =
                bias ? reinterpret_cast<_spe_fp16_ *>(bias + nc * epilogue_params->parameters.AddBias.bias_stride_0) :
                              nullptr;
            auto * temp_out = out_ptr + nc * (nb / 2);

            for (int64_t mri = 0; mri < mr; ++mri) {
                auto * out_row = temp_out + mri * out_stride[1];
                for (int64_t nri = 0; nri < nr; ++nri) {
                    _spe_fp16_ accumulator = static_cast<_spe_fp16_>(0.0f);
                    for (int64_t kci = 0; kci < kc; ++kci) {
                        const auto *  lhs_row = lhs_ptr + kci * packed_tile_bytes + mri * packed_row_bytes;
                        const auto *  rhs_row = temp_rhs + kci * packed_tile_bytes + nri * packed_row_bytes;
                        const int64_t valid_k = std::min<int64_t>(kb, k - kci * kb);
                        int32_t       dot     = 0;
                        for (int64_t kri = 0; kri < valid_k; ++kri) {
                            dot += static_cast<int32_t>(load_u4(lhs_row, kri)) *
                                   static_cast<int32_t>(load_x4(rhs_row, kri));
                        }

                        auto * scale_group = reinterpret_cast<_spe_fp16_ *>(temp_scale + kci * scale_k_stride);
                        accumulator =
                            static_cast<_spe_fp16_>(static_cast<float>(accumulator) +
                                                    static_cast<float>(dot) * static_cast<float>(scale_group[nri]));
                    }

                    float value = static_cast<float>(accumulator);
                    if (temp_bias) {
                        value += static_cast<float>(temp_bias[nri]);
                    }
                    value                = std::max(value, real_clip_min);
                    value                = std::min(value, real_clip_max);
                    value                = std::nearbyintf(value * rq_multiplier) + static_cast<float>(output_zp);
                    const auto quantized = std::clamp(static_cast<int32_t>(value), 0, 15);
                    store_x4(out_row, nri, quantized);
                }
            }
        }
    }
}
}  // namespace mlir::speir::spekernel::detail
