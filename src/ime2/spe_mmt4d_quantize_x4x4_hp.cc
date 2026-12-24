// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>

#include "spe_mmt4d_quantize_x4x4_hp_inner_kernel.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::ime2;

namespace {

constexpr int64_t x4_accumulator_index(int64_t m, int64_t n) {
    return ((m / 8) * 4 + n / 8) * 64 + (m % 8) * 8 + n % 8;
}

void store_x4(int8_t * row, int64_t n, int32_t value) {
    auto &        byte   = row[n / 2];
    const uint8_t nibble = static_cast<uint8_t>(value) & 0x0F;
    if ((n & 1) == 0) {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0xF0) | nibble);
    } else {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0x0F) | (nibble << 4));
    }
}

}  // namespace

template <>
void ime2_mmt4d_quantize<int4x2_t,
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
    constexpr int64_t mb = 32;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 32;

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

    if (m % mb == 0 && n % nb == 0) {
        auto * temp_rhs = rhs_ptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc, temp_rhs += rhs_stride[0]) {
            auto * temp_scale = group_scale + nc * scale_n_stride;
            auto * temp_bias =
                bias ? reinterpret_cast<_spe_fp16_ *>(bias + nc * epilogue_params->parameters.AddBias.bias_stride_0) :
                       nullptr;
            auto * temp_out = out_ptr + nc * (nb / 2);

            _spe_mmt4d_quantize_x4x4_hp_n32_m32_loop(lhs_ptr, temp_rhs, temp_scale, temp_bias, temp_out, lhs_stride[0],
                                                     out_stride[0], out_stride[1], m / mb, kc, scale_k_stride,
                                                     rq_multiplier, output_zp, real_clip_min, real_clip_max);
        }
        return;
    }

    alignas(128) _spe_fp16_ accumulator[mb * nb];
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
            if (mr == mb && nr == nb) {
                _spe_mmt4d_quantize_x4x4_hp_m32n32k32_full(lhs_ptr, temp_rhs, temp_scale, temp_bias, temp_out,
                                                           out_stride[1], kc, scale_k_stride, rq_multiplier, output_zp,
                                                           real_clip_min, real_clip_max);
                continue;
            }

            _spe_mmt4d_quantize_x4x4_hp_m32n32k32_kloop(lhs_ptr, temp_rhs, temp_scale, accumulator, kc, scale_k_stride);

            for (int64_t mri = 0; mri < mr; ++mri) {
                auto * out_row = temp_out + mri * out_stride[1];
                for (int64_t nri = 0; nri < nr; ++nri) {
                    float value = static_cast<float>(accumulator[x4_accumulator_index(mri, nri)]);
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
void ime2_mmt4d_quantize<uint4x2_t,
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
    constexpr int64_t mb = 32;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 32;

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

    if (m % mb == 0 && n % nb == 0) {
        auto * temp_rhs = rhs_ptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc, temp_rhs += rhs_stride[0]) {
            auto * temp_scale = group_scale + nc * scale_n_stride;
            auto * temp_bias =
                bias ? reinterpret_cast<_spe_fp16_ *>(bias + nc * epilogue_params->parameters.AddBias.bias_stride_0) :
                       nullptr;
            auto * temp_out = out_ptr + nc * (nb / 2);

            _spe_mmt4d_quantize_u4s4u4_hp_n32_m32_loop(
                lhs_ptr, temp_rhs, temp_scale, temp_bias, temp_out, lhs_stride[0], out_stride[0], out_stride[1], m / mb,
                kc, scale_k_stride, rq_multiplier, output_zp, real_clip_min, real_clip_max);
        }
        return;
    }

    alignas(128) _spe_fp16_ accumulator[mb * nb];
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
            if (mr == mb && nr == nb) {
                _spe_mmt4d_quantize_u4s4u4_hp_m32n32k32_full(lhs_ptr, temp_rhs, temp_scale, temp_bias, temp_out,
                                                             out_stride[1], kc, scale_k_stride, rq_multiplier,
                                                             output_zp, real_clip_min, real_clip_max);
                continue;
            }

            _spe_mmt4d_quantize_u4s4u4_hp_m32n32k32_kloop(lhs_ptr, temp_rhs, temp_scale, accumulator, kc,
                                                          scale_k_stride);

            for (int64_t mri = 0; mri < mr; ++mri) {
                auto * out_row = temp_out + mri * out_stride[1];
                for (int64_t nri = 0; nri < nr; ++nri) {
                    float value = static_cast<float>(accumulator[x4_accumulator_index(mri, nri)]);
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
