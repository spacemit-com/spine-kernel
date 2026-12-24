// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>

#include "spe_mmt4d_quantize_x4x4_inner_kernel.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::ime2;

namespace {

uint8_t load_x4(const int8_t * row, int64_t index) {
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
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 16;
    constexpr int64_t kb = 32;

    // K=0 skips the gather-index setup required by the bias epilogue.
    SPE_ASSERT(k > 0);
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
    const int64_t cols_n_stride  = epilogue_params->parameters.MMT4D.cols_sum_stride_0;
    const int64_t rows_m_stride  = epilogue_params->parameters.MMT4D.rows_sum_stride_0;
    const int64_t bias_n_stride  = epilogue_params->parameters.AddBias.bias_stride_0;
    const float   rq_multiplier  = epilogue_params->parameters.MMT4DX4.rq_multiplier;
    const float   clip_min       = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   clip_max       = epilogue_params->parameters.MinMaxClip.f_max_value;

    alignas(128) int8_t tail_out[mb * nb / 2];

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, ++mc) {
        const int64_t mr        = std::min<int64_t>(m - mi, mb);
        const auto *  lhs_tile  = lhs_ptr + mc * lhs_stride[0];
        auto *        out_tile  = out_ptr + mc * out_stride[0];
        const auto *  tile_rows = rows_sum ? rows_sum + mc * rows_m_stride : nullptr;

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc) {
            const int64_t nr         = std::min<int64_t>(n - ni, nb);
            const auto *  rhs_tile   = rhs_ptr + nc * rhs_stride[0];
            const auto *  tile_scale = group_scale + nc * scale_n_stride;
            const auto *  tile_cols  = cols_sum ? cols_sum + nc * cols_n_stride : nullptr;
            const auto *  tile_bias  = bias ? bias + nc * bias_n_stride : nullptr;
            auto *        tile_out   = out_tile + nc * (nb / 2);
            const bool    full_tile  = mr == mb && nr == nb;

            mmt4d_quantize_x4x4_i32_params_t params{
                lhs_tile,
                rhs_tile,
                tile_scale,
                tile_cols,
                tile_rows,
                tile_bias,
                full_tile ? tile_out : tail_out,
                kc,
                lhs_stride[1],
                rhs_stride[1],
                epilogue_params->parameters.MMT4DX4.group_dequant_stride_1,
                epilogue_params->parameters.MMT4D.cols_sum_stride_1,
                epilogue_params->parameters.MMT4D.rows_sum_stride_1,
                full_tile ? out_stride[1] : nb / 2,
                epilogue_params->parameters.MMT4DX4.output_zero_point,
                output_min,
                output_max,
            };

            if constexpr (lhs_unsigned) {
                _spe_mmt4d_quantize_u4s4s32_m16n16k32_full(&params, rq_multiplier, clip_min, clip_max);
            } else {
                _spe_mmt4d_quantize_s4s4s32_m16n16k32_full(&params, rq_multiplier, clip_min, clip_max);
            }

            if (!full_tile) {
                for (int64_t mri = 0; mri < mr; ++mri) {
                    auto *       out_row  = tile_out + mri * out_stride[1];
                    const auto * tail_row = tail_out + mri * (nb / 2);
                    for (int64_t nri = 0; nri < nr; ++nri) {
                        store_x4(out_row, nri, load_x4(tail_row, nri));
                    }
                }
            }
        }
    }
}

}  // namespace

template <>
void ime2_mmt4d_quantize<int4x2_t,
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
void ime2_mmt4d_quantize<uint4x2_t,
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
