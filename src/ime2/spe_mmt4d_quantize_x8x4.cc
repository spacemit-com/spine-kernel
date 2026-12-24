// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdint>

#include "spe_mmt4d_quantize_x8x4_inner_kernel.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::ime2;

template <>
void ime2_mmt4d_quantize<int8_t,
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
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 16;

    static_assert(sizeof(int4x2_t) == 1, "packed s4 weight storage must be one byte");

    if (m == 0 || n == 0) {
        return;
    }

    SPE_ASSERT(k > 0);
    SPE_ASSERT(epilogue != nullptr);

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);
    SPE_ASSERT(epilogue_params->parameters.ReQuantAndDeQuant.scale != nullptr);
    SPE_ASSERT(lhs_stride[1] == mb * kb * static_cast<int64_t>(sizeof(int8_t)));
    // One byte stores B[2*n][k] in its low nibble and B[2*n+1][k] in
    // its high nibble. Per-N epilogue data follows the same physical order.
    SPE_ASSERT(rhs_stride[1] == nb * kb / 2 * static_cast<int64_t>(sizeof(int4x2_t)));
    SPE_ASSERT(epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_1 == static_cast<int64_t>(sizeof(float)));
    if (epilogue_params->parameters.MMT4D.cols_sum) {
        SPE_ASSERT(epilogue_params->parameters.MMT4D.cols_sum_stride_1 == static_cast<int64_t>(sizeof(int32_t)));
    }
    if (epilogue_params->parameters.AddBias.bias) {
        SPE_ASSERT(epilogue_params->parameters.AddBias.bias_stride_1 == static_cast<int64_t>(sizeof(float)));
    }
    (void) m_start;

    const int64_t nci = n_start / nb;
    const int64_t kc  = (k + kb - 1) / kb;

    const auto * lhs_ptr = reinterpret_cast<const int8_t *>(lhs) + lhs_offset;
    const auto * rhs_ptr = reinterpret_cast<const int8_t *>(rhs) + rhs_offset;
    auto *       out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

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

    const float   rq_multiplier = epilogue_params->parameters.MMT4DX4.rq_multiplier;
    const int32_t output_zp     = epilogue_params->parameters.MMT4DX4.output_zero_point;
    const float   clip_min      = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   clip_max      = epilogue_params->parameters.MinMaxClip.f_max_value;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, ++mc) {
        const int64_t mr       = std::min<int64_t>(m - mi, mb);
        const auto *  lhs_tile = lhs_ptr + mc * lhs_stride[0];
        auto *        out_tile = out_ptr + mc * out_stride[0];

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc) {
            const int64_t nr       = std::min<int64_t>(n - ni, nb);
            const auto *  rhs_tile = rhs_ptr + nc * rhs_stride[0];
            const auto *  tile_cols =
                cols_sum ? cols_sum + nc * epilogue_params->parameters.MMT4D.cols_sum_stride_0 : nullptr;
            const auto * tile_bias  = bias ? bias + nc * epilogue_params->parameters.AddBias.bias_stride_0 : nullptr;
            const auto * tile_scale = scale + nc * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
            auto *       tile_out   = out_tile + nc * nb;

            _spe_mmt4d_quantize_s8s4s8_m16n32k16_dq_col_sum_bias_clip_rq(
                lhs_tile, rhs_tile, tile_cols, tile_bias, tile_scale, tile_out, out_stride[1], kc, mr, nr, output_zp,
                clip_min, clip_max, rq_multiplier);
        }
    }
}

}  // namespace mlir::speir::spekernel::detail
