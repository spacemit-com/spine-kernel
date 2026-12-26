// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_1xn_inner_kernel.h"

#include <algorithm>

namespace mlir::speir::spekernel::ime2 {

template <typename OutType>
void spe_direct_conv2d_quantize_channel_1xn_m16n32k16(  //
    void *                         feature,
    int64_t                        feature_offset,
    const std::array<int64_t, 4> & feature_stride,
    void *                         weight,
    int64_t                        weight_offset,
    const std::array<int64_t, 4> & weight_stride,
    void *                         out,
    int64_t                        out_offset,
    const std::array<int64_t, 3> & out_stride,
    int64_t                        b,
    int64_t                        h,
    int64_t                        m,
    int64_t                        n,
    int64_t                        k,
    int64_t                        m_start,
    int64_t                        n_start,
    void *                         epilogue,
    int64_t                        kernel_w) {
    (void) m_start;
    if (b <= 0 || h <= 0 || m <= 0 || n <= 0) {
        return;
    }
    constexpr int64_t mb = 16, nb = 32, kb = 16;
    constexpr int64_t out_elem_bytes = static_cast<int64_t>(sizeof(OutType));
    const int64_t     kc             = (k + kb - 1) / kb;
    const int64_t     nci            = n_start / nb;

    auto * ep = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int64_t scale_stride = ep->parameters.ReQuantAndDeQuant.scale_stride_0;
    auto * scale_base = reinterpret_cast<const int8_t *>(ep->parameters.ReQuantAndDeQuant.scale) + nci * scale_stride;

    const int64_t bias_stride = ep->parameters.AddBias.bias ? ep->parameters.AddBias.bias_stride_0 : 0;
    auto *        bias_base   = ep->parameters.AddBias.bias ?
                                    reinterpret_cast<const int8_t *>(ep->parameters.AddBias.bias) + nci * bias_stride :
                                    nullptr;

    const int64_t col_sum_stride = ep->parameters.MMT4D.cols_sum ? ep->parameters.MMT4D.cols_sum_stride_0 : 0;
    auto *        col_sum_base   = ep->parameters.MMT4D.cols_sum ?
                                       reinterpret_cast<const int8_t *>(ep->parameters.MMT4D.cols_sum) + nci * col_sum_stride :
                                       nullptr;

    const float   min_f      = ep->parameters.MinMaxClip.f_min_value;
    const float   max_f      = ep->parameters.MinMaxClip.f_max_value;
    const int32_t min_i      = ep->parameters.MinMaxClip.min_value;
    const int32_t max_i      = ep->parameters.MinMaxClip.max_value;
    const int32_t zero_point = ep->parameters.ReQuantAndDeQuant.zero_point;

    const auto * feature_ptr = reinterpret_cast<const int8_t *>(feature) + feature_offset;
    const auto * weight_ptr  = reinterpret_cast<const int8_t *>(weight) + weight_offset;
    auto *       out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    const int64_t a_batch_stride = feature_stride[0];
    const int64_t a_row_stride   = feature_stride[1];
    const int64_t a_tile_stride  = feature_stride[2];

    const int64_t w_tile_stride = weight_stride[0];

    const int64_t c_batch_stride = out_stride[0];
    const int64_t c_row_stride   = out_stride[1];
    const int64_t c_stride       = out_stride[2];

    for (int64_t bi = 0; bi < b; ++bi) {
        for (int64_t hi = 0; hi < h; ++hi) {
            for (int64_t mi = 0; mi < m; mi += mb) {
                const size_t m_remain = static_cast<size_t>(std::min<int64_t>(m - mi, mb));
                const auto * a_ptr = feature_ptr + bi * a_batch_stride + hi * a_row_stride + (mi / mb) * a_tile_stride;

                for (int64_t ni = 0; ni < n; ni += nb) {
                    const size_t  n_remain = static_cast<size_t>(std::min<int64_t>(n - ni, nb));
                    const int64_t nc_idx   = ni / nb;
                    const auto *  w_ptr    = weight_ptr + nc_idx * w_tile_stride;
                    auto *        c_ptr =
                        out_ptr + bi * c_batch_stride + hi * c_row_stride + mi * c_stride + ni * out_elem_bytes;

                    const auto * scale_ptr = reinterpret_cast<const float *>(scale_base + nc_idx * scale_stride);
                    const auto * bias_ptr =
                        bias_base ? reinterpret_cast<const float *>(bias_base + nc_idx * bias_stride) : nullptr;
                    const auto * col_sum_ptr =
                        col_sum_base ? reinterpret_cast<const int32_t *>(col_sum_base + nc_idx * col_sum_stride) :
                                       nullptr;

                    spe_direct_conv2d_quantize_channel_m16n32k16_1xn_kernel<OutType>(
                        a_ptr, w_ptr, c_ptr, m_remain, n_remain, static_cast<size_t>(kc), kernel_w, a_tile_stride,
                        c_stride, scale_ptr, bias_ptr, col_sum_ptr, min_f, max_f, min_i, max_i, zero_point);
                }
            }
        }
    }
}

template void spe_direct_conv2d_quantize_channel_1xn_m16n32k16<float>(void *,
                                                                      int64_t,
                                                                      const std::array<int64_t, 4> &,
                                                                      void *,
                                                                      int64_t,
                                                                      const std::array<int64_t, 4> &,
                                                                      void *,
                                                                      int64_t,
                                                                      const std::array<int64_t, 3> &,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t);

template void spe_direct_conv2d_quantize_channel_1xn_m16n32k16<_spe_fp16_>(void *,
                                                                           int64_t,
                                                                           const std::array<int64_t, 4> &,
                                                                           void *,
                                                                           int64_t,
                                                                           const std::array<int64_t, 4> &,
                                                                           void *,
                                                                           int64_t,
                                                                           const std::array<int64_t, 3> &,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t);

template void spe_direct_conv2d_quantize_channel_1xn_m16n32k16<int8_t>(void *,
                                                                       int64_t,
                                                                       const std::array<int64_t, 4> &,
                                                                       void *,
                                                                       int64_t,
                                                                       const std::array<int64_t, 4> &,
                                                                       void *,
                                                                       int64_t,
                                                                       const std::array<int64_t, 3> &,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t);

}  // namespace mlir::speir::spekernel::ime2
