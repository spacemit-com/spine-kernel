// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_x8x8_stride2_inner_kernel.h"

namespace mlir::speir::spekernel::ime1 {

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        int8_t,
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        3,
                                        3,
                                        2,
                                        2,
                                        1,
                                        1,                                           //
                                        (0x01 << spe_epilogue_type::REQUANT) |       //
                                            (0x01 << spe_epilogue_type::ADD_BIAS) |  //
                                            (0x01 << spe_epilogue_type::MinMaxClip)  //
                                        >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),                                   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),                                    //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 3),                                       //
    int64_t b,
    int64_t h,                                                                       //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
#if new_version
    const int64_t mr = 8, nr = 16, kr = 8;
#else
    const int64_t mr = 8 / 2, nr = 16, kr = 8;
#endif
    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

    float * bias = reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias);

    int32_t * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    float * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    if (bias) {
        bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias) +
                                         nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = static_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = static_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride  = feature_stride[2];  // mr * kc * kr
    int64_t a_row_stride   = feature_stride[1];
    int64_t a_batch_stride = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];  // nr *(kc * kr + sizeof(int32_t) + sizeof(scale))

    int64_t c_channel_stride = out_stride[2];  // oc
    int64_t c_row_stride     = out_stride[1];
    int64_t c_batch_stride   = out_stride[0];

    //loop batch
    for (size_t batch_index = 0; batch_index < b; ++batch_index) {
        //loop height
        for (size_t h_index = 0; h_index < h; ++h_index) {
            //loop width
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);
#if new_version
                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride * 2;
#else
                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
#endif
                //loop oc
                for (size_t n_index = 0; n_index < n; n_index += nr) {
                    size_t n_remain = (n - n_index) > nr ? nr : (n - n_index);

                    const int8_t * w_ptr = weight_ptr + (n_index / nr) * w_tile_stride;

                    int8_t * c_ptr = out_ptr + batch_index * c_batch_stride + h_index * c_row_stride +
                                     m_index * c_channel_stride + n_index;

                    float *   bias_ptr     = bias;
                    int32_t * cols_sum_ptr = reinterpret_cast<int32_t *>(
                        reinterpret_cast<int8_t *>(cols_sum) +
                        (n_index / nr) * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
                    float * scale_ptr = reinterpret_cast<float *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias_ptr) +
                                                             (n_index / nr) *
                                                                 epilogue_params->parameters.AddBias.bias_stride_0);
                    }
                    _spe_sliding_gemm_requant_impl_8x16c8s3_conv3x3_stride2(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, c_channel_stride, min_value, max_value, zero_point);
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        float,
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        3,
                                        3,
                                        2,
                                        2,
                                        1,
                                        1,                                           //
                                        (0x01 << spe_epilogue_type::DEQUANT) |       //
                                            (0x01 << spe_epilogue_type::ADD_BIAS) |  //
                                            (0x01 << spe_epilogue_type::MinMaxClip)  //
                                        >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),                                   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),                                    //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 3),                                       //
    int64_t b,
    int64_t h,                                                                       //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
#if new_version
    const int64_t mr = 8, nr = 16, kr = 8;
#else
    const int64_t mr = 8 / 2, nr = 16, kr = 8;
#endif
    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    float min_value = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_value = epilogue_params->parameters.MinMaxClip.f_max_value;

    float * bias = reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias);

    int32_t * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    float * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    if (bias) {
        bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias) +
                                         nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = static_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = static_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);

    int64_t a_tile_stride  = feature_stride[2];  // mr * kc * kr
    int64_t a_row_stride   = feature_stride[1];
    int64_t a_batch_stride = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];  // nr *(kc * kr + sizeof(int32_t) + sizeof(scale))

    int64_t c_channel_stride = out_stride[2];  // oc
    int64_t c_row_stride     = out_stride[1];
    int64_t c_batch_stride   = out_stride[0];

    //loop batch
    for (size_t batch_index = 0; batch_index < b; ++batch_index) {
        //loop height
        for (size_t h_index = 0; h_index < h; ++h_index) {
            //loop width
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);
#if new_version
                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride * 2;
#else
                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
#endif
                //loop oc
                for (size_t n_index = 0; n_index < n; n_index += nr) {
                    size_t n_remain = (n - n_index) > nr ? nr : (n - n_index);

                    const int8_t * w_ptr = weight_ptr + (n_index / nr) * w_tile_stride;

                    float * c_ptr =
                        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out_ptr) + batch_index * c_batch_stride +
                                                  h_index * c_row_stride + m_index * c_channel_stride) +
                        n_index;

                    float *   bias_ptr     = bias;
                    int32_t * cols_sum_ptr = reinterpret_cast<int32_t *>(
                        reinterpret_cast<int8_t *>(cols_sum) +
                        (n_index / nr) * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
                    float * scale_ptr = reinterpret_cast<float *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias_ptr) +
                                                             (n_index / nr) *
                                                                 epilogue_params->parameters.AddBias.bias_stride_0);
                    }
                    _spe_sliding_gemm_dequant_impl_8x16c8s3_conv3x3_stride2<float>(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, c_channel_stride, min_value, max_value);
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        _spe_fp16_,
                                        spe_kernel_block_m8n16k8,
                                        1,
                                        3,
                                        3,
                                        2,
                                        2,
                                        1,
                                        1,
                                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 3),
    int64_t b,
    int64_t h,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_start,
    int64_t n_start,
    void *  epilogue) {
    (void) m_start;
#if new_version
    const int64_t mr = 8, nr = 16, kr = 8;
#else
    const int64_t mr = 8 / 2, nr = 16, kr = 8;
#endif
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    const float min_value = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float max_value = epilogue_params->parameters.MinMaxClip.f_max_value;

    float *   bias = reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias);
    int32_t * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    float * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    if (bias) {
        bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias) +
                                         nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = static_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = static_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = static_cast<int8_t *>(out) + out_offset;

    const int64_t a_tile_stride    = feature_stride[2];
    const int64_t a_row_stride     = feature_stride[1];
    const int64_t a_batch_stride   = feature_stride[0];
    const int64_t w_tile_stride    = weight_stride[0];
    const int64_t c_channel_stride = out_stride[2];
    const int64_t c_row_stride     = out_stride[1];
    const int64_t c_batch_stride   = out_stride[0];

    for (int64_t batch_index = 0; batch_index < b; ++batch_index) {
        for (int64_t h_index = 0; h_index < h; ++h_index) {
            for (int64_t m_index = 0; m_index < m; m_index += mr) {
                const size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);
#if new_version
                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride * 2;
#else
                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
#endif
                for (int64_t n_index = 0; n_index < n; n_index += nr) {
                    const size_t   n_remain = (n - n_index) > nr ? nr : (n - n_index);
                    const int8_t * w_ptr    = weight_ptr + (n_index / nr) * w_tile_stride;
                    auto *         c_ptr    = reinterpret_cast<_spe_fp16_ *>(out_ptr + batch_index * c_batch_stride +
                                                                             h_index * c_row_stride + m_index * c_channel_stride) +
                                   n_index;

                    float *   bias_ptr     = bias;
                    int32_t * cols_sum_ptr = reinterpret_cast<int32_t *>(
                        reinterpret_cast<int8_t *>(cols_sum) +
                        (n_index / nr) * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
                    float * scale_ptr = reinterpret_cast<float *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias_ptr) +
                                                             (n_index / nr) *
                                                                 epilogue_params->parameters.AddBias.bias_stride_0);
                    }
                    _spe_sliding_gemm_dequant_impl_8x16c8s3_conv3x3_stride2<_spe_fp16_>(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, c_channel_stride, min_value, max_value);
                }
            }
        }
    }
}
}  // namespace mlir::speir::spekernel::ime1
