// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_x8x8_stride1_inner_kernel.h"

namespace mlir::speir::spekernel::ime1 {
template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        int8_t,
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        1,
                                        3,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_requant_impl_8x16c8s3_conv1x3_stride1(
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
                                        1,
                                        3,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    float min_value = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_value = epilogue_params->parameters.MinMaxClip.f_max_value;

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x3_stride1(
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
                                        int8_t,
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        1,
                                        5,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_impl_8x16c8s3_conv1x5_stride1(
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
                                        1,
                                        5,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    float min_value = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_value = epilogue_params->parameters.MinMaxClip.f_max_value;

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x5_stride1(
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
                                        int8_t,
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        1,
                                        7,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_impl_8x16c8s3_conv1x7_stride1(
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
                                        1,
                                        7,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    float min_value = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_value = epilogue_params->parameters.MinMaxClip.f_max_value;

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x7_stride1(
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
                                        int8_t,
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        1,
                                        11,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_impl_8x16c8s3_conv1x11_stride1(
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
                                        1,
                                        11,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    float min_value  = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_value  = epilogue_params->parameters.MinMaxClip.f_max_value;
    auto  zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        //loop width
        for (size_t h_index = 0; h_index < h; ++h_index) {
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x11_stride1(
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
                                        int8_t,
                                        spe_kernel_block_m8n8k8,  //
                                        2,
                                        3,
                                        3,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 8, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        for (size_t h_index = 0; h_index < h; h_index += 2) {
            size_t h_remain = (h - h_index) > 1 ? 2 : 1;
            //loop width
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_requant_impl_8x8x2c8s3_conv3x3_stride1(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, h_remain == 2 ? c_row_stride : 0, c_channel_stride, min_value, max_value,
                        zero_point);
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        float,
                                        spe_kernel_block_m8n8k8,  //
                                        2,
                                        3,
                                        3,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 8, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    float min_value = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_value = epilogue_params->parameters.MinMaxClip.f_max_value;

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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
        for (size_t h_index = 0; h_index < h; h_index += 2) {
            size_t h_remain = (h - h_index) > 1 ? 2 : 1;
            //loop width
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_dequant_impl_8x8x2c8s3_conv3x3_stride1(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, h_remain == 2 ? c_row_stride : 0, c_channel_stride, min_value, max_value);
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        int8_t,
                                        spe_kernel_block_m16n4k8,  //
                                        1,
                                        3,
                                        3,
                                        1,
                                        1,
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
    const int64_t mr = 16, nr = 4, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    zero_point      = (zero_point << 16) | (max_value << 8) | (min_value & 0xff);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_requant_impl_16x4c8s3_conv3x3_stride1(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, c_channel_stride, zero_point);
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        int8_t,
                                        spe_kernel_block_m16n8k8,  //
                                        1,
                                        3,
                                        3,
                                        1,
                                        1,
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
    const int64_t mr = 16, nr = 8, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    zero_point      = (zero_point << 16) | (max_value << 8) | (min_value & 0xff);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_requant_impl_16x8c8s3_conv3x3_stride1(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, c_channel_stride, zero_point);
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        int8_t,
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        3,
                                        3,
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    auto max_value  = reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    auto zero_point = reinterpret_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_requant_impl_8x16c8s3_conv3x3_stride1(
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
                                        1,
                                        1,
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
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    float min_value = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_value = epilogue_params->parameters.MinMaxClip.f_max_value;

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    // [cols_sum[nr] weight-data[nr * kc * kr] scale[nr]]
    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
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

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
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
                    _spe_sliding_gemm_dequant_impl_8x16c8s3_conv3x3_stride1(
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
                                        spe_kernel_block_m8n16k8,  //
                                        1,
                                        3,
                                        3,
                                        1,
                                        1,
                                        1,
                                        1,                                              //
                                        (0x01 << spe_epilogue_type::HP_REQUANT) |       //
                                            (0x01 << spe_epilogue_type::HP_ADD_BIAS) |  //
                                            (0x01 << spe_epilogue_type::MinMaxClip)     //
                                        >(                                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),                                      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),                                       //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 3),                                          //
    int64_t b,
    int64_t h,                                                                          //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    const int64_t mr = 8, nr = 16, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<_spe_fp16_> *>(epilogue);

    _spe_fp16_ min_value = (_spe_fp16_) reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    _spe_fp16_ max_value = (_spe_fp16_) reinterpret_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    _spe_fp16_ * bias = reinterpret_cast<_spe_fp16_ *>(epilogue_params->parameters.AddBias.bias);

    _spe_fp16_ * scale =
        reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                       nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    if (bias) {
        bias = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(bias) +
                                              nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;

    auto * weight_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride  = feature_stride[2];  // mr * kc * kr
    int64_t a_row_stride   = feature_stride[1];
    int64_t a_batch_stride = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];  // nr *(kc * kr + sizeof(int32_t) + sizeof(scale))

    int64_t c_channel_stride = out_stride[2];  // oc
    int64_t c_row_stride     = out_stride[1];
    int64_t c_batch_stride   = out_stride[0];
#if 1
    //loop batch
    for (size_t batch_index = 0; batch_index < b; ++batch_index) {
        //loop height
        for (size_t h_index = 0; h_index < h; ++h_index) {
            //loop width
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
                //loop oc
                for (size_t n_index = 0; n_index < n; n_index += nr) {
                    size_t n_remain = (n - n_index) > nr ? nr : (n - n_index);

                    const int8_t * w_ptr = weight_ptr + (n_index / nr) * w_tile_stride;

                    int8_t * c_ptr = out_ptr + batch_index * c_batch_stride + h_index * c_row_stride +
                                     m_index * c_channel_stride + n_index;

                    _spe_fp16_ * bias_ptr  = bias;
                    _spe_fp16_ * scale_ptr = reinterpret_cast<_spe_fp16_ *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<_spe_fp16_ *>(
                            reinterpret_cast<int8_t *>(bias_ptr) +
                            (n_index / nr) * epilogue_params->parameters.AddBias.bias_stride_0);
                    }
                    _spe_sliding_gemm_hp_requant_impl_8x16c8s3_conv3x3_stride1(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, nullptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, c_channel_stride, min_value, max_value);
                }
            }
        }
    }
#endif
}

namespace {

template <typename OutType, typename KernelBlock, typename KernelFn>
void run_ime1_dequant_s1(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(OutType, out, 3),
                         int64_t  b,
                         int64_t  h,
                         int64_t  m,
                         int64_t  n,
                         int64_t  k,
                         int64_t  m_start,
                         int64_t  n_start,
                         void *   epilogue,
                         KernelFn kernel_fn) {
    (void) m_start;
    constexpr int64_t mr = KernelBlock::mb, nr = KernelBlock::nb, kr = KernelBlock::kb;
    const int64_t     kc  = (k + kr - 1) / kr;
    const size_t      nci = n_start / nr;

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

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
                const size_t   m_remain = (m - m_index) > mr ? mr : (m - m_index);
                const int8_t * a_ptr    = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
                for (int64_t n_index = 0; n_index < n; n_index += nr) {
                    const size_t   n_remain = (n - n_index) > nr ? nr : (n - n_index);
                    const int8_t * w_ptr    = weight_ptr + (n_index / nr) * w_tile_stride;
                    auto *         c_ptr    = reinterpret_cast<OutType *>(out_ptr + batch_index * c_batch_stride +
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
                    kernel_fn(m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr,
                              a_row_stride, a_tile_stride, c_channel_stride, min_value, max_value);
                }
            }
        }
    }
}

template <typename OutType>
void run_ime1_dequant_h2(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(OutType, out, 3),
                         int64_t b,
                         int64_t h,
                         int64_t m,
                         int64_t n,
                         int64_t k,
                         int64_t m_start,
                         int64_t n_start,
                         void *  epilogue) {
    (void) m_start;
    constexpr int64_t mr = 8, nr = 8, kr = 8;
    const int64_t     kc  = (k + kr - 1) / kr;
    const size_t      nci = n_start / nr;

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

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    const int64_t a_tile_stride    = feature_stride[2];
    const int64_t a_row_stride     = feature_stride[1];
    const int64_t a_batch_stride   = feature_stride[0];
    const int64_t w_tile_stride    = weight_stride[0];
    const int64_t c_channel_stride = out_stride[2];
    const int64_t c_row_stride     = out_stride[1];
    const int64_t c_batch_stride   = out_stride[0];

    for (int64_t batch_index = 0; batch_index < b; ++batch_index) {
        for (int64_t h_index = 0; h_index < h; h_index += 2) {
            const size_t h_remain = (h - h_index) > 1 ? 2 : 1;
            for (int64_t m_index = 0; m_index < m; m_index += mr) {
                const size_t   m_remain = (m - m_index) > mr ? mr : (m - m_index);
                const int8_t * a_ptr    = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
                for (int64_t n_index = 0; n_index < n; n_index += nr) {
                    const size_t   n_remain = (n - n_index) > nr ? nr : (n - n_index);
                    const int8_t * w_ptr    = weight_ptr + (n_index / nr) * w_tile_stride;
                    auto *         c_ptr    = reinterpret_cast<OutType *>(out_ptr + batch_index * c_batch_stride +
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
                    _spe_sliding_gemm_dequant_impl_8x8x2c8s3_conv3x3_stride1<OutType>(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, h_remain == 2 ? c_row_stride : 0, c_channel_stride, min_value, max_value);
                }
            }
        }
    }
}

}  // namespace

#define DEFINE_IME1_DEQUANT_S1_SPEC(OUT_T, BLOCK, KH, KW, KERNEL_FN)                                                   \
    template <>                                                                                                        \
    void spe_direct_conv2d_quantize_channel<int8_t, int8_t, OUT_T, BLOCK, 1, KH, KW, 1, 1, 1, 1,                       \
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(                                \
        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4), MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),                   \
        MEMREF_ARGDEF_STRIDEN_CXX(OUT_T, out, 3), int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,               \
        int64_t m_start, int64_t n_start, void * epilogue) {                                                           \
        run_ime1_dequant_s1<OUT_T, BLOCK>(feature, feature_offset, feature_stride, weight, weight_offset,              \
                                          weight_stride, out, out_offset, out_stride, b, h, m, n, k, m_start, n_start, \
                                          epilogue, KERNEL_FN<OUT_T>);                                                 \
    }

DEFINE_IME1_DEQUANT_S1_SPEC(_spe_fp16_,
                            spe_kernel_block_m8n16k8,
                            1,
                            3,
                            _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x3_stride1)
DEFINE_IME1_DEQUANT_S1_SPEC(_spe_fp16_,
                            spe_kernel_block_m8n16k8,
                            1,
                            5,
                            _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x5_stride1)
DEFINE_IME1_DEQUANT_S1_SPEC(_spe_fp16_,
                            spe_kernel_block_m8n16k8,
                            1,
                            7,
                            _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x7_stride1)
DEFINE_IME1_DEQUANT_S1_SPEC(_spe_fp16_,
                            spe_kernel_block_m8n16k8,
                            1,
                            11,
                            _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x11_stride1)
DEFINE_IME1_DEQUANT_S1_SPEC(_spe_fp16_,
                            spe_kernel_block_m8n16k8,
                            3,
                            3,
                            _spe_sliding_gemm_dequant_impl_8x16c8s3_conv3x3_stride1)

DEFINE_IME1_DEQUANT_S1_SPEC(float,
                            spe_kernel_block_m16n4k8,
                            3,
                            3,
                            _spe_sliding_gemm_dequant_impl_16x4c8s3_conv3x3_stride1)
DEFINE_IME1_DEQUANT_S1_SPEC(_spe_fp16_,
                            spe_kernel_block_m16n4k8,
                            3,
                            3,
                            _spe_sliding_gemm_dequant_impl_16x4c8s3_conv3x3_stride1)
DEFINE_IME1_DEQUANT_S1_SPEC(float,
                            spe_kernel_block_m16n8k8,
                            3,
                            3,
                            _spe_sliding_gemm_dequant_impl_16x8c8s3_conv3x3_stride1)
DEFINE_IME1_DEQUANT_S1_SPEC(_spe_fp16_,
                            spe_kernel_block_m16n8k8,
                            3,
                            3,
                            _spe_sliding_gemm_dequant_impl_16x8c8s3_conv3x3_stride1)

#undef DEFINE_IME1_DEQUANT_S1_SPEC

template <>
void spe_direct_conv2d_quantize_channel<int8_t,
                                        int8_t,
                                        _spe_fp16_,
                                        spe_kernel_block_m8n8k8,
                                        2,
                                        3,
                                        3,
                                        1,
                                        1,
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
    run_ime1_dequant_h2<_spe_fp16_>(feature, feature_offset, feature_stride, weight, weight_offset, weight_stride, out,
                                    out_offset, out_stride, b, h, m, n, k, m_start, n_start, epilogue);
}

}  // namespace mlir::speir::spekernel::ime1
