// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv1d_quantize_channel_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_direct_conv1d_quantize_channel<int8_t,
                                        int8_t,
                                        float,
                                        spe_kernel_block_m16n32k16,
                                        11,
                                        (0x01 << spe_epilogue_type::DEQUANT) |    //
                                        (0x01 << spe_epilogue_type::ADD_BIAS) |   //
                                        (0x01 << spe_epilogue_type::MinMaxClip)   //
                                        >(                                      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 3),                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 2),                               //
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),                                   //
    int64_t b,                                                                  //
    int64_t m,                                                                  //
    int64_t n,                                                                  //
    int64_t k,                                                                  //
    int64_t m_start,                                                            //
    int64_t n_start,                                                            // for epilogue
    void *  epilogue                                                            //
) {
    const int64_t mb = 16, nb = 32, kb = 16;
    const int64_t mc  = (m + mb - 1) / mb;
    const int64_t nc  = (n + nb - 1) / nb;
    const int64_t kc  = (k + kb - 1) / kb;
    const size_t  nci = n_start / nb;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias);
    auto * scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                   nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;

    int64_t bias_stride_0 = bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    bias                  = bias ? bias + nci * bias_stride_0 : nullptr;

    auto * col_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum);
    int64_t col_sum_stride_0 = col_sum ? epilogue_params->parameters.MMT4D.cols_sum_stride_0 : 0;
    col_sum = col_sum ? col_sum + nci * col_sum_stride_0 : nullptr;

    float min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride   = feature_stride[1];
    int64_t a_batch_stride  = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];

    int64_t c_stride        = out_stride[1];
    int64_t c_batch_stride  = out_stride[0];

    // loop batch
    for (size_t batch_index = 0; batch_index < b; ++batch_index) {
        // loop m (spatial)
        for (size_t m_index = 0; m_index < m; m_index += mb) {
            size_t m_remain = (m - m_index) > mb ? mb : (m - m_index);

            auto * a_ptr = feature_ptr + batch_index * a_batch_stride + (m_index / mb) * a_tile_stride;

            // loop n (channel)
            for (size_t n_index = 0; n_index < n; n_index += nb) {
                size_t n_remain = (n - n_index) > nb ? nb : (n - n_index);

                auto * w_ptr = weight_ptr + (n_index / nb) * w_tile_stride;

                auto * c_ptr = out_ptr + batch_index * c_batch_stride + m_index * c_stride + n_index * sizeof(float);

                auto * bias_ptr = bias + (n_index / nb) * bias_stride_0;
                auto * scale_ptr = scale + (n_index / nb) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
                auto * col_sum_ptr = col_sum ? col_sum + (n_index / nb) * col_sum_stride_0 : nullptr;

                // inner kernel: m16n32k16, kw=11, stride=1
                spe_direct_conv1d_quantize_channel_m16n32k16_kw11_kernel(
                    a_ptr, w_ptr, c_ptr, m_remain, n_remain, kc, a_tile_stride, c_stride, scale_ptr, bias_ptr, col_sum_ptr,
                    min_f, max_f);

            }
        }
    }
}

template <>
void spe_direct_conv1d_quantize_channel<int8_t,
                                        int8_t,
                                        float,
                                        spe_kernel_block_m16n32k16,
                                        7,
                                        (0x01 << spe_epilogue_type::DEQUANT) |    //
                                        (0x01 << spe_epilogue_type::ADD_BIAS) |   //
                                        (0x01 << spe_epilogue_type::MinMaxClip)   //
                                        >(                                      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 3),                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 2),                               //
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),                                   //
    int64_t b,                                                                  //
    int64_t m,                                                                  //
    int64_t n,                                                                  //
    int64_t k,                                                                  //
    int64_t m_start,                                                            //
    int64_t n_start,                                                            // for epilogue
    void *  epilogue                                                            //
) {
    const int64_t mb = 16, nb = 32, kb = 16;
    const int64_t mc  = (m + mb - 1) / mb;
    const int64_t nc  = (n + nb - 1) / nb;
    const int64_t kc  = (k + kb - 1) / kb;
    const size_t  nci = n_start / nb;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias);
    auto * scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                   nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;

    int64_t bias_stride_0 = bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    bias                  = bias ? bias + nci * bias_stride_0 : nullptr;

    auto * col_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum);
    int64_t col_sum_stride_0 = col_sum ? epilogue_params->parameters.MMT4D.cols_sum_stride_0 : 0;
    col_sum = col_sum ? col_sum + nci * col_sum_stride_0 : nullptr;

    float min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride   = feature_stride[1];
    int64_t a_batch_stride  = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];

    int64_t c_stride        = out_stride[1];
    int64_t c_batch_stride  = out_stride[0];

    // loop batch
    for (size_t batch_index = 0; batch_index < b; ++batch_index) {
        // loop m (spatial)
        for (size_t m_index = 0; m_index < m; m_index += mb) {
            size_t m_remain = (m - m_index) > mb ? mb : (m - m_index);

            auto * a_ptr = feature_ptr + batch_index * a_batch_stride + (m_index / mb) * a_tile_stride;

            // loop n (channel)
            for (size_t n_index = 0; n_index < n; n_index += nb) {
                size_t n_remain = (n - n_index) > nb ? nb : (n - n_index);

                auto * w_ptr = weight_ptr + (n_index / nb) * w_tile_stride;

                auto * c_ptr = out_ptr + batch_index * c_batch_stride + m_index * c_stride + n_index * sizeof(float);

                auto * bias_ptr = bias + (n_index / nb) * bias_stride_0;
                auto * scale_ptr = scale + (n_index / nb) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
                auto * col_sum_ptr = col_sum ? col_sum + (n_index / nb) * col_sum_stride_0 : nullptr;

                // inner kernel: m16n32k16, kw=7, stride=1
                spe_direct_conv1d_quantize_channel_m16n32k16_kw7_kernel(
                    a_ptr, w_ptr, c_ptr, m_remain, n_remain, kc, a_tile_stride, c_stride, scale_ptr, bias_ptr, col_sum_ptr,
                    min_f, max_f);
            }
        }
    }
}

template <>
void spe_direct_conv1d_quantize_channel<int8_t,
                                        int8_t,
                                        float,
                                        spe_kernel_block_m16n32k16,
                                        3,
                                        (0x01 << spe_epilogue_type::DEQUANT) |    //
                                        (0x01 << spe_epilogue_type::ADD_BIAS) |   //
                                        (0x01 << spe_epilogue_type::MinMaxClip)   //
                                        >(                                      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 3),                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 2),                               //
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),                                   //
    int64_t b,                                                                  //
    int64_t m,                                                                  //
    int64_t n,                                                                  //
    int64_t k,                                                                  //
    int64_t m_start,                                                            //
    int64_t n_start,                                                            // for epilogue
    void *  epilogue                                                            //
) {
    const int64_t mb = 16, nb = 32, kb = 16;
    const int64_t mc  = (m + mb - 1) / mb;
    const int64_t nc  = (n + nb - 1) / nb;
    const int64_t kc  = (k + kb - 1) / kb;
    const size_t  nci = n_start / nb;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias);
    auto * scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                   nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;

    int64_t bias_stride_0 = bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    bias                  = bias ? bias + nci * bias_stride_0 : nullptr;

    auto * col_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum);
    int64_t col_sum_stride_0 = col_sum ? epilogue_params->parameters.MMT4D.cols_sum_stride_0 : 0;
    col_sum = col_sum ? col_sum + nci * col_sum_stride_0 : nullptr;

    float min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride   = feature_stride[1];
    int64_t a_batch_stride  = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];

    int64_t c_stride        = out_stride[1];
    int64_t c_batch_stride  = out_stride[0];

    // loop batch
    for (size_t batch_index = 0; batch_index < b; ++batch_index) {
        // loop m (spatial)
        for (size_t m_index = 0; m_index < m; m_index += mb) {
            size_t m_remain = (m - m_index) > mb ? mb : (m - m_index);

            auto * a_ptr = feature_ptr + batch_index * a_batch_stride + (m_index / mb) * a_tile_stride;

            // loop n (channel)
            for (size_t n_index = 0; n_index < n; n_index += nb) {
                size_t n_remain = (n - n_index) > nb ? nb : (n - n_index);

                auto * w_ptr = weight_ptr + (n_index / nb) * w_tile_stride;

                auto * c_ptr = out_ptr + batch_index * c_batch_stride + m_index * c_stride + n_index * sizeof(float);

                auto * bias_ptr = bias + (n_index / nb) * bias_stride_0;
                auto * scale_ptr = scale + (n_index / nb) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
                auto * col_sum_ptr = col_sum ? col_sum + (n_index / nb) * col_sum_stride_0 : nullptr;

                // inner kernel: m16n32k16, kw=3, stride=1
                spe_direct_conv1d_quantize_channel_m16n32k16_kw3_kernel(
                    a_ptr, w_ptr, c_ptr, m_remain, n_remain, kc, a_tile_stride, c_stride, scale_ptr, bias_ptr, col_sum_ptr,
                    min_f, max_f);
            }
        }
    }
}

spe_direct_conv1d_quantize_channel_function_def get_spe_direct_conv1d_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_dtype,
    const std::type_info & weight_dtype,
    const std::type_info & out_dtype,
    std::array<int, 3>     kernel_block,
    size_t                 kernel_w,
    size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<
            std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, size_t, size_t,
                       spe_direct_conv1d_quantize_channel_function_def>>
            func_table = {
                {
                 { typeid(int8_t),
                      typeid(int8_t),
                      typeid(float),
                      { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
                      11,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                      spe_direct_conv1d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m16n32k16, 11,
                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
                 { typeid(int8_t),
                      typeid(int8_t),
                      typeid(float),
                      { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
                      7,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                      spe_direct_conv1d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m16n32k16, 7,
                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
                 { typeid(int8_t),
                      typeid(int8_t),
                      typeid(float),
                      { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
                      3,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                      spe_direct_conv1d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m16n32k16, 3,
                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
                 }
        };
        for (const auto & [in_dtype_def, weight_dtype_def, out_dtype_def, kernel_block_def, kernel_w_def,
                           epilogue_type_def, func_def] : func_table) {
            if (in_dtype_def == std::type_index(in_dtype) && weight_dtype_def == std::type_index(weight_dtype) &&
                out_dtype_def == std::type_index(out_dtype) && kernel_block_def[0] == kernel_block[0] &&
                kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
                kernel_w_def == kernel_w && epilogue_type_def == epilogue_type) {
                return func_def;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
