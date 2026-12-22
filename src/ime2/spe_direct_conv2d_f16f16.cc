// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_f16f16_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_direct_conv2d<_spe_fp16_,
                       _spe_fp16_,
                       _spe_fp16_,
                       spe_kernel_block_m16n32k8,  //
                       1,
                       3,
                       3,
                       1,
                       1,
                       1,
                       1,
                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, feature, 4),      //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, weight, 4),       //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 3),          //
    int64_t b,
    int64_t h,                                              //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    const int64_t mr = 16, nr = 32, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + nci * bias_stride_0 :
                      nullptr;

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride  = feature_stride[2];
    int64_t a_row_stride   = feature_stride[1];
    int64_t a_batch_stride = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];

    int64_t c_channel_stride = out_stride[2];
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
                //loop cout
                for (size_t n_index = 0; n_index < n; n_index += nr) {
                    size_t n_remain = (n - n_index) > nr ? nr : (n - n_index);

                    const int8_t * w_ptr = weight_ptr + (n_index / nr) * w_tile_stride;

                    int8_t * c_ptr = out_ptr + batch_index * c_batch_stride + h_index * c_row_stride +
                                     m_index * c_channel_stride + n_index * 2;

                    auto * bias_ptr = bias ? bias + (n_index / nr) * bias_stride_0 : nullptr;

                    if (m_remain <= mr - 2) {
                        _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1_tail(m_remain, n_remain, kc, a_ptr, w_ptr,
                                                                            bias_ptr, c_ptr, a_row_stride,
                                                                            c_channel_stride, min_f, max_f);
                    } else {
                        _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1(m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr,
                                                                       c_ptr, a_row_stride, a_tile_stride,
                                                                       c_channel_stride, min_f, max_f);
                    }
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d<_spe_fp16_,
                       _spe_fp16_,
                       _spe_fp16_,
                       spe_kernel_block_m16n32k8,  //
                       1,
                       3,
                       3,
                       1,
                       1,
                       1,
                       1,
                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, feature, 4),         //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, weight, 4),          //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 3),             //
    int64_t b,
    int64_t h,                                                 //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    const int64_t mr = 16, nr = 32, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<_spe_fp16_> *>(epilogue);

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + nci * bias_stride_0 :
                      nullptr;

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride  = feature_stride[2];
    int64_t a_row_stride   = feature_stride[1];
    int64_t a_batch_stride = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];

    int64_t c_channel_stride = out_stride[2];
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
                //loop cout
                for (size_t n_index = 0; n_index < n; n_index += nr) {
                    size_t n_remain = (n - n_index) > nr ? nr : (n - n_index);

                    const int8_t * w_ptr = weight_ptr + (n_index / nr) * w_tile_stride;

                    int8_t * c_ptr = out_ptr + batch_index * c_batch_stride + h_index * c_row_stride +
                                     m_index * c_channel_stride + n_index * 2;

                    auto * bias_ptr = bias ? bias + (n_index / nr) * bias_stride_0 : nullptr;

                    if (m_remain <= mr - 2) {
                        _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1_tail_hpbias(m_remain, n_remain, kc, a_ptr, w_ptr,
                                                                                   bias_ptr, c_ptr, a_row_stride,
                                                                                   c_channel_stride, min_f, max_f);
                    } else {
                        _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1_hpbias(
                            m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, c_ptr, a_row_stride, a_tile_stride,
                            c_channel_stride, min_f, max_f);
                    }
                }
            }
        }
    }
}

template <>
void spe_direct_conv2d<_spe_fp16_,
                       _spe_fp16_,
                       _spe_fp16_,
                       spe_kernel_block_m16n32k8,  //
                       1,
                       3,
                       3,
                       2,
                       2,
                       1,
                       1,
                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, feature, 4),      //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, weight, 4),       //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 3),          //
    int64_t b,
    int64_t h,                                              //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    const int64_t mr = 16 / 2, nr = 32, kr = 8;

    const int64_t mc  = (m + mr - 1) / mr;
    const int64_t nc  = (n + nr - 1) / nr;
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + nci * bias_stride_0 :
                      nullptr;

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t a_tile_stride  = feature_stride[2];
    int64_t a_row_stride   = feature_stride[1];
    int64_t a_batch_stride = feature_stride[0];

    int64_t w_tile_stride = weight_stride[0];

    int64_t c_channel_stride = out_stride[2];
    int64_t c_row_stride     = out_stride[1];
    int64_t c_batch_stride   = out_stride[0];

    //loop batch
    for (size_t batch_index = 0; batch_index < b; ++batch_index) {
        //loop height
        for (size_t h_index = 0; h_index < h; ++h_index) {
            //loop width
            for (size_t m_index = 0; m_index < m; m_index += mr) {
                size_t m_remain = (m - m_index) > mr ? mr : (m - m_index);

                const int8_t * a_ptr = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
                //loop cout
                for (size_t n_index = 0; n_index < n; n_index += nr) {
                    size_t n_remain = (n - n_index) > nr ? nr : (n - n_index);

                    const int8_t * w_ptr = weight_ptr + (n_index / nr) * w_tile_stride;

                    int8_t * c_ptr = out_ptr + batch_index * c_batch_stride + h_index * c_row_stride +
                                     m_index * c_channel_stride + n_index * 2;

                    auto * bias_ptr = bias ? bias + (n_index / nr) * bias_stride_0 : nullptr;

                    _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s2d1(m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr,
                                                                   c_ptr, a_row_stride, a_tile_stride, c_channel_stride,
                                                                   min_f, max_f);
                }
            }
        }
    }
}

spe_direct_conv2d_function_def get_spe_direct_conv2d_function(const uint64_t         march,
                                                              const std::type_info & in_dtype,
                                                              const std::type_info & weight_dtype,
                                                              const std::type_info & out_dtype,
                                                              std::array<int, 3>     kernel_block,
                                                              int                    slide_h,
                                                              std::array<int, 2>     kernel_shape,
                                                              std::array<int, 2>     strides,
                                                              std::array<int, 2>     dilations,
                                                              size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<
            std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, int, std::array<int, 2>,
                       std::array<int, 2>, std::array<int, 2>, size_t, spe_direct_conv2d_function_def>>
            func_table = {
                {
                 { typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { spe_kernel_block_m16n32k8::mb, spe_kernel_block_m16n32k8::nb, spe_kernel_block_m16n32k8::kb },
                      1,
                      { 3, 3 },
                      { 1, 1 },
                      { 1, 1 },
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_direct_conv2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 1, 1, 1,
                                        1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 { typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { spe_kernel_block_m16n32k8::mb, spe_kernel_block_m16n32k8::nb, spe_kernel_block_m16n32k8::kb },
                      1,
                      { 3, 3 },
                      { 1, 1 },
                      { 1, 1 },
                      EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
                      spe_direct_conv2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 1, 1, 1,
                                        1, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP> },
                 { typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { spe_kernel_block_m16n32k8::mb, spe_kernel_block_m16n32k8::nb, spe_kernel_block_m16n32k8::kb },
                      1,
                      { 3, 3 },
                      { 2, 2 },
                      { 1, 1 },
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_direct_conv2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 2, 2, 1,
                                        1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 }
        };
        for (const auto & [in_dtype_def, weight_dtype_def, out_dtype_def, kernel_block_def, slide_h_def,
                           kernel_shape_def, strides_def, dilations_def, epilogue_type_def, func_def] : func_table) {
            if (in_dtype_def == std::type_index(in_dtype) && weight_dtype_def == std::type_index(weight_dtype) &&
                out_dtype_def == std::type_index(out_dtype) && kernel_block_def[0] == kernel_block[0] &&
                kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
                slide_h_def == slide_h && kernel_shape_def[0] == kernel_shape[0] &&
                kernel_shape_def[1] == kernel_shape[1] && strides_def[0] == strides[0] &&
                strides_def[1] == strides[1] && dilations_def[0] == dilations[0] && dilations_def[1] == dilations[1] &&
                epilogue_type_def == epilogue_type) {
                return func_def;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::ime2
