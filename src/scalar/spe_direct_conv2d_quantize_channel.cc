// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

#include <cstring>

namespace mlir::speir::spekernel::scalar {
template <typename feature_type,
          typename weight_type,
          typename out_type,
          typename kernel_block,
          size_t slide_h,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w,
          size_t epilogue_type>
void spe_direct_conv2d_quantize_channel(                  //
    MEMREF_ARGDEF_STRIDEN_CXX(feature_type, feature, 4),  //
    MEMREF_ARGDEF_STRIDEN_CXX(weight_type, weight, 4),    //
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 3),          //
    int64_t b,
    int64_t h,                                            //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb   = kernel_block::nb;
    constexpr int64_t mb   = kernel_block::mb;
    constexpr int64_t kb   = kernel_block::kb;
    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    // bias may be nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                      nullptr;

    int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    int32_t min_i = epilogue_params->parameters.MinMaxClip.min_value;
    int32_t max_i = epilogue_params->parameters.MinMaxClip.max_value;

    float         min_f   = epilogue_params->parameters.MinMaxClip.f_min_value;
    float         max_f   = epilogue_params->parameters.MinMaxClip.f_max_value;
    const int64_t kc      = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int32_t accumulator[mb * nb];
    int64_t valid_m, valid_n;

    for (int64_t bi = 0; bi < b; ++bi, out_ptr += out_stride[0], lhs_ptr += feature_stride[0]) {
        auto * out_ptr_h = out_ptr;
        auto * lhs_ptr_h = lhs_ptr;
        for (int64_t hi = 0; hi < h; ++hi, out_ptr_h += out_stride[1], lhs_ptr_h += feature_stride[1] * stride_h) {
            auto * lhs_ptr_w = lhs_ptr_h;
            for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1) {
                valid_m = std::min(m - mi, mb);

                auto *   rhs_ptr_n    = rhs_ptr;
                int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
                int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
                int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
                for (int64_t ni = 0, nc = 0; ni < n;
                     ni += nb, nc += 1,                                                           //
                     rhs_ptr_n += weight_stride[0],                                               //
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,         //
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,  //
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
                    valid_n = std::min(n - ni, nb);

                    // rhs contiguous [kc, kh, kw, nb, kb]
                    auto * rhs_data = reinterpret_cast<weight_type *>(rhs_ptr_n);
                    memset(accumulator, 0, sizeof(int32_t) * mb * nb);
                    for (int64_t ki = 0; ki < kc; ki++) {
                        // slide h
                        auto * lhs_ptr_h_kernel = lhs_ptr_w;

                        for (int64_t k_hi = 0; k_hi < (kernel_h); k_hi++, lhs_ptr_h_kernel += feature_stride[1]) {
                            for (int64_t k_wi = 0; k_wi < (kernel_w); k_wi++, rhs_data += nb * kb) {
                                for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                    for (int64_t ki_idx = 0; ki_idx < kb; ki_idx++) {
                                        int32_t rhs_val = rhs_data[ni_idx * kb + ki_idx];
                                        // lhs contiguous [kc, mb, kb]
                                        // slide w
                                        for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                                            auto *  lhs_ptr_w_kernel = lhs_ptr_h_kernel;
                                            int64_t lhs_m_index      = (mi_idx + mi) * stride_w + k_wi;
                                            while (lhs_m_index >= mb) {
                                                lhs_m_index -= mb;
                                                lhs_ptr_w_kernel += feature_stride[2];  // to next mc
                                            }
                                            int32_t lhs_val = (reinterpret_cast<feature_type *>(
                                                lhs_ptr_w_kernel))[lhs_m_index * kb + ki_idx + ki * mb * kb];
                                            accumulator[mi_idx * nb + ni_idx] += lhs_val * rhs_val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if constexpr (epilogue_type == ((0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |    //
                                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |   //
                                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip))  //
                    ) {
                        auto * temp_scale_data   = reinterpret_cast<float *>(temp_scale);
                        auto * temp_col_sum_data = reinterpret_cast<int32_t *>(temp_col_sum);
                        auto * temp_bias_data    = reinterpret_cast<float *>(temp_bias);
                        for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                            auto * out_data =
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi)) + ni;
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                auto scale_val   = temp_scale_data[ni_idx];
                                auto col_sum_val = temp_col_sum_data[ni_idx];
                                auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;

                                auto out_val     = (float) (accumulator[mi_idx * nb + ni_idx] + col_sum_val);
                                out_val          = out_val * scale_val + bias_val;
                                out_val          = std::max(out_val, min_f);
                                out_val          = std::min(out_val, max_f);
                                out_data[ni_idx] = static_cast<out_type>(out_val);
                            }
                        }
                    } else if constexpr (epilogue_type ==
                                         ((0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |    //
                                          (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |   //
                                          (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip))  //
                    ) {
                        auto * temp_scale_data   = reinterpret_cast<float *>(temp_scale);
                        auto * temp_col_sum_data = reinterpret_cast<int32_t *>(temp_col_sum);
                        auto * temp_bias_data    = reinterpret_cast<float *>(temp_bias);
                        for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                            auto * out_data =
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi) + ni);
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                auto scale_val   = temp_scale_data[ni_idx];
                                auto col_sum_val = temp_col_sum_data[ni_idx];
                                auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;

                                auto out_val     = (float) (accumulator[mi_idx * nb + ni_idx] + col_sum_val);
                                out_val          = std::nearbyintf(out_val * scale_val + bias_val);
                                auto out_val_i32 = static_cast<int32_t>(out_val) + zero_point;
                                out_val_i32      = std::max(out_val_i32, min_i);
                                out_val_i32      = std::min(out_val_i32, max_i);
                                out_data[ni_idx] = static_cast<out_type>(out_val_i32);
                            }
                        }
                    } else if constexpr (epilogue_type ==
                                         ((0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |   //
                                          (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS) |  //
                                          (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip))    //
                    ) {
                        auto * temp_scale_data = reinterpret_cast<_spe_fp16_ *>(temp_scale);
                        auto * temp_bias_data  = reinterpret_cast<_spe_fp16_ *>(temp_bias);
                        for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                            auto * out_data =
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi) + ni);
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                auto  scale_val = temp_scale_data[ni_idx];
                                auto  bias_val  = bias ? temp_bias_data[ni_idx] : (_spe_fp16_) 0;
                                float out_val   = (float) (accumulator[mi_idx * nb + ni_idx]);
                                out_val         = out_val * (float) scale_val;
#if defined(__riscv) && defined(__riscv_zfh)
                                _spe_fp16_ out_val_f16 = (_spe_fp16_) (out_val + (float) bias_val);
                                out_val_f16            = std::max(out_val_f16, (_spe_fp16_) min_i);
                                out_val_f16            = std::min(out_val_f16, (_spe_fp16_) max_i);
                                out_data[ni_idx]       = static_cast<out_type>(out_val_f16);
#else
                                out_val          = out_val + (float) bias_val;
                                out_val          = std::max(out_val, (float) min_i);
                                out_val          = std::min(out_val, (float) max_i);
                                out_data[ni_idx] = static_cast<out_type>(out_val);
#endif
                            }
                        }
                    } else {
                        throw std::invalid_argument("epilogue not implemented");
                    }
                }
            }
        }
    }
}

template <typename out_type, typename kernel_block, size_t epilogue_type>
void spe_direct_conv2d_quantize_channel_1xn_runtime(  //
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
    constexpr int64_t mb = kernel_block::mb;
    constexpr int64_t nb = kernel_block::nb;
    constexpr int64_t kb = kernel_block::kb;

    auto *        ep    = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int64_t nci   = n_start / nb;
    auto *        scale = reinterpret_cast<int8_t *>(ep->parameters.ReQuantAndDeQuant.scale) +
                   nci * ep->parameters.ReQuantAndDeQuant.scale_stride_0;
    auto * cols_sum = ep->parameters.MMT4D.cols_sum ? reinterpret_cast<int8_t *>(ep->parameters.MMT4D.cols_sum) +
                                                          nci * ep->parameters.MMT4D.cols_sum_stride_0 :
                                                      nullptr;
    auto * bias     = ep->parameters.AddBias.bias ? reinterpret_cast<int8_t *>(ep->parameters.AddBias.bias) +
                                                    nci * ep->parameters.AddBias.bias_stride_0 :
                                                    nullptr;

    const int32_t zero_point = ep->parameters.ReQuantAndDeQuant.zero_point;
    const int32_t min_i      = ep->parameters.MinMaxClip.min_value;
    const int32_t max_i      = ep->parameters.MinMaxClip.max_value;
    const float   min_f      = ep->parameters.MinMaxClip.f_min_value;
    const float   max_f      = ep->parameters.MinMaxClip.f_max_value;
    const int64_t kc         = (k + kb - 1) / kb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int32_t accumulator[mb * nb];

    for (int64_t bi = 0; bi < b; ++bi, out_ptr += out_stride[0], lhs_ptr += feature_stride[0]) {
        auto * out_ptr_h = out_ptr;
        auto * lhs_ptr_h = lhs_ptr;
        for (int64_t hi = 0; hi < h; ++hi, out_ptr_h += out_stride[1], lhs_ptr_h += feature_stride[1]) {
            for (int64_t mi = 0; mi < m; mi += mb) {
                const int64_t valid_m = std::min(m - mi, mb);

                auto * rhs_ptr_n    = rhs_ptr;
                auto * temp_col_sum = cols_sum;
                auto * temp_scale   = scale;
                auto * temp_bias    = bias;
                for (int64_t ni = 0; ni < n; ni += nb, rhs_ptr_n += weight_stride[0],
                             temp_scale += ep->parameters.ReQuantAndDeQuant.scale_stride_0) {
                    const int64_t valid_n  = std::min(n - ni, nb);
                    auto *        rhs_data = reinterpret_cast<int8_t *>(rhs_ptr_n);
                    std::memset(accumulator, 0, sizeof(accumulator));
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        for (int64_t k_wi = 0; k_wi < kernel_w; ++k_wi, rhs_data += nb * kb) {
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ++ni_idx) {
                                for (int64_t ki_idx = 0; ki_idx < kb; ++ki_idx) {
                                    const int32_t rhs_val = rhs_data[ni_idx * kb + ki_idx];
                                    for (int64_t mi_idx = 0; mi_idx < valid_m; ++mi_idx) {
                                        auto *  lhs_ptr_w_kernel = lhs_ptr_h;
                                        int64_t lhs_m_index      = (mi_idx + mi) + k_wi;
                                        while (lhs_m_index >= mb) {
                                            lhs_m_index -= mb;
                                            lhs_ptr_w_kernel += feature_stride[2];
                                        }
                                        const int32_t lhs_val =
                                            lhs_ptr_w_kernel[lhs_m_index * kb + ki_idx + ki * mb * kb];
                                        accumulator[mi_idx * nb + ni_idx] += lhs_val * rhs_val;
                                    }
                                }
                            }
                        }
                    }

                    const auto * temp_scale_data   = reinterpret_cast<const float *>(temp_scale);
                    const auto * temp_col_sum_data = reinterpret_cast<const int32_t *>(temp_col_sum);
                    const auto * temp_bias_data    = reinterpret_cast<const float *>(temp_bias);
                    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
                        for (int64_t mi_idx = 0; mi_idx < valid_m; ++mi_idx) {
                            auto * out_data =
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi)) + ni;
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ++ni_idx) {
                                const float   scale_val   = temp_scale_data[ni_idx];
                                const int32_t col_sum_val = cols_sum ? temp_col_sum_data[ni_idx] : 0;
                                const float   bias_val    = bias ? temp_bias_data[ni_idx] : 0.0f;
                                float         out_val =
                                    static_cast<float>(accumulator[mi_idx * nb + ni_idx] + col_sum_val) * scale_val +
                                    bias_val;
                                out_val          = std::max(out_val, min_f);
                                out_val          = std::min(out_val, max_f);
                                out_data[ni_idx] = static_cast<out_type>(out_val);
                            }
                        }
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
                        for (int64_t mi_idx = 0; mi_idx < valid_m; ++mi_idx) {
                            auto * out_data =
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi) + ni);
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ++ni_idx) {
                                const float   scale_val   = temp_scale_data[ni_idx];
                                const int32_t col_sum_val = cols_sum ? temp_col_sum_data[ni_idx] : 0;
                                const float   bias_val    = bias ? temp_bias_data[ni_idx] : 0.0f;
                                float         out_val =
                                    static_cast<float>(accumulator[mi_idx * nb + ni_idx] + col_sum_val) * scale_val +
                                    bias_val;
                                out_val             = std::nearbyintf(out_val);
                                int32_t out_val_i32 = static_cast<int32_t>(out_val) + zero_point;
                                out_val_i32         = std::max(out_val_i32, min_i);
                                out_val_i32         = std::min(out_val_i32, max_i);
                                out_data[ni_idx]    = static_cast<out_type>(out_val_i32);
                            }
                        }
                    }
                    if (temp_col_sum) {
                        temp_col_sum += ep->parameters.MMT4D.cols_sum_stride_0;
                    }
                    if (temp_bias) {
                        temp_bias += ep->parameters.AddBias.bias_stride_0;
                    }
                }
            }
        }
    }
}

spe_direct_conv2d_quantize_channel_function_def get_spe_direct_conv2d_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_dtype,
    const std::type_info & weight_dtype,
    const std::type_info & out_dtype,
    std::array<int, 3>     kernel_block,
    int                    slide_h,
    std::array<int, 2>     kernel_shape,
    std::array<int, 2>     strides,
    std::array<int, 2>     dilations,
    size_t                 epilogue_type) {
    (void) march;
    if (std::type_index(in_dtype) == std::type_index(typeid(int8_t)) &&
        std::type_index(weight_dtype) == std::type_index(typeid(int8_t)) &&
        kernel_block == std::array<int, 3>{ spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb,
                                            spe_kernel_block_m16n32k16::kb } &&
        slide_h == 1 && kernel_shape[0] == 1 && kernel_shape[1] >= 2 && strides == std::array<int, 2>{ 1, 1 } &&
        dilations == std::array<int, 2>{ 1, 1 }) {
        const int64_t kw = kernel_shape[1];
        if (std::type_index(out_dtype) == std::type_index(typeid(float)) &&
            epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
            return [kw](void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride,
                        void * weight, int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out,
                        int64_t out_offset, const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m,
                        int64_t n, int64_t k, int64_t m_start, int64_t n_start, void * epilogue) {
                spe_direct_conv2d_quantize_channel_1xn_runtime<float, spe_kernel_block_m16n32k16,
                                                               EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                    feature, feature_offset, feature_stride, weight, weight_offset, weight_stride, out, out_offset,
                    out_stride, b, h, m, n, k, m_start, n_start, epilogue, kw);
            };
        }
        if (std::type_index(out_dtype) == std::type_index(typeid(int8_t)) &&
            epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
            return [kw](void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride,
                        void * weight, int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out,
                        int64_t out_offset, const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m,
                        int64_t n, int64_t k, int64_t m_start, int64_t n_start, void * epilogue) {
                spe_direct_conv2d_quantize_channel_1xn_runtime<int8_t, spe_kernel_block_m16n32k16,
                                                               EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                    feature, feature_offset, feature_stride, weight, weight_offset, weight_stride, out, out_offset,
                    out_stride, b, h, m, n, k, m_start, n_start, epilogue, kw);
            };
        }
    }
    static const std::vector<
        std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, int, std::array<int, 2>,
                   std::array<int, 2>, std::array<int, 2>, size_t, spe_direct_conv2d_quantize_channel_function_def>>
        func_table = {
            {
             // ime1

                { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, 1, 1, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(float),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n16k8, 1, 1, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 5 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, 1, 1, 5, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(float),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 5 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n16k8, 1, 1, 5, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 7 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, 1, 1, 7, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(float),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 7 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n16k8, 1, 1, 7, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 11 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, 1, 1, 11, 1, 1,
                                                     1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(float),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 1, 11 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n16k8, 1, 1, 11, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n8k8::mb, spe_kernel_block_m8n8k8::nb, spe_kernel_block_m8n8k8::kb },
                  2,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n8k8, 2, 3, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(float),
                  { spe_kernel_block_m8n8k8::mb, spe_kernel_block_m8n8k8::nb, spe_kernel_block_m8n8k8::kb },
                  2,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n8k8, 2, 3, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m16n4k8::mb, spe_kernel_block_m16n4k8::nb, spe_kernel_block_m16n4k8::kb },
                  1,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n4k8, 1, 3, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             // TODO
                //  { typeid(int8_t), typeid(int8_t), typeid(float), {spe_kernel_block_m16n4k8::mb, spe_kernel_block_m16n4k8::nb, spe_kernel_block_m16n4k8::kb}, 1, {3, 3}, {1, 1}, {1, 1},
                //       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                //       spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m16n4k8, 1, 3, 3, 1, 1, 1, 1,
                //                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

                { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m16n8k8::mb, spe_kernel_block_m16n8k8::nb, spe_kernel_block_m16n8k8::kb },
                  1,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n8k8, 1, 3, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             // TODO
                //  { typeid(int8_t), typeid(int8_t), typeid(float), {spe_kernel_block_m16n8k8::mb, spe_kernel_block_m16n8k8::nb, spe_kernel_block_m16n8k8::kb}, 1, {3, 3}, {1, 1}, {1, 1},
                //       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                //       spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m16n8k8, 1, 3, 3, 1, 1, 1, 1,
                //                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

                { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 3, 3 },
                  { 2, 2 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, 1, 3, 3, 2, 2, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(float),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 3, 3 },
                  { 2, 2 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n16k8, 1, 3, 3, 2, 2, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(float),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1, 1,
                                                     1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(_spe_fp16_),
                  { spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb },
                  1,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m8n16k8, 1, 3, 3, 1,
                                                     1, 1, 1, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },
             // TODO
                //  { typeid(int8_t), typeid(int8_t), typeid(float), {spe_kernel_block_m8n16k8::mb, spe_kernel_block_m8n16k8::nb, spe_kernel_block_m8n16k8::kb}, 1, {3, 3}, {1, 1}, {1, 1},
                //       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
                //       spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1, 1, 1,
                //                         EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT> },

                // ime2
                { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
                  1,
                  { 5, 5 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 5, 5, 1, 1,
                                                     1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
                  1,
                  { 7, 7 },
                  { 2, 2 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 7, 7, 2, 2,
                                                     1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             // TODO
                //  { typeid(int8_t), typeid(int8_t), typeid(float), {spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb}, 1, {7, 7}, {2, 2},
                //       {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                //       spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m16n32k16, 1, 7, 7, 2, 2, 1, 1,
                //                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

                { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m8n32k16::mb, spe_kernel_block_m8n32k16::nb, spe_kernel_block_m8n32k16::kb },
                  2,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n32k16, 2, 3, 3, 1, 1,
                                                     1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             // TODO
                //  { typeid(int8_t), typeid(int8_t), typeid(float), {spe_kernel_block_m8n32k16::mb, spe_kernel_block_m8n32k16::nb, spe_kernel_block_m8n32k16::kb}, 2, {3, 3},
                // {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                //       spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n32k16, 2, 3, 3,
                // 1, 1, 1, 1,
                //                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

                { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
                  1,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 3, 3, 1, 1,
                                                     1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t),
                  typeid(int8_t),
                  typeid(int8_t),
                  { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
                  1,
                  { 3, 3 },
                  { 2, 2 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 3, 3, 2, 2,
                                                     1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

             }
    };
    for (const auto & [in_dtype_def, weight_dtype_def, out_dtype_def, kernel_block_def, slide_h_def, kernel_shape_def,
                       strides_def, dilations_def, epilogue_type_def, func_def] : func_table) {
        if (in_dtype_def == std::type_index(in_dtype) && weight_dtype_def == std::type_index(weight_dtype) &&
            out_dtype_def == std::type_index(out_dtype) && kernel_block_def[0] == kernel_block[0] &&
            kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
            slide_h_def == slide_h && kernel_shape_def[0] == kernel_shape[0] &&
            kernel_shape_def[1] == kernel_shape[1] && strides_def[0] == strides[0] && strides_def[1] == strides[1] &&
            dilations_def[0] == dilations[0] && dilations_def[1] == dilations[1] &&
            epilogue_type_def == epilogue_type) {
            return func_def;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
