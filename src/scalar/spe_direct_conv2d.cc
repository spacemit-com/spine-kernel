// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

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
void spe_direct_conv2d(                                   //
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
    constexpr int64_t nb = kernel_block::nb;
    constexpr int64_t mb = kernel_block::mb;
    constexpr int64_t kb = kernel_block::kb;

    auto *  epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci             = n_start / nb;

    // bias may be nullptr
    auto *  bias          = epilogue_params->parameters.AddBias.bias ?
                                reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                nullptr;
    int64_t bias_stride_0 = bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    [[maybe_unused]] float min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] float max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    const int64_t kc      = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    float   accumulator[mb * nb];
    int64_t valid_m, valid_n;

    for (int64_t bi = 0; bi < b; ++bi, out_ptr += out_stride[0], lhs_ptr += feature_stride[0]) {
        auto * out_ptr_h = out_ptr;
        auto * lhs_ptr_h = lhs_ptr;
        for (int64_t hi = 0; hi < h; ++hi, out_ptr_h += out_stride[1], lhs_ptr_h += feature_stride[1] * stride_h) {
            auto * lhs_ptr_w = lhs_ptr_h;
            for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1) {
                valid_m            = std::min(m - mi, mb);
                auto *   rhs_ptr_n = rhs_ptr;
                int8_t * temp_bias = reinterpret_cast<int8_t *>(bias);
                for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1,              //
                                                     rhs_ptr_n += weight_stride[0],  //
                                                     temp_bias += bias_stride_0) {
                    valid_n         = std::min(n - ni, nb);
                    // rhs contiguous [kc, kh, kw, nb, kb]
                    auto * rhs_data = reinterpret_cast<weight_type *>(rhs_ptr_n);
                    memset(accumulator, 0, sizeof(float) * mb * nb);

                    for (int64_t ki = 0; ki < kc; ki++) {
                        // slide h
                        auto * lhs_ptr_h_kernel = lhs_ptr_w;
                        for (int64_t k_hi = 0; k_hi < (kernel_h); k_hi++, lhs_ptr_h_kernel += feature_stride[1]) {
                            for (int64_t k_wi = 0; k_wi < (kernel_w); k_wi++, rhs_data += nb * kb) {
                                for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                    for (int64_t ki_idx = 0; ki_idx < kb; ki_idx++) {
                                        auto rhs_val = static_cast<float>(rhs_data[ni_idx * kb + ki_idx]);
                                        // lhs contiguous [kc, mb, kb]
                                        // slide w
                                        for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                                            auto *  lhs_ptr_w_kernel = lhs_ptr_h_kernel;
                                            int64_t lhs_m_index      = (mi_idx + mi) * stride_w + k_wi;
                                            while (lhs_m_index >= mb) {
                                                lhs_m_index -= mb;
                                                lhs_ptr_w_kernel += feature_stride[2];  // to next mc
                                            }
                                            auto lhs_val = static_cast<float>((reinterpret_cast<feature_type *>(
                                                lhs_ptr_w_kernel))[lhs_m_index * kb + ki_idx + ki * mb * kb]);
                                            accumulator[mi_idx * nb + ni_idx] += lhs_val * rhs_val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
                        auto * temp_bias_data = reinterpret_cast<float *>(temp_bias);
                        for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                            auto * out_data =
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi)) + ni;
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                float bias_val   = bias ? temp_bias_data[ni_idx] : 0;
                                float out_val    = accumulator[mi_idx * nb + ni_idx] + bias_val;
                                auto  out_val_   = static_cast<out_type>(out_val);
                                out_val_         = std::max(out_val_, static_cast<out_type>(min_f));
                                out_val_         = std::min(out_val_, static_cast<out_type>(max_f));
                                out_data[ni_idx] = out_val_;
                            }
                        }
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP) {
                        auto * temp_bias_data = reinterpret_cast<_spe_fp16_ *>(temp_bias);
                        for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                            auto * out_data =
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi)) + ni;
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                _spe_fp16_ bias_val = bias ? temp_bias_data[ni_idx] : _spe_fp16_(0);
                                float      out_val  = accumulator[mi_idx * nb + ni_idx];
                                auto       out_val_ = static_cast<out_type>(out_val) + bias_val;
                                out_val_            = std::max(out_val_, static_cast<out_type>(min_f));
                                out_val_            = std::min(out_val_, static_cast<out_type>(max_f));
                                out_data[ni_idx]    = out_val_;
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
                  spe_direct_conv2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 1, 1, 1, 1,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
             { typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  { spe_kernel_block_m16n32k8::mb, spe_kernel_block_m16n32k8::nb, spe_kernel_block_m16n32k8::kb },
                  1,
                  { 3, 3 },
                  { 1, 1 },
                  { 1, 1 },
                  EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
                  spe_direct_conv2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 1, 1, 1, 1,
                                    EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP> },

             { typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  { spe_kernel_block_m16n32k8::mb, spe_kernel_block_m16n32k8::nb, spe_kernel_block_m16n32k8::kb },
                  1,
                  { 3, 3 },
                  { 2, 2 },
                  { 1, 1 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_direct_conv2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 2, 2, 1, 1,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
             }
    };
    for (const auto & [in_dtype_def, weight_dtype_def, out_dtype_def, kernel_block_def, slide_h_def, kernel_shape_def,
                       strides_def, dilations_def, epilogue_type_def, func_def] : func_table) {
        if (in_dtype_def == std::type_index(in_dtype_def) && weight_dtype_def == std::type_index(weight_dtype) &&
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
