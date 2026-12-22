// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename feature_type,
          typename weight_type,
          typename out_type,
          typename kernel_block,
          size_t kernel_w,
          size_t epilogue_type>
void spe_direct_conv1d_quantize_channel(                  //
    MEMREF_ARGDEF_STRIDEN_CXX(feature_type, feature, 3),  //
    MEMREF_ARGDEF_STRIDEN_CXX(weight_type, weight, 2),    //
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),          //
    int64_t b,                                            //
    int64_t m,                                            //
    int64_t n,                                            //
    int64_t k,                                            //
    int64_t m_start,                                      //
    int64_t n_start,                                      // for epilogue
    void *  epilogue                                      //
) {
    constexpr int64_t mb   = kernel_block::mb;
    constexpr int64_t nb   = kernel_block::nb;
    constexpr int64_t kb   = kernel_block::kb;
    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    // bias maybe nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                      nullptr;
    auto * col_sum = epilogue_params->parameters.MMT4D.cols_sum ?
                         reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                                     nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0) :
                         nullptr;

    float min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    const int64_t kc      = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int32_t accumulator[mb * nb];
    int64_t valid_m, valid_n;

    for (int64_t bi = 0; bi < b; ++bi, out_ptr += out_stride[0], lhs_ptr += feature_stride[0]) {
        auto * lhs_ptr_w = lhs_ptr;
        for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1) {
            valid_m = std::min(m - mi, mb);

            auto * rhs_ptr_n = rhs_ptr;
            for (int64_t ni = 0, nc = 0; ni < n;
                 ni += nb, nc += 1,                                                           //
                 rhs_ptr_n += weight_stride[0]) {
                valid_n = std::min(n - ni, nb);

                // rhs contiguous [kc, kernel_w, nb, kb]
                auto * rhs_data = reinterpret_cast<weight_type *>(rhs_ptr_n);
                memset(accumulator, 0, sizeof(int32_t) * mb * nb);
                for (int64_t ki = 0; ki < kc; ki++) {
                    for (int64_t k_wi = 0; k_wi < (kernel_w); k_wi++, rhs_data += nb * kb) {
                        for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                            for (int64_t ki_idx = 0; ki_idx < kb; ki_idx++) {
                                int32_t rhs_val = rhs_data[ni_idx * kb + ki_idx];
                                // lhs contiguous [kc, mb, kb]
                                // slide w
                                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                                    auto *  lhs_ptr_w_kernel = lhs_ptr_w;
                                    int64_t lhs_m_index      = (mi_idx + mi) + k_wi;
                                    while (lhs_m_index >= mb) {
                                        lhs_m_index -= mb;
                                        lhs_ptr_w_kernel += feature_stride[1];  // to next mc
                                    }
                                    int32_t lhs_val = (reinterpret_cast<feature_type *>(
                                        lhs_ptr_w_kernel))[lhs_m_index * kb + ki_idx + ki * mb * kb];
                                    accumulator[mi_idx * nb + ni_idx] += lhs_val * rhs_val;
                                }
                            }
                        }
                    }
                }
                if constexpr (epilogue_type == ((0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |    //
                                                       (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |   //
                                                       (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip))  //
                ) {
                    auto * temp_scale = reinterpret_cast<int8_t *>(scale) +
                                        nc * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
                    auto * temp_bias = bias ? reinterpret_cast<int8_t *>(bias) +
                                                  nc * epilogue_params->parameters.AddBias.bias_stride_0 :
                                              nullptr;
                    auto * temp_col_sum = col_sum ? reinterpret_cast<int8_t *>(col_sum) +
                                                        nc * epilogue_params->parameters.MMT4D.cols_sum_stride_0 :
                                                    nullptr;
                    auto * temp_scale_data = reinterpret_cast<float *>(temp_scale);
                    auto * temp_bias_data  = reinterpret_cast<float *>(temp_bias);
                    auto * temp_col_sum_data = reinterpret_cast<int32_t *>(temp_col_sum);
                    for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                        auto * out_data =
                            reinterpret_cast<out_type *>(out_ptr + out_stride[1] * (mi_idx + mi)) + ni;
                        for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                            auto scale_val   = temp_scale_data[ni_idx];
                            auto col_sum_val = col_sum ? temp_col_sum_data[ni_idx] : 0;
                            auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;

                            auto out_val = static_cast<float>(accumulator[mi_idx * nb + ni_idx]);
                            out_val      = (out_val + col_sum_val) * scale_val + bias_val;
                            out_val      = std::max(out_val, min_f);
                            out_val      = std::min(out_val, max_f);
                            out_data[ni_idx] = static_cast<out_type>(out_val);
                        }
                    }
                } else {
                    throw std::invalid_argument("epilogue not implemented");
                }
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
    (void) march;
    static const std::vector<
        std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, size_t, size_t,
                   spe_direct_conv1d_quantize_channel_function_def>>
        func_table = {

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
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
