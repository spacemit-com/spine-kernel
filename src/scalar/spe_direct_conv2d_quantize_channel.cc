// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

#include <cstring>

namespace mlir::speir::spekernel::scalar {
SPE_DIRECT_V2_TEMPLATE
typename spe_direct_signature<A, B, C>::direct::type spe_direct_conv2d_quantize_v2(SPE_DIRECT_V2_ARGS) {
    if (b <= 0 || h <= 0 || m <= 0 || n <= 0) {
        return;
    }
    using feature_type   = typename A::raw_elem_t;
    using weight_type    = typename B::raw_elem_t;
    using out_type       = typename C::raw_elem_t;
    constexpr int64_t mb = A::logical_tile_r, nb = B::logical_tile_r, kb = A::logical_tile_c;
    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        epilogue_params->parameters.MMT4D.cols_sum ?
            reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                        nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0) :
            nullptr;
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
    auto *        lhs_ptr = reinterpret_cast<const int8_t *>(feature.data());
    auto *        rhs_ptr = reinterpret_cast<const int8_t *>(weight.data());
    auto *        out_ptr = reinterpret_cast<int8_t *>(out.data());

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
                     temp_col_sum = temp_col_sum ? temp_col_sum + epilogue_params->parameters.MMT4D.cols_sum_stride_0 :
                                                   nullptr,                                       //
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,  //
                     temp_bias = temp_bias ? temp_bias + epilogue_params->parameters.AddBias.bias_stride_0 : nullptr) {
                    valid_n = std::min(n - ni, nb);

                    // rhs contiguous [kc, kh, kw, nb, kb]
                    auto * rhs_data = reinterpret_cast<const weight_type *>(rhs_ptr_n);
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
                                            int32_t lhs_val = (reinterpret_cast<const feature_type *>(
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
                                auto col_sum_val = cols_sum ? temp_col_sum_data[ni_idx] : 0;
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
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi)) + ni;
                            for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                                auto scale_val   = temp_scale_data[ni_idx];
                                auto col_sum_val = cols_sum ? temp_col_sum_data[ni_idx] : 0;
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
                                reinterpret_cast<out_type *>(out_ptr_h + out_stride[2] * (mi_idx + mi)) + ni;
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

spe_direct_conv2d_function_def get_spe_direct_conv2d_quantize_function_v2(uint64_t                   march,
                                                                          std::type_index            operands,
                                                                          int                        slide_h,
                                                                          const std::array<int, 2> & kernel_shape,
                                                                          const std::array<int, 2> & strides,
                                                                          const std::array<int, 2> & dilations,
                                                                          size_t                     epilogue) {
    (void) march;
    static const detail::DirectEntry entries[] = {
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 5, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 7, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 11, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 3, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 3, 3, 2),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 5, 5, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 7, 7, 2),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n8k8, 2, 3, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n4k8, 1, 3, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n8k8, 1, 3, 3, 1),
        SPE_DIRECT_INT8(_spe_fp16_, spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1,
                        EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT),

        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 1, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 1, 5, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 1, 7, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 1, 11, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 3, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 3, 3, 2),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 5, 5, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n32k16, 1, 7, 7, 2),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n32k16, 2, 3, 3, 1),
    };
    return detail::select_direct(entries, operands, slide_h, kernel_shape, strides, dilations, epilogue);
}
}  // namespace mlir::speir::spekernel::scalar
