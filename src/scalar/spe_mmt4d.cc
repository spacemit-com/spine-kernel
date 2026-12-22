// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type>
void spe_mmt4d(
    MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t nb = kernel_block::nb;
    constexpr int64_t mb = kernel_block::mb;
    constexpr int64_t kb = kernel_block::kb;

    // Compile-time epilogue flags
    constexpr bool has_add_bias = has_epilogue_flag<epilogue_type, spe_epilogue_type::ADD_BIAS>() ||
                                  has_epilogue_flag<epilogue_type, spe_epilogue_type::HP_ADD_BIAS>();
    constexpr bool has_minmax_clip = has_epilogue_flag<epilogue_type, spe_epilogue_type::MinMaxClip>();
    constexpr bool has_inplace_add = has_epilogue_flag<epilogue_type, spe_epilogue_type::InplaceADD>();
    constexpr bool has_mul_scalar  = has_epilogue_flag<epilogue_type, spe_epilogue_type::MulScalar>();
    constexpr bool has_leaky_relu  = has_epilogue_flag<epilogue_type, spe_epilogue_type::LeakyRelu>();
    constexpr bool has_prelu       = has_epilogue_flag<epilogue_type, spe_epilogue_type::PReLU>();

    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / nb;
    // bias maybe nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f       = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f       = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i       = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i       = static_cast<int32_t>(numeric_limits_max<out_type>());
    [[maybe_unused]] float   mul_scalar  = 1.0f;
    [[maybe_unused]] float   leaky_alpha = 0.0f;
    [[maybe_unused]] float   prelu_alpha = 0.0f;

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

        if constexpr (has_mul_scalar) {
            mul_scalar = epilogue_params->parameters.MulScalar.mul_scalar;
        }

        if constexpr (has_leaky_relu) {
            leaky_alpha = epilogue_params->parameters.LeakyRelu.alpha;
        }

        if constexpr (has_prelu) {
            prelu_alpha = epilogue_params->parameters.PReLU.alpha;
        }
    }

    const int64_t kc      = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    float    accumulator[mb * nb];
    out_type output_temp[mb * nb];
    int64_t  valid_m, valid_n;
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        valid_m       = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_bias = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += (epilogue_params ? epilogue_params->parameters.AddBias.bias_stride_0 : 0)) {
            valid_n = std::min(n - ni, nb);

            auto * temp_rhs_data = reinterpret_cast<rhs_type *>(temp_rhs);
            auto * temp_lhs_data = reinterpret_cast<lhs_type *>(lhs_ptr);
            memset(accumulator, 0, sizeof(float) * mb * nb);

            for (int64_t ki = 0; ki < kc; ki++, temp_rhs_data += (nb * kb), temp_lhs_data += (mb * kb)) {
                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                    for (int64_t ki_idx = 0; ki_idx < kb; ki_idx++) {
                        float lhs_val = temp_lhs_data[mi_idx * kb + ki_idx];
                        for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                            float rhs_val = temp_rhs_data[ni_idx * kb + ki_idx];
                            accumulator[mi_idx * nb + ni_idx] += lhs_val * rhs_val;
                        }
                    }
                }
            }

            auto * temp_bias_data = reinterpret_cast<EpilogueBiasType<epilogue_type> *>(temp_bias);

            for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                    float out_val = accumulator[mi_idx * nb + ni_idx];

                    if constexpr (has_add_bias) {
                        if (bias) {
                            out_val += static_cast<float>(temp_bias_data[ni_idx]);
                        }
                    }

                    if constexpr (has_inplace_add) {
                        auto * temp_out =
                            out_ptr + nc * nb * sizeof(out_type) + mi_idx * out_stride[1] + ni_idx * sizeof(out_type);
                        float inplace_add_out_value = static_cast<float>((reinterpret_cast<out_type *>(temp_out))[0]);
                        out_val += inplace_add_out_value;
                    }

                    if constexpr (has_prelu) {
                        out_val = out_val > 0.0f ? out_val : prelu_alpha * out_val;
                    }

                    if constexpr (has_leaky_relu) {
                        out_val = out_val > 0.0f ? out_val : leaky_alpha * out_val;
                    }

                    if constexpr (has_minmax_clip) {
                        out_val = std::max(out_val, min_f);
                        out_val = std::min(out_val, max_f);
                    }

                    if constexpr (has_mul_scalar) {
                        out_val *= mul_scalar;
                    }
                    output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val);
                }
            }

            if constexpr (blockwise_output) {
                auto * temp_out = out_ptr + out_stride[1] * nc;
                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++, temp_out += nb * sizeof(out_type)) {
                    auto * out_data = reinterpret_cast<out_type *>(temp_out);
                    for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                        out_data[ni_idx] = output_temp[mi_idx * nb + ni_idx];
                    }
                }
            } else {
                auto * temp_out = out_ptr + nc * nb * sizeof(out_type);
                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++, temp_out += out_stride[1]) {
                    auto * out_data = reinterpret_cast<out_type *>(temp_out);
                    for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                        out_data[ni_idx] = output_temp[mi_idx * nb + ni_idx];
                    }
                }
            }
        }
    }
}

spe_mmt4d_function_def get_spe_mmt4d_function(const uint64_t         march,
                                              const std::type_info & lhs_type,
                                              const std::type_info & rhs_type,
                                              const std::type_info & out_type,
                                              std::array<int, 3>     kernel_block,
                                              bool                   blockwise_output,
                                              size_t                 epilogue_type) {
    using mmt4d_dispatch_entry_t =
        std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, bool, size_t,
                   spe_mmt4d_function_def>;

    // clang-format off
    static const std::vector<mmt4d_dispatch_entry_t> func_table = {
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>,
        },
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP>,
        },
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP>,
        },
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_NONE,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_NONE>,
        },
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>,
        },
        mmt4d_dispatch_entry_t{
            typeid(float), typeid(float), typeid(float), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
            spe_mmt4d<float, float, float, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>,
        },
        mmt4d_dispatch_entry_t{
            typeid(float), typeid(float), typeid(float), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_ADD_BIAS,
            spe_mmt4d<float, float, float, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_ADD_BIAS>,
        },
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_ADD_BIAS,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_ADD_BIAS>,
        },
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD>,
        },
        mmt4d_dispatch_entry_t{
            typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
            EPILOGUE_TYPE_MULSCALAR,
            spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                      EPILOGUE_TYPE_MULSCALAR>,
        },
    };
    // clang-format on
    for (const auto & [lhs_type_def, rhs_type_def, out_type_def, kernel_block_def, blockwise_output_def,
                       epilogue_type_def, func_def] : func_table) {
        if (lhs_type_def == std::type_index(lhs_type) && rhs_type_def == std::type_index(rhs_type) &&
            out_type_def == std::type_index(out_type) && kernel_block_def[0] == kernel_block[0] &&
            kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
            blockwise_output_def == blockwise_output && epilogue_type_def == epilogue_type) {
            return func_def;
        }
    }

    return nullptr;
}
}  // namespace mlir::speir::spekernel::scalar
