// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_layernorm_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_skip_layernorm<float, true>(  //
    void *  in,
    int64_t in_offset,                 //
    void *  skip_in,
    int64_t skip_in_offset,            //
    void *  gamma,
    int64_t gamma_offset,              //
    void *  beta,
    int64_t beta_offset,               //
    void *  bias,
    int64_t bias_offset,               //
    void *  out,
    int64_t out_offset,                //
    void *  skip_out,
    int64_t skip_out_offset,           //
    int64_t size,                      //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type         = float;
    const bool simplified = true;
    auto *     p_input    = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *     p_skip     = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);

    auto *    p_output = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type * p_skip_input_bias_add_output_data =
        skip_out == nullptr ? p_output :
                              reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);
    auto * p_temp_output = p_skip_input_bias_add_output_data;
    auto * p_gamma_data  = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    auto * p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    auto * p_bias_data =
        bias == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(bias) + bias_offset);

    if (nullptr != mean_out) {
        *mean_out = 0;
    }

    _spe_skip_layernorm_f32_simplified(p_input, p_skip, p_bias_data, p_temp_output, p_gamma_data, p_output,
                                       p_skip_input_bias_add_output_data, inv_mean_square_out, size, epsilon);
}

template <>
void spe_skip_layernorm<float, false>(  //
    void *  in,
    int64_t in_offset,                  //
    void *  skip_in,
    int64_t skip_in_offset,             //
    void *  gamma,
    int64_t gamma_offset,               //
    void *  beta,
    int64_t beta_offset,                //
    void *  bias,
    int64_t bias_offset,                //
    void *  out,
    int64_t out_offset,                 //
    void *  skip_out,
    int64_t skip_out_offset,            //
    int64_t size,                       //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type         = float;
    const bool simplified = false;
    auto *     p_input    = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *     p_skip     = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);

    auto *    p_output = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type * p_skip_input_bias_add_output_data =
        skip_out == nullptr ? p_output :
                              reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);
    auto * p_temp_output = p_skip_input_bias_add_output_data;
    auto * p_gamma_data  = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    auto * p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    auto * p_bias_data =
        bias == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(bias) + bias_offset);

    SPE_ASSERT(size > 0);
    if (size > 1) {
        _spe_skip_layernorm_f32(p_input, p_skip, p_bias_data, p_temp_output, p_gamma_data, p_beta_data, p_output,
                                p_skip_input_bias_add_output_data, inv_mean_square_out, mean_out, size, epsilon);
    } else {
        mlir::speir::spekernel::scalar::spe_skip_layernorm<float, false>(
            in, in_offset, skip_in, skip_in_offset, gamma, gamma_offset, beta, beta_offset, bias, bias_offset, out,
            out_offset, skip_out, skip_out_offset, size, epsilon, mean_out, inv_mean_square_out);
    }
}

template <>
void spe_layernorm<float, true>(  //
    void *  in,
    int64_t in_offset,            //
    void *  gamma,
    int64_t gamma_offset,         //
    void *  beta,
    int64_t beta_offset,          //
    void *  out,
    int64_t out_offset,           //
    int64_t size,                 //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type                = float;
    const bool      simplified   = true;
    const in_type * p_input      = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    in_type *       p_output     = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type *       p_gamma_data = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    in_type *       p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);

    auto * temp_out = p_input;
    _spe_layernorm_f32_simplified(p_input, temp_out, p_gamma_data, p_output, mean_out, inv_mean_square_out, size,
                                  epsilon);
}

template <>
void spe_layernorm<float, false>(  //
    void *  in,
    int64_t in_offset,             //
    void *  gamma,
    int64_t gamma_offset,          //
    void *  beta,
    int64_t beta_offset,           //
    void *  out,
    int64_t out_offset,            //
    int64_t size,                  //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type                = float;
    const bool      simplified   = false;
    const in_type * p_input      = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    in_type *       p_output     = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type *       p_gamma_data = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    in_type *       p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);

    auto * temp_out = p_input;
    SPE_ASSERT(size > 0);
    if (size > 1) {
        _spe_layernorm_f32(p_input, temp_out, p_gamma_data, p_beta_data, p_output, mean_out, inv_mean_square_out, size,
                           epsilon);
    } else {
        mlir::speir::spekernel::scalar::spe_layernorm<float, false>(in, in_offset, gamma, gamma_offset, beta,
                                                                    beta_offset, out, out_offset, size, epsilon,
                                                                    mean_out, inv_mean_square_out);
    }
}

template <>
void spe_skip_layernorm<_spe_fp16_, true>(  //
    void *  in,
    int64_t in_offset,                      //
    void *  skip_in,
    int64_t skip_in_offset,                 //
    void *  gamma,
    int64_t gamma_offset,                   //
    void *  beta,
    int64_t beta_offset,                    //
    void *  bias,
    int64_t bias_offset,                    //
    void *  out,
    int64_t out_offset,                     //
    void *  skip_out,
    int64_t skip_out_offset,                //
    int64_t size,                           //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type         = _spe_fp16_;
    const bool simplified = true;

    auto * p_input = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * p_skip  = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);

    auto *    p_output = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type * p_skip_input_bias_add_output_data =
        skip_out == nullptr ? p_output :
                              reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);
    auto * p_temp_output = p_skip_input_bias_add_output_data;
    auto * p_gamma_data  = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    auto * p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    auto * p_bias_data =
        bias == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(bias) + bias_offset);

    if (nullptr != mean_out) {
        *mean_out = 0;
    }
    _spe_skip_layernorm_f16_simplified(p_input, p_skip, p_bias_data, p_temp_output, p_gamma_data, p_output,
                                       p_skip_input_bias_add_output_data, inv_mean_square_out, size, epsilon);
}

template <>
void spe_skip_layernorm<_spe_fp16_, false>(  //
    void *  in,
    int64_t in_offset,                       //
    void *  skip_in,
    int64_t skip_in_offset,                  //
    void *  gamma,
    int64_t gamma_offset,                    //
    void *  beta,
    int64_t beta_offset,                     //
    void *  bias,
    int64_t bias_offset,                     //
    void *  out,
    int64_t out_offset,                      //
    void *  skip_out,
    int64_t skip_out_offset,                 //
    int64_t size,                            //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type         = _spe_fp16_;
    const bool simplified = false;
    auto *     p_input    = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *     p_skip     = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);

    auto *    p_output = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type * p_skip_input_bias_add_output_data =
        skip_out == nullptr ? p_output :
                              reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);
    auto * p_temp_output = p_skip_input_bias_add_output_data;
    auto * p_gamma_data  = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    auto * p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    auto * p_bias_data =
        bias == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(bias) + bias_offset);

    if (size != 1) {
        _spe_skip_layernorm_f16(p_input, p_skip, p_bias_data, p_temp_output, p_gamma_data, p_beta_data, p_output,
                                p_skip_input_bias_add_output_data, inv_mean_square_out, mean_out, size, epsilon);
    } else {
        // when size==1
        float sum    = 0.0;
        float sum_sq = 0.0;
        for (int64_t ii = 0; ii < size; ii += 1) {
            float src_data  = static_cast<float>(p_input[ii]);
            float skip_data = static_cast<float>(p_skip[ii]);
            src_data        = src_data + skip_data;
            if (nullptr != p_bias_data) {
                float bias_data_v = static_cast<float>(p_bias_data[ii]);
                src_data          = src_data + bias_data_v;
            }
            if constexpr (!simplified) {
                sum = sum + src_data;
            }
            sum_sq                                = sum_sq + src_data * src_data;
            p_skip_input_bias_add_output_data[ii] = static_cast<in_type>(src_data);
        }
        float zero_v = 0.0;
        float mean   = 0.f;
        if constexpr (!simplified) {
            mean = sum / size;
        }
        if (nullptr != mean_out) {
            *mean_out = mean;
        }
        float inv_mean_square = sum_sq / size;
        if constexpr (simplified) {
            inv_mean_square = sqrt(inv_mean_square + epsilon);
        } else {
            inv_mean_square = sqrt(inv_mean_square - mean * mean + epsilon);
        }
        inv_mean_square = 1.0f / inv_mean_square;
        if (nullptr != inv_mean_square_out) {
            *inv_mean_square_out = inv_mean_square;
        }
        for (int64_t ii = 0; ii < size; ii += 1) {
            if constexpr (simplified) {
                p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii])) * inv_mean_square *
                                                    static_cast<float>(p_gamma_data[ii]));
            } else if (nullptr == p_beta_data) {
                p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii]) - mean) * inv_mean_square *
                                                    static_cast<float>(p_gamma_data[ii]));
            } else {
                p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii]) - mean) * inv_mean_square *
                                                        static_cast<float>(p_gamma_data[ii]) +
                                                    static_cast<float>(p_beta_data[ii]));
            }
        }
    }
}

template <>
void spe_layernorm<_spe_fp16_, false>(  //
    void *  in,
    int64_t in_offset,                  //
    void *  gamma,
    int64_t gamma_offset,               //
    void *  beta,
    int64_t beta_offset,                //
    void *  out,
    int64_t out_offset,                 //
    int64_t size,                       //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type                = _spe_fp16_;
    const bool      simplified   = false;
    const in_type * p_input      = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    in_type *       p_output     = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type *       p_gamma_data = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    in_type *       p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);

    auto * temp_out = p_input;
    _spe_layernorm_f16(p_input, temp_out, p_gamma_data, p_beta_data, p_output, mean_out, inv_mean_square_out, size,
                       epsilon);
}

template <>
void spe_layernorm<_spe_fp16_, true>(  //
    void *  in,
    int64_t in_offset,                 //
    void *  gamma,
    int64_t gamma_offset,              //
    void *  beta,
    int64_t beta_offset,               //
    void *  out,
    int64_t out_offset,                //
    int64_t size,                      //
    float   epsilon,
    float * mean_out,
    float * inv_mean_square_out) {
    using in_type                = _spe_fp16_;
    const bool      simplified   = true;
    const in_type * p_input      = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    in_type *       p_output     = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    in_type *       p_gamma_data = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    in_type *       p_beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);

    auto * temp_out = p_input;
    _spe_layernorm_f16_simplified(p_input, temp_out, p_gamma_data, p_output, mean_out, inv_mean_square_out, size,
                                  epsilon);
}

spe_layernorm_function_def get_spe_layernorm_function(const uint64_t         march,
                                                      const std::type_info & datatype,
                                                      const bool             simplified) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, bool, spe_layernorm_function_def>> func_table = {
            {
             { typeid(float), true, spe_layernorm<float, true> },
             { typeid(float), false, spe_layernorm<float, false> },
             { typeid(_spe_fp16_), true, spe_layernorm<_spe_fp16_, true> },
             { typeid(_spe_fp16_), false, spe_layernorm<_spe_fp16_, false> },
             }
        };

        for (const auto & [data_type_def, simplified_def, func] : func_table) {
            if (std::type_index(datatype) == data_type_def && simplified == simplified_def) {
                return func;
            }
        }
    }
    return nullptr;
}

spe_skip_layernorm_function_def get_spe_skip_layernorm_function(const uint64_t         march,
                                                                const std::type_info & datatype,
                                                                const bool             simplified) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, bool, spe_skip_layernorm_function_def>> func_table = {
            {
             { typeid(float), true, spe_skip_layernorm<float, true> },
             { typeid(float), false, spe_skip_layernorm<float, false> },
             { typeid(_spe_fp16_), true, spe_skip_layernorm<_spe_fp16_, true> },
             { typeid(_spe_fp16_), false, spe_skip_layernorm<_spe_fp16_, false> },
             }
        };

        for (const auto & [data_type_def, simplified_def, func] : func_table) {
            if (std::type_index(datatype) == data_type_def && simplified == simplified_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
