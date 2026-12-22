// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_layernorm.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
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

    CODE_CPU_LAYERNORM_SKIP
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

    CODE_CPU_LAYERNORM_SKIP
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

    CODE_CPU_LAYERNORM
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

    CODE_CPU_LAYERNORM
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

    CODE_CPU_LAYERNORM_SKIP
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

    CODE_CPU_LAYERNORM_SKIP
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

    CODE_CPU_LAYERNORM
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

    CODE_CPU_LAYERNORM
}

spe_layernorm_function_def get_spe_layernorm_function(const uint64_t         march,
                                                      const std::type_info & datatype,
                                                      const bool             simplified) {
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
    return nullptr;
}

spe_skip_layernorm_function_def get_spe_skip_layernorm_function(const uint64_t         march,
                                                                const std::type_info & datatype,
                                                                const bool             simplified) {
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
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
