// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_layernorm_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
// clang-format off
void spe_layernorm_nc<float, true>(void * in, int64_t in_offset,
                                   void * gamma, int64_t gamma_offset,
                                   void * beta, int64_t beta_offset,
                                   void * out, int64_t out_offset,
                                   int64_t n, int64_t c,
                                   float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_UNUSED_PARAMETER(beta);
    SPE_UNUSED_PARAMETER(beta_offset);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    const auto * input_ptr  = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * gamma_ptr  = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    auto *       output_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_layernorm_nc_f32_simplified(input_ptr, gamma_ptr, output_ptr, mean_out, inv_mean_square_out, n, c, epsilon);
}

template <>
// clang-format off
void spe_layernorm_nc<float, false>(void * in, int64_t in_offset,
                                    void * gamma, int64_t gamma_offset,
                                    void * beta, int64_t beta_offset,
                                    void * out, int64_t out_offset,
                                    int64_t n, int64_t c,
                                    float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    if (c == 1) {
        mlir::speir::spekernel::scalar::spe_layernorm_nc<float, false>(in, in_offset, gamma, gamma_offset, beta,
                                                                       beta_offset, out, out_offset, n, c, epsilon,
                                                                       mean_out, inv_mean_square_out);
        return;
    }

    const auto * input_ptr = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * gamma_ptr = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * beta_ptr =
        beta == nullptr ? nullptr : reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    auto * output_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_layernorm_nc_f32(input_ptr, gamma_ptr, beta_ptr, output_ptr, mean_out, inv_mean_square_out, n, c, epsilon);
}

template <>
// clang-format off
void spe_layernorm_nc<_spe_fp16_, true>(void * in, int64_t in_offset,
                                        void * gamma, int64_t gamma_offset,
                                        void * beta, int64_t beta_offset,
                                        void * out, int64_t out_offset,
                                        int64_t n, int64_t c,
                                        float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_UNUSED_PARAMETER(beta);
    SPE_UNUSED_PARAMETER(beta_offset);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    const auto * input_ptr  = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * gamma_ptr  = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    auto *       output_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_layernorm_nc_f16_simplified(input_ptr, gamma_ptr, output_ptr, mean_out, inv_mean_square_out, n, c, epsilon);
}

template <>
// clang-format off
void spe_layernorm_nc<_spe_fp16_, false>(void * in, int64_t in_offset,
                                         void * gamma, int64_t gamma_offset,
                                         void * beta, int64_t beta_offset,
                                         void * out, int64_t out_offset,
                                         int64_t n, int64_t c,
                                         float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    if (c == 1) {
        mlir::speir::spekernel::scalar::spe_layernorm_nc<_spe_fp16_, false>(in, in_offset, gamma, gamma_offset, beta,
                                                                            beta_offset, out, out_offset, n, c, epsilon,
                                                                            mean_out, inv_mean_square_out);
        return;
    }

    const auto * input_ptr  = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * gamma_ptr  = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * beta_ptr   = beta == nullptr ?
                                  nullptr :
                                  reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    auto *       output_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_layernorm_nc_f16(input_ptr, gamma_ptr, beta_ptr, output_ptr, mean_out, inv_mean_square_out, n, c, epsilon);
}

template <>
// clang-format off
void spe_skip_layernorm_nc<float, true>(void * in, int64_t in_offset,
                                        void * skip_in, int64_t skip_in_offset,
                                        void * gamma, int64_t gamma_offset,
                                        void * beta, int64_t beta_offset,
                                        void * bias, int64_t bias_offset,
                                        void * out, int64_t out_offset,
                                        void * skip_out, int64_t skip_out_offset,
                                        int64_t n, int64_t c,
                                        float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_UNUSED_PARAMETER(beta);
    SPE_UNUSED_PARAMETER(beta_offset);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    const auto * input_ptr      = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * skip_input_ptr = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);
    const auto * gamma_ptr      = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * bias_ptr =
        bias == nullptr ? nullptr : reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(bias) + bias_offset);
    auto * output_ptr      = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);
    auto * skip_output_ptr = skip_out == nullptr ?
                                 nullptr :
                                 reinterpret_cast<float *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);

    _spe_skip_layernorm_nc_f32_simplified(input_ptr, skip_input_ptr, gamma_ptr, bias_ptr, output_ptr, skip_output_ptr,
                                          mean_out, inv_mean_square_out, n, c, epsilon);
}

template <>
// clang-format off
void spe_skip_layernorm_nc<float, false>(void * in, int64_t in_offset,
                                         void * skip_in, int64_t skip_in_offset,
                                         void * gamma, int64_t gamma_offset,
                                         void * beta, int64_t beta_offset,
                                         void * bias, int64_t bias_offset,
                                         void * out, int64_t out_offset,
                                         void * skip_out, int64_t skip_out_offset,
                                         int64_t n, int64_t c,
                                         float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    if (c == 1) {
        mlir::speir::spekernel::scalar::spe_skip_layernorm_nc<float, false>(
            in, in_offset, skip_in, skip_in_offset, gamma, gamma_offset, beta, beta_offset, bias, bias_offset, out,
            out_offset, skip_out, skip_out_offset, n, c, epsilon, mean_out, inv_mean_square_out);
        return;
    }

    const auto * input_ptr      = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * skip_input_ptr = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);
    const auto * gamma_ptr      = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * beta_ptr =
        beta == nullptr ? nullptr : reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    const auto * bias_ptr =
        bias == nullptr ? nullptr : reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(bias) + bias_offset);
    auto * output_ptr      = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);
    auto * skip_output_ptr = skip_out == nullptr ?
                                 nullptr :
                                 reinterpret_cast<float *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);

    _spe_skip_layernorm_nc_f32(input_ptr, skip_input_ptr, gamma_ptr, beta_ptr, bias_ptr, output_ptr, skip_output_ptr,
                               mean_out, inv_mean_square_out, n, c, epsilon);
}

template <>
// clang-format off
void spe_skip_layernorm_nc<_spe_fp16_, true>(void * in, int64_t in_offset,
                                             void * skip_in, int64_t skip_in_offset,
                                             void * gamma, int64_t gamma_offset,
                                             void * beta, int64_t beta_offset,
                                             void * bias, int64_t bias_offset,
                                             void * out, int64_t out_offset,
                                             void * skip_out, int64_t skip_out_offset,
                                             int64_t n, int64_t c,
                                             float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_UNUSED_PARAMETER(beta);
    SPE_UNUSED_PARAMETER(beta_offset);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    const auto * input_ptr = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * skip_input_ptr =
        reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);
    const auto * gamma_ptr  = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * bias_ptr   = bias == nullptr ?
                                  nullptr :
                                  reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(bias) + bias_offset);
    auto *       output_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    auto *       skip_output_ptr = skip_out == nullptr ?
                                       nullptr :
                                       reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);

    _spe_skip_layernorm_nc_f16_simplified(input_ptr, skip_input_ptr, gamma_ptr, bias_ptr, output_ptr, skip_output_ptr,
                                          mean_out, inv_mean_square_out, n, c, epsilon);
}

template <>
// clang-format off
void spe_skip_layernorm_nc<_spe_fp16_, false>(void * in, int64_t in_offset,
                                              void * skip_in, int64_t skip_in_offset,
                                              void * gamma, int64_t gamma_offset,
                                              void * beta, int64_t beta_offset,
                                              void * bias, int64_t bias_offset,
                                              void * out, int64_t out_offset,
                                              void * skip_out, int64_t skip_out_offset,
                                              int64_t n, int64_t c,
                                              float epsilon, float * mean_out, float * inv_mean_square_out) {
    // clang-format on
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    if (c == 1) {
        mlir::speir::spekernel::scalar::spe_skip_layernorm_nc<_spe_fp16_, false>(
            in, in_offset, skip_in, skip_in_offset, gamma, gamma_offset, beta, beta_offset, bias, bias_offset, out,
            out_offset, skip_out, skip_out_offset, n, c, epsilon, mean_out, inv_mean_square_out);
        return;
    }

    const auto * input_ptr = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * skip_input_ptr =
        reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);
    const auto * gamma_ptr  = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * beta_ptr   = beta == nullptr ?
                                  nullptr :
                                  reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    const auto * bias_ptr   = bias == nullptr ?
                                  nullptr :
                                  reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(bias) + bias_offset);
    auto *       output_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    auto *       skip_output_ptr = skip_out == nullptr ?
                                       nullptr :
                                       reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);

    _spe_skip_layernorm_nc_f16(input_ptr, skip_input_ptr, gamma_ptr, beta_ptr, bias_ptr, output_ptr, skip_output_ptr,
                               mean_out, inv_mean_square_out, n, c, epsilon);
}

spe_layernorm_nc_function_def get_spe_layernorm_nc_function(const uint64_t         march,
                                                            const std::type_info & datatype,
                                                            const bool             simplified) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }

    struct layernorm_dispatch_entry_t {
        std::type_index               data_type;
        bool                          simplified;
        spe_layernorm_nc_function_def func;
    };

    static const std::vector<layernorm_dispatch_entry_t> func_table = {
        { typeid(float),      true,  spe_layernorm_nc<float, true>       },
        { typeid(float),      false, spe_layernorm_nc<float, false>      },
        { typeid(_spe_fp16_), true,  spe_layernorm_nc<_spe_fp16_, true>  },
        { typeid(_spe_fp16_), false, spe_layernorm_nc<_spe_fp16_, false> },
    };

    for (const auto & entry : func_table) {
        if (std::type_index(datatype) == entry.data_type && simplified == entry.simplified) {
            return entry.func;
        }
    }
    return nullptr;
}

spe_skip_layernorm_nc_function_def get_spe_skip_layernorm_nc_function(const uint64_t         march,
                                                                      const std::type_info & datatype,
                                                                      const bool             simplified) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }

    struct skip_layernorm_dispatch_entry_t {
        std::type_index                    data_type;
        bool                               simplified;
        spe_skip_layernorm_nc_function_def func;
    };

    static const std::vector<skip_layernorm_dispatch_entry_t> func_table = {
        { typeid(float),      true,  spe_skip_layernorm_nc<float, true>       },
        { typeid(float),      false, spe_skip_layernorm_nc<float, false>      },
        { typeid(_spe_fp16_), true,  spe_skip_layernorm_nc<_spe_fp16_, true>  },
        { typeid(_spe_fp16_), false, spe_skip_layernorm_nc<_spe_fp16_, false> },
    };

    for (const auto & entry : func_table) {
        if (std::type_index(datatype) == entry.data_type && simplified == entry.simplified) {
            return entry.func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
