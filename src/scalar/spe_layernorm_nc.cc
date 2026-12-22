// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

// Scalar NC layernorm treats input as N rows, each row has C channels. Gamma,
// beta, and skip bias are per-channel parameters shared by all N rows.
// SkipLayerNorm first materializes in + skip + optional bias into skip_out (or
// out when skip_out is null), then applies LayerNorm/RMSNorm to that row.

namespace {
template <typename in_type, bool simplified>
void layernorm_nc_impl(const in_type * input_ptr,
                       const in_type * gamma_ptr,
                       const in_type * beta_ptr,
                       in_type *       output_ptr,
                       int64_t         c,
                       float           epsilon,
                       float *         mean_out,
                       float *         inv_norm_out) {
    float sum        = 0.0f;
    float square_sum = 0.0f;

    for (int64_t ci = 0; ci < c; ++ci) {
        const float input_value = static_cast<float>(input_ptr[ci]);

        output_ptr[ci] = input_ptr[ci];
        sum += input_value;
        square_sum += input_value * input_value;
    }

    const float mean        = sum / c;
    const float square_mean = square_sum / c;

    float inv_norm = 0.0f;
    if constexpr (simplified) {
        // simplified=true is RMSNorm: normalize by root mean square without mean subtraction.
        inv_norm = 1.0f / static_cast<float>(std::sqrt(square_mean + epsilon));
    } else {
        const float variance = square_mean - mean * mean;
        inv_norm             = 1.0f / static_cast<float>(std::sqrt(variance + epsilon));
    }

    for (int64_t ci = 0; ci < c; ++ci) {
        const float input_value = static_cast<float>(output_ptr[ci]);
        const float gamma_value = static_cast<float>(gamma_ptr[ci]);

        if constexpr (simplified) {
            output_ptr[ci] = static_cast<in_type>(input_value * inv_norm * gamma_value);
        } else if (beta_ptr == nullptr) {
            output_ptr[ci] = static_cast<in_type>((input_value - mean) * inv_norm * gamma_value);
        } else {
            const float beta_value = static_cast<float>(beta_ptr[ci]);
            output_ptr[ci]         = static_cast<in_type>((input_value - mean) * inv_norm * gamma_value + beta_value);
        }
    }

    if (mean_out != nullptr) {
        *mean_out = mean;
    }
    if (inv_norm_out != nullptr) {
        *inv_norm_out = inv_norm;
    }
}

template <typename in_type, bool simplified>
void skip_layernorm_nc_impl(const in_type * input_ptr,
                            const in_type * skip_ptr,
                            const in_type * gamma_ptr,
                            const in_type * beta_ptr,
                            const in_type * bias_ptr,
                            in_type *       output_ptr,
                            in_type *       temp_ptr,
                            int64_t         c,
                            float           epsilon,
                            float *         mean_out,
                            float *         inv_norm_out) {
    float sum        = 0.0f;
    float square_sum = 0.0f;

    for (int64_t ci = 0; ci < c; ++ci) {
        float input_value = static_cast<float>(input_ptr[ci]) + static_cast<float>(skip_ptr[ci]);
        if (bias_ptr != nullptr) {
            input_value += static_cast<float>(bias_ptr[ci]);
        }

        if constexpr (!simplified) {
            sum += input_value;
        }
        square_sum += input_value * input_value;
        temp_ptr[ci] = static_cast<in_type>(input_value);
    }

    // simplified=true is RMSNorm: the residual-add result is normalized by RMS only.
    float mean = 0.0f;
    if constexpr (!simplified) {
        mean = sum / c;
    }

    const float square_mean = square_sum / c;
    float       inv_norm    = 0.0f;
    if constexpr (simplified) {
        inv_norm = 1.0f / static_cast<float>(std::sqrt(square_mean + epsilon));
    } else {
        const float variance = square_mean - mean * mean;
        inv_norm             = 1.0f / static_cast<float>(std::sqrt(variance + epsilon));
    }

    for (int64_t ci = 0; ci < c; ++ci) {
        const float input_value = static_cast<float>(temp_ptr[ci]);
        const float gamma_value = static_cast<float>(gamma_ptr[ci]);

        if constexpr (simplified) {
            output_ptr[ci] = static_cast<in_type>(input_value * inv_norm * gamma_value);
        } else if (beta_ptr == nullptr) {
            output_ptr[ci] = static_cast<in_type>((input_value - mean) * inv_norm * gamma_value);
        } else {
            const float beta_value = static_cast<float>(beta_ptr[ci]);
            output_ptr[ci]         = static_cast<in_type>((input_value - mean) * inv_norm * gamma_value + beta_value);
        }
    }

    if (mean_out != nullptr) {
        *mean_out = mean;
    }
    if (inv_norm_out != nullptr) {
        *inv_norm_out = inv_norm;
    }
}

template <typename in_type, bool simplified>
// clang-format off
void layernorm_nc(void * in, int64_t in_offset,
                  void * gamma, int64_t gamma_offset,
                  void * beta, int64_t beta_offset,
                  void * out, int64_t out_offset,
                  int64_t n, int64_t c,
                  float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    const auto * input_base_ptr = reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * gamma_ptr      = reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * beta_ptr =
        beta == nullptr ? nullptr : reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    auto * output_base_ptr = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);

    for (int64_t ni = 0; ni < n; ++ni) {
        const auto * input_ptr  = input_base_ptr + ni * c;
        auto *       output_ptr = output_base_ptr + ni * c;

        float * mean_ptr     = mean_out == nullptr ? nullptr : mean_out + ni;
        float * inv_norm_ptr = inv_norm_out == nullptr ? nullptr : inv_norm_out + ni;

        layernorm_nc_impl<in_type, simplified>(input_ptr, gamma_ptr, beta_ptr, output_ptr, c, epsilon, mean_ptr,
                                               inv_norm_ptr);
    }
}

template <typename in_type, bool simplified>
// clang-format off
void skip_layernorm_nc(void * in, int64_t in_offset,
                       void * skip_in, int64_t skip_in_offset,
                       void * gamma, int64_t gamma_offset,
                       void * beta, int64_t beta_offset,
                       void * bias, int64_t bias_offset,
                       void * out, int64_t out_offset,
                       void * skip_out, int64_t skip_out_offset,
                       int64_t n, int64_t c,
                       float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    const auto * input_base_ptr = reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    const auto * skip_base_ptr =
        reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(skip_in) + skip_in_offset);
    const auto * gamma_ptr = reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const auto * beta_ptr =
        beta == nullptr ? nullptr : reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
    const auto * bias_ptr =
        bias == nullptr ? nullptr : reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(bias) + bias_offset);
    auto * output_base_ptr = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);
    auto * temp_base_ptr   = skip_out == nullptr ?
                                 output_base_ptr :
                                 reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(skip_out) + skip_out_offset);

    for (int64_t ni = 0; ni < n; ++ni) {
        const auto * input_ptr  = input_base_ptr + ni * c;
        const auto * skip_ptr   = skip_base_ptr + ni * c;
        auto *       output_ptr = output_base_ptr + ni * c;
        auto *       temp_ptr   = temp_base_ptr + ni * c;

        float * mean_ptr     = mean_out == nullptr ? nullptr : mean_out + ni;
        float * inv_norm_ptr = inv_norm_out == nullptr ? nullptr : inv_norm_out + ni;

        skip_layernorm_nc_impl<in_type, simplified>(input_ptr, skip_ptr, gamma_ptr, beta_ptr, bias_ptr, output_ptr,
                                                    temp_ptr, c, epsilon, mean_ptr, inv_norm_ptr);
    }
}
}  // namespace

template <>
// clang-format off
void spe_layernorm_nc<float, true>(void * in, int64_t in_offset,
                                   void * gamma, int64_t gamma_offset,
                                   void * beta, int64_t beta_offset,
                                   void * out, int64_t out_offset,
                                   int64_t n, int64_t c,
                                   float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    layernorm_nc<float, true>(in, in_offset, gamma, gamma_offset, beta, beta_offset, out, out_offset, n, c, epsilon,
                              mean_out, inv_norm_out);
}

template <>
// clang-format off
void spe_layernorm_nc<float, false>(void * in, int64_t in_offset,
                                    void * gamma, int64_t gamma_offset,
                                    void * beta, int64_t beta_offset,
                                    void * out, int64_t out_offset,
                                    int64_t n, int64_t c,
                                    float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    layernorm_nc<float, false>(in, in_offset, gamma, gamma_offset, beta, beta_offset, out, out_offset, n, c, epsilon,
                               mean_out, inv_norm_out);
}

template <>
// clang-format off
void spe_layernorm_nc<_spe_fp16_, true>(void * in, int64_t in_offset,
                                        void * gamma, int64_t gamma_offset,
                                        void * beta, int64_t beta_offset,
                                        void * out, int64_t out_offset,
                                        int64_t n, int64_t c,
                                        float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    layernorm_nc<_spe_fp16_, true>(in, in_offset, gamma, gamma_offset, beta, beta_offset, out, out_offset, n, c,
                                   epsilon, mean_out, inv_norm_out);
}

template <>
// clang-format off
void spe_layernorm_nc<_spe_fp16_, false>(void * in, int64_t in_offset,
                                         void * gamma, int64_t gamma_offset,
                                         void * beta, int64_t beta_offset,
                                         void * out, int64_t out_offset,
                                         int64_t n, int64_t c,
                                         float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    layernorm_nc<_spe_fp16_, false>(in, in_offset, gamma, gamma_offset, beta, beta_offset, out, out_offset, n, c,
                                    epsilon, mean_out, inv_norm_out);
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
                                        float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    skip_layernorm_nc<float, true>(in, in_offset, skip_in, skip_in_offset, gamma, gamma_offset, beta, beta_offset, bias,
                                   bias_offset, out, out_offset, skip_out, skip_out_offset, n, c, epsilon, mean_out,
                                   inv_norm_out);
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
                                         float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    skip_layernorm_nc<float, false>(in, in_offset, skip_in, skip_in_offset, gamma, gamma_offset, beta, beta_offset,
                                    bias, bias_offset, out, out_offset, skip_out, skip_out_offset, n, c, epsilon,
                                    mean_out, inv_norm_out);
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
                                             float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    skip_layernorm_nc<_spe_fp16_, true>(in, in_offset, skip_in, skip_in_offset, gamma, gamma_offset, beta, beta_offset,
                                        bias, bias_offset, out, out_offset, skip_out, skip_out_offset, n, c, epsilon,
                                        mean_out, inv_norm_out);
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
                                              float epsilon, float * mean_out, float * inv_norm_out) {
    // clang-format on
    skip_layernorm_nc<_spe_fp16_, false>(in, in_offset, skip_in, skip_in_offset, gamma, gamma_offset, beta, beta_offset,
                                         bias, bias_offset, out, out_offset, skip_out, skip_out_offset, n, c, epsilon,
                                         mean_out, inv_norm_out);
}

spe_layernorm_nc_function_def get_spe_layernorm_nc_function(const uint64_t         march,
                                                            const std::type_info & datatype,
                                                            const bool             simplified) {
    SPE_UNUSED_PARAMETER(march);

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
    SPE_UNUSED_PARAMETER(march);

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

}  // namespace mlir::speir::spekernel::scalar
