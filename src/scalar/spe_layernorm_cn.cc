// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

// input [C, N] (channel-major, N contiguous): full LayerNorm reducing over C for each column,
// vectorized over N. gamma/beta are per-channel (length C); beta may be null. in_stride/out_stride
// are byte strides between consecutive C rows. This scalar path is the golden reference.
namespace mlir::speir::spekernel::scalar {

template <typename in_type>
static void spe_layernorm_cn_impl(  //
    void *  in,
    int64_t in_offset,
    int64_t in_stride,  //
    void *  gamma,
    int64_t gamma_offset,  //
    void *  beta,
    int64_t beta_offset,  //
    void *  out,
    int64_t out_offset,
    int64_t out_stride,  //
    int64_t n,
    int64_t c,
    float   epsilon) {
    auto *          in_base    = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *          out_base   = reinterpret_cast<int8_t *>(out) + out_offset;
    const in_type * gamma_data = reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    const in_type * beta_data =
        beta == nullptr ? nullptr : reinterpret_cast<const in_type *>(reinterpret_cast<int8_t *>(beta) + beta_offset);

    const float inv_c = 1.0f / static_cast<float>(c);

    constexpr int64_t nb = 32;
    float             sum[nb];
    float             sum_sq[nb];
    float             mean[nb];
    float             inv_std[nb];

    for (int64_t ni0 = 0; ni0 < n; ni0 += nb) {
        const int64_t n_remain = (n - ni0) > nb ? nb : (n - ni0);

        for (int64_t j = 0; j < n_remain; ++j) {
            sum[j]    = 0.0f;
            sum_sq[j] = 0.0f;
        }
        // pass 1: accumulate sum / sum_sq along C for each column in the block.
        for (int64_t ci = 0; ci < c; ++ci) {
            const in_type * in_row = reinterpret_cast<const in_type *>(in_base + ci * in_stride) + ni0;
            for (int64_t j = 0; j < n_remain; ++j) {
                const float x = static_cast<float>(in_row[j]);
                sum[j] += x;
                sum_sq[j] += x * x;
            }
        }
        for (int64_t j = 0; j < n_remain; ++j) {
            mean[j]         = sum[j] * inv_c;
            const float var = sum_sq[j] * inv_c - mean[j] * mean[j];
            inv_std[j]      = 1.0f / std::sqrt(var + epsilon);
        }
        // pass 2: normalize + per-channel affine.
        for (int64_t ci = 0; ci < c; ++ci) {
            const in_type * in_row  = reinterpret_cast<const in_type *>(in_base + ci * in_stride) + ni0;
            in_type *       out_row = reinterpret_cast<in_type *>(out_base + ci * out_stride) + ni0;
            const float     g       = static_cast<float>(gamma_data[ci]);
            const float     b       = beta_data == nullptr ? 0.0f : static_cast<float>(beta_data[ci]);
            for (int64_t j = 0; j < n_remain; ++j) {
                const float y = (static_cast<float>(in_row[j]) - mean[j]) * inv_std[j] * g + b;
                out_row[j]    = static_cast<in_type>(y);
            }
        }
    }
}

template <>
void spe_layernorm_cn<float>(  //
    void *  in,
    int64_t in_offset,
    int64_t in_stride,
    void *  gamma,
    int64_t gamma_offset,
    void *  beta,
    int64_t beta_offset,
    void *  out,
    int64_t out_offset,
    int64_t out_stride,
    int64_t n,
    int64_t c,
    float   epsilon) {
    spe_layernorm_cn_impl<float>(in, in_offset, in_stride, gamma, gamma_offset, beta, beta_offset, out, out_offset,
                                 out_stride, n, c, epsilon);
}

template <>
void spe_layernorm_cn<_spe_fp16_>(  //
    void *  in,
    int64_t in_offset,
    int64_t in_stride,
    void *  gamma,
    int64_t gamma_offset,
    void *  beta,
    int64_t beta_offset,
    void *  out,
    int64_t out_offset,
    int64_t out_stride,
    int64_t n,
    int64_t c,
    float   epsilon) {
    spe_layernorm_cn_impl<_spe_fp16_>(in, in_offset, in_stride, gamma, gamma_offset, beta, beta_offset, out, out_offset,
                                      out_stride, n, c, epsilon);
}

spe_layernorm_cn_function_def get_spe_layernorm_cn_function(const uint64_t march, const std::type_info & datatype) {
    (void) march;
    static const std::vector<std::tuple<std::type_index, spe_layernorm_cn_function_def>> func_table = {
        {
         { typeid(float), spe_layernorm_cn<float> },
         { typeid(_spe_fp16_), spe_layernorm_cn<_spe_fp16_> },
         }
    };

    for (const auto & [data_type_def, func] : func_table) {
        if (std::type_index(datatype) == data_type_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
