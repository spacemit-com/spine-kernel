// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <>
void spe_softmax_cn<float>(  //
    void *  input,
    int64_t input_offset,
    int64_t input_stride,  //
    void *  output,
    int64_t output_offset,
    int64_t output_stride,  //
    int64_t n,
    int64_t c,
    void *  softmax_buffer) {
    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

    const size_t nb                 = 32;
    auto *       scale_ptr          = reinterpret_cast<float *>(softmax_buffer);
    auto *       softmax_buffer_ptr = reinterpret_cast<float *>(softmax_buffer) + n;

    if (input_stride != static_cast<int64_t>(n * sizeof(float))) {
        for (int64_t ni = 0; ni < n; ++ni) {
            float sum = 0.0f;
            for (int64_t ci = 0; ci < c; ++ci) {
                auto * in_ptr  = reinterpret_cast<const float *>(input_raw_ptr + ci * input_stride);
                float  exp_val = std::exp(in_ptr[ni]);
                scale_ptr[ci]  = exp_val;
                sum += exp_val;
            }
            float sum_reciprocal = 1.0f / sum;
            for (int64_t ci = 0; ci < c; ++ci) {
                auto * out_ptr = reinterpret_cast<float *>(output_raw_ptr + ci * output_stride);
                out_ptr[ni]    = sum_reciprocal * scale_ptr[ci];
            }
        }
        return;
    }

    spe_unary<float, float, spe_unary_op::Exp>(input_raw_ptr, 0, sizeof(float), softmax_buffer_ptr, 0, sizeof(float),
                                               n * c, nullptr);

    for (size_t ni = 0; ni < n; ni += nb) {
        size_t n_remain = (n - ni) > nb ? nb : (n - ni);
        auto * src = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(softmax_buffer_ptr) + ni * sizeof(float));
        auto * dst = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(output_raw_ptr) + ni * sizeof(float));

        for (size_t nbi = 0; nbi < n_remain; ++nbi) {
            scale_ptr[nbi] = 0.0f;
        }
        for (size_t ci = 0; ci < c; ++ci) {
            for (size_t nbi = 0; nbi < n_remain; ++nbi) {
                scale_ptr[nbi] += src[ci * n + nbi];
            }
        }
        for (size_t nbi = 0; nbi < n_remain; ++nbi) {
            scale_ptr[nbi] = 1.0f / scale_ptr[nbi];
        }

        for (size_t ci = 0; ci < c; ++ci) {
            auto * row_dst =
                reinterpret_cast<float *>(reinterpret_cast<int8_t *>(dst) + static_cast<int64_t>(ci) * output_stride);
            for (size_t nbi = 0; nbi < n_remain; ++nbi) {
                row_dst[nbi] = scale_ptr[nbi] * src[ci * n + nbi];
            }
        }
    }
}

template <>
void spe_softmax_cn<_spe_fp16_>(  //
    void *  input,
    int64_t input_offset,
    int64_t input_stride,  //
    void *  output,
    int64_t output_offset,
    int64_t output_stride,  //
    int64_t n,
    int64_t c,
    void *  softmax_buffer) {
    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

    const size_t nb                 = 32;
    auto *       scale_ptr          = reinterpret_cast<float *>(softmax_buffer);
    auto *       softmax_buffer_ptr = reinterpret_cast<float *>(softmax_buffer) + n;

    if (input_stride != static_cast<int64_t>(n * sizeof(_spe_fp16_))) {
        for (int64_t ni = 0; ni < n; ++ni) {
            float sum = 0.0f;
            for (int64_t ci = 0; ci < c; ++ci) {
                auto * in_ptr  = reinterpret_cast<const _spe_fp16_ *>(input_raw_ptr + ci * input_stride);
                float  exp_val = std::exp(static_cast<float>(in_ptr[ni]));
                scale_ptr[ci]  = exp_val;
                sum += exp_val;
            }
            float sum_reciprocal = 1.0f / sum;
            for (int64_t ci = 0; ci < c; ++ci) {
                auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(output_raw_ptr + ci * output_stride);
                out_ptr[ni]    = static_cast<_spe_fp16_>(sum_reciprocal * scale_ptr[ci]);
            }
        }
        return;
    }

    spe_unary<_spe_fp16_, float, spe_unary_op::Exp>(input_raw_ptr, 0, sizeof(_spe_fp16_), softmax_buffer_ptr, 0,
                                                    sizeof(float), n * c, nullptr);

    for (size_t ni = 0; ni < n; ni += nb) {
        size_t n_remain = (n - ni) > nb ? nb : (n - ni);
        auto * src = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(softmax_buffer_ptr) + ni * sizeof(float));
        auto * dst =
            reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(output_raw_ptr) + ni * sizeof(_spe_fp16_));

        for (size_t nbi = 0; nbi < n_remain; ++nbi) {
            scale_ptr[nbi] = 0.0f;
        }
        for (size_t ci = 0; ci < c; ++ci) {
            for (size_t nbi = 0; nbi < n_remain; ++nbi) {
                scale_ptr[nbi] += src[ci * n + nbi];
            }
        }
        for (size_t nbi = 0; nbi < n_remain; ++nbi) {
            scale_ptr[nbi] = 1.0f / scale_ptr[nbi];
        }

        for (size_t ci = 0; ci < c; ++ci) {
            auto * row_dst = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(dst) +
                                                            static_cast<int64_t>(ci) * output_stride);
            for (size_t nbi = 0; nbi < n_remain; ++nbi) {
                row_dst[nbi] = (_spe_fp16_) (scale_ptr[nbi] * src[ci * n + nbi]);
            }
        }
    }
}

template <>
void spe_softmax_cn_quantize_single<int8_t>(  //
    void *  input,
    int64_t input_offset,
    int64_t input_stride,  //
    void *  output,
    int64_t output_offset,
    int64_t output_stride,  //
    int64_t n,
    int64_t c,
    void *  softmax_buffer,     //
    float   input_scale,
    int32_t input_zero_point,   //
    float   output_scale,
    int32_t output_zero_point,  //
    int64_t precision_mode      //
) {
    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

    const size_t nb                 = 32;
    auto *       scale_ptr          = reinterpret_cast<float *>(softmax_buffer);
    auto *       softmax_buffer_ptr = reinterpret_cast<float *>(softmax_buffer) + n;

    spe_unary_quantize<int8_t, float, spe_unary_op::Exp>(input_raw_ptr, 0, sizeof(int8_t), softmax_buffer_ptr, 0,
                                                         sizeof(float), c * n, nullptr, input_scale, input_zero_point,
                                                         output_scale, output_zero_point);

    for (size_t ni = 0; ni < n; ni += nb) {
        size_t n_remain = (n - ni) > nb ? nb : (n - ni);
        auto * src = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(softmax_buffer_ptr) + ni * sizeof(float));
        auto * dst = reinterpret_cast<int8_t *>(output_raw_ptr) + ni * sizeof(int8_t);

        for (size_t nbi = 0; nbi < n_remain; ++nbi) {
            scale_ptr[nbi] = 0.0f;
        }
        for (size_t ci = 0; ci < c; ++ci) {
            for (size_t nbi = 0; nbi < n_remain; ++nbi) {
                scale_ptr[nbi] += src[ci * n + nbi];
            }
        }
        for (size_t nbi = 0; nbi < n_remain; ++nbi) {
            scale_ptr[nbi] = 1.0f / scale_ptr[nbi] * output_scale;
        }

        for (size_t ci = 0; ci < c; ++ci) {
            for (size_t nbi = 0; nbi < n_remain; ++nbi) {
                dst[ci * n + nbi] = (int8_t) (std::nearbyintf(scale_ptr[nbi] * src[ci * n + nbi]) + output_zero_point);
            }
        }
    }
}

spe_softmax_function_def get_spe_softmax_cn_function(const uint64_t march, const std::type_info & datatype) {
    static const std::vector<std::tuple<std::type_index, spe_softmax_function_def>> func_table = {
        {
         { typeid(float), spe_softmax_cn<float> },
         { typeid(_spe_fp16_), spe_softmax_cn<_spe_fp16_> },
         }
    };

    for (const auto & [data_type_def, func] : func_table) {
        if (std::type_index(datatype) == data_type_def) {
            return func;
        }
    }
    return nullptr;
}

spe_softmax_quantize_single_function_def get_spe_softmax_cn_quantize_single_function(const uint64_t         march,
                                                                                     const std::type_info & datatype) {
    static const std::vector<std::tuple<std::type_index, spe_softmax_quantize_single_function_def>> func_table = {
        { { typeid(int8_t), spe_softmax_cn_quantize_single<int8_t> } }
    };

    for (const auto & [data_type_def, func] : func_table) {
        if (std::type_index(datatype) == data_type_def) {
            return func;
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::scalar
