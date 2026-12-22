// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <>
void spe_softmax_nc<float>(  //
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

    for (int64_t i = 0; i < n; i++, input_raw_ptr += input_stride, output_raw_ptr += output_stride) {
        auto * input_ptr  = reinterpret_cast<float *>(input_raw_ptr);
        auto * output_ptr = reinterpret_cast<float *>(output_raw_ptr);
        float reduce_max = 0.0f;
        spe_reduce<float, float, spe_reduce_op::ReduceMax>(input_ptr, 0, sizeof(float), &reduce_max, 0,
                                                           sizeof(float), c);
        spe_binary<float, float, float, spe_binary_op::SUB, true>(input_ptr, 0,
                                                                  sizeof(float),                 //
                                                                  &reduce_max, 0, sizeof(float), //
                                                                  output_ptr, 0, sizeof(float),  //
                                                                  c, int64_t{ 1 }, c);
        spe_unary<float, float, spe_unary_op::Exp>(output_ptr, 0, sizeof(float), softmax_buffer, 0,
                                                   sizeof(float), c, nullptr);
        float reduce_sum = 0.0f;
        spe_reduce<float, float, spe_reduce_op::ReduceSum>(softmax_buffer, 0, sizeof(float), &reduce_sum, 0,
                                                           sizeof(float), c);
        float scale = 1.0f / reduce_sum;
        spe_binary<float, float, float, spe_binary_op::MUL, true>(softmax_buffer, 0,
                                                                  sizeof(float),                 //
                                                                  &scale, 0, sizeof(float),      //
                                                                  output_ptr, 0, sizeof(float),  //
                                                                  c, int64_t{ 1 }, c);
    }
}

template <>
void spe_softmax_nc<_spe_fp16_>(  //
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

    for (int64_t i = 0; i < n; i++, input_raw_ptr += input_stride, output_raw_ptr += output_stride) {
        auto * input_ptr  = reinterpret_cast<_spe_fp16_ *>(input_raw_ptr);
        auto * output_ptr = reinterpret_cast<_spe_fp16_ *>(output_raw_ptr);

        _spe_fp16_ reduce_max = static_cast<_spe_fp16_>(0.0f);
        spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMax>(input_ptr, 0, sizeof(_spe_fp16_), &reduce_max,
                                                                     0, sizeof(_spe_fp16_), c);
        spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB, true>(input_ptr, 0,
                                                                                  sizeof(_spe_fp16_), //
                                                                                  &reduce_max, 0,
                                                                                  sizeof(_spe_fp16_), //
                                                                                  output_ptr, 0,
                                                                                  sizeof(_spe_fp16_), //
                                                                                  c, int64_t{ 1 }, c);
        spe_unary<_spe_fp16_, float, spe_unary_op::Exp>(output_ptr, 0, sizeof(_spe_fp16_), softmax_buffer, 0,
                                                        sizeof(float), c, nullptr);
        float reduce_sum = 0.0f;
        spe_reduce<float, float, spe_reduce_op::ReduceSum>(softmax_buffer, 0, sizeof(float), &reduce_sum, 0,
                                                           sizeof(float), c);

        float scale = 1.0f / reduce_sum;
        spe_binary<float, float, _spe_fp16_, spe_binary_op::MUL, true>(softmax_buffer, 0,
                                                                       sizeof(float),                      //
                                                                       &scale, 0, sizeof(float),           //
                                                                       output_ptr, 0, sizeof(_spe_fp16_),  //
                                                                       c, int64_t{ 1 }, c);
    }
}

template <>
void spe_softmax_nc_quantize_single<int8_t>(  //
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

    for (int64_t i = 0; i < n; i++, input_raw_ptr += input_stride, output_raw_ptr += output_stride) {
        auto * input_ptr  = reinterpret_cast<float *>(input_raw_ptr);
        auto * output_ptr = reinterpret_cast<int8_t *>(output_raw_ptr);
        spe_unary_quantize<int8_t, float, spe_unary_op::Exp>(input_ptr, 0, sizeof(int8_t), softmax_buffer, 0,
                                                             sizeof(float), c, nullptr, input_scale, -input_zero_point,
                                                             output_scale, output_zero_point);
        float reduce_sum = 0.0f;
        spe_reduce<float, float, spe_reduce_op::ReduceSum>(softmax_buffer, 0, sizeof(float), &reduce_sum, 0,
                                                           sizeof(float), c);
        float scale = (1.0f / reduce_sum) * output_scale;

        for (size_t index = 0; index < c; ++index) {
            output_ptr[index] =
                (int8_t) (std::nearbyintf(((float *) softmax_buffer)[index] * scale) + output_zero_point);
        }
    }
}

spe_softmax_function_def get_spe_softmax_nc_function(const uint64_t march, const std::type_info & datatype) {
    static const std::vector<std::tuple<std::type_index, spe_softmax_function_def>> func_table = {
        {
         { typeid(float), spe_softmax_nc<float> },
         { typeid(_spe_fp16_), spe_softmax_nc<_spe_fp16_> },
         }
    };

    for (const auto & [data_type_def, func] : func_table) {
        if (std::type_index(datatype) == data_type_def) {
            return func;
        }
    }
    return nullptr;
}

spe_softmax_quantize_single_function_def get_spe_softmax_nc_quantize_single_function(const uint64_t         march,
                                                                                     const std::type_info & datatype) {
    static const std::vector<std::tuple<std::type_index, spe_softmax_quantize_single_function_def>> func_table = {
        { { typeid(int8_t), spe_softmax_nc_quantize_single<int8_t> } }
    };

    for (const auto & [data_type_def, func] : func_table) {
        if (std::type_index(datatype) == data_type_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
