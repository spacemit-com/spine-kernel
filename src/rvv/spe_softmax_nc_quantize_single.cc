// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_softmax_nc_quantize_single_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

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
    size_t vlenb          = __riscv_vlenb();
    if (precision_mode == 1 && n * c >= 512 && c <= 256 && vlenb == 128) {
        _spe_softmax_nc_quantize_single_s8_lut64(reinterpret_cast<int8_t *>(input_raw_ptr), input_stride,
                                                 reinterpret_cast<int8_t *>(output_raw_ptr), output_stride, n, c,
                                                 reinterpret_cast<float *>(softmax_buffer), input_scale,
                                                 input_zero_point, output_scale, output_zero_point);
    } else {
        for (int64_t i = 0; i < n; i++, input_raw_ptr += input_stride, output_raw_ptr += output_stride) {
            auto * input_ptr  = reinterpret_cast<int8_t *>(input_raw_ptr);
            auto * output_ptr = reinterpret_cast<int8_t *>(output_raw_ptr);

            spe_unary_quantize<int8_t, float, spe_unary_op::Exp>(input_ptr, 0, sizeof(int8_t), softmax_buffer, 0,
                                                                 sizeof(float), c, nullptr, input_scale,
                                                                 -input_zero_point, output_scale, output_zero_point);
            float reduce_sum = 0.0f;
            spe_reduce<float, float, spe_reduce_op::ReduceSum>(softmax_buffer, 0, sizeof(float), &reduce_sum, 0,
                                                               sizeof(float), c);
            float scale = (1.0f / reduce_sum) * output_scale;
            _spe_softmax_nc_quantize_single_s8(softmax_buffer, output_ptr, c, scale, output_zero_point);
        }
    }
}

spe_softmax_quantize_single_function_def get_spe_softmax_nc_quantize_single_function(const uint64_t         march,
    const std::type_info & datatype) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, spe_softmax_quantize_single_function_def>> func_table = {
            { { typeid(int8_t), spe_softmax_nc_quantize_single<int8_t> } }
        };

        for (const auto & [data_type_def, func] : func_table) {
            if (std::type_index(datatype) == data_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
