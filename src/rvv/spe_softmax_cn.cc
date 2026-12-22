// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_softmax_cn_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_softmax_cn<float>(
    void *  input,
    int64_t input_offset,
    int64_t input_stride,
    void *  output,
    int64_t output_offset,
    int64_t output_stride,
    int64_t n,
    int64_t c,
    void *  softmax_buffer
) {
    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

    // Keep the first n floats unused for compatibility with the existing workspace contract.
    auto * softmax_buffer_ptr = reinterpret_cast<float *>(softmax_buffer) + n;
    _spe_softmax_cn_f32(input_raw_ptr, input_stride, output_raw_ptr, output_stride, n, c, softmax_buffer_ptr);
}

template <>
void spe_softmax_cn<_spe_fp16_>(
    void *  input,
    int64_t input_offset,
    int64_t input_stride,
    void *  output,
    int64_t output_offset,
    int64_t output_stride,
    int64_t n,
    int64_t c,
    void *  softmax_buffer
) {
    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

    // Keep the first n floats unused for compatibility with the existing workspace contract.
    auto * softmax_buffer_ptr = reinterpret_cast<float *>(softmax_buffer) + n;
    _spe_softmax_cn_f16(input_raw_ptr, input_stride, output_raw_ptr, output_stride, n, c, softmax_buffer_ptr);
}

spe_softmax_function_def get_spe_softmax_cn_function(const uint64_t march, const std::type_info & datatype) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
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
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
 