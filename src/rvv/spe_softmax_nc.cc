// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_softmax_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_softmax_nc<float>(
    void  * input, 
    int64_t input_offset, 
    int64_t input_stride, 
    void  * output,                 
    int64_t output_offset, 
    int64_t output_stride, 
    int64_t n, 
    int64_t c, 
    void  * softmax_buffer
) {
    // Pre-apply memref offsets so asm receives row base pointers.
    const auto * input_ptr  = reinterpret_cast<const int8_t *>(input) + input_offset;
    auto *       output_ptr = reinterpret_cast<int8_t *>(output) + output_offset;
    _spe_softmax_nc_f32(input_ptr, input_stride, output_ptr, output_stride, n, c, softmax_buffer);
}

template <>
void spe_softmax_nc<_spe_fp16_>(
    void  * input, 
    int64_t input_offset, 
    int64_t input_stride, 
    void  * output,                   
    int64_t output_offset, 
    int64_t output_stride, 
    int64_t n, 
    int64_t c,                 
    void  * softmax_buffer
) {
    if (n <= 0 || c <= 0) {
        return;
    }
    // Pre-apply memref offsets so asm receives row base pointers.
    const auto * input_ptr  = reinterpret_cast<const int8_t *>(input) + input_offset;
    auto *       output_ptr = reinterpret_cast<int8_t *>(output) + output_offset;
    // FP16 workspace layout: C FP32 exp values followed by 8 raw 32-bit slots.
    // Each row-max slot holds a NaN-boxed FP16 scalar.
    auto *       row_max    = reinterpret_cast<float *>(softmax_buffer) + c;
    while (n >= 8) {
        _spe_softmax_nc_f16_reduce_max_8rows_m1(input_ptr, input_stride, c, row_max);
        for (int64_t row = 0; row < 8; ++row) {
            _spe_softmax_nc_f16_with_max(input_ptr + row * input_stride, output_ptr + row * output_stride, c,
                                         softmax_buffer, row_max[row]);
        }
        input_ptr += 8 * input_stride;
        output_ptr += 8 * output_stride;
        n -= 8;
    }
    if (n != 0) {
        _spe_softmax_nc_f16(input_ptr, input_stride, output_ptr, output_stride, n, c, softmax_buffer);
    }
}

spe_softmax_function_def get_spe_softmax_nc_function(const uint64_t march, const std::type_info & datatype) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }
    if (std::type_index(datatype) == std::type_index(typeid(float))) {
        return spe_softmax_nc<float>;
    }
    if (std::type_index(datatype) == std::type_index(typeid(_spe_fp16_))) {
        return spe_softmax_nc<_spe_fp16_>;
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
