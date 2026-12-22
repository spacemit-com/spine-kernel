// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_concat_quantize_inner_kernel.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_concat_quantize<1>(void **                        inputs,
                            const int64_t *                input_offsets,
                            const std::array<int64_t, 2> * input_strides,
                            void *                         output,
                            int64_t                        output_offset,
                            const std::array<int64_t, 2> & output_stride,
                            const float *                  input_scales,
                            const int32_t *                input_zero_points,
                            float                          output_scale,
                            int32_t                        output_zero_point,
                            int64_t                        num_inputs,
                            const int64_t *                concat_sizes,
                            const std::array<int64_t, 2> & output_shape) {
    SPE_ASSERT(num_inputs > 0);
    SPE_ASSERT(inputs != nullptr);
    SPE_ASSERT(input_offsets != nullptr);
    SPE_ASSERT(input_strides != nullptr);
    SPE_ASSERT(output != nullptr);
    SPE_ASSERT(input_scales != nullptr);
    SPE_ASSERT(input_zero_points != nullptr);
    SPE_ASSERT(concat_sizes != nullptr);

    int64_t rows = output_shape[0];

    // Verify concat_sizes sum equals output columns
    int64_t cols_sum = 0;
    for (int64_t i = 0; i < num_inputs; ++i) {
        cols_sum += concat_sizes[i];
    }
    SPE_ASSERT(cols_sum == output_shape[1]);

    // Get output pointer
    auto * output_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

    // Generic path: loop through each input and call inner kernel
    int64_t col_offset = 0;

    for (int64_t in_idx = 0; in_idx < num_inputs; ++in_idx) {
        auto *  src_ptr = reinterpret_cast<int8_t *>(inputs[in_idx]) + input_offsets[in_idx];
        int64_t cols    = concat_sizes[in_idx];

        int64_t src_stride_row = input_strides[in_idx][0];
        int64_t dst_stride_row = output_stride[0];

        auto * dst_ptr = output_ptr + col_offset;

        _spe_concat_quantize_x8_single_input(src_ptr, src_stride_row, rows, cols, input_scales[in_idx],
                                             input_zero_points[in_idx], output_scale, output_zero_point, dst_ptr,
                                             dst_stride_row);

        col_offset += cols * sizeof(int8_t);
    }
}

spe_concat_quantize_function_def get_spe_concat_quantize_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    static const std::vector<std::tuple<size_t, spe_concat_quantize_function_def>> func_table = {
        { 1UL, spe_concat_quantize<1> },
    };

    for (const auto & [bytes, func] : func_table) {
        if (element_bytes == bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
