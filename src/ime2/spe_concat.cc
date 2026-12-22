// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_concat_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_concat<1>(void **                        inputs,
                   const int64_t *                input_offsets,
                   const std::array<int64_t, 2> * input_strides,
                   void *                         output,
                   int64_t                        output_offset,
                   const std::array<int64_t, 2> & output_stride,
                   int64_t                        num_inputs,
                   const int64_t *                concat_sizes,
                   const std::array<int64_t, 2> & output_shape) {
    SPE_ASSERT(num_inputs > 0);
    SPE_ASSERT(inputs != nullptr);
    SPE_ASSERT(input_offsets != nullptr);
    SPE_ASSERT(input_strides != nullptr);
    SPE_ASSERT(output != nullptr);
    SPE_ASSERT(concat_sizes != nullptr);

    int64_t dst_rows       = output_shape[0];
    int64_t total_cols     = output_shape[1];
    int64_t processed_rows = 0;

    // Verify concat_sizes sum equals output columns
    int64_t cols_sum                = 0;
    bool    is_all_input_same_cols  = true;
    bool    is_all_input_contiguous = true;
    bool    is_output_contiguous    = output_stride[0] == total_cols;
    for (int64_t i = 0; i < num_inputs; ++i) {
        cols_sum += concat_sizes[i];
        if (concat_sizes[i] != concat_sizes[0]) {
            is_all_input_same_cols = false;
        }
        if (input_strides[i][0] != concat_sizes[i]) {
            is_all_input_contiguous = false;
        }
    }
    SPE_ASSERT(cols_sum == total_cols);

    if (is_all_input_same_cols && is_all_input_contiguous && is_output_contiguous && concat_sizes[0] == 32 &&
        num_inputs == 3) {
        const int64_t fast_rows = dst_rows / 4 * 4;
        _spe_concat_x8_n3c32_n1c96_ime2(inputs, input_offsets, output, output_offset, fast_rows);
        processed_rows = fast_rows;
    }
    if (is_all_input_same_cols && is_all_input_contiguous && is_output_contiguous && concat_sizes[0] == 32 &&
        num_inputs == 4) {
        const int64_t fast_rows = dst_rows / 4 * 4;
        _spe_concat_x8_n4c32_n1c128_ime2(inputs, input_offsets, output, output_offset, fast_rows);
        processed_rows = fast_rows;
    }

    // common
    dst_rows -= processed_rows;
    if (dst_rows != 0) {
        int64_t axis_offset_bytes = processed_rows * output_stride[0];
        for (size_t i = 0; i < num_inputs; ++i) {
            const int64_t src_row_bytes = input_strides[i][0];
            const int64_t src_offset    = input_offsets[i] + processed_rows * src_row_bytes;
            const int64_t dst_offset    = output_offset + axis_offset_bytes;
            rvv::spe_memcpy2d<1>(inputs[i], src_offset, src_row_bytes, output, dst_offset, output_stride[0], dst_rows,
                                 src_row_bytes);
            axis_offset_bytes += src_row_bytes;
        }
    }
}

spe_concat_function_def get_spe_concat_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    static const std::vector<std::tuple<size_t, spe_concat_function_def>> func_table = {
        { 1UL, spe_concat<1> },
    };

    for (const auto & [bytes, func] : func_table) {
        if (element_bytes == bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
