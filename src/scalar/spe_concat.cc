// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t element_bytes>
void spe_concat(void **                        inputs,
                const int64_t *                input_offsets,
                const std::array<int64_t, 2> * input_strides,
                void *                         output,
                int64_t                        output_offset,
                const std::array<int64_t, 2> & output_stride,
                int64_t                        num_inputs,
                const int64_t *                concat_sizes,
                const std::array<int64_t, 2> & output_shape) {
    using data_type = typename type_selector<element_bytes>::type;

    SPE_ASSERT(num_inputs > 0);
    SPE_ASSERT(inputs != nullptr);
    SPE_ASSERT(input_offsets != nullptr);
    SPE_ASSERT(input_strides != nullptr);
    SPE_ASSERT(output != nullptr);
    SPE_ASSERT(concat_sizes != nullptr);

    int64_t rows       = output_shape[0];
    int64_t total_cols = output_shape[1];

    // Verify concat_sizes sum equals output columns
    int64_t cols_sum = 0;
    for (int64_t i = 0; i < num_inputs; ++i) {
        cols_sum += concat_sizes[i];
    }
    SPE_ASSERT(cols_sum == total_cols);

    // Get output pointer
    auto * output_ptr = reinterpret_cast<data_type *>(
        reinterpret_cast<int8_t *>(output) + output_offset);

    // Process each input tensor
    int64_t col_offset = 0;
    for (int64_t in_idx = 0; in_idx < num_inputs; ++in_idx) {
        auto * input_ptr = reinterpret_cast<data_type *>(
            reinterpret_cast<int8_t *>(inputs[in_idx]) + input_offsets[in_idx]);
        int64_t input_cols = concat_sizes[in_idx];

        int64_t input_stride_0_bytes = input_strides[in_idx][0];
        int64_t input_stride_1_bytes = input_strides[in_idx][1];

        for (int64_t r = 0; r < rows; ++r) {
            int8_t * src_row_ptr   = reinterpret_cast<int8_t *>(input_ptr) + r * input_stride_0_bytes;
            int64_t  dst_row_start = r * output_stride[0];

            for (int64_t c = 0; c < input_cols; ++c) {
                data_type * src_ptr = reinterpret_cast<data_type *>(src_row_ptr + c * input_stride_1_bytes);
                int64_t     dst_col = col_offset + c;
                int64_t     dst_pos = dst_row_start + dst_col * output_stride[1];

                output_ptr[dst_pos] = *src_ptr;
            }
        }

        col_offset += input_cols;
    }
}

spe_concat_function_def get_spe_concat_function(const uint64_t march, const size_t element_bytes) {
    (void)march;

    static const std::vector<std::tuple<size_t, spe_concat_function_def>> func_table = {
        { sizeof(int8_t), spe_concat<sizeof(int8_t)> },
    };

    for (const auto & [bytes, func] : func_table) {
        if (element_bytes == bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
