// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t element_bytes>
void spe_split(void *                         input,
               int64_t                        input_offset,
               const std::array<int64_t, 2> & input_stride,
               void **                        outputs,
               const std::array<int64_t, 2> & output_stride,
               const int64_t *                split_sizes,
               int64_t                        axis,
               int64_t                        num_outputs,
               const std::array<int64_t, 2> & input_shape) {
    using data_type = typename type_selector<element_bytes>::type;

    // Handle negative axis
    if (axis < 0) axis += 2;
    SPE_ASSERT(axis >= 0 && axis < 2);
    SPE_ASSERT(num_outputs > 0);
    SPE_ASSERT(outputs != nullptr);

    // Get input pointer
    auto * input_ptr = reinterpret_cast<data_type *>(
        reinterpret_cast<int8_t *>(input) + input_offset);

    // Determine output sizes
    std::vector<int64_t> output_sizes(num_outputs);
    if (split_sizes != nullptr) {
        for (int64_t i = 0; i < num_outputs; ++i) {
            output_sizes[i] = split_sizes[i];
        }
    } else {
        int64_t split_dim_size = input_shape[axis];
        SPE_ASSERT(split_dim_size % num_outputs == 0);
        std::fill(output_sizes.begin(), output_sizes.end(), split_dim_size / num_outputs);
    }

    // For 2D tensor [rows, cols]:
    // axis=0: split rows, each output has [rows/num_outputs, cols]
    // axis=1: split cols, each output has [rows, cols/num_outputs]

    int64_t rows = input_shape[0];
    int64_t cols = input_shape[1];

    if (axis == 0) {
        // Split along rows
        int64_t output_rows = output_sizes[0];
        int64_t row_offset = 0;

        for (int64_t out_idx = 0; out_idx < num_outputs; ++out_idx) {
            auto * output_ptr = reinterpret_cast<data_type *>(outputs[out_idx]);
            int64_t current_output_rows = output_sizes[out_idx];

            for (int64_t r = 0; r < current_output_rows; ++r) {
                int64_t src_row = row_offset + r;
                int64_t dst_row = r;

                for (int64_t c = 0; c < cols; ++c) {
                    int64_t src_pos = src_row * input_stride[0] + c * input_stride[1];
                    int64_t dst_pos = dst_row * output_stride[0] + c * output_stride[1];
                    output_ptr[dst_pos] = input_ptr[src_pos];
                }
            }
            row_offset += current_output_rows;
        }
    } else {
        // axis == 1, split along cols (dim1 is the continuous dimension)
        int64_t output_cols = output_sizes[0];
        int64_t col_offset = 0;

        for (int64_t out_idx = 0; out_idx < num_outputs; ++out_idx) {
            auto * output_ptr = reinterpret_cast<data_type *>(outputs[out_idx]);
            int64_t current_output_cols = output_sizes[out_idx];

            for (int64_t r = 0; r < rows; ++r) {
                int64_t src_row_start = r * input_stride[0];
                int64_t dst_row_start = r * output_stride[0];

                for (int64_t c = 0; c < current_output_cols; ++c) {
                    int64_t src_col = col_offset + c;
                    int64_t dst_col = c;
                    int64_t src_pos = src_row_start + src_col * input_stride[1];
                    int64_t dst_pos = dst_row_start + dst_col * output_stride[1];
                    output_ptr[dst_pos] = input_ptr[src_pos];
                }
            }
            col_offset += current_output_cols;
        }
    }
}

spe_split_function_def get_spe_split_function(const uint64_t march, const size_t element_bytes) {
    (void)march;

    static const std::vector<std::tuple<size_t, spe_split_function_def>> func_table = {
        {
         { sizeof(int8_t), spe_split<sizeof(int8_t)> },
         }
    };

    for (const auto & [bytes, func] : func_table) {
        if (element_bytes == bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
