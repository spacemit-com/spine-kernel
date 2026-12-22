// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_split_inner_kernel.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_split<1>(void *                         input,
                  int64_t                        input_offset,
                  const std::array<int64_t, 2> & input_stride,
                  void **                        outputs,
                  const std::array<int64_t, 2> & output_stride,
                  const int64_t *                split_sizes,
                  int64_t                        axis,
                  int64_t                        num_outputs,
                  const std::array<int64_t, 2> & input_shape) {

    SPE_ASSERT(axis == 1);
    SPE_ASSERT(num_outputs == 2);
    SPE_ASSERT(outputs != nullptr);
    SPE_ASSERT(outputs[0] != nullptr);
    SPE_ASSERT(outputs[1] != nullptr);

    int64_t rows = input_shape[0];
    int64_t cols = input_shape[1];
    
    SPE_ASSERT(cols % 2 == 0);

    auto * input_ptr = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * output0_ptr = reinterpret_cast<int8_t *>(outputs[0]);
    auto * output1_ptr = reinterpret_cast<int8_t *>(outputs[1]);
    int64_t in_stride_0  = input_stride[0];
    int64_t in_stride_1  = input_stride[1];
    int64_t out_stride_0 = output_stride[0];
    int64_t out_stride_1 = output_stride[1];

    if (rows % 32 == 0 &&  cols == 32) {
        _spe_split_x8_c32(input_ptr, rows, output0_ptr, output1_ptr);
        return;
    }
    if (rows % 16 == 0 && cols == 64) {
        _spe_split_x8_c64(input_ptr, rows, output0_ptr, output1_ptr);
        return;
    }

    int64_t split_size = cols / 2;

    for (int64_t r = 0; r < rows; ++r) {
        int8_t * src_row = input_ptr + r * in_stride_0;
        int8_t * dst0_row = output0_ptr + r * out_stride_0;
        int8_t * dst1_row = output1_ptr + r * out_stride_0;

        for (int64_t c = 0; c < split_size; ++c) {
            dst0_row[c * out_stride_1] = src_row[c * in_stride_1];
        }

        int8_t * src_row_second = src_row + split_size * in_stride_1;
        for (int64_t c = 0; c < split_size; ++c) {
            dst1_row[c * out_stride_1] = src_row_second[c * in_stride_1];
        }
    }
}

spe_split_function_def get_spe_split_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    static const std::vector<std::tuple<size_t, spe_split_function_def>> func_table = {
        {
         { 1UL, spe_split<1> },
         }
    };

    for (const auto & [bytes, func] : func_table) {
        if (element_bytes == bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
