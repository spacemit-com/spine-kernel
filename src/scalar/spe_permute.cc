// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t element_bytes>
void spe_permute(                                //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),  //
    STATIC_RANGE_ARGS(in_size, 2),
    void * cache_buffer) {
    size_t in_size_0 = in_size[0];
    size_t in_size_1 = in_size[1];

    size_t in_stride_0 = in_stride[0];
    size_t in_stride_1 = in_stride[1];

    size_t out_stride_0 = out_stride[0];
    size_t out_stride_1 = out_stride[1];

    int8_t * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t i = 0; i < in_size_0; i++, out_ptr += out_stride[1], in_ptr += in_stride[0]) {
        if constexpr (sizeof(int8_t) == element_bytes) {
            auto * input_data = reinterpret_cast<int8_t *>(in_ptr);
            for (int64_t j = 0; j < in_size_1; j++) {
                auto * output_data = reinterpret_cast<int8_t *>(out_ptr + j * out_stride[0]);
                *output_data       = input_data[j];
            }
        } else if constexpr (sizeof(int16_t) == element_bytes) {
            auto * input_data = reinterpret_cast<int16_t *>(in_ptr);
            for (int64_t j = 0; j < in_size_1; j++) {
                auto * output_data = reinterpret_cast<int16_t *>(out_ptr + j * out_stride[0]);
                *output_data       = input_data[j];
            }
        } else if constexpr (sizeof(int32_t) == element_bytes) {
            auto * input_data = reinterpret_cast<int32_t *>(in_ptr);
            for (int64_t j = 0; j < in_size_1; j++) {
                auto * output_data = reinterpret_cast<int32_t *>(out_ptr + j * out_stride[0]);
                *output_data       = input_data[j];
            }
        } else if constexpr (sizeof(int64_t) == element_bytes) {
            auto * input_data = reinterpret_cast<int64_t *>(in_ptr);
            for (int64_t j = 0; j < in_size_1; j++) {
                auto * output_data = reinterpret_cast<int64_t *>(out_ptr + j * out_stride[0]);
                *output_data       = input_data[j];
            }
        }
    }
}

spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes) {
    static const std::vector<std::tuple<size_t, spe_permute_function_def>> func_table = {
        { { 1UL, spe_permute<1UL> }, { 2UL, spe_permute<2UL> }, { 4UL, spe_permute<4UL> }, { 8UL, spe_permute<8UL> } }
    };
    for (const auto & [data_type_bytes, func] : func_table) {
        if (element_bytes == data_type_bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
