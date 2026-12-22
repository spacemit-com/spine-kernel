// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_memcpy2d_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <size_t element_bytes>
void spe_memcpy2d(void *  in,
                  int64_t in_offset,
                  int64_t in_stride_0,
                  void *  out,
                  int64_t out_offset,
                  int64_t out_stride_0,
                  int64_t n,
                  int64_t c) {
    auto * input_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   copy_size  = c * element_bytes;
    _spe_memcpy2d(input_ptr, in_stride_0, output_ptr, out_stride_0, n, copy_size);
}

spe_memcpy2d_function_def get_spe_memcpy2d_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<size_t, spe_memcpy2d_function_def>> func_table = {
            {
             { 1UL, spe_memcpy2d<1UL> },
             { 2UL, spe_memcpy2d<2UL> },
             { 4UL, spe_memcpy2d<4UL> },
             { 8UL, spe_memcpy2d<8UL> },
             }
        };
        for (const auto & [data_type_bytes, func] : func_table) {
            if (element_bytes == data_type_bytes) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
