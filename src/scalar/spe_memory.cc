// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

void spe_memcpy(void * dst, const void * src, int64_t size) {
    size_t byte_size_all = size;
    memcpy(dst, src, byte_size_all);
}

template <size_t element_bytes> void * spe_fill_n(void * dst, int64_t size, const void * val_ptr) {
    size_t elements_size_all = size;
    using data_type      = typename type_selector<element_bytes>::type;
    auto val             = ((data_type *) val_ptr)[0];
    return (std::fill_n((data_type *) dst, elements_size_all, val));
}

spe_memcpy_function_def get_spe_memcpy_function(const uint64_t march) {
    return spe_memcpy;
}

spe_fill_n_function_def get_spe_fill_n_function(const uint64_t march, const size_t element_bytes) {
    static const std::vector<std::tuple<size_t, spe_fill_n_function_def>> func_table = {
        {
         { sizeof(int8_t), spe_fill_n<sizeof(int8_t)> },
         { sizeof(int16_t), spe_fill_n<sizeof(int16_t)> },
         { sizeof(int32_t), spe_fill_n<sizeof(int32_t)> },
         { sizeof(int64_t), spe_fill_n<sizeof(int64_t)> },
         }
    };
    for (const auto & [data_type_bytes, func] : func_table) {
        if (element_bytes == data_type_bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
