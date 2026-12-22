// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_fill_n_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {
template <size_t element_bytes> void * spe_fill_n(void * dst, int64_t size, const void * val_ptr) {
    if constexpr (element_bytes == sizeof(int8_t)) {
        return _spe_fill_n_b1(dst, size, val_ptr);
    } else if constexpr (element_bytes == sizeof(int32_t)) {
        return _spe_fill_n_b4(dst, size, val_ptr);
    } else if constexpr (element_bytes == sizeof(int16_t)) {
        return _spe_fill_n_b2(dst, size, val_ptr);
    } else if constexpr (element_bytes == sizeof(int64_t)) {
        return _spe_fill_n_b8(dst, size, val_ptr);
    } else {
        return dst;
    }
}

spe_fill_n_function_def get_spe_fill_n_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<size_t, spe_fill_n_function_def>> func_table = {
            {
             { 1UL, spe_fill_n<1UL> },
             { 2UL, spe_fill_n<2UL> },
             { 4UL, spe_fill_n<4UL> },
             { 8UL, spe_fill_n<8UL> },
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
