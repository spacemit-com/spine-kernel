// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_memcpy_quantize_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_memcpy_quantize<int8_t>(           //
    MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
    MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
    float   in_scale,
    int32_t in_zero_point,                  //
    float   out_scale,
    int32_t out_zero_point,                 //
    int64_t size) {
    auto *      input_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *      output_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    const float scale      = in_scale / out_scale;
    _spe_memcpy_quantize_s8(input_ptr, output_ptr, size, scale, static_cast<int8_t>(in_zero_point),
                            static_cast<int8_t>(out_zero_point));
}

spe_memcpy_quantize_function_def get_spe_memcpy_quantize_function(const uint64_t         march,
                                                                  const std::type_info & data_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, spe_memcpy_quantize_function_def>> func_table = {
            {
             { typeid(int8_t), spe_memcpy_quantize<int8_t> },
             }
        };

        for (const auto & [data_type_def, func] : func_table) {
            if (std::type_index(data_type) == data_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
