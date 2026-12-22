// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_memcpy2d_quantize_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type>
void spe_memcpy2d_quantize(                  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),   //
    MEMREF_ARGDEF_STRIDEN(in_type, out, 1),  //
    float   in_scale,
    int32_t in_zero_point,                   //
    float   out_scale,
    int32_t out_zero_point,                  //
    int64_t n,
    int64_t c) {
    auto *      input_ptr  = reinterpret_cast<in_type *>(in) + in_offset;
    auto *      output_ptr = reinterpret_cast<in_type *>(out) + out_offset;
    const float scale      = in_scale / out_scale;
    const auto  in_zp      = static_cast<in_type>(in_zero_point);
    const auto  out_zp     = static_cast<in_type>(out_zero_point);

    if constexpr (std::is_same<in_type, int8_t>::value) {
        _spe_memcpy2d_quantize_s8(input_ptr, in_stride_0, output_ptr, out_stride_0, n, c, scale, in_zp, out_zp);
    } else if constexpr (std::is_same<in_type, uint8_t>::value) {
        for (int64_t i = 0; i < n; i++, input_ptr += in_stride_0, output_ptr += out_stride_0) {
            _spe_memcpy2d_quantize_u8(input_ptr, output_ptr, c, scale, in_zp, out_zp);
        }
    } else {
        throw std::invalid_argument("out_type not implemented");
    }
}

spe_memcpy2d_quantize_function_def get_spe_memcpy2d_quantize_function(const uint64_t         march,
                                                                      const std::type_info & data_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, spe_memcpy2d_quantize_function_def>> func_table = {
            {
             { typeid(uint8_t), spe_memcpy2d_quantize<uint8_t> },
             { typeid(int8_t), spe_memcpy2d_quantize<int8_t> },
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
