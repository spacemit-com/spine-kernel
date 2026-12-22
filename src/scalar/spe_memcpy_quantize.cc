// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename in_type>
void spe_memcpy_quantize(                    //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),   //
    MEMREF_ARGDEF_STRIDEN(in_type, out, 1),  //
    float   in_scale,
    int32_t in_zero_point,                   //
    float   out_scale,
    int32_t out_zero_point,                  //
    int64_t size) {
    in_type * input_ptr  = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(in) + in_offset);
    in_type * output_ptr = reinterpret_cast<in_type *>(reinterpret_cast<int8_t *>(out) + out_offset);

    constexpr float out_max = numeric_limits_max<in_type>();
    constexpr float out_min = numeric_limits_min<in_type>();
    const float     scale   = in_scale / out_scale;

    for (int64_t i = 0; i < size; i++, input_ptr++, output_ptr++) {
        const float scaled  = (static_cast<float>(*input_ptr) - in_zero_point) * scale;
        const float shifted = std::nearbyintf(scaled) + out_zero_point;
        *output_ptr         = static_cast<in_type>(std::clamp(shifted, out_min, out_max));
    }
}

spe_memcpy_quantize_function_def get_spe_memcpy_quantize_function(const uint64_t         march,
                                                                  const std::type_info & data_type) {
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
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
