// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename in_type, typename out_type>
void spe_cast(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),    //
              MEMREF_ARGDEF_STRIDEN(out_type, out, 1),  //
              int64_t size) {
    SPE_ASSERT(in_stride_0 == sizeof(in_type));
    SPE_ASSERT(out_stride_0 == sizeof(out_type));
    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw_ptr);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw_ptr);
    for (int64_t i = 0; i < size; i++) {
        output_ptr[i] = static_cast<out_type>(input_ptr[i]);
    }
}

spe_cast_function_def get_spe_cast_function(const uint64_t         march,
                                            const std::type_info & in_type,
                                            const std::type_info & out_type) {
    static const std::vector<std::tuple<std::type_index, std::type_index, spe_cast_function_def>> func_table = {
        {
         { typeid(uint8_t), typeid(float), spe_cast<uint8_t, float> },
         { typeid(uint8_t), typeid(_spe_fp16_), spe_cast<uint8_t, _spe_fp16_> },
         { typeid(uint8_t), typeid(int32_t), spe_cast<uint8_t, int32_t> },
         { typeid(uint8_t), typeid(int64_t), spe_cast<uint8_t, int64_t> },
         { typeid(int32_t), typeid(float), spe_cast<int32_t, float> },
         { typeid(int32_t), typeid(_spe_fp16_), spe_cast<int32_t, _spe_fp16_> },
         { typeid(int32_t), typeid(uint8_t), spe_cast<int32_t, uint8_t> },
         { typeid(int32_t), typeid(int64_t), spe_cast<int32_t, int64_t> },
         { typeid(int64_t), typeid(float), spe_cast<int64_t, float> },
         { typeid(int64_t), typeid(_spe_fp16_), spe_cast<int64_t, _spe_fp16_> },
         { typeid(int64_t), typeid(uint8_t), spe_cast<int64_t, uint8_t> },
         { typeid(int64_t), typeid(int32_t), spe_cast<int64_t, int32_t> },
         { typeid(float), typeid(_spe_fp16_), spe_cast<float, _spe_fp16_> },
         { typeid(float), typeid(int32_t), spe_cast<float, int32_t> },
         { typeid(float), typeid(int64_t), spe_cast<float, int64_t> },
         { typeid(_spe_fp16_), typeid(float), spe_cast<_spe_fp16_, float> },
         { typeid(_spe_fp16_), typeid(int32_t), spe_cast<_spe_fp16_, int32_t> },
         { typeid(_spe_fp16_), typeid(int64_t), spe_cast<_spe_fp16_, int64_t> },
         }
    };

    for (const auto & [in_type_def, out_type_def, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
