// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_dequantize_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, typename out_type>
void spe_dequantize(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(out_type, scale, 1),
                    MEMREF_ARGDEF_STRIDEN_CXX(in_type, zp, 1),
                    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                    int64_t n,
                    int64_t c) {
    // element continuous in memory
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(zp_stride[0] == sizeof(in_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t i = 0; i < n; i++) {
        auto scale_scalar = reinterpret_cast<out_type *>(scale_raw)[i];
        auto zp_scalar    = zp_raw != nullptr ? reinterpret_cast<in_type *>(zp_raw)[i] : 0;
        auto zp_f32       = static_cast<float>(zp_scalar) * static_cast<float>(scale_scalar);

        // actually i * c * in_stride_1 and i * c * out_stride_1
        auto * input_ptr  = reinterpret_cast<in_type *>(input_raw + i * c * sizeof(in_type));
        auto * output_ptr = reinterpret_cast<out_type *>(output_raw + i * c * sizeof(out_type));

        auto c_temp = c;
        for (int64_t vl; c_temp > 0; c_temp -= vl, input_ptr += vl, output_ptr += vl) {
            if constexpr (std::is_same<out_type, float>::value) {
                if constexpr (std::is_same<in_type, int8_t>::value) {
                    _spe_dequantize_s8_to_f32(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_scalar);
                } else if constexpr (std::is_same<in_type, uint8_t>::value) {
                    _spe_dequantize_u8_to_f32(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_scalar);
                } else if constexpr (std::is_same<in_type, int16_t>::value) {
                    _spe_dequantize_s16_to_f32(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_f32);
                } else if constexpr (std::is_same<in_type, int32_t>::value) {
                    _spe_dequantize_s32_to_f32(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_f32);
                } else {
                    throw std::invalid_argument("in_type not implemented");
                }
            } else {
                throw std::invalid_argument("out_type not implemented");
            }
        }
    }
}

template <>
void spe_dequantize<int8_t, _spe_fp16_>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                                        MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, scale, 1),
                                        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, zp, 1),
                                        MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
                                        int64_t n,
                                        int64_t c) {
    using in_type  = int8_t;
    using out_type = _spe_fp16_;
    // element continuous in memory
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(zp_stride[0] == sizeof(in_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw);
    _spe_dequantize_s8_to_f16(n, c, input_ptr, output_ptr, scale_raw, zp_raw);
}

template <>
void spe_dequantize<uint8_t, _spe_fp16_>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                                         MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, scale, 1),
                                         MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, zp, 1),
                                         MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
                                         int64_t n,
                                         int64_t c) {
    using in_type  = uint8_t;
    using out_type = _spe_fp16_;
    // element continuous in memory
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(zp_stride[0] == sizeof(in_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw);
    _spe_dequantize_u8_to_f16(n, c, input_ptr, output_ptr, scale_raw, zp_raw);
}

spe_dequantize_function_def get_spe_dequantize_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, spe_dequantize_function_def>>
            func_table = {
                {
                 // for float
                    { typeid(int16_t), typeid(float), spe_dequantize<int16_t, float> },
                 { typeid(int32_t), typeid(float), spe_dequantize<int32_t, float> },
                 { typeid(uint8_t), typeid(float), spe_dequantize<uint8_t, float> },
                 { typeid(int8_t), typeid(float), spe_dequantize<int8_t, float> },
                 // for _spe_fp16_
                    { typeid(uint8_t), typeid(_spe_fp16_), spe_dequantize<uint8_t, _spe_fp16_> },
                 { typeid(int8_t), typeid(_spe_fp16_), spe_dequantize<int8_t, _spe_fp16_> },

                 }
        };

        for (const auto & [in_type_def, out_type_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
