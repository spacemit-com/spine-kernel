// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_quantize_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, typename out_type>
void spe_quantize(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),     //
                  MEMREF_ARGDEF_STRIDEN_CXX(in_type, scale, 1),  //
                  MEMREF_ARGDEF_STRIDEN_CXX(out_type, zp, 1),    //
                  MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),   //
                  int64_t n,
                  int64_t c                                      //
) {
    // element continuous in memory
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(scale_stride[0] == sizeof(in_type));
    SPE_ASSERT(zp_stride[0] == sizeof(out_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t i = 0; i < n; i++) {
        auto  scale_s      = reinterpret_cast<in_type *>(scale_raw)[i];
        float scale_scalar = 1.0 / scale_s;
        auto  zp_scalar    = zp_raw != nullptr ? reinterpret_cast<out_type *>(zp_raw)[i] : 0;

        // actually i * c * in_stride_1 and i * c * out_stride_1
        auto * input_ptr  = reinterpret_cast<in_type *>(input_raw + i * c * sizeof(in_type));
        auto * output_ptr = reinterpret_cast<out_type *>(output_raw + i * c * sizeof(out_type));

        auto c_temp = c;
        for (int64_t vl; c_temp > 0; c_temp -= vl, input_ptr += vl, output_ptr += vl) {
            if constexpr (std::is_same<in_type, float>::value) {
                if constexpr (std::is_same<out_type, int8_t>::value) {
                    _spe_quantize_f32_to_s8(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_scalar);
                } else if constexpr (std::is_same<out_type, uint8_t>::value) {
                    _spe_quantize_f32_to_u8(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_scalar);
                } else if constexpr (std::is_same<out_type, int16_t>::value) {
                    _spe_quantize_f32_to_s16(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_scalar);
                } else if constexpr (std::is_same<out_type, int32_t>::value) {
                    _spe_quantize_f32_to_s32(vl, c_temp, input_ptr, output_ptr, scale_scalar, zp_scalar);
                } else {
                    throw std::invalid_argument("out_type not implemented");
                }
            } else {
                throw std::invalid_argument("in_type not implemented");
            }
        }
    }
}

template <>
void spe_quantize<_spe_fp16_, uint8_t>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),     //
                                       MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, scale, 1),  //
                                       MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, zp, 1),        //
                                       MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),       //
                                       int64_t n,
                                       int64_t c                                         //
) {
    using in_type  = _spe_fp16_;
    using out_type = uint8_t;

    // element continuous in memory
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(scale_stride[0] == sizeof(in_type));
    SPE_ASSERT(zp_stride[0] == sizeof(out_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw);
    _spe_quantize_f16_to_u8(n, c, input_ptr, output_ptr, scale_raw, zp_raw);
}

template <>
void spe_quantize<_spe_fp16_, int8_t>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),     //
                                      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, scale, 1),  //
                                      MEMREF_ARGDEF_STRIDEN_CXX(int8_t, zp, 1),         //
                                      MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),        //
                                      int64_t n,
                                      int64_t c                                         //
) {
    using in_type  = _spe_fp16_;
    using out_type = int8_t;

    // element continuous in memory
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(scale_stride[0] == sizeof(in_type));
    SPE_ASSERT(zp_stride[0] == sizeof(out_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw);
    _spe_quantize_f16_to_s8(n, c, input_ptr, output_ptr, scale_raw, zp_raw);
}

template <typename in_type, typename scale_type, typename out_type>
void spe_quantize_with_scale_type(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),        //
                                  MEMREF_ARGDEF_STRIDEN_CXX(scale_type, scale, 1),  //
                                  MEMREF_ARGDEF_STRIDEN_CXX(out_type, zp, 1),       //
                                  MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),      //
                                  int64_t n,
                                  int64_t c                                         //
) {
    throw std::invalid_argument("in_type/scale_type/out_type not implemented");
}

template <>
void spe_quantize_with_scale_type<_spe_fp16_, float, uint8_t>(
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(float, scale, 1),    //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, zp, 1),     //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),    //
    int64_t n,
    int64_t c                                      //
) {
    using in_type    = _spe_fp16_;
    using scale_type = float;
    using out_type   = uint8_t;

    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(scale_stride[0] == sizeof(scale_type));
    SPE_ASSERT(zp_stride[0] == sizeof(out_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw);
    _spe_quantize_f16_f32scale_to_u8(n, c, input_ptr, output_ptr, reinterpret_cast<const float *>(scale_raw), zp_raw);
}

template <>
void spe_quantize_with_scale_type<_spe_fp16_, float, int8_t>(
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(float, scale, 1),    //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, zp, 1),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),     //
    int64_t n,
    int64_t c                                      //
) {
    using in_type    = _spe_fp16_;
    using scale_type = float;
    using out_type   = int8_t;

    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(scale_stride[0] == sizeof(scale_type));
    SPE_ASSERT(zp_stride[0] == sizeof(out_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw);
    _spe_quantize_f16_f32scale_to_s8(n, c, input_ptr, output_ptr, reinterpret_cast<const float *>(scale_raw), zp_raw);
}

spe_quantize_function_def get_spe_quantize_function(const uint64_t         march,
                                                    const std::type_info & in_type,
                                                    const std::type_info & out_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, spe_quantize_function_def>> func_table = {
            {
             // for float
                { typeid(float), typeid(int16_t), spe_quantize<float, int16_t> },
             { typeid(float), typeid(int32_t), spe_quantize<float, int32_t> },
             { typeid(float), typeid(uint8_t), spe_quantize<float, uint8_t> },
             { typeid(float), typeid(int8_t), spe_quantize<float, int8_t> },
             // for _spe_fp16_
                { typeid(_spe_fp16_), typeid(uint8_t), spe_quantize<_spe_fp16_, uint8_t> },
             { typeid(_spe_fp16_), typeid(int8_t), spe_quantize<_spe_fp16_, int8_t> },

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

spe_quantize_function_def get_spe_quantize_with_scale_type_function(const uint64_t         march,
                                                                    const std::type_info & in_type,
                                                                    const std::type_info & scale_type,
                                                                    const std::type_info & out_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, std::type_index, spe_quantize_function_def>>
            func_table = {
                { typeid(_spe_fp16_), typeid(float), typeid(uint8_t),
                  spe_quantize_with_scale_type<_spe_fp16_, float, uint8_t> },
                { typeid(_spe_fp16_), typeid(float), typeid(int8_t),
                  spe_quantize_with_scale_type<_spe_fp16_, float, int8_t> },
            };

        for (const auto & [in_type_def, scale_type_def, out_type_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(scale_type) == scale_type_def &&
                std::type_index(out_type) == out_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
