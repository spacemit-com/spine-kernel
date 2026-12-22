// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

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
    SPE_ASSERT(zp_stride[0] == sizeof(out_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t i = 0; i < n; i++) {
        auto  scale_s      = reinterpret_cast<in_type *>(scale_raw)[i];
        float scale_scalar = 1.0 / (float) scale_s;
        auto  zp_scalar    = zp_raw != nullptr ? reinterpret_cast<out_type *>(zp_raw)[i] : 0;

        // actually i * c * in_stride_1 and i * c * out_stride_1
        auto * input_ptr  = reinterpret_cast<in_type *>(input_raw + i * c * sizeof(in_type));
        auto * output_ptr = reinterpret_cast<out_type *>(output_raw + i * c * sizeof(out_type));

        constexpr auto MinimumValue = numeric_limits_min<out_type>();
        constexpr auto MaximumValue = numeric_limits_max<out_type>();
        for (size_t j = 0; j < c; j++) {
            float FloatValue = std::nearbyintf(static_cast<float>(input_ptr[j]) * static_cast<float>(scale_scalar) +
                                               static_cast<float>(zp_scalar));
            FloatValue       = std::max(FloatValue, (float) MinimumValue);
            FloatValue       = std::min(FloatValue, (float) MaximumValue);
            output_ptr[j]    = static_cast<out_type>(FloatValue);
        }
    }
}

template <typename in_type, typename scale_type, typename out_type>
void spe_quantize_with_scale_type(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),        //
                                  MEMREF_ARGDEF_STRIDEN_CXX(scale_type, scale, 1),  //
                                  MEMREF_ARGDEF_STRIDEN_CXX(out_type, zp, 1),       //
                                  MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),      //
                                  int64_t n,
                                  int64_t c                                         //
) {
    // element continuous in memory
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));
    SPE_ASSERT(scale_stride[0] == sizeof(scale_type));
    SPE_ASSERT(zp_stride[0] == sizeof(out_type));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * scale_raw  = reinterpret_cast<int8_t *>(scale) + scale_offset;
    auto * zp_raw     = zp != nullptr ? reinterpret_cast<int8_t *>(zp) + zp_offset : nullptr;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    constexpr auto MinimumValue = numeric_limits_min<out_type>();
    constexpr auto MaximumValue = numeric_limits_max<out_type>();
    for (size_t i = 0; i < n; i++) {
        auto  scale_s      = reinterpret_cast<scale_type *>(scale_raw)[i];
        float scale_scalar = 1.0 / static_cast<float>(scale_s);
        auto  zp_scalar    = zp_raw != nullptr ? reinterpret_cast<out_type *>(zp_raw)[i] : 0;

        // actually i * c * in_stride_1 and i * c * out_stride_1
        auto * input_ptr  = reinterpret_cast<in_type *>(input_raw + i * c * sizeof(in_type));
        auto * output_ptr = reinterpret_cast<out_type *>(output_raw + i * c * sizeof(out_type));

        for (size_t j = 0; j < c; j++) {
            float FloatValue =
                std::nearbyintf(static_cast<float>(input_ptr[j]) * scale_scalar + static_cast<float>(zp_scalar));
            FloatValue    = std::max(FloatValue, (float) MinimumValue);
            FloatValue    = std::min(FloatValue, (float) MaximumValue);
            output_ptr[j] = static_cast<out_type>(FloatValue);
        }
    }
}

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

        for (size_t j = 0; j < c; j++) {
            output_ptr[j] = static_cast<out_type>((static_cast<float>(input_ptr[j]) - static_cast<float>(zp_scalar)) *
                                                  static_cast<float>(scale_scalar));
        }
    }
}

spe_quantize_function_def get_spe_quantize_function(const uint64_t         march,
                                                    const std::type_info & in_type,
                                                    const std::type_info & out_type) {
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
    return nullptr;
}

spe_quantize_function_def get_spe_quantize_with_scale_type_function(const uint64_t         march,
                                                                    const std::type_info & in_type,
                                                                    const std::type_info & scale_type,
                                                                    const std::type_info & out_type) {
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
    return nullptr;
}

spe_dequantize_function_def get_spe_dequantize_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type) {
    static const std::vector<std::tuple<std::type_index, std::type_index, spe_dequantize_function_def>> func_table = {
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
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
