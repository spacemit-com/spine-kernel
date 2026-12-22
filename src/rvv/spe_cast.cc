// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_cast_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, typename out_type>
void spe_cast(MEMREF_ARGDEF_STRIDEN(in_type,  in,  1),
              MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
              int64_t size) {
    SPE_ASSERT(in_stride_0  == sizeof(in_type));
    SPE_ASSERT(out_stride_0 == sizeof(out_type));
    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * input_ptr  = reinterpret_cast<in_type *>(input_raw_ptr);
    auto * output_ptr = reinterpret_cast<out_type *>(output_raw_ptr);
    for (int64_t i = 0; i < size; i++) {
        output_ptr[i] = static_cast<out_type>(input_ptr[i]);
    }
}

template <>
void spe_cast<float, _spe_fp16_>(MEMREF_ARGDEF_STRIDEN(float, in, 1),
                                 MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),
                                 int64_t size) {
    SPE_ASSERT(size >= 0);
    SPE_ASSERT(in_stride_0 == sizeof(float));
    SPE_ASSERT(out_stride_0 == sizeof(_spe_fp16_));
    if (size == 0) {
        return;
    }
    const auto * input_raw_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output_raw_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_cast_f32_f16(size, input_raw_ptr, output_raw_ptr);
}

template <>
void spe_cast<_spe_fp16_, float>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),
                                 MEMREF_ARGDEF_STRIDEN(float, out, 1),
                                 int64_t size) {
    SPE_ASSERT(size >= 0);
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == sizeof(float));
    if (size == 0) {
        return;
    }
    const auto * input_raw_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output_raw_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_cast_f16_f32(size, input_raw_ptr, output_raw_ptr);
}

spe_cast_function_def get_spe_cast_function(const uint64_t         march,
                                            const std::type_info & in_type,
                                            const std::type_info & out_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }

    struct dispatch_entry_t {
        std::type_index       in_type;
        std::type_index       out_type;
        spe_cast_function_def func;
    };

    // clang-format off
    static const std::vector<dispatch_entry_t> func_table = {
        { typeid(uint8_t),    typeid(float),      spe_cast<uint8_t,    float>      },
        { typeid(uint8_t),    typeid(_spe_fp16_), spe_cast<uint8_t,    _spe_fp16_> },
        { typeid(uint8_t),    typeid(int32_t),    spe_cast<uint8_t,    int32_t>    },
        { typeid(uint8_t),    typeid(int64_t),    spe_cast<uint8_t,    int64_t>    },
        { typeid(int32_t),    typeid(float),      spe_cast<int32_t,    float>      },
        { typeid(int32_t),    typeid(uint8_t),    spe_cast<int32_t,    uint8_t>    },
        { typeid(int32_t),    typeid(int64_t),    spe_cast<int32_t,    int64_t>    },
        { typeid(int64_t),    typeid(float),      spe_cast<int64_t,    float>      },
        { typeid(int64_t),    typeid(uint8_t),    spe_cast<int64_t,    uint8_t>    },
        { typeid(int64_t),    typeid(int32_t),    spe_cast<int64_t,    int32_t>    },
        { typeid(float),      typeid(_spe_fp16_), spe_cast<float,      _spe_fp16_> },
        { typeid(float),      typeid(int32_t),    spe_cast<float,      int32_t>    },
        { typeid(float),      typeid(int64_t),    spe_cast<float,      int64_t>    },
        { typeid(_spe_fp16_), typeid(float),      spe_cast<_spe_fp16_, float>      },
        { typeid(_spe_fp16_), typeid(int32_t),    spe_cast<_spe_fp16_, int32_t>    },
        { typeid(_spe_fp16_), typeid(int64_t),    spe_cast<_spe_fp16_, int64_t>    },
    };
    // clang-format on

    const std::type_index in_type_index(in_type);
    const std::type_index out_type_index(out_type);

    for (const auto & entry : func_table) {
        if (entry.in_type == in_type_index && entry.out_type == out_type_index) {
            return entry.func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
