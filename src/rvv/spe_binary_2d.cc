// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_binary_2d_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_binary_2d<float, float, float, spe_binary_op::PReLU>(MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),
                                                              MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 1),
                                                              MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
                                                              int64_t n,
                                                              int64_t c) {
    SPE_ASSERT(n > 0 && c > 0);
    SPE_ASSERT(lhs_stride[1] == sizeof(float));
    SPE_ASSERT(rhs_stride[0] == sizeof(float));
    SPE_ASSERT(out_stride[1] == sizeof(float));

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_2d_f32f32f32_prelu(n, c, lhs_raw, lhs_stride[0], rhs_raw, out_raw, out_stride[0]);
}

template <>
void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU>(
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 1),
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
    int64_t n,
    int64_t c) {
    SPE_ASSERT(n > 0 && c > 0);
    SPE_ASSERT(lhs_stride[1] == sizeof(_spe_fp16_));
    SPE_ASSERT(rhs_stride[0] == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride[1] == sizeof(_spe_fp16_));

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_2d_f16f16f16_prelu(n, c, lhs_raw, lhs_stride[0], rhs_raw, out_raw, out_stride[0]);
}

spe_binary_2d_function_def get_spe_binary_2d_function(const uint64_t         march,
                                                      const std::type_info & lhs_type,
                                                      const std::type_info & rhs_type,
                                                      const std::type_info & out_type,
                                                      const spe_binary_op    op) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }

    struct binary_2d_dispatch_entry_t {
        std::type_index            lhs_type;
        std::type_index            rhs_type;
        std::type_index            out_type;
        spe_binary_op              op;
        spe_binary_2d_function_def func;
    };

    // clang-format off
    static const std::vector<binary_2d_dispatch_entry_t> func_table = {
        { typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU,
          spe_binary_2d<float, float, float, spe_binary_op::PReLU> },
          
        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::PReLU,
          spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU> },
    };
    // clang-format on

    const std::type_index lhs_type_index(lhs_type);
    const std::type_index rhs_type_index(rhs_type);
    const std::type_index out_type_index(out_type);

    for (const auto & entry : func_table) {
        if (entry.lhs_type == lhs_type_index && entry.rhs_type == rhs_type_index && entry.out_type == out_type_index &&
            entry.op == op) {
            return entry.func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
