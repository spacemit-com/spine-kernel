// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op>
void spe_binary_2d(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 1),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t n,
                   int64_t c) {
    static_assert(op == spe_binary_op::PReLU, "binary_2d currently only supports PReLU");
    SPE_ASSERT(n > 0 && c > 0);
    SPE_ASSERT(lhs_stride[1] == sizeof(lhs_type));
    SPE_ASSERT(rhs_stride[0] == sizeof(rhs_type));
    SPE_ASSERT(out_stride[1] == sizeof(out_type));

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        auto * lhs_row = lhs_raw + ni * lhs_stride[0];
        auto * out_row = out_raw + ni * out_stride[0];
        spe_binary<lhs_type, rhs_type, out_type, op, false>(lhs_row, 0, lhs_stride[1], rhs_raw, 0, rhs_stride[0],
                                                            out_row, 0, out_stride[1], c, c, c);
    }
}

spe_binary_2d_function_def get_spe_binary_2d_function(const uint64_t         march,
                                                      const std::type_info & lhs_type,
                                                      const std::type_info & rhs_type,
                                                      const std::type_info & out_type,
                                                      const spe_binary_op    op) {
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

}  // namespace mlir::speir::spekernel::scalar
