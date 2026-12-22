// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op, bool vector_scalar>
void spe_binary(MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
                MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
                MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
                int64_t lhs_size,
                int64_t rhs_size,
                int64_t out_size) {
    auto * lhs_ptr = reinterpret_cast<lhs_type *>((intptr_t) lhs + lhs_offset);
    auto * rhs_ptr = reinterpret_cast<rhs_type *>((intptr_t) rhs + rhs_offset);
    auto * out_ptr = reinterpret_cast<out_type *>((intptr_t) out + out_offset);
    for (int64_t i = 0; i < out_size; i++) {
        double out_val, lhs_val, rhs_val;
        if constexpr (vector_scalar) {
            lhs_val = lhs_size == 1 ? static_cast<double>(lhs_ptr[0]) : static_cast<double>(lhs_ptr[i]);
            rhs_val = rhs_size == 1 ? static_cast<double>(rhs_ptr[0]) : static_cast<double>(rhs_ptr[i]);
        } else {
            lhs_val = static_cast<double>(lhs_ptr[i]);
            rhs_val = static_cast<double>(rhs_ptr[i]);
        }

        out_val = static_cast<double>(out_ptr[i]);
        if constexpr (op == spe_binary_op::ADD) {
            out_val = lhs_val + rhs_val;
        } else if constexpr (op == spe_binary_op::SUB) {
            out_val = lhs_val - rhs_val;
        } else if constexpr (op == spe_binary_op::MUL) {
            out_val = lhs_val * rhs_val;
        } else if constexpr (op == spe_binary_op::DIV) {
            out_val = lhs_val / rhs_val;
        } else if constexpr (op == spe_binary_op::MUL_ADD) {
            out_val = lhs_val * rhs_val + out_val;
        } else if constexpr (op == spe_binary_op::POW) {
            out_val = std::pow(lhs_val, rhs_val);
        } else if constexpr (op == spe_binary_op::PReLU) {
            // lhs is the data, rhs is the slope (per-element for vv, scalar for vf).
            out_val = (lhs_val > 0.0) ? lhs_val : lhs_val * rhs_val;
        }
        out_ptr[i] = static_cast<out_type>(out_val);
    }
}

// clang-format off
#define BINARY_FUNC_DEF(IN_TYPE, OUT_TYPE, VECTOR_SCALAR)                                                     \
    { typeid(IN_TYPE), typeid(IN_TYPE), typeid(OUT_TYPE), spe_binary_op::ADD, VECTOR_SCALAR,                  \
      spe_binary<IN_TYPE, IN_TYPE, OUT_TYPE, spe_binary_op::ADD, VECTOR_SCALAR> },                            \
    { typeid(IN_TYPE), typeid(IN_TYPE), typeid(OUT_TYPE), spe_binary_op::SUB, VECTOR_SCALAR,                  \
      spe_binary<IN_TYPE, IN_TYPE, OUT_TYPE, spe_binary_op::SUB, VECTOR_SCALAR> },                            \
    { typeid(IN_TYPE), typeid(IN_TYPE), typeid(OUT_TYPE), spe_binary_op::MUL, VECTOR_SCALAR,                  \
      spe_binary<IN_TYPE, IN_TYPE, OUT_TYPE, spe_binary_op::MUL, VECTOR_SCALAR> },                            \
    { typeid(IN_TYPE), typeid(IN_TYPE), typeid(OUT_TYPE), spe_binary_op::DIV, VECTOR_SCALAR,                  \
      spe_binary<IN_TYPE, IN_TYPE, OUT_TYPE, spe_binary_op::DIV, VECTOR_SCALAR> },                            \
    { typeid(IN_TYPE), typeid(IN_TYPE), typeid(OUT_TYPE), spe_binary_op::MUL_ADD, VECTOR_SCALAR,              \
      spe_binary<IN_TYPE, IN_TYPE, OUT_TYPE, spe_binary_op::MUL_ADD, VECTOR_SCALAR> },                        \
    { typeid(IN_TYPE), typeid(IN_TYPE), typeid(OUT_TYPE), spe_binary_op::POW, VECTOR_SCALAR,                  \
      spe_binary<IN_TYPE, IN_TYPE, OUT_TYPE, spe_binary_op::POW, VECTOR_SCALAR> },

// clang-format on

spe_binary_function_def get_spe_binary_function(const uint64_t         march,
                                                const std::type_info & lhs_type,
                                                const std::type_info & rhs_type,
                                                const std::type_info & out_type,
                                                const spe_binary_op    op,
                                                const bool             vector_scalar) {
    struct binary_dispatch_entry_t {
        std::type_index         lhs_type;
        std::type_index         rhs_type;
        std::type_index         out_type;
        spe_binary_op           op;
        bool                    vector_scalar;
        spe_binary_function_def func;
    };

    // clang-format off
    static const std::vector<binary_dispatch_entry_t> func_table = {
        BINARY_FUNC_DEF(float, float, false)
        BINARY_FUNC_DEF(float, float, true)
        BINARY_FUNC_DEF(float, _spe_fp16_, false)
        BINARY_FUNC_DEF(float, _spe_fp16_, true)
        BINARY_FUNC_DEF(_spe_fp16_, _spe_fp16_, false)
        BINARY_FUNC_DEF(_spe_fp16_, _spe_fp16_, true)
        BINARY_FUNC_DEF(_spe_fp16_, float, false)
        BINARY_FUNC_DEF(_spe_fp16_, float, true)
        BINARY_FUNC_DEF(int64_t, int64_t, false)
        BINARY_FUNC_DEF(int64_t, int64_t, true)
        BINARY_FUNC_DEF(int32_t, int32_t, false)
        BINARY_FUNC_DEF(int32_t, int32_t, true)
        { typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU, false,
          spe_binary<float, float, float, spe_binary_op::PReLU, false> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU, true,
          spe_binary<float, float, float, spe_binary_op::PReLU, true> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::PReLU, false,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU, false> },
          
        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::PReLU, true,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU, true> },
    };
    // clang-format on

    const std::type_index lhs_type_index(lhs_type);
    const std::type_index rhs_type_index(rhs_type);
    const std::type_index out_type_index(out_type);

    for (const auto & entry : func_table) {
        if (entry.lhs_type == lhs_type_index && entry.rhs_type == rhs_type_index && entry.out_type == out_type_index &&
            entry.op == op && entry.vector_scalar == vector_scalar) {
            return entry.func;
        }
    }
    return nullptr;
}

#undef BINARY_FUNC_DEF

}  // namespace mlir::speir::spekernel::scalar
