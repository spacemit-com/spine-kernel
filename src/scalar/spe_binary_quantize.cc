// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
template <typename lhs_type,                                      //
          typename rhs_type,                                      //
          typename out_type,                                      //
          spe_binary_op op,                                       //
          bool          vector_scalar>
void spe_binary_quantize(MEMREF_ARGDEF_STRIDEN(uint8_t, lhs, 1),  //
                         MEMREF_ARGDEF_STRIDEN(uint8_t, rhs, 1),  //
                         MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                         int64_t lhs_size,
                         int64_t rhs_size,
                         int64_t out_size,        //
                         float   lhs_scale,
                         int32_t lhs_zero_point,  //
                         float   rhs_scale,
                         int32_t rhs_zero_point,  //
                         float   out_scale,
                         int32_t out_zero_point) {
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
        lhs_val = (lhs_val - lhs_zero_point) * lhs_scale;
        rhs_val = (rhs_val - rhs_zero_point) * rhs_scale;

        if constexpr (op == spe_binary_op::ADD) {
            out_val = lhs_val + rhs_val;
        } else if constexpr (op == spe_binary_op::SUB) {
            out_val = lhs_val - rhs_val;
        } else if constexpr (op == spe_binary_op::MUL) {
            out_val = lhs_val * rhs_val;
        } else if constexpr (op == spe_binary_op::DIV) {
            out_val = lhs_val / rhs_val;
        } else if constexpr (op == spe_binary_op::PReLU) {
            out_val = lhs_val > 0.0 ? lhs_val : lhs_val * rhs_val;
        }
        out_val    = std::nearbyintf((out_val / out_scale) + out_zero_point);
        out_val    = std::max(out_val, (double) numeric_limits_min<out_type>());
        out_val    = std::min(out_val, (double) numeric_limits_max<out_type>());
        out_ptr[i] = static_cast<out_type>(out_val);
    }
}

spe_binary_quantize_function_def get_spe_binary_quantize_function(const uint64_t         march,
                                                                  const std::type_info & lhs_type,
                                                                  const std::type_info & rhs_type,
                                                                  const std::type_info & out_type,
                                                                  const spe_binary_op    op,
                                                                  const bool             vector_scalar) {
    static const std::vector<std::tuple<std::type_index, std::type_index, std::type_index, spe_binary_op, bool,
                                        spe_binary_quantize_function_def>>
        func_table = {
            {
             // for int8_t
                // for vv
                { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::ADD, false,
                  spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, false> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::MUL, false,
                  spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, false> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::PReLU, false,
                  spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU, false> },
             // for vf
                { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::ADD, true,
                  spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, true> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::MUL, true,
                  spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, true> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::PReLU, true,
                  spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU, true> },
             // for uint8_t
                // for vv
                { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::ADD, false,
                  spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD, false> },
             { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::MUL, false,
                  spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL, false> },
             // for vf
                { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::ADD, true,
                  spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD, true> },
             { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::MUL, true,
                  spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL, true> },

             }
    };

    for (const auto & [lhs_type_def, rhs_type_def, out_type_def, op_def, vector_scalar_def, func] : func_table) {
        if (std::type_index(lhs_type) == lhs_type_def && std::type_index(rhs_type) == rhs_type_def &&
            std::type_index(out_type) == out_type_def && op == op_def && vector_scalar == vector_scalar_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
