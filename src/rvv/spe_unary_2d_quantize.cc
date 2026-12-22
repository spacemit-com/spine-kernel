// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_unary_2d_quantize_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::PReLU>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                                                                MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                int64_t n,
                                                                int64_t c,
                                                                void *  config,
                                                                QUANTIZE_ARGDEF(int8_t, in),
                                                                QUANTIZE_ARGDEF(int8_t, out)) {
    auto *         in_ptr   = reinterpret_cast<int8_t *>(reinterpret_cast<intptr_t>(in) + in_offset);
    auto *         out_ptr  = reinterpret_cast<int8_t *>(reinterpret_cast<intptr_t>(out) + out_offset);
    constexpr auto MinValue = numeric_limits_min<int8_t>();
    constexpr auto MaxValue = numeric_limits_max<int8_t>();

    // Extract alpha for PReLU
    const float * alpha = nullptr;
    if (config != nullptr) {
        const auto * cfg          = reinterpret_cast<const spe_unary_config *>(config);
        int64_t      alpha_offset = cfg->parameters.PReLU.channel_offset;
        alpha = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(cfg->parameters.PReLU.alpha) +
                                                alpha_offset);
    }

    spe_unary_2d_quantize_prelu_s8s8_generic(in_ptr, out_ptr, alpha, n, c, in_zero_point, out_zero_point, in_scale,
                                             out_scale, in_stride[0], out_stride[0]);
}

spe_unary_2d_quantize_function_def get_spe_unary_2d_quantize_function(const uint64_t         march,
                                                                      const std::type_info & in_type,
                                                                      const std::type_info & out_type,
                                                                      const spe_unary_op     op) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<
            std::tuple<std::type_index, std::type_index, spe_unary_op, spe_unary_2d_quantize_function_def>>
            func_table = {
                // for int8_t
                { typeid(int8_t), typeid(int8_t), spe_unary_op::PReLU,
                 spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::PReLU> },
        };

        for (const auto & [in_type_def, out_type_def, op_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def && op == op_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
