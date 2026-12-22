/// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary_2d_quantize(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                           MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                           int64_t n,
                           int64_t c,
                           void *  config,
                           QUANTIZE_ARGDEF(in_type, in),
                           QUANTIZE_ARGDEF(out_type, out)) {
    auto *         in_ptr   = reinterpret_cast<in_type *>(reinterpret_cast<intptr_t>(in) + in_offset);
    auto *         out_ptr  = reinterpret_cast<out_type *>(reinterpret_cast<intptr_t>(out) + out_offset);
    constexpr auto MinValue = numeric_limits_min<out_type>();
    constexpr auto MaxValue = numeric_limits_max<out_type>();

    // Extract alpha for PReLU
    const float * alpha = nullptr;
    if constexpr (op == spe_unary_op::PReLU) {
        if (config != nullptr) {
            const auto * cfg          = reinterpret_cast<const spe_unary_config *>(config);
            int64_t      alpha_offset = cfg->parameters.PReLU.channel_offset;
            alpha = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(cfg->parameters.PReLU.alpha) +
                                                    alpha_offset);
        }
    }

    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ci = 0; ci < c; ++ci) {
            // Dequantize input
            int64_t in_idx = ni * in_stride[0] + ci * in_stride[1];
            float   in_val = (static_cast<float>(in_ptr[in_idx]) - in_zero_point) * in_scale;

            // Apply activation
            float out_val;
            if constexpr (op == spe_unary_op::PReLU) {
                float alpha_val = (alpha != nullptr) ? alpha[ci] : 0.0f;
                out_val         = (in_val > 0.0f) ? in_val : (alpha_val * in_val);
            }

            // Requantize
            out_val = std::nearbyintf((out_val / out_scale) + out_zero_point);
            out_val = std::max(out_val, static_cast<float>(MinValue));
            out_val = std::min(out_val, static_cast<float>(MaxValue));

            int64_t out_idx  = ni * out_stride[0] + ci * out_stride[1];
            out_ptr[out_idx] = static_cast<out_type>(out_val);
        }
    }
}

spe_unary_2d_quantize_function_def get_spe_unary_2d_quantize_function(const uint64_t         march,
                                                                      const std::type_info & in_type,
                                                                      const std::type_info & out_type,
                                                                      const spe_unary_op     op) {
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
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
