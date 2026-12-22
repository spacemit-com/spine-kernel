/// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary_quantize(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),
                        MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
                        int64_t size,
                        void *  config,
                        QUANTIZE_ARGDEF(in_type, in),
                        QUANTIZE_ARGDEF(out_type, out)) {
    const spe_unary_config * unary_cfg    = (spe_unary_config *) config;
    auto *                   in_ptr       = reinterpret_cast<in_type *>((intptr_t) in + in_offset);
    auto *                   out_ptr      = reinterpret_cast<out_type *>((intptr_t) out + out_offset);
    constexpr auto           MinimumValue = numeric_limits_min<out_type>();
    constexpr auto           MaximumValue = numeric_limits_max<out_type>();
    float                    alpha = 0, beta = 0;

    if (unary_cfg) {
        alpha = unary_cfg->parameters.HardSigmoid.alpha;
        beta  = unary_cfg->parameters.HardSigmoid.beta;
    }

    auto operator_impl = [&](double in_val) {
        double out_val;
        in_val = (in_val - in_zero_point) * in_scale;
        if constexpr (op == spe_unary_op::Relu) {
            out_val = std::max(0.0, in_val);
        } else if constexpr (op == spe_unary_op::LeakyRelu) {
            out_val = (in_val >= 0.0) ? in_val : in_val * alpha;
        } else if constexpr (op == spe_unary_op::Tanh) {
            out_val = std::tanh(in_val);
        } else if constexpr (op == spe_unary_op::Sigmoid) {
            out_val = 1.0 / (1.0 + std::exp(-in_val));
        } else if constexpr (op == spe_unary_op::Clip) {
            out_val = in_val;
            if (in_val < alpha) {
                out_val = alpha;
            }
            if (in_val > beta) {
                out_val = beta;
            }
        } else if constexpr (op == spe_unary_op::HardSigmoid) {
            out_val = std::max(0.0, std::min(1.0, alpha * in_val + beta));
        } else if constexpr (op == spe_unary_op::Swish) {
            out_val = 1.0 / (1.0 + std::exp(-(alpha * in_val))) * in_val;
        } else if constexpr (op == spe_unary_op::HardSwish) {
            double temp_ = in_val * alpha + beta;
            temp_        = temp_ >= 0.0f ? temp_ : 0.0f;
            temp_        = temp_ <= 1.0f ? temp_ : 1.0f;
            out_val      = temp_ * in_val;
        } else if constexpr (op == spe_unary_op::Elu) {
            out_val = in_val;
            if (in_val < 0) {
                out_val = alpha * (std::exp(in_val) - 1);
            }
        } else if constexpr (op == spe_unary_op::GeluTanh) {
            out_val = 0.5 * in_val *
                      (1 + std::tanh(SpeGeluTanhConstants.SQRT_2_OVER_PI * (in_val + 0.044715 * std::pow(in_val, 3))));
        } else if constexpr (op == spe_unary_op::GeluErf) {
            out_val = 0.5f * in_val * (1.0f + std::erff(in_val / std::sqrt(2.0)));
        } else if constexpr (op == spe_unary_op::Exp) {
            out_val = std::exp(in_val);
        } else if constexpr (op == spe_unary_op::Sqrt) {
            out_val = std::sqrt(in_val);
        } else if constexpr (op == spe_unary_op::Reciprocal) {
            out_val = 1.0 / in_val;
        } else if constexpr (op == spe_unary_op::RSqrt) {
            out_val = 1.0 / std::sqrt(in_val);
        } else if constexpr (op == spe_unary_op::Abs) {
            out_val = std::abs(in_val);
        } else if constexpr (op == spe_unary_op::Erf) {
            out_val = std::erff(in_val);
        } else if constexpr (true) {
            throw std::runtime_error("Unsupported spe_unary_op in spe_unary_quantize.");
        }
        if (typeid(float) != typeid(out_type)) {
            out_val = std::nearbyintf((out_val / out_scale) + out_zero_point);
            out_val = std::max(out_val, (double) MinimumValue);
            out_val = std::min(out_val, (double) MaximumValue);
        }
        return out_val;
    };

    if constexpr (std::is_integral_v<in_type> && std::is_integral_v<out_type>) {
        // Use lookup table for integral input and output types
        constexpr int64_t table_size = numeric_limits_max<out_type>() - numeric_limits_min<out_type>() + 1;
        out_type          out_val_table[table_size];
        for (int64_t i = 0; i < table_size; i++) {
            double out_val, in_val;
            in_val           = static_cast<double>(i + numeric_limits_min<out_type>());
            out_val_table[i] = static_cast<out_type>(operator_impl(in_val));
        }

        for (int64_t i = 0; i < size; i++) {
            out_ptr[i] = out_val_table[static_cast<int64_t>(in_ptr[i]) - numeric_limits_min<out_type>()];
        }
    } else {
        for (int64_t i = 0; i < size; i++) {
            double in_val  = static_cast<double>(in_ptr[i]);
            double out_val = operator_impl(in_val);
            out_ptr[i]     = static_cast<out_type>(out_val);
        }
    }
}

spe_unary_quantize_function_def get_spe_unary_quantize_function(const uint64_t         march,
                                                                const std::type_info & in_type,
                                                                const std::type_info & out_type,
                                                                const spe_unary_op     op) {
    static const std::vector<
        std::tuple<std::type_index, std::type_index, spe_unary_op, spe_unary_quantize_function_def>>
        func_table = {
            {
             // for int8_t
                { typeid(int8_t), typeid(int8_t), spe_unary_op::Relu,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Relu> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::LeakyRelu,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::Tanh,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Tanh> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::Sigmoid,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Sigmoid> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::Clip,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Clip> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::HardSigmoid,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::Swish,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Swish> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::HardSwish,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSwish> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::Elu,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Elu> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::GeluTanh,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::GeluTanh> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::GeluErf,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::GeluErf> },
             //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Exp,
                //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Exp>},
                //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Sqrt,
                //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Sqrt>},
                //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Reciprocal,
                //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Reciprocal>},
                //   {typeid(int8_t), typeid(int8_t), spe_unary_op::RSqrt,
                //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::RSqrt>},
                { typeid(int8_t), typeid(int8_t), spe_unary_op::Abs,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Abs> },
             { typeid(int8_t), typeid(int8_t), spe_unary_op::Erf,
                  spe_unary_quantize<int8_t, int8_t, spe_unary_op::Erf> },
             // for uint8_t
                { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Relu,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Relu> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::LeakyRelu,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Tanh,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Tanh> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Sigmoid,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Clip,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Clip> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::HardSigmoid,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Swish,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Swish> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::HardSwish,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Elu,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Elu> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::GeluTanh,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::GeluErf,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf> },
             //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Exp,
                //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Exp>},
                //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Sqrt,
                //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Sqrt>},
                //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Reciprocal,
                //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Reciprocal>},
                //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::RSqrt,
                //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::RSqrt>},
                { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Abs,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Abs> },
             { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Erf,
                  spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Erf> },
             // for int8_t, float
                { typeid(int8_t), typeid(float), spe_unary_op::Exp,
                  spe_unary_quantize<int8_t, float, spe_unary_op::Exp> },
             }
    };

    for (const auto & [in_type_def, out_type_def, op_def, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def && op == op_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
