// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),
               MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
               int64_t size,
               void *  config) {
    const spe_unary_config * unary_cfg = reinterpret_cast<const spe_unary_config *>(config);

    auto * in_ptr  = reinterpret_cast<in_type *>((intptr_t) in + in_offset);
    auto * out_ptr = reinterpret_cast<out_type *>((intptr_t) out + out_offset);

    for (int64_t i = 0; i < size; i++) {
        double out_val, in_val;

        in_val  = static_cast<double>(in_ptr[i]);
        out_val = static_cast<double>(out_ptr[i]);
        if constexpr (op == spe_unary_op::Relu) {
            out_val = std::max(0.0, in_val);
        } else if constexpr (op == spe_unary_op::LeakyRelu) {
            const float alpha = unary_cfg->parameters.LeakyRelu.alpha;

            out_val = (in_val >= 0.0) ? in_val : in_val * alpha;
        } else if constexpr (op == spe_unary_op::Tanh) {
            out_val = std::tanh(in_val);
        } else if constexpr (op == spe_unary_op::Sigmoid) {
            out_val = 1.0 / (1.0 + std::exp(-in_val));

        } else if constexpr (op == spe_unary_op::Clip) {
            const float minimum = unary_cfg->parameters.Clip.minimum;
            const float maximum = unary_cfg->parameters.Clip.maximum;

            out_val = std::clamp(in_val, (double) minimum, (double) maximum);

        } else if constexpr (op == spe_unary_op::HardSigmoid) {
            const float alpha = unary_cfg->parameters.HardSigmoid.alpha;
            const float beta  = unary_cfg->parameters.HardSigmoid.beta;

            out_val = std::max(0.0, std::min(1.0, alpha * in_val + beta));

        } else if constexpr (op == spe_unary_op::Swish) {
            const float alpha = unary_cfg->parameters.Swish.alpha;

            out_val = 1.0 / (1.0 + std::exp(-(alpha * in_val))) * in_val;

        } else if constexpr (op == spe_unary_op::HardSwish) {
            const float alpha = unary_cfg->parameters.HardSigmoid.alpha;
            const float beta  = unary_cfg->parameters.HardSigmoid.beta;

            double temp_ = in_val * alpha + beta;
            temp_        = temp_ >= 0.0f ? temp_ : 0.0f;
            temp_        = temp_ <= 1.0f ? temp_ : 1.0f;
            out_val      = temp_ * in_val;

        } else if constexpr (op == spe_unary_op::Elu) {
            const float alpha = unary_cfg->parameters.Elu.alpha;

            out_val = in_val;
            if ((float) in_ptr[i] < 0.0f) {
                out_val = alpha * (std::exp(in_val) - 1);
            }

        } else if constexpr (op == spe_unary_op::GeluTanh) {
            out_val = 0.5 * in_val *
                      (1 + std::tanh(SpeGeluTanhConstants.SQRT_2_OVER_PI * (in_val + 0.044715 * std::pow(in_val, 3))));

        } else if constexpr (op == spe_unary_op::GeluErf) {
            const int64_t precision_mode = unary_cfg ? unary_cfg->precision_mode : 1;
            if (precision_mode == 1) {
                out_val = in_val / (1.0 + std::exp(-1.702 * in_val));
            } else {
                out_val = 0.5f * in_val * (1.0f + std::erff(in_val / std::sqrt(2.0)));
            }

        } else if constexpr (op == spe_unary_op::Celu) {
            const float alpha = unary_cfg->parameters.Celu.alpha;

            out_val = std::max(0.0, in_val) + std::min(0.0, alpha * (std::exp(in_val / alpha) - 1.0));

        } else if constexpr (op == spe_unary_op::Selu) {
            const float alpha = unary_cfg->parameters.Selu.alpha;
            const float gamma = unary_cfg->parameters.Selu.gamma;

            out_val = in_val > 0.0 ? gamma * in_val : gamma * alpha * (std::exp(in_val) - 1.0);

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
        } else if constexpr (op == spe_unary_op::Neg) {
            out_val = -1.0 * (in_val);
        } else if constexpr (op == spe_unary_op::Log) {
            out_val = std::log(in_val);
        } else if constexpr (op == spe_unary_op::Erf) {
            out_val = std::erff(in_val);
        } else if constexpr (op == spe_unary_op::Softplus) {
            out_val = std::max(in_val, 0.0) + std::log1p(std::exp(-std::abs(in_val)));
        } else if constexpr (op == spe_unary_op::Softsign) {
            out_val = in_val / (1.0 + std::abs(in_val));
        } else if constexpr (op == spe_unary_op::Sin) {
            out_val = std::sin(in_val);
        } else if constexpr (op == spe_unary_op::Cos) {
            out_val = std::cos(in_val);
        } else if constexpr (op == spe_unary_op::Tan) {
            out_val = std::tan(in_val);
        } else if constexpr (op == spe_unary_op::Sinh) {
            out_val = std::sinh(in_val);
        } else if constexpr (op == spe_unary_op::Cosh) {
            out_val = std::cosh(in_val);
        } else if constexpr (op == spe_unary_op::Tanh) {
            out_val = std::tanh(in_val);
        } else if constexpr (op == spe_unary_op::Floor) {
            out_val = std::floor(in_val);
        } else if constexpr (op == spe_unary_op::Ceil) {
            out_val = std::ceil(in_val);
        }
        out_ptr[i] = static_cast<out_type>(out_val);
    }
}

spe_unary_function_def get_spe_unary_function(const uint64_t         march,
                                              const std::type_info & in_type,
                                              const std::type_info & out_type,
                                              const spe_unary_op     op) {
    static const std::vector<std::tuple<std::type_index, std::type_index, spe_unary_op, spe_unary_function_def>>
        func_table = {
            {
             // for float
                { typeid(float), typeid(float), spe_unary_op::Relu, spe_unary<float, float, spe_unary_op::Relu> },
             { typeid(float), typeid(float), spe_unary_op::LeakyRelu,
                  spe_unary<float, float, spe_unary_op::LeakyRelu> },
             { typeid(float), typeid(float), spe_unary_op::Sigmoid, spe_unary<float, float, spe_unary_op::Sigmoid> },
             { typeid(float), typeid(float), spe_unary_op::Clip, spe_unary<float, float, spe_unary_op::Clip> },
             { typeid(float), typeid(float), spe_unary_op::HardSigmoid,
                  spe_unary<float, float, spe_unary_op::HardSigmoid> },
             { typeid(float), typeid(float), spe_unary_op::Swish, spe_unary<float, float, spe_unary_op::Swish> },
             { typeid(float), typeid(float), spe_unary_op::HardSwish,
                  spe_unary<float, float, spe_unary_op::HardSwish> },
             { typeid(float), typeid(float), spe_unary_op::Elu, spe_unary<float, float, spe_unary_op::Elu> },
             { typeid(float), typeid(float), spe_unary_op::Celu, spe_unary<float, float, spe_unary_op::Celu> },
             { typeid(float), typeid(float), spe_unary_op::Selu, spe_unary<float, float, spe_unary_op::Selu> },
             { typeid(float), typeid(float), spe_unary_op::GeluTanh,
                  spe_unary<float, float, spe_unary_op::GeluTanh> },
             { typeid(float), typeid(float), spe_unary_op::GeluErf, spe_unary<float, float, spe_unary_op::GeluErf> },
             { typeid(float), typeid(float), spe_unary_op::Exp, spe_unary<float, float, spe_unary_op::Exp> },
             { typeid(float), typeid(float), spe_unary_op::Sqrt, spe_unary<float, float, spe_unary_op::Sqrt> },
             { typeid(float), typeid(float), spe_unary_op::Reciprocal,
                  spe_unary<float, float, spe_unary_op::Reciprocal> },
             { typeid(float), typeid(float), spe_unary_op::RSqrt, spe_unary<float, float, spe_unary_op::RSqrt> },
             { typeid(float), typeid(float), spe_unary_op::Abs, spe_unary<float, float, spe_unary_op::Abs> },
             { typeid(float), typeid(float), spe_unary_op::Neg, spe_unary<float, float, spe_unary_op::Neg> },
             { typeid(float), typeid(float), spe_unary_op::Log, spe_unary<float, float, spe_unary_op::Log> },
             { typeid(float), typeid(float), spe_unary_op::Erf, spe_unary<float, float, spe_unary_op::Erf> },
             { typeid(float), typeid(float), spe_unary_op::Softplus,
                  spe_unary<float, float, spe_unary_op::Softplus> },
             { typeid(float), typeid(float), spe_unary_op::Softsign,
                  spe_unary<float, float, spe_unary_op::Softsign> },
             { typeid(float), typeid(float), spe_unary_op::Sin, spe_unary<float, float, spe_unary_op::Sin> },
             { typeid(float), typeid(float), spe_unary_op::Cos, spe_unary<float, float, spe_unary_op::Cos> },
             { typeid(float), typeid(float), spe_unary_op::Tan, spe_unary<float, float, spe_unary_op::Tan> },
             { typeid(float), typeid(float), spe_unary_op::Sinh, spe_unary<float, float, spe_unary_op::Sinh> },
             { typeid(float), typeid(float), spe_unary_op::Cosh, spe_unary<float, float, spe_unary_op::Cosh> },
             { typeid(float), typeid(float), spe_unary_op::Tanh, spe_unary<float, float, spe_unary_op::Tanh> },
             { typeid(float), typeid(float), spe_unary_op::Floor, spe_unary<float, float, spe_unary_op::Floor> },
             { typeid(float), typeid(float), spe_unary_op::Ceil, spe_unary<float, float, spe_unary_op::Ceil> },
             { typeid(_spe_fp16_), typeid(float), spe_unary_op::Exp,
                  spe_unary<_spe_fp16_, float, spe_unary_op::Exp> },
             // for _spe_fp16_
                { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Relu,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::LeakyRelu,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Tanh,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sigmoid,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Clip,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Clip> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::HardSigmoid,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Swish,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::HardSwish,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Elu,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Celu,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Celu> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Selu,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::GeluTanh,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::GeluErf,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Exp,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sqrt,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Reciprocal,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::RSqrt,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Abs,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Neg,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Log,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Log> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Erf,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Softplus,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Softplus> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Softsign,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Softsign> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sin,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Cos,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Tan,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Tan> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sinh,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sinh> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Cosh,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Cosh> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Floor,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Floor> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Ceil,
                  spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Ceil> },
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
