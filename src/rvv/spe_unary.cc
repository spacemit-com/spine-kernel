// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_unary_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

spe_unary_function_def get_spe_unary_function(const uint64_t         march,
                                              const std::type_info & in_type,
                                              const std::type_info & out_type,
                                              const spe_unary_op     op) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, spe_unary_op, spe_unary_function_def>>
            func_table = {
                {
                 // for float
                    { typeid(float), typeid(float), spe_unary_op::Relu, spe_unary<float, float, spe_unary_op::Relu> },
                 { typeid(float), typeid(float), spe_unary_op::LeakyRelu,
                      spe_unary<float, float, spe_unary_op::LeakyRelu> },
                 { typeid(float), typeid(float), spe_unary_op::Tanh, spe_unary<float, float, spe_unary_op::Tanh> },
                 { typeid(float), typeid(float), spe_unary_op::Sigmoid,
                      spe_unary<float, float, spe_unary_op::Sigmoid> },
                 { typeid(float), typeid(float), spe_unary_op::Clip, spe_unary<float, float, spe_unary_op::Clip> },
                 { typeid(float), typeid(float), spe_unary_op::HardSigmoid,
                      spe_unary<float, float, spe_unary_op::HardSigmoid> },
                 { typeid(float), typeid(float), spe_unary_op::Swish, spe_unary<float, float, spe_unary_op::Swish> },
                 { typeid(float), typeid(float), spe_unary_op::HardSwish,
                      spe_unary<float, float, spe_unary_op::HardSwish> },
                 { typeid(float), typeid(float), spe_unary_op::Elu, spe_unary<float, float, spe_unary_op::Elu> },
                 { typeid(float), typeid(float), spe_unary_op::Selu, spe_unary<float, float, spe_unary_op::Selu> },
                 { typeid(float), typeid(float), spe_unary_op::GeluTanh,
                      spe_unary<float, float, spe_unary_op::GeluTanh> },
                 { typeid(float), typeid(float), spe_unary_op::GeluErf,
                      spe_unary<float, float, spe_unary_op::GeluErf> },
                 { typeid(float), typeid(float), spe_unary_op::Exp, spe_unary<float, float, spe_unary_op::Exp> },
                 { typeid(float), typeid(float), spe_unary_op::Sqrt, spe_unary<float, float, spe_unary_op::Sqrt> },
                 { typeid(float), typeid(float), spe_unary_op::Reciprocal,
                      spe_unary<float, float, spe_unary_op::Reciprocal> },
                 { typeid(float), typeid(float), spe_unary_op::RSqrt, spe_unary<float, float, spe_unary_op::RSqrt> },
                 { typeid(float), typeid(float), spe_unary_op::Abs, spe_unary<float, float, spe_unary_op::Abs> },
                 { typeid(float), typeid(float), spe_unary_op::Neg, spe_unary<float, float, spe_unary_op::Neg> },
                 { typeid(float), typeid(float), spe_unary_op::Log, spe_unary<float, float, spe_unary_op::Log> },
                 { typeid(float), typeid(float), spe_unary_op::Sin, spe_unary<float, float, spe_unary_op::Sin> },
                 { typeid(float), typeid(float), spe_unary_op::Cos, spe_unary<float, float, spe_unary_op::Cos> },
                 { typeid(float), typeid(float), spe_unary_op::Erf, spe_unary<float, float, spe_unary_op::Erf> },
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
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sin,
                      spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Cos,
                      spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Erf,
                      spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf> },

                 }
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
