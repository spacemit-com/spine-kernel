// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <class in_type, class out_type, spe_reduce_op op>
void spe_reduce(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),    //
                MEMREF_ARGDEF_STRIDEN(out_type, out, 1),  //
                int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(in_type));
    SPE_ASSERT(out_stride_0 == sizeof(out_type));
    auto * in_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    auto * in_ptr  = reinterpret_cast<in_type *>(in_raw);
    auto * out_ptr = reinterpret_cast<out_type *>(out_raw);

    double out_val0 = static_cast<double>(in_ptr[0]);
    double out_val1 = static_cast<double>(in_ptr[0]);
    if constexpr (op == spe_reduce_op::ReduceL2) {
        out_val0 *= out_val0;
    }
    for (int64_t i = 1; i < in_size; i++) {
        if constexpr (op == spe_reduce_op::ReduceSum) {
            out_val0 += static_cast<double>(in_ptr[i]);
        } else if constexpr (op == spe_reduce_op::ReduceMean) {
            out_val0 += static_cast<double>(in_ptr[i]);
        } else if constexpr (op == spe_reduce_op::ReduceL2) {
            double val = static_cast<double>(in_ptr[i]);
            out_val0 += val * val;
        } else if constexpr (op == spe_reduce_op::ReduceMax) {
            out_val0 = std::max(out_val0, static_cast<double>(in_ptr[i]));
        } else if constexpr (op == spe_reduce_op::ReduceMin) {
            out_val0 = std::min(out_val0, static_cast<double>(in_ptr[i]));
        } else if constexpr (op == spe_reduce_op::ReduceMinMax) {
            out_val0 = std::min(out_val0, static_cast<double>(in_ptr[i]));
            out_val1 = std::max(out_val1, static_cast<double>(in_ptr[i]));
        }
    }

    int64_t best_idx = 0;
    if constexpr (op == spe_reduce_op::ArgMax || op == spe_reduce_op::ArgMin) {
        double best_val = static_cast<double>(in_ptr[0]);
        for (int64_t i = 1; i < in_size; i++) {
            double val = static_cast<double>(in_ptr[i]);
            if constexpr (op == spe_reduce_op::ArgMax) {
                if (val > best_val) {
                    best_val = val;
                    best_idx = i;
                }
            } else {
                if (val < best_val) {
                    best_val = val;
                    best_idx = i;
                }
            }
        }
        out_val0 = static_cast<double>(best_idx);
    }

    if constexpr (op == spe_reduce_op::ReduceSum) {
        out_ptr[0] = static_cast<out_type>(out_val0);
    } else if constexpr (op == spe_reduce_op::ReduceMean) {
        out_ptr[0] = static_cast<out_type>(out_val0 / in_size);
    } else if constexpr (op == spe_reduce_op::ReduceL2) {
        out_ptr[0] = static_cast<out_type>(std::sqrt(out_val0));
    } else if constexpr (op == spe_reduce_op::ReduceMax) {
        out_ptr[0] = static_cast<out_type>(out_val0);
    } else if constexpr (op == spe_reduce_op::ReduceMin) {
        out_ptr[0] = static_cast<out_type>(out_val0);
    } else if constexpr (op == spe_reduce_op::ReduceMinMax) {
        out_ptr[0] = static_cast<out_type>(out_val0);
        out_ptr[1] = static_cast<out_type>(out_val1);
    } else if constexpr (op == spe_reduce_op::ArgMax || op == spe_reduce_op::ArgMin) {
        out_ptr[0] = static_cast<out_type>(out_val0);
    }
}

spe_reduce_function_def get_spe_reduce_function(const uint64_t         march,
                                                const std::type_info & in_type,
                                                const std::type_info & out_type,
                                                const spe_reduce_op    op) {
    static const std::vector<std::tuple<std::type_index, std::type_index, spe_reduce_op, spe_reduce_function_def>>
        func_table = {
            {
             { typeid(float), typeid(float), spe_reduce_op::ReduceMax,
                  spe_reduce<float, float, spe_reduce_op::ReduceMax> },
             { typeid(float), typeid(float), spe_reduce_op::ReduceMin,
                  spe_reduce<float, float, spe_reduce_op::ReduceMin> },
             { typeid(float), typeid(float), spe_reduce_op::ReduceMinMax,
                  spe_reduce<float, float, spe_reduce_op::ReduceMinMax> },
             { typeid(float), typeid(float), spe_reduce_op::ReduceSum,
                  spe_reduce<float, float, spe_reduce_op::ReduceSum> },
             { typeid(float), typeid(float), spe_reduce_op::ReduceMean,
                  spe_reduce<float, float, spe_reduce_op::ReduceMean> },
             { typeid(float), typeid(float), spe_reduce_op::ReduceL2,
                  spe_reduce<float, float, spe_reduce_op::ReduceL2> },

             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMax,
                  spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMax> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMin,
                  spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMin> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMinMax,
                  spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMinMax> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceSum,
                  spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceSum> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMean,
                  spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMean> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceL2,
                  spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceL2> },

             { typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceMax,
                  spe_reduce<int32_t, int32_t, spe_reduce_op::ReduceMax> },
             { typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceMin,
                  spe_reduce<int32_t, int32_t, spe_reduce_op::ReduceMin> },
             { typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceSum,
                  spe_reduce<int32_t, int32_t, spe_reduce_op::ReduceSum> },
             { typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceMean,
                  spe_reduce<int32_t, int32_t, spe_reduce_op::ReduceMean> },

             { typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceMax,
                  spe_reduce<int64_t, int64_t, spe_reduce_op::ReduceMax> },
             { typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceMin,
                  spe_reduce<int64_t, int64_t, spe_reduce_op::ReduceMin> },
             { typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceSum,
                  spe_reduce<int64_t, int64_t, spe_reduce_op::ReduceSum> },
             { typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceMean,
                  spe_reduce<int64_t, int64_t, spe_reduce_op::ReduceMean> },

             { typeid(float), typeid(int64_t), spe_reduce_op::ArgMax,
                  spe_reduce<float, int64_t, spe_reduce_op::ArgMax> },
             { typeid(float), typeid(int64_t), spe_reduce_op::ArgMin,
                  spe_reduce<float, int64_t, spe_reduce_op::ArgMin> },
             { typeid(_spe_fp16_), typeid(int64_t), spe_reduce_op::ArgMax,
                  spe_reduce<_spe_fp16_, int64_t, spe_reduce_op::ArgMax> },
             { typeid(_spe_fp16_), typeid(int64_t), spe_reduce_op::ArgMin,
                  spe_reduce<_spe_fp16_, int64_t, spe_reduce_op::ArgMin> },
             { typeid(int8_t), typeid(int64_t), spe_reduce_op::ArgMax,
                  spe_reduce<int8_t, int64_t, spe_reduce_op::ArgMax> },
             { typeid(int8_t), typeid(int64_t), spe_reduce_op::ArgMin,
                  spe_reduce<int8_t, int64_t, spe_reduce_op::ArgMin> },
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
