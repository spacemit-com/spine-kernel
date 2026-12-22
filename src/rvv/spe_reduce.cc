// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_reduce_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_reduce<float, float, spe_reduce_op::ReduceMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),              //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(float));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f32_f32_max(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<float, float, spe_reduce_op::ReduceMin>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),              //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(float));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f32_f32_min(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<float, float, spe_reduce_op::ReduceMinMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                   //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                 //
    int64_t in_size) {
    using in_type  = float;
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f32_f32_minmax(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMinMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                             //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                           //
    int64_t in_size) {
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f16_f16_minmax(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                          //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                        //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(_spe_fp16_));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f16_f16_max(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMin>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                          //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                        //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(_spe_fp16_));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f16_f16_min(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceSum>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                          //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                        //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(_spe_fp16_));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f16_f16_sum(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMean>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                           //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                         //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(_spe_fp16_));
    auto *     in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *     out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_fp16_ sum;
    _spe_reduce_f16_f16_sum(in_size, in_ptr, &sum);
    *reinterpret_cast<_spe_fp16_ *>(out_ptr) = static_cast<_spe_fp16_>(static_cast<float>(sum) / in_size);
}

template <>
void spe_reduce<float, float, spe_reduce_op::ReduceSum>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),              //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(float));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f32_f32_sum(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<float, float, spe_reduce_op::ReduceMean>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                 //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),               //
    int64_t in_size) {
    SPE_ASSERT(out_stride_0 == sizeof(float));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f32_f32_mean(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<float, int64_t, spe_reduce_op::ArgMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),               //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),             //
    int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(float));
    SPE_ASSERT(out_stride_0 == sizeof(int64_t));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f32_i64_argmax(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<float, int64_t, spe_reduce_op::ArgMin>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),               //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),             //
    int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(float));
    SPE_ASSERT(out_stride_0 == sizeof(int64_t));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f32_i64_argmin(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<_spe_fp16_, int64_t, spe_reduce_op::ArgMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                    //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                  //
    int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == sizeof(int64_t));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f16_i64_argmax(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<_spe_fp16_, int64_t, spe_reduce_op::ArgMin>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                    //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                  //
    int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == sizeof(int64_t));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_f16_i64_argmin(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<int8_t, int8_t, spe_reduce_op::ReduceMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                  //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),                //
    int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == sizeof(int8_t));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_i8_i8_max(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<int8_t, int64_t, spe_reduce_op::ArgMax>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),              //
    int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == sizeof(int64_t));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_i8_i64_argmax(in_size, in_ptr, out_ptr);
}

template <>
void spe_reduce<int8_t, int64_t, spe_reduce_op::ArgMin>(  //
    MEMREF_ARGDEF_STRIDEN(in_type, in, 1),                //
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),              //
    int64_t in_size) {
    SPE_ASSERT(in_size > 0);
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == sizeof(int64_t));
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_reduce_i8_i64_argmin(in_size, in_ptr, out_ptr);
}

spe_reduce_function_def get_spe_reduce_function(const uint64_t         march,
                                                const std::type_info & in_type,
                                                const std::type_info & out_type,
                                                const spe_reduce_op    op) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, spe_reduce_op, spe_reduce_function_def>>
            func_table = {
                {{ typeid(float), typeid(float), spe_reduce_op::ReduceMax,
                    spe_reduce<float, float, spe_reduce_op::ReduceMax> },
                 { typeid(float), typeid(float), spe_reduce_op::ReduceMin,
                    spe_reduce<float, float, spe_reduce_op::ReduceMin> },
                 { typeid(float), typeid(float), spe_reduce_op::ReduceMinMax,
                    spe_reduce<float, float, spe_reduce_op::ReduceMinMax> },
                 { typeid(float), typeid(float), spe_reduce_op::ReduceSum,
                    spe_reduce<float, float, spe_reduce_op::ReduceSum> },
                 { typeid(float), typeid(float), spe_reduce_op::ReduceMean,
                    spe_reduce<float, float, spe_reduce_op::ReduceMean> },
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
                 { typeid(float), typeid(int64_t), spe_reduce_op::ArgMax,
                    spe_reduce<float, int64_t, spe_reduce_op::ArgMax> },
                 { typeid(float), typeid(int64_t), spe_reduce_op::ArgMin,
                    spe_reduce<float, int64_t, spe_reduce_op::ArgMin> },
                 { typeid(_spe_fp16_), typeid(int64_t), spe_reduce_op::ArgMax,
                    spe_reduce<_spe_fp16_, int64_t, spe_reduce_op::ArgMax> },
                 { typeid(_spe_fp16_), typeid(int64_t), spe_reduce_op::ArgMin,
                    spe_reduce<_spe_fp16_, int64_t, spe_reduce_op::ArgMin> },
                 { typeid(int8_t), typeid(int8_t), spe_reduce_op::ReduceMax,
                    spe_reduce<int8_t, int8_t, spe_reduce_op::ReduceMax> },
                 { typeid(int8_t), typeid(int64_t), spe_reduce_op::ArgMax,
                    spe_reduce<int8_t, int64_t, spe_reduce_op::ArgMax> },
                 { typeid(int8_t), typeid(int64_t), spe_reduce_op::ArgMin,
                    spe_reduce<int8_t, int64_t, spe_reduce_op::ArgMin> }}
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
