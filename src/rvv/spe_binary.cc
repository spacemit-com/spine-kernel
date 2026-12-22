// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_binary_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::ADD, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<float *>(rhs_raw) : reinterpret_cast<float *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];
    _spe_binary_f32f32f32_add_vf(out_size, lhs_raw, rhs_val, out_raw);
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::ADD, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f32f32f32_add_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::SUB, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    if (1 == lhs_size) {
        auto * lhs_ptr    = reinterpret_cast<float *>(lhs_raw);
        auto   scalar_val = lhs_ptr[0];
        _spe_binary_f32f32f32_sub_fv(out_size, scalar_val, rhs_raw, out_raw);
    } else {
        auto * rhs_ptr    = reinterpret_cast<float *>(rhs_raw);
        auto   scalar_val = rhs_ptr[0];
        _spe_binary_f32f32f32_sub_vf(out_size, lhs_raw, scalar_val, out_raw);
    }
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::SUB, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    _spe_binary_f32f32f32_sub_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::MUL, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<float *>(rhs_raw) : reinterpret_cast<float *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];

    _spe_binary_f32f32f32_mul_vf(out_size, lhs_raw, rhs_val, out_raw);
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::MUL, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f32f32f32_mul_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::DIV, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<float *>(rhs_raw) : reinterpret_cast<float *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    bool   flag    = 1 != rhs_size;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];

    if (flag) {
        _spe_binary_f32f32f32_div_fv(out_size, rhs_val, lhs_raw, out_raw);
    } else {
        rhs_val = 1.0 / rhs_val;
        _spe_binary_f32f32f32_div_vf(out_size, lhs_raw, rhs_val, out_raw);
    }
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::DIV, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f32f32f32_div_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::MUL_ADD, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<float *>(rhs_raw) : reinterpret_cast<float *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];
    _spe_binary_f32f32f32_muladd_vf(out_size, lhs_raw, rhs_val, out_raw);
}

template <>
void spe_binary<float, float, float, mlir::speir::spekernel::spe_binary_op::MUL_ADD, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f32f32f32_muladd_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<float, float, float, spe_binary_op::POW, false>(MEMREF_ARGDEF_STRIDEN(float, lhs, 1),  //
                                                                MEMREF_ARGDEF_STRIDEN(float, rhs, 1),  //
                                                                MEMREF_ARGDEF_STRIDEN(float, out, 1),  //
                                                                int64_t lhs_size,
                                                                int64_t rhs_size,                      //
                                                                int64_t out_size                       //
) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * lhs_ptr = reinterpret_cast<float *>(lhs_raw);
    auto * rhs_ptr = reinterpret_cast<float *>(rhs_raw);
    auto * out_ptr = reinterpret_cast<float *>(out_raw);

    _spe_binary_f32f32f32_pow_vv(out_size, lhs_ptr, rhs_ptr, out_ptr);
}

template <>
void spe_binary<float, float, float, spe_binary_op::POW, true>(MEMREF_ARGDEF_STRIDEN(float, lhs, 1),  //
                                                               MEMREF_ARGDEF_STRIDEN(float, rhs, 1),  //
                                                               MEMREF_ARGDEF_STRIDEN(float, out, 1),  //
                                                               int64_t lhs_size,
                                                               int64_t rhs_size,                      //
                                                               int64_t out_size                       //
) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * rhs_ptr = reinterpret_cast<float *>(rhs_raw);
    auto * lhs_ptr = reinterpret_cast<float *>(lhs_raw);
    auto * out_ptr = reinterpret_cast<float *>(out_raw);

    float   s_value = 0;
    float * in;
    in      = lhs_ptr;
    s_value = rhs_ptr[0];
    if (rhs_size == 1) {
        _spe_binary_f32f32f32_pow_vf(out_size, lhs_raw, rhs_ptr[0], out_ptr);
    } else {
        _spe_binary_f32f32f32_pow_fv(out_size, lhs_ptr[0], rhs_raw, out_ptr);
    }
}

template <>
void spe_binary<float, float, _spe_fp16_, spe_binary_op::MUL, true>(MEMREF_ARGDEF_STRIDEN(float, lhs, 1),       //
                                                                    MEMREF_ARGDEF_STRIDEN(float, rhs, 1),       //
                                                                    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                                    int64_t lhs_size,
                                                                    int64_t rhs_size,
                                                                    int64_t out_size  //
) {
    SPE_ASSERT((lhs_size == out_size && rhs_size == 1) || (rhs_size == out_size && lhs_size == 1));
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0);
    SPE_ASSERT(out_stride_0 == sizeof(_spe_fp16_));

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<float *>(rhs_raw) : reinterpret_cast<float *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];
    _spe_binary_f32f32f16_mul_vf(out_size, lhs_raw, rhs_val, out_raw);
}

//_spe_fp16_
template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::ADD, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<_spe_fp16_ *>(rhs_raw) : reinterpret_cast<_spe_fp16_ *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];
    _spe_binary_f16f16f16_add_vf(out_size, lhs_raw, rhs_val, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::ADD, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f16f16f16_add_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::SUB, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    if (1 == lhs_size) {
        auto * lhs_ptr    = reinterpret_cast<_spe_fp16_ *>(lhs_raw);
        auto   scalar_val = lhs_ptr[0];
        _spe_binary_f16f16f16_sub_fv(out_size, scalar_val, rhs_raw, out_raw);
    } else {
        auto * rhs_ptr    = reinterpret_cast<_spe_fp16_ *>(rhs_raw);
        auto   scalar_val = rhs_ptr[0];
        _spe_binary_f16f16f16_sub_vf(out_size, lhs_raw, scalar_val, out_raw);
    }
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::SUB, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    _spe_binary_f16f16f16_sub_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::MUL, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<_spe_fp16_ *>(rhs_raw) : reinterpret_cast<_spe_fp16_ *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];

    _spe_binary_f16f16f16_mul_vf(out_size, lhs_raw, rhs_val, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::MUL, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f16f16f16_mul_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::DIV, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<_spe_fp16_ *>(rhs_raw) : reinterpret_cast<_spe_fp16_ *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    bool   flag    = 1 != rhs_size;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];

    if (flag) {
        _spe_binary_f16f16f16_div_fv(out_size, rhs_val, lhs_raw, out_raw);
    } else {
        rhs_val = (_spe_fp16_) 1.0 / rhs_val;
        _spe_binary_f16f16f16_div_vf(out_size, lhs_raw, rhs_val, out_raw);
    }
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::DIV, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f16f16f16_div_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::MUL_ADD, true>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == rhs_size ? reinterpret_cast<_spe_fp16_ *>(rhs_raw) : reinterpret_cast<_spe_fp16_ *>(lhs_raw);
    lhs_raw        = 1 == rhs_size ? lhs_raw : rhs_raw;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   rhs_val = rhs_ptr[0];
    _spe_binary_f16f16f16_muladd_vf(out_size, lhs_raw, rhs_val, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::MUL_ADD, false>(
    MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f16f16f16_muladd_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW, false>(
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, lhs, 1),  //
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, rhs, 1),  //
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
    int64_t lhs_size,
    int64_t rhs_size,                           //
    int64_t out_size                            //
) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * lhs_ptr = reinterpret_cast<_spe_fp16_ *>(lhs_raw);
    auto * rhs_ptr = reinterpret_cast<_spe_fp16_ *>(rhs_raw);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(out_raw);

    for (int i = 0; i < out_size; i++) {
        out_ptr[i] = (_spe_fp16_) std::pow((float) lhs_ptr[i], (float) rhs_ptr[i]);
    }
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW, true>(
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, lhs, 1),  //
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, rhs, 1),  //
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
    int64_t lhs_size,
    int64_t rhs_size,                           //
    int64_t out_size                            //
) {
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * rhs_ptr = rhs_size == 1 ? reinterpret_cast<_spe_fp16_ *>(rhs_raw) : reinterpret_cast<_spe_fp16_ *>(lhs_raw);
    auto   rhs_val = rhs_ptr[0];
    auto * lhs_ptr = rhs_size == 1 ? reinterpret_cast<_spe_fp16_ *>(lhs_raw) : reinterpret_cast<_spe_fp16_ *>(rhs_raw);
    auto * output_ptr = reinterpret_cast<_spe_fp16_ *>(out_raw);

    if (rhs_size == 1) {
        for (int64_t i = 0; i < out_size; i++) {
            output_ptr[i] = (_spe_fp16_) std::pow((float) lhs_ptr[i], (float) rhs_val);
        }
    } else {
        for (int64_t i = 0; i < out_size; i++) {
            output_ptr[i] = (_spe_fp16_) std::pow((float) rhs_val, (float) lhs_ptr[i]);
        }
    }
}

// PReLU: out = lhs > 0 ? lhs : slope * lhs. lhs is the data; rhs is the slope
// (vv: per-channel slope vector aligned 1:1 with lhs; vf: a single scalar slope).
template <>
void spe_binary<float, float, float, spe_binary_op::PReLU, false>(MEMREF_ARGDEF_STRIDEN(float, lhs, 1),
                                                                  MEMREF_ARGDEF_STRIDEN(float, rhs, 1),
                                                                  MEMREF_ARGDEF_STRIDEN(float, out, 1),
                                                                  int64_t lhs_size,
                                                                  int64_t rhs_size,
                                                                  int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f32f32f32_prelu_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<float, float, float, spe_binary_op::PReLU, true>(MEMREF_ARGDEF_STRIDEN(float, lhs, 1),
                                                                 MEMREF_ARGDEF_STRIDEN(float, rhs, 1),
                                                                 MEMREF_ARGDEF_STRIDEN(float, out, 1),
                                                                 int64_t lhs_size,
                                                                 int64_t rhs_size,
                                                                 int64_t out_size) {
    // PReLU is non-commutative: lhs is the data, rhs is the scalar slope.
    SPE_ASSERT(rhs_size == 1 && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(float));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f32f32f32_prelu_vf(out_size, lhs_raw, rhs_ptr[0], out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU, false>(
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f16f16f16_prelu_vv(out_size, lhs_raw, rhs_raw, out_raw);
}

template <>
void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU, true>(
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, lhs, 1),
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, rhs, 1),
    MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),
    int64_t lhs_size,
    int64_t rhs_size,
    int64_t out_size) {
    SPE_ASSERT(rhs_size == 1 && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_binary_f16f16f16_prelu_vf(out_size, lhs_raw, rhs_ptr[0], out_raw);
}

spe_binary_function_def get_spe_binary_function(const uint64_t         march,
                                                const std::type_info & lhs_type,
                                                const std::type_info & rhs_type,
                                                const std::type_info & out_type,
                                                const spe_binary_op    op,
                                                const bool             vector_scalar) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }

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
        { typeid(float), typeid(float), typeid(float), spe_binary_op::ADD, false,
          spe_binary<float, float, float, spe_binary_op::ADD, false> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::SUB, false,
          spe_binary<float, float, float, spe_binary_op::SUB, false> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::MUL, false,
          spe_binary<float, float, float, spe_binary_op::MUL, false> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::DIV, false,
          spe_binary<float, float, float, spe_binary_op::DIV, false> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::MUL_ADD, false,
          spe_binary<float, float, float, spe_binary_op::MUL_ADD, false> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::POW, false,
          spe_binary<float, float, float, spe_binary_op::POW, false> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::ADD, true,
          spe_binary<float, float, float, spe_binary_op::ADD, true> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::SUB, true,
          spe_binary<float, float, float, spe_binary_op::SUB, true> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::MUL, true,
          spe_binary<float, float, float, spe_binary_op::MUL, true> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::DIV, true,
          spe_binary<float, float, float, spe_binary_op::DIV, true> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::MUL_ADD, true,
          spe_binary<float, float, float, spe_binary_op::MUL_ADD, true> },

        { typeid(float), typeid(float), typeid(float), spe_binary_op::POW, true,
          spe_binary<float, float, float, spe_binary_op::POW, true> },

        { typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::MUL, true,
          spe_binary<float, float, _spe_fp16_, spe_binary_op::MUL, true> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::ADD, false,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ADD, false> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::SUB, false,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB, false> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL, false,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL, false> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::DIV, false,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::DIV, false> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL_ADD, false,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD, false> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::POW, false,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW, false> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::ADD, true,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ADD, true> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::SUB, true,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB, true> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL, true,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL, true> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::DIV, true,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::DIV, true> },

        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL_ADD, true,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD, true> },
          
        { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::POW, true,
          spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW, true> },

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

}  // namespace mlir::speir::spekernel::rvv
