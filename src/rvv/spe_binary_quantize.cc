// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_binary_quantize_inner_kernel.h"
#include "spe_unary_quantize_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU, false>(MEMREF_ARGDEF_STRIDEN(int8_t, lhs, 1),  //
                                                                              MEMREF_ARGDEF_STRIDEN(int8_t, rhs, 1),  //
                                                                              MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                              int64_t lhs_size,
                                                                              int64_t rhs_size,
                                                                              int64_t out_size,        //
                                                                              float   lhs_scale,
                                                                              int32_t lhs_zero_point,  //
                                                                              float   rhs_scale,
                                                                              int32_t rhs_zero_point,  //
                                                                              float   out_scale,
                                                                              int32_t out_zero_point) {
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(int8_t));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto *      lhs_raw          = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *      rhs_raw          = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *      out_raw          = reinterpret_cast<int8_t *>(out) + out_offset;
    const float lhs_to_out_scale = lhs_scale / out_scale;
    _spe_binary_quantize_s8s8s8_prelu_vv(out_size, lhs_raw, rhs_raw, out_raw, lhs_to_out_scale, lhs_zero_point,
                                         rhs_scale, rhs_zero_point, out_zero_point);
}

template <>
void spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU, true>(MEMREF_ARGDEF_STRIDEN(int8_t, lhs, 1),  //
                                                                            MEMREF_ARGDEF_STRIDEN(int8_t, rhs, 1),  //
                                                                            MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                            int64_t lhs_size,
                                                                            int64_t rhs_size,
                                                                            int64_t out_size,        //
                                                                            float   lhs_scale,
                                                                            int32_t lhs_zero_point,  //
                                                                            float   rhs_scale,
                                                                            int32_t rhs_zero_point,  //
                                                                            float   out_scale,
                                                                            int32_t out_zero_point) {
    SPE_ASSERT(rhs_size == 1);
    SPE_ASSERT(lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(int8_t));
    SPE_ASSERT(lhs_stride_0 == out_stride_0);

    auto * rhs_raw = reinterpret_cast<int8_t *>(rhs);
    float  alpha   = (static_cast<float>(rhs_raw[0]) - static_cast<float>(rhs_zero_point)) * rhs_scale;

    auto * lhs_raw = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    float out_scale_d = 1.0f / out_scale;
    _spe_unary_quantize_s8s8_leakyrelu(lhs_raw, out_raw, out_size, MinimumValue, MaximumValue, lhs_scale, out_scale_d,
                                       lhs_zero_point, out_zero_point, alpha);
}
template <>
void spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, false>(MEMREF_ARGDEF_STRIDEN(int8_t, lhs, 1),  //
                                                                            MEMREF_ARGDEF_STRIDEN(int8_t, rhs, 1),  //
                                                                            MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                            int64_t lhs_size,
                                                                            int64_t rhs_size,
                                                                            int64_t out_size,        //
                                                                            float   lhs_scale,
                                                                            int32_t lhs_zero_point,  //
                                                                            float   rhs_scale,
                                                                            int32_t rhs_zero_point,  //
                                                                            float   out_scale,
                                                                            int32_t out_zero_point) {
    using datatype = int8_t;
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<datatype *>(out) + out_offset;
    _spe_binary_quantize_s8s8s8_add_vv(out_size, lhs_raw, rhs_raw, out_raw, lhs_scale, lhs_zero_point, rhs_scale,
                                       rhs_zero_point, out_scale, out_zero_point);
}

template <>
void spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, true>(MEMREF_ARGDEF_STRIDEN(int8_t, lhs, 1),  //
                                                                           MEMREF_ARGDEF_STRIDEN(int8_t, rhs, 1),  //
                                                                           MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                           int64_t lhs_size,
                                                                           int64_t rhs_size,
                                                                           int64_t out_size,        //
                                                                           float   lhs_scale,
                                                                           int32_t lhs_zero_point,  //
                                                                           float   rhs_scale,
                                                                           int32_t rhs_zero_point,  //
                                                                           float   out_scale,
                                                                           int32_t out_zero_point) {
    using datatype = int8_t;
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == lhs_size ? reinterpret_cast<datatype *>(lhs_raw) : reinterpret_cast<datatype *>(rhs_raw);
    lhs_raw        = 1 == lhs_size ? rhs_raw : lhs_raw;
    float   lhs_scale_val = 1 == lhs_size ? rhs_scale : lhs_scale;
    float   rhs_scale_val = 1 == lhs_size ? lhs_scale : rhs_scale;
    auto *  out_raw       = reinterpret_cast<datatype *>(out) + out_offset;
    int32_t i32_lhs_zp    = 1 == lhs_size ? static_cast<int32_t>(rhs_zero_point) : static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp    = 1 == lhs_size ? static_cast<int32_t>(lhs_zero_point) : static_cast<int32_t>(rhs_zero_point);
    int32_t i32_out_zp    = static_cast<int32_t>(out_zero_point);

    _spe_binary_quantize_s8s8s8_add_vx(out_size, lhs_raw, *rhs_ptr, out_raw, lhs_scale_val, i32_lhs_zp, rhs_scale_val,
                                       i32_rhs_zp, out_scale, out_zero_point);
}

template <>
void spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD, false>(
    MEMREF_ARGDEF_STRIDEN(uint8_t, lhs, 1),  //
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
    using datatype = uint8_t;
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<datatype *>(out) + out_offset;
    _spe_binary_quantize_u8u8u8_add_vv(out_size, lhs_raw, rhs_raw, out_raw, lhs_scale, lhs_zero_point, rhs_scale,
                                       rhs_zero_point, out_scale, out_zero_point);
}

template <>
void spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD, true>(
    MEMREF_ARGDEF_STRIDEN(uint8_t, lhs, 1),  //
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
    using datatype = uint8_t;
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == lhs_size ? reinterpret_cast<datatype *>(lhs_raw) : reinterpret_cast<datatype *>(rhs_raw);
    lhs_raw        = 1 == lhs_size ? rhs_raw : lhs_raw;
    float   lhs_scale_val = 1 == lhs_size ? rhs_scale : lhs_scale;
    float   rhs_scale_val = 1 == lhs_size ? lhs_scale : rhs_scale;
    int32_t i32_lhs_zp    = 1 == lhs_size ? static_cast<int32_t>(rhs_zero_point) : static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp    = 1 == lhs_size ? static_cast<int32_t>(lhs_zero_point) : static_cast<int32_t>(rhs_zero_point);
    auto *  out_raw       = reinterpret_cast<datatype *>(out) + out_offset;
    int32_t i32_out_zp    = static_cast<int32_t>(out_zero_point);
    _spe_binary_quantize_u8u8u8_add_vx(out_size, lhs_raw, rhs_ptr[0], out_raw, lhs_scale_val, i32_lhs_zp, rhs_scale_val,
                                       i32_rhs_zp, out_scale, out_zero_point);
}

template <>
void spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, false>(MEMREF_ARGDEF_STRIDEN(int8_t, lhs, 1),  //
                                                                            MEMREF_ARGDEF_STRIDEN(int8_t, rhs, 1),  //
                                                                            MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                            int64_t lhs_size,
                                                                            int64_t rhs_size,
                                                                            int64_t out_size,        //
                                                                            float   lhs_scale,
                                                                            int32_t lhs_zero_point,  //
                                                                            float   rhs_scale,
                                                                            int32_t rhs_zero_point,  //
                                                                            float   out_scale,
                                                                            int32_t out_zero_point) {
    using datatype = int8_t;
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<datatype *>(out) + out_offset;

    auto *  rhs_ptr    = reinterpret_cast<datatype *>(rhs_raw);
    auto *  lhs_ptr    = reinterpret_cast<datatype *>(lhs_raw);
    auto *  output_ptr = reinterpret_cast<datatype *>(out_raw);
    int32_t i32_lhs_zp = static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp = static_cast<int32_t>(rhs_zero_point);
    int32_t i32_out_zp = static_cast<int32_t>(out_zero_point);
    _spe_binary_quantize_s8s8s8_mul_vv(out_size, lhs_raw, rhs_raw, out_raw, lhs_scale, lhs_zero_point, rhs_scale,
                                       rhs_zero_point, out_scale, out_zero_point);
}

template <>
void spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, true>(MEMREF_ARGDEF_STRIDEN(int8_t, lhs, 1),  //
                                                                           MEMREF_ARGDEF_STRIDEN(int8_t, rhs, 1),  //
                                                                           MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                           int64_t lhs_size,
                                                                           int64_t rhs_size,
                                                                           int64_t out_size,        //
                                                                           float   lhs_scale,
                                                                           int32_t lhs_zero_point,  //
                                                                           float   rhs_scale,
                                                                           int32_t rhs_zero_point,  //
                                                                           float   out_scale,
                                                                           int32_t out_zero_point) {
    using datatype = int8_t;
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == lhs_size ? reinterpret_cast<datatype *>(lhs_raw) : reinterpret_cast<datatype *>(rhs_raw);
    lhs_raw        = 1 == lhs_size ? rhs_raw : lhs_raw;
    float   lhs_scale_val = 1 == lhs_size ? rhs_scale : lhs_scale;
    float   rhs_scale_val = 1 == lhs_size ? lhs_scale : rhs_scale;
    auto *  out_raw       = reinterpret_cast<datatype *>(out) + out_offset;
    int32_t i32_lhs_zp    = 1 == lhs_size ? static_cast<int32_t>(rhs_zero_point) : static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp    = 1 == lhs_size ? static_cast<int32_t>(lhs_zero_point) : static_cast<int32_t>(rhs_zero_point);
    int32_t i32_out_zp    = static_cast<int32_t>(out_zero_point);

    _spe_binary_quantize_s8s8s8_mul_vx(out_size, lhs_raw, rhs_ptr[0], out_raw, lhs_scale_val, i32_lhs_zp, rhs_scale_val,
                                       i32_rhs_zp, out_scale, out_zero_point);
}

template <>
void spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL, false>(
    MEMREF_ARGDEF_STRIDEN(uint8_t, lhs, 1),  //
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
    using datatype = uint8_t;
    SPE_ASSERT(lhs_size == rhs_size && lhs_size == out_size);
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * out_raw = reinterpret_cast<datatype *>(out) + out_offset;

    auto * rhs_ptr    = reinterpret_cast<datatype *>(rhs_raw);
    auto * lhs_ptr    = reinterpret_cast<datatype *>(lhs_raw);
    auto * output_ptr = reinterpret_cast<datatype *>(out_raw);

    int32_t i32_lhs_zp = static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp = static_cast<int32_t>(rhs_zero_point);
    int32_t i32_out_zp = static_cast<int32_t>(out_zero_point);

    _spe_binary_quantize_u8u8u8_mul_vv(out_size, lhs_raw, rhs_raw, out_raw, lhs_scale, lhs_zero_point, rhs_scale,
                                       rhs_zero_point, out_scale, out_zero_point);
}

template <>
void spe_binary_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL, true>(
    MEMREF_ARGDEF_STRIDEN(uint8_t, lhs, 1),  //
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
    using datatype = uint8_t;
    SPE_ASSERT((lhs_size == 1 && out_size == rhs_size) || (rhs_size == 1 && out_size == lhs_size));
    SPE_ASSERT(lhs_stride_0 == sizeof(datatype));
    SPE_ASSERT(lhs_stride_0 == rhs_stride_0 && lhs_stride_0 == out_stride_0);

    auto * lhs_raw = reinterpret_cast<datatype *>(lhs) + lhs_offset;
    auto * rhs_raw = reinterpret_cast<datatype *>(rhs) + rhs_offset;
    auto * rhs_ptr = 1 == lhs_size ? reinterpret_cast<datatype *>(lhs_raw) : reinterpret_cast<datatype *>(rhs_raw);
    lhs_raw        = 1 == lhs_size ? rhs_raw : lhs_raw;
    float   lhs_scale_val = 1 == lhs_size ? rhs_scale : lhs_scale;
    float   rhs_scale_val = 1 == lhs_size ? lhs_scale : rhs_scale;
    auto *  out_raw       = reinterpret_cast<datatype *>(out) + out_offset;
    int32_t i32_lhs_zp    = 1 == lhs_size ? static_cast<int32_t>(rhs_zero_point) : static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp    = 1 == lhs_size ? static_cast<int32_t>(lhs_zero_point) : static_cast<int32_t>(rhs_zero_point);
    int32_t i32_out_zp    = static_cast<int32_t>(out_zero_point);

    _spe_binary_quantize_u8u8u8_mul_vx(out_size, lhs_raw, rhs_ptr[0], out_raw, lhs_scale_val, i32_lhs_zp, rhs_scale_val,
                                       i32_rhs_zp, out_scale, out_zero_point);
}

spe_binary_quantize_function_def get_spe_binary_quantize_function(const uint64_t         march,
                                                                  const std::type_info & lhs_type,
                                                                  const std::type_info & rhs_type,
                                                                  const std::type_info & out_type,
                                                                  const spe_binary_op    op,
                                                                  const bool             vector_scalar) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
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
                    { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::PReLU, true,
                      spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU, true> },
                 { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::ADD, true,
                      spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, true> },
                 { typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::MUL, true,
                      spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, true> },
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
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
