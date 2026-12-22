// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "ime1/spe_kernel_helper.h"
#include "ime2/spe_kernel_helper.h"
#include "rvv/spe_kernel_helper.h"
#include "scalar/spe_kernel_helper.h"
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel {
spe_binary_function_def get_spe_binary_function(const uint64_t         march,
                                                const std::type_info & lhs_type,
                                                const std::type_info & rhs_type,
                                                const std::type_info & out_type,
                                                const spe_binary_op    op,
                                                const bool             vector_scalar) {
    spe_binary_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_binary_function(march, lhs_type, rhs_type, out_type, op, vector_scalar),
                            binary_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_binary_function(march, lhs_type, rhs_type, out_type, op, vector_scalar),
                          binary_scalar);

    return nullptr;
}

spe_binary_2d_function_def get_spe_binary_2d_function(const uint64_t         march,
                                                      const std::type_info & lhs_type,
                                                      const std::type_info & rhs_type,
                                                      const std::type_info & out_type,
                                                      const spe_binary_op    op) {
    spe_binary_2d_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_binary_2d_function(march, lhs_type, rhs_type, out_type, op),
                            binary_2d_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_binary_2d_function(march, lhs_type, rhs_type, out_type, op),
                          binary_2d_scalar);
    return nullptr;
}

spe_binary_quantize_function_def get_spe_binary_quantize_function(const uint64_t         march,
                                                                  const std::type_info & lhs_type,
                                                                  const std::type_info & rhs_type,
                                                                  const std::type_info & out_type,
                                                                  const spe_binary_op    op,
                                                                  const bool             vector_scalar) {
    spe_binary_quantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_binary_quantize_function(march, lhs_type, rhs_type, out_type, op, vector_scalar),
        binary_quantize_rvv);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_binary_quantize_function(march, lhs_type, rhs_type, out_type, op, vector_scalar),
        binary_quantize_scalar);
    return nullptr;
}

spe_unary_function_def get_spe_unary_function(const uint64_t         march,
                                              const std::type_info & in_type,
                                              const std::type_info & out_type,
                                              const spe_unary_op     op) {
    spe_unary_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_unary_function(march, in_type, out_type, op), unary_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_unary_function(march, in_type, out_type, op), unary_scalar);
    return nullptr;
}

spe_unary_quantize_function_def get_spe_unary_quantize_function(const uint64_t         march,
                                                                const std::type_info & in_type,
                                                                const std::type_info & out_type,
                                                                const spe_unary_op     op) {
    spe_unary_quantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_unary_quantize_function(march, in_type, out_type, op),
                            unary_quantize_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_unary_quantize_function(march, in_type, out_type, op),
                          unary_quantize_scalar);
    return nullptr;
}

spe_unary_2d_quantize_function_def get_spe_unary_2d_quantize_function(const uint64_t         march,
                                                                      const std::type_info & in_type,
                                                                      const std::type_info & out_type,
                                                                      const spe_unary_op     op) {
    spe_unary_2d_quantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_unary_2d_quantize_function(march, in_type, out_type, op),
                            unary_2d_quantize_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_unary_2d_quantize_function(march, in_type, out_type, op),
                          unary_2d_quantize_scalar);
    return nullptr;
}

spe_quantize_function_def get_spe_quantize_function(const uint64_t         march,
                                                    const std::type_info & in_type,
                                                    const std::type_info & out_type) {
    spe_quantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_quantize_function(march, in_type, out_type), quantize_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_quantize_function(march, in_type, out_type), quantize_scalar);
    return nullptr;
}

spe_quantize_function_def get_spe_quantize_with_scale_type_function(const uint64_t         march,
                                                                    const std::type_info & in_type,
                                                                    const std::type_info & scale_type,
                                                                    const std::type_info & out_type) {
    spe_quantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_quantize_with_scale_type_function(march, in_type, scale_type, out_type),
                            quantize_with_scale_type_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_quantize_with_scale_type_function(march, in_type, scale_type, out_type),
                          quantize_with_scale_type_scalar);
    return nullptr;
}

spe_dequantize_function_def get_spe_dequantize_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type) {
    spe_dequantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_dequantize_function(march, in_type, out_type), dequantize_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_dequantize_function(march, in_type, out_type), dequantize_scalar);
    return nullptr;
}

spe_cast_function_def get_spe_cast_function(const uint64_t         march,
                                            const std::type_info & in_type,
                                            const std::type_info & out_type) {
    spe_cast_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_cast_function(march, in_type, out_type), cast_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_cast_function(march, in_type, out_type), cast_scalar);
    return nullptr;
}

spe_reduce_function_def get_spe_reduce_function(const uint64_t         march,
                                                const std::type_info & in_type,
                                                const std::type_info & out_type,
                                                const spe_reduce_op    op) {
    spe_reduce_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_reduce_function(march, in_type, out_type, op), reduce_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_function(march, in_type, out_type, op), reduce_scalar);
    return nullptr;
}

spe_reduce_max_nc_function_def get_spe_reduce_max_nc_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    spe_reduce_max_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_reduce_max_nc_function(march, in_type, out_type, epilogue_type),
                            reduce_max_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_max_nc_function(march, in_type, out_type, epilogue_type),
                          reduce_max_nc_scalar);
    return nullptr;
}

spe_reduce_max_cn_function_def get_spe_reduce_max_cn_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    spe_reduce_max_cn_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_reduce_max_cn_function(march, in_type, out_type, epilogue_type),
                            reduce_max_cn_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_max_cn_function(march, in_type, out_type, epilogue_type),
                          reduce_max_cn_scalar);
    return nullptr;
}

spe_reduce_avg_nc_function_def get_spe_reduce_avg_nc_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    spe_reduce_avg_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_reduce_avg_nc_function(march, in_type, out_type, epilogue_type),
                            reduce_avg_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_avg_nc_function(march, in_type, out_type, epilogue_type),
                          reduce_avg_nc_scalar);
    return nullptr;
}

spe_reduce_sum_nc_function_def get_spe_reduce_sum_nc_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    spe_reduce_sum_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_reduce_sum_nc_function(march, in_type, out_type, epilogue_type),
                            reduce_sum_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_sum_nc_function(march, in_type, out_type, epilogue_type),
                          reduce_sum_nc_scalar);
    return nullptr;
}

spe_reduce_avg_cn_function_def get_spe_reduce_avg_cn_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    spe_reduce_avg_cn_function_def func;
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_avg_cn_function(march, in_type, out_type, epilogue_type),
                          reduce_avg_cn_scalar);
    return nullptr;
}

spe_reduce_sum_cn_function_def get_spe_reduce_sum_cn_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    spe_reduce_sum_cn_function_def func;
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_sum_cn_function(march, in_type, out_type, epilogue_type),
                          reduce_sum_cn_scalar);
    return nullptr;
}

spe_reduce_avg_cn_quantize_single_function_def get_spe_reduce_avg_cn_quantize_single_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    spe_reduce_avg_cn_quantize_single_function_def func;
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_reduce_avg_cn_quantize_single_function(march, in_type, out_type, epilogue_type),
        reduce_avg_cn_quantize_single_scalar);
    return nullptr;
}

spe_reduce_sum_cn_quantize_single_function_def get_spe_reduce_sum_cn_quantize_single_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    spe_reduce_sum_cn_quantize_single_function_def func;
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_reduce_sum_cn_quantize_single_function(march, in_type, out_type, epilogue_type),
        reduce_sum_cn_quantize_single_scalar);
    return nullptr;
}

spe_reduce_L2_nc_function_def get_spe_reduce_L2_nc_function(const uint64_t         march,
                                                            const std::type_info & in_type,
                                                            const std::type_info & out_type,
                                                            const size_t           epilogue_type) {
    spe_reduce_L2_nc_function_def func;
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_L2_nc_function(march, in_type, out_type, epilogue_type),
                          reduce_L2_nc_scalar);
    return nullptr;
}

spe_reduce_L2_cn_function_def get_spe_reduce_L2_cn_function(const uint64_t march, const std::type_info & datatype) {
    spe_reduce_L2_cn_function_def func;
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_reduce_L2_cn_function(march, datatype), reduce_L2_cn_scalar);
    return nullptr;
}

spe_reduce_avg_nc_quantize_single_function_def get_spe_reduce_avg_nc_quantize_single_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    spe_reduce_avg_nc_quantize_single_function_def func;
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_reduce_avg_nc_quantize_single_function(march, in_type, out_type, epilogue_type),
        reduce_avg_nc_quantize_single_rvv);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_reduce_avg_nc_quantize_single_function(march, in_type, out_type, epilogue_type),
        reduce_avg_nc_quantize_single_scalar);
    return nullptr;
}

spe_reduce_avg_nc_quantize_channel_function_def get_spe_reduce_avg_nc_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    spe_reduce_avg_nc_quantize_channel_function_def func;
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_reduce_avg_nc_quantize_channel_function(march, in_type, out_type, epilogue_type),
        reduce_avg_nc_quantize_channel_rvv);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_reduce_avg_nc_quantize_channel_function(march, in_type, out_type, epilogue_type),
        reduce_avg_nc_quantize_channel_scalar);
    return nullptr;
}

spe_reduce_sum_nc_quantize_single_function_def get_spe_reduce_sum_nc_quantize_single_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    spe_reduce_sum_nc_quantize_single_function_def func;
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_reduce_sum_nc_quantize_single_function(march, in_type, out_type, epilogue_type),
        reduce_sum_nc_quantize_single_rvv);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_reduce_sum_nc_quantize_single_function(march, in_type, out_type, epilogue_type),
        reduce_sum_nc_quantize_single_scalar);
    return nullptr;
}

spe_maxpool_nc_function_def get_spe_maxpool_nc_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type,
                                                        const size_t           kb,
                                                        const size_t           epilogue_type) {
    spe_maxpool_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_maxpool_nc_function(march, in_type, out_type, kb, epilogue_type),
                            maxpool_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_maxpool_nc_function(march, in_type, out_type, kb, epilogue_type),
                          maxpool_nc_scalar);
    return nullptr;
}

spe_avgpool_nc_function_def get_spe_avgpool_nc_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type,
                                                        const size_t           kb,
                                                        const size_t           epilogue_type) {
    spe_avgpool_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_avgpool_nc_function(march, in_type, out_type, kb, epilogue_type),
                            avgpool_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_avgpool_nc_function(march, in_type, out_type, kb, epilogue_type),
                          avgpool_nc_scalar);
    return nullptr;
}

spe_avgpool_nc_quantize_single_function_def get_spe_avgpool_nc_quantize_single_function(const uint64_t         march,
                                                                                        const std::type_info & in_type,
                                                                                        const std::type_info & out_type,
                                                                                        const size_t           kb,
                                                                                        const size_t epilogue_type) {
    spe_avgpool_nc_quantize_single_function_def func;
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_avgpool_nc_quantize_single_function(march, in_type, out_type, kb, epilogue_type),
        avgpool_nc_quantize_single_rvv);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_avgpool_nc_quantize_single_function(march, in_type, out_type, kb, epilogue_type),
        avgpool_nc_quantize_single_scalar);
    return nullptr;
}

spe_softmax_function_def get_spe_softmax_nc_function(const uint64_t march, const std::type_info & datatype) {
    spe_softmax_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_softmax_nc_function(march, datatype), softmax_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_softmax_nc_function(march, datatype), softmax_nc_scalar);
    return nullptr;
}

spe_softmax_quantize_single_function_def get_spe_softmax_nc_quantize_single_function(const uint64_t         march,
                                                                                     const std::type_info & datatype) {
    spe_softmax_quantize_single_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_softmax_nc_quantize_single_function(march, datatype),
                            softmax_nc_quantize_single_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_softmax_nc_quantize_single_function(march, datatype),
                          softmax_nc_quantize_single_scalar);
    return nullptr;
}

spe_softmax_function_def get_spe_softmax_cn_function(const uint64_t march, const std::type_info & datatype) {
    spe_softmax_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_softmax_cn_function(march, datatype), softmax_cn_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_softmax_cn_function(march, datatype), softmax_cn_scalar);
    return nullptr;
}

spe_softmax_quantize_single_function_def get_spe_softmax_cn_quantize_single_function(const uint64_t         march,
                                                                                     const std::type_info & datatype) {
    spe_softmax_quantize_single_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_softmax_cn_quantize_single_function(march, datatype),
                            softmax_cn_quantize_single_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_softmax_cn_quantize_single_function(march, datatype),
                          softmax_cn_quantize_single_scalar);
    return nullptr;
}

spe_memcpy_function_def get_spe_memcpy_function(const uint64_t march) {
    spe_memcpy_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_memcpy_function(march), memcpy_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_memcpy_function(march), memcpy_scalar);
    return nullptr;
}

spe_fill_n_function_def get_spe_fill_n_function(const uint64_t march, const size_t element_bytes) {
    spe_fill_n_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_fill_n_function(march, element_bytes), fill_n_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_fill_n_function(march, element_bytes), fill_n_scalar);
    return nullptr;
}

spe_memcpy2d_function_def get_spe_memcpy2d_function(const uint64_t march, const size_t element_bytes) {
    spe_memcpy2d_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_memcpy2d_function(march, element_bytes), memcpy2d_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_memcpy2d_function(march, element_bytes), memcpy2d_scalar);
    return nullptr;
}

spe_memcpy_quantize_function_def get_spe_memcpy_quantize_function(const uint64_t         march,
                                                                  const std::type_info & datatype) {
    spe_memcpy_quantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_memcpy_quantize_function(march, datatype), spe_memcpy_quantize_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_memcpy_quantize_function(march, datatype), spe_memcpy_quantize_scalar);
    return nullptr;
}

spe_memcpy2d_quantize_function_def get_spe_memcpy2d_quantize_function(const uint64_t         march,
                                                                      const std::type_info & datatype) {
    spe_memcpy2d_quantize_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_memcpy2d_quantize_function(march, datatype), spe_memcpy2d_quantize_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_memcpy2d_quantize_function(march, datatype),
                          spe_memcpy2d_quantize_scalar);
    return nullptr;
}

spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes) {
    spe_permute_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_permute_function(march, element_bytes), permute_ime2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_permute_function(march, element_bytes), permute_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_permute_function(march, element_bytes), permute_scalar);
    return nullptr;
}

spe_permute_3d_function_def get_spe_permute_3d_function(const uint64_t march, const size_t element_bytes) {
    spe_permute_3d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_permute_3d_function(march, element_bytes), permute_3d_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_permute_3d_function(march, element_bytes), permute_3d_scalar);
    return nullptr;
}

spe_resize_nearest_nc_function_def get_spe_resize_nearest_nc_function(
    const uint64_t                      march,
    const std::type_info &              datatype,
    const spe_resize_op_coordinate_mode coordinate_mode,
    const size_t                        rank) {
    spe_resize_nearest_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_resize_nearest_nc_function(march, datatype, coordinate_mode, rank),
                            resize_nearest_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_resize_nearest_nc_function(march, datatype, coordinate_mode, rank),
                          resize_nearest_nc_scalar);
    return nullptr;
}

spe_resize_linear_nc_function_def get_spe_resize_linear_nc_function(const uint64_t                      march,
                                                                    const std::type_info &              datatype,
                                                                    const spe_resize_op_coordinate_mode coordinate_mode,
                                                                    const size_t                        rank) {
    spe_resize_linear_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_resize_linear_nc_function(march, datatype, coordinate_mode, rank),
                            resize_linear_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_resize_linear_nc_function(march, datatype, coordinate_mode, rank),
                          resize_linear_nc_scalar);
    return nullptr;
}

spe_layernorm_function_def get_spe_layernorm_function(const uint64_t         march,
                                                      const std::type_info & datatype,
                                                      const bool             simplified) {
    spe_layernorm_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_layernorm_function(march, datatype, simplified), layernorm_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_layernorm_function(march, datatype, simplified), layernorm_scalar);
    return nullptr;
}

spe_layernorm_cn_function_def get_spe_layernorm_cn_function(const uint64_t march, const std::type_info & datatype) {
    spe_layernorm_cn_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_layernorm_cn_function(march, datatype), layernorm_cn_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_layernorm_cn_function(march, datatype), layernorm_cn_scalar);
    return nullptr;
}

spe_layernorm_nc_function_def get_spe_layernorm_nc_function(const uint64_t         march,
                                                            const std::type_info & datatype,
                                                            const bool             simplified) {
    spe_layernorm_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_layernorm_nc_function(march, datatype, simplified), layernorm_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_layernorm_nc_function(march, datatype, simplified),
                          layernorm_nc_scalar);
    return nullptr;
}

spe_skip_layernorm_function_def get_spe_skip_layernorm_function(const uint64_t         march,
                                                                const std::type_info & datatype,
                                                                const bool             simplified) {
    spe_skip_layernorm_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_skip_layernorm_function(march, datatype, simplified),
                            skip_layernorm_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_skip_layernorm_function(march, datatype, simplified),
                          skip_layernorm_scalar);
    return nullptr;
}

spe_skip_layernorm_nc_function_def get_spe_skip_layernorm_nc_function(const uint64_t         march,
                                                                      const std::type_info & datatype,
                                                                      const bool             simplified) {
    spe_skip_layernorm_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_skip_layernorm_nc_function(march, datatype, simplified),
                            skip_layernorm_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_skip_layernorm_nc_function(march, datatype, simplified),
                          skip_layernorm_nc_scalar);
    return nullptr;
}

spe_rotary_embedding_hd_function_def get_spe_rotary_embedding_hd_function(const uint64_t         march,
                                                                          const std::type_info & data_type,
                                                                          const std::type_info & cache_type,
                                                                          const bool             interleaved) {
    spe_rotary_embedding_hd_function_def func;
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_rotary_embedding_hd_function(march, data_type, cache_type, interleaved),
                          rotary_embedding_hd_scalar);
    return nullptr;
}

spe_dwconv2d_nc_function_def get_spe_dwconv2d_nc_function(const uint64_t         march,
                                                          const std::type_info & lhs_type,
                                                          const std::type_info & rhs_type,
                                                          const std::type_info & out_type,
                                                          const size_t           kh,
                                                          const size_t           kw,
                                                          const size_t           stride_h,
                                                          const size_t           stride_w,
                                                          const size_t           epilogue_type) {
    spe_dwconv2d_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func,
                            rvv::get_spe_dwconv2d_nc_function(march, lhs_type, rhs_type, out_type, kh, kw, stride_h,
                                                              stride_w, epilogue_type),
                            dwconv_rvv);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_dwconv2d_nc_function(march, lhs_type, rhs_type, out_type, kh, kw, stride_h,
                                                               stride_w, epilogue_type),
                          dwconv_scalar);
    return nullptr;
}

spe_dwconv_nc_function_def get_spe_dwconv_nc_function(const uint64_t         march,
                                                      const std::type_info & in_type,
                                                      const std::type_info & out_type,
                                                      const size_t           kb,
                                                      const size_t           epilogue_type) {
    spe_dwconv_nc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_dwconv_nc_function(march, in_type, out_type, kb, epilogue_type),
                            dwconv_nc_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_dwconv_nc_function(march, in_type, out_type, kb, epilogue_type),
                          dwconv_nc_scalar);
    return nullptr;
}

spe_dwconv_nc_quantize_channel_function_def get_spe_dwconv_nc_quantize_channel_function(const uint64_t         march,
                                                                                        const std::type_info & in_type,
                                                                                        const std::type_info & out_type,
                                                                                        const size_t           kb,
                                                                                        const size_t epilogue_type) {
    spe_dwconv_nc_quantize_channel_function_def func;
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_dwconv_nc_quantize_channel_function(march, in_type, out_type, kb, epilogue_type),
        dwconv_nc_quantize_channel_rvv);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_dwconv_nc_quantize_channel_function(march, in_type, out_type, kb, epilogue_type),
        dwconv_nc_quantize_channel_scalar);
    return nullptr;
}

spe_im2col_function_def get_spe_im2col_function(const uint64_t march, const size_t element_bytes, const size_t rank) {
    spe_im2col_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_im2col_function(march, element_bytes, rank), im2col_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_im2col_function(march, element_bytes, rank), im2col_scalar);
    return nullptr;
}

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function(const uint64_t           march,
                                                                const size_t             in_element_bytes,
                                                                const size_t             out_element_bytes,
                                                                const size_t             mb,
                                                                const size_t             kb,
                                                                const std::array<int, 2> expand_kernel_shape,
                                                                const std::array<int, 2> format_strides,
                                                                const std::array<int, 2> format_dilations) {
    spe_im2col_pack_2d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func,
        ime2::get_spe_im2col_pack_2d_function(march, in_element_bytes, out_element_bytes, mb, kb, expand_kernel_shape,
                                              format_strides, format_dilations),
        im2col_pack_2d_ime2);
    RISCV_RVV_FUNC_INSTANCE(func,
                            rvv::get_spe_im2col_pack_2d_function(march, in_element_bytes, out_element_bytes, mb, kb,
                                                                 expand_kernel_shape, format_strides, format_dilations),
                            im2col_pack_2d_rvv);
    GENERIC_FUNC_INSTANCE(
        func,
        scalar::get_spe_im2col_pack_2d_function(march, in_element_bytes, out_element_bytes, mb, kb, expand_kernel_shape,
                                                format_strides, format_dilations),
        im2col_pack_2d_scalar);
    return nullptr;
}

spe_patch_embedding_pack_3d_function_def get_spe_patch_embedding_pack_3d_function(
    const uint64_t           march,
    const size_t             in_element_bytes,
    const size_t             out_element_bytes,
    const size_t             mb,
    const size_t             nb,
    const std::array<int, 2> expand_kernel_shape,
    const std::array<int, 2> format_strides,
    const std::array<int, 2> format_dilations,
    const std::array<int, 4> expand_pad) {
    spe_patch_embedding_pack_3d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_patch_embedding_pack_3d_function(march, in_element_bytes, out_element_bytes,
                                                                            mb, nb, expand_kernel_shape, format_strides,
                                                                            format_dilations, expand_pad),
                             patch_embedding_pack_3d_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_patch_embedding_pack_3d_function(march, in_element_bytes, out_element_bytes,
                                                                           mb, nb, expand_kernel_shape, format_strides,
                                                                           format_dilations, expand_pad),
                          patch_embedding_pack_3d_scalar);
    return nullptr;
}

spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(
    const uint64_t           march,
    const size_t             in_element_bytes,
    const size_t             out_element_bytes,
    const size_t             mb,
    const size_t             kb,
    const size_t             channels,
    const std::array<int, 2> kernel_shape,
    const std::array<int, 2> dilations) {
    spe_patch_embedding_pack_3d_v2_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_patch_embedding_pack_3d_v2_function(
                                 march, in_element_bytes, out_element_bytes, mb, kb, channels, kernel_shape, dilations),
                             patch_embedding_pack_3d_v2_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_patch_embedding_pack_3d_v2_function(
                              march, in_element_bytes, out_element_bytes, mb, kb, channels, kernel_shape, dilations),
                          patch_embedding_pack_3d_v2_scalar);
    return nullptr;
}

spe_col2im_nwc_function_def get_spe_col2im_nwc_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type,
                                                        const size_t           rank,
                                                        size_t                 epilogue_type) {
    spe_col2im_nwc_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_col2im_nwc_function(march, in_type, out_type, rank, epilogue_type),
                            im2col_transpose_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_col2im_nwc_function(march, in_type, out_type, rank, epilogue_type),
                          im2col_transpose_scalar);
    return nullptr;
}

spe_pack_function_def get_spe_pack_function(const uint64_t march,
                                            const size_t   in_element_bytes,
                                            const size_t   out_element_bytes,
                                            const size_t   mb,
                                            const size_t   nb,
                                            const bool     perm_inner,
                                            const bool     perm_outer) {
    spe_pack_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func, ime2::get_spe_pack_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        pack_ime2);
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_pack_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        pack_rvv);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_pack_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        pack_scalar);
    return nullptr;
}

spe_pack_dnn_32x8_function_def get_spe_pack_dnn_32x8_function(const uint64_t march,
                                                              const size_t   in_element_bytes,
                                                              const size_t   out_element_bytes,
                                                              const size_t   mb,
                                                              const size_t   nb,
                                                              const bool     perm_inner,
                                                              const bool     perm_outer) {
    spe_pack_dnn_32x8_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_pack_dnn_32x8_function(march, in_element_bytes, out_element_bytes, mb, nb,
                                                                  perm_inner, perm_outer),
                             pack_dnn_32x8);
    return nullptr;
}

spe_unpack_function_def get_spe_unpack_function(const uint64_t march,
                                                const size_t   in_element_bytes,
                                                const size_t   out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb,
                                                const bool     perm_inner,
                                                const bool     perm_outer) {
    spe_unpack_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func, ime2::get_spe_unpack_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        unpack_ime2);
    GENERIC_FUNC_INSTANCE(
        func,
        scalar::get_spe_unpack_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        unpack_scalar);
    return nullptr;
}

spe_repack_function_def get_spe_repack_function(const uint64_t march,
                                                const size_t   in_out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb) {
    spe_pack_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_repack_function(march, in_out_element_bytes, mb, nb), repack_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_repack_function(march, in_out_element_bytes, mb, nb), repack_scalar);
    return nullptr;
}

spe_pack_slide_function_def get_spe_pack_slide_function(const uint64_t march,
                                                        const size_t   in_element_bytes,
                                                        const size_t   out_element_bytes,
                                                        const size_t   mb,
                                                        const size_t   nb,
                                                        const bool     perm_inner,
                                                        const bool     perm_outer) {
    spe_pack_slide_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func,
        ime2::get_spe_pack_slide_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        pack_slide_ime2);
    RISCV_RVV_FUNC_INSTANCE(
        func,
        rvv::get_spe_pack_slide_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        pack_slide_rvv);
    GENERIC_FUNC_INSTANCE(
        func,
        scalar::get_spe_pack_slide_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        pack_slide_scalar);
    return nullptr;
}

spe_pack_slide_shuffle_function_def get_spe_pack_slide_shuffle_function(const uint64_t march,
                                                                        const size_t   in_element_bytes,
                                                                        const size_t   out_element_bytes,
                                                                        const size_t   mb,
                                                                        const size_t   nb,
                                                                        const bool     perm_inner,
                                                                        const bool     perm_outer) {
    spe_pack_slide_shuffle_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_pack_slide_shuffle_function(march, in_element_bytes, out_element_bytes, mb,
                                                                       nb, perm_inner, perm_outer),
                             pack_slide_shuffle_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_pack_slide_shuffle_function(march, in_element_bytes, out_element_bytes, mb,
                                                                      nb, perm_inner, perm_outer),
                          pack_slide_shuffle_scalar);
    return nullptr;
}

spe_shuffle_pack_x4_function_def get_spe_shuffle_pack_x4_function(const uint64_t march,
                                                                  const size_t   nb,
                                                                  const size_t   kb) {
    spe_shuffle_pack_x4_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_shuffle_pack_x4_function(march, nb, kb), shuffle_pack_x4_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_shuffle_pack_x4_function(march, nb, kb), shuffle_pack_x4_scalar);
    return nullptr;
}

spe_direct_conv2d_function_def get_spe_direct_conv2d_function(const uint64_t         march,
                                                              const std::type_info & in_dtype,
                                                              const std::type_info & weight_dtype,
                                                              const std::type_info & out_dtype,
                                                              std::array<int, 3>     kernel_block,
                                                              int                    slide_h,
                                                              std::array<int, 2>     kernel_shape,
                                                              std::array<int, 2>     strides,
                                                              std::array<int, 2>     dilations,
                                                              size_t                 epilogue_type) {
    spe_direct_conv2d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func,
        ime2::get_spe_direct_conv2d_function(march, in_dtype, weight_dtype, out_dtype, kernel_block, slide_h,
                                             kernel_shape, strides, dilations, epilogue_type),
        direct_conv2d_ime2);
    GENERIC_FUNC_INSTANCE(
        func,
        scalar::get_spe_direct_conv2d_function(march, in_dtype, weight_dtype, out_dtype, kernel_block, slide_h,
                                               kernel_shape, strides, dilations, epilogue_type),
        direct_conv2d_scalar);
    return nullptr;
}

spe_direct_conv2d_quantize_channel_function_def get_spe_direct_conv2d_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_dtype,
    const std::type_info & weight_dtype,
    const std::type_info & out_dtype,
    std::array<int, 3>     kernel_block,
    int                    slide_h,
    std::array<int, 2>     kernel_shape,
    std::array<int, 2>     strides,
    std::array<int, 2>     dilations,
    size_t                 epilogue_type) {
    spe_direct_conv2d_quantize_channel_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func,
        ime2::get_spe_direct_conv2d_quantize_channel_function(march, in_dtype, weight_dtype, out_dtype, kernel_block,
                                                              slide_h, kernel_shape, strides, dilations, epilogue_type),
        direct_conv2d_quantize_channel_ime2);
    RISCV_IME1_FUNC_INSTANCE(
        func,
        ime1::get_spe_direct_conv2d_quantize_channel_function(march, in_dtype, weight_dtype, out_dtype, kernel_block,
                                                              slide_h, kernel_shape, strides, dilations, epilogue_type),
        direct_conv2d_quantize_channel_ime1);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_direct_conv2d_quantize_channel_function(
                              march, in_dtype, weight_dtype, out_dtype, kernel_block, slide_h, kernel_shape, strides,
                              dilations, epilogue_type),
                          direct_conv2d_quantize_channel_scalar);
    return nullptr;
}

spe_direct_conv1d_quantize_channel_function_def get_spe_direct_conv1d_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_dtype,
    const std::type_info & weight_dtype,
    const std::type_info & out_dtype,
    std::array<int, 3>     kernel_block,
    size_t                 kernel_w,
    size_t                 epilogue_type) {
    spe_direct_conv1d_quantize_channel_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_direct_conv1d_quantize_channel_function(
                                 march, in_dtype, weight_dtype, out_dtype, kernel_block, kernel_w, epilogue_type),
                             direct_conv1d_quantize_channel_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_direct_conv1d_quantize_channel_function(
                              march, in_dtype, weight_dtype, out_dtype, kernel_block, kernel_w, epilogue_type),
                          direct_conv1d_quantize_channel_scalar);
    return nullptr;
}

spe_mmt4d_function_def get_spe_mmt4d_function(const uint64_t         march,
                                              const std::type_info & lhs_type,
                                              const std::type_info & rhs_type,
                                              const std::type_info & out_type,
                                              std::array<int, 3>     kernel_block,
                                              bool                   blockwise_output,
                                              size_t                 epilogue_type) {
    spe_mmt4d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_mmt4d_function(march, lhs_type, rhs_type, out_type, kernel_block,
                                                          blockwise_output, epilogue_type),
                             mmt4d_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_mmt4d_function(march, lhs_type, rhs_type, out_type, kernel_block,
                                                         blockwise_output, epilogue_type),
                          mmt4d_scalar);
    return nullptr;
}

spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function(const uint64_t         march,
                                                                const std::type_info & lhs_type,
                                                                const std::type_info & rhs_type,
                                                                const std::type_info & out_type,
                                                                std::array<int, 3>     kernel_block,
                                                                bool                   blockwise_output,
                                                                size_t                 epilogue_type) {
    spe_mmt4d_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_mmt4d_quantize_function(march, lhs_type, rhs_type, out_type, kernel_block,
                                                                   blockwise_output, epilogue_type),
                             mmt4d_quantize_ime2);
    RISCV_IME1_FUNC_INSTANCE(func,
                             ime1::get_spe_mmt4d_quantize_function(march, lhs_type, rhs_type, out_type, kernel_block,
                                                                   blockwise_output, epilogue_type),
                             mmt4d_quantize_ime1);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_mmt4d_quantize_function(march, lhs_type, rhs_type, out_type, kernel_block,
                                                                  blockwise_output, epilogue_type),
                          mmt4d_quantize_scalar);
    return nullptr;
}

spe_mmt4d_transb_function_def get_spe_mmt4d_transb_function(const uint64_t         march,
                                                            const std::type_info & lhs_type,
                                                            const std::type_info & rhs_type,
                                                            const std::type_info & out_type,
                                                            std::array<int, 3>     kernel_block,
                                                            bool                   blockwise_output,
                                                            size_t                 epilogue_type) {
    spe_mmt4d_transb_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func,
                            rvv::get_spe_mmt4d_transb_function(march, lhs_type, rhs_type, out_type, kernel_block,
                                                               blockwise_output, epilogue_type),
                            mmt4d_transb_rvv);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_mmt4d_transb_function(march, lhs_type, rhs_type, out_type, kernel_block,
                                                                blockwise_output, epilogue_type),
                          mmt4d_transb_scalar);
    return nullptr;
}

spe_mmt4d_repack_quantize_function_def get_spe_mmt4d_repack_quantize_function(const uint64_t         march,
                                                                              const std::type_info & lhs_type,
                                                                              const std::type_info & rhs_type,
                                                                              const std::type_info & out_type,
                                                                              std::array<int, 3>     kernel_block,
                                                                              size_t                 epilogue_type) {
    spe_mmt4d_repack_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func,
        ime2::get_spe_mmt4d_repack_quantize_function(march, lhs_type, rhs_type, out_type, kernel_block, epilogue_type),
        mmt4d_repack_quantize_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_mmt4d_repack_quantize_function(march, lhs_type, rhs_type, out_type,
                                                                         kernel_block, epilogue_type),
                          mmt4d_repack_quantize_scalar);
    return nullptr;
}

spe_mmt4d_repack_function_def get_spe_mmt4d_repack_function(const uint64_t         march,
                                                            const std::type_info & lhs_type,
                                                            const std::type_info & rhs_type,
                                                            const std::type_info & out_type,
                                                            std::array<int, 3>     kernel_block,
                                                            size_t                 epilogue_type) {
    spe_mmt4d_repack_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func, ime2::get_spe_mmt4d_repack_function(march, lhs_type, rhs_type, out_type, kernel_block, epilogue_type),
        mmt4d_repack_ime2);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_mmt4d_repack_function(march, lhs_type, rhs_type, out_type, kernel_block, epilogue_type),
        mmt4d_repack_scalar);
    return nullptr;
}

spe_split_function_def get_spe_split_function(const uint64_t march, const size_t element_bytes) {
    spe_split_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_split_function(march, element_bytes), split_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_split_function(march, element_bytes), split_scalar);
    return nullptr;
}

spe_concat_quantize_function_def get_spe_concat_quantize_function(const uint64_t march, const size_t element_bytes) {
    spe_concat_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_concat_quantize_function(march, element_bytes), concat_quantize_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_concat_quantize_function(march, element_bytes), concat_quantize_scalar);
    return nullptr;
}

spe_concat_function_def get_spe_concat_function(const uint64_t march, const size_t element_bytes) {
    spe_concat_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_concat_function(march, element_bytes), concat_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_concat_function(march, element_bytes), concat_scalar);
    return nullptr;
}

spe_pad_function_def get_spe_pad_function(const uint64_t march, const size_t element_bytes, const SpinePadMode mode) {
    spe_pad_function_def func;
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_pad_function(march, element_bytes, mode), pad_scalar);
    return nullptr;
}

// V2 kernel factories.
spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    spe_mmt4d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_function_v2(march, operands, epilogue), spe_mmt4d_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_mmt4d_function_v2(march, operands, epilogue), spe_mmt4d_rvv_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_function_v2(march, operands, epilogue), spe_mmt4d_scalar_v2);
    return nullptr;
}

spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(uint64_t        march,
                                                                   std::type_index operands,
                                                                   size_t          epilogue) {
    spe_mmt4d_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_quantize_ime2_v2);
    RISCV_IME1_FUNC_INSTANCE(func, ime1::get_spe_mmt4d_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_quantize_ime1_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_quantize_function_v2(march, operands, epilogue),
                          spe_mmt4d_quantize_scalar_v2);
    return nullptr;
}

spe_mmt4d_add_function_def get_spe_mmt4d_add_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    spe_mmt4d_add_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_add_function_v2(march, operands, epilogue),
                             spe_mmt4d_add_ime2_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_add_function_v2(march, operands, epilogue),
                          spe_mmt4d_add_scalar_v2);
    return nullptr;
}

spe_mmt4d_add_quantize_function_def get_spe_mmt4d_add_quantize_function_v2(uint64_t        march,
                                                                           std::type_index operands,
                                                                           size_t          epilogue) {
    spe_mmt4d_add_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_add_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_add_quantize_ime2_v2);
    RISCV_IME1_FUNC_INSTANCE(func, ime1::get_spe_mmt4d_add_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_add_quantize_ime1_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_add_quantize_function_v2(march, operands, epilogue),
                          spe_mmt4d_add_quantize_scalar_v2);
    return nullptr;
}

spe_pack_function_def get_spe_pack_function_v2(uint64_t march, std::type_index layout) {
    spe_pack_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_pack_function_v2(march, layout), pack_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_pack_function_v2(march, layout), pack_rvv_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_pack_function_v2(march, layout), pack_scalar_v2);
    return nullptr;
}

spe_pack_slide_function_def get_spe_pack_slide_function_v2(uint64_t march, std::type_index layout) {
    spe_pack_slide_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_pack_slide_function_v2(march, layout), slide_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_pack_slide_function_v2(march, layout), slide_rvv_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_pack_slide_function_v2(march, layout), slide_scalar_v2);
    return nullptr;
}

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t                   march,
                                                                   std::type_index            layout,
                                                                   const std::array<int, 2> & kernel_shape,
                                                                   const std::array<int, 2> & strides,
                                                                   const std::array<int, 2> & dilations) {
    spe_im2col_pack_2d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_im2col_pack_2d_function_v2(march, layout, kernel_shape, strides, dilations),
                             im2col_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_im2col_pack_2d_function_v2(march, layout, kernel_shape, strides, dilations), im2col_rvv_v2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_im2col_pack_2d_function_v2(march, layout, kernel_shape, strides, dilations),
                          im2col_scalar_v2);
    return nullptr;
}

}  // namespace mlir::speir::spekernel
