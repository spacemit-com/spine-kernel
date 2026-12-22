// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef SPE_MMT4D_INNER_KERNEL_IME2_H
#define SPE_MMT4D_INNER_KERNEL_IME2_H

#include "spe_kernel_helper.h"
#include "spe_mmt4d_asm.h"

namespace mlir::speir::spekernel::ime2 {

/**
 * @brief FP16 GEMM kernel with FP32 bias and minmax clipping
 *
 * Computes: C = clip(A @ B + bias, min, max)
 * Where bias is FP32 format
 *
 * @param m     Number of output rows (up to 16)
 * @param n     Number of output columns (up to 32)
 * @param kc    Number of K iterations
 * @param a     Pointer to A matrix (packed format)
 * @param b     Pointer to B matrix (packed format)
 * @param bias  Pointer to FP32 bias vector (can be nullptr)
 * @param c     Pointer to output C matrix
 * @param c_stride  Row stride of C matrix in bytes
 * @param min_value Minimum clipping value (FP16)
 * @param max_value Maximum clipping value (FP16)
 */
SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_bias_minmax(size_t       m,
                                                              size_t       n,
                                                              size_t       kc,
                                                              const void * a,
                                                              const void * b,
                                                              const void * bias,
                                                              int8_t *     c,
                                                              size_t       c_stride,
                                                              _spe_fp16_   min_value,
                                                              _spe_fp16_   max_value) {
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [bias] "r"(bias), [n] "r"(n), [kc] "r"(kc), [min] "f"(min_value),
          [max] "f"(max_value), [cs] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

/**
 * @brief FP16 GEMM kernel with FP32 bias, scalar FP32 PReLU, and minmax clipping
 *
 * Computes: C = clip(prelu(A @ B + bias, alpha), min, max)
 * Where bias and alpha are FP32 format
 *
 * @param m     Number of output rows (up to 16)
 * @param n     Number of output columns (up to 32)
 * @param kc    Number of K iterations
 * @param a     Pointer to A matrix (packed format)
 * @param b     Pointer to B matrix (packed format)
 * @param bias  Pointer to FP32 bias vector (can be nullptr)
 * @param c     Pointer to output C matrix
 * @param c_stride  Row stride of C matrix in bytes
 * @param alpha Scalar PReLU alpha
 * @param min_value Minimum clipping value (FP16)
 * @param max_value Maximum clipping value (FP16)
 */
SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_bias_prelu_minmax(size_t       m,
                                                                    size_t       n,
                                                                    size_t       kc,
                                                                    const void * a,
                                                                    const void * b,
                                                                    const void * bias,
                                                                    int8_t *     c,
                                                                    size_t       c_stride,
                                                                    float        alpha,
                                                                    _spe_fp16_   min_value,
                                                                    _spe_fp16_   max_value) {
    const float zero_value = 0.0f;
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_PRELU_MINMAX

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [bias] "r"(bias), [n] "r"(n), [kc] "r"(kc), [alpha] "f"(alpha),
          [zero] "f"(zero_value), [min] "f"(min_value), [max] "f"(max_value), [cs] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

/**
 * @brief FP16 GEMM kernel with FP32 bias, scalar FP32 LeakyRelu, and minmax clipping
 *
 * Computes: C = clip(leakyrelu(A @ B + bias, alpha), min, max)
 * Where bias and alpha are FP32 format
 */
SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_bias_leakyrelu_minmax(size_t       m,
                                                                        size_t       n,
                                                                        size_t       kc,
                                                                        const void * a,
                                                                        const void * b,
                                                                        const void * bias,
                                                                        int8_t *     c,
                                                                        size_t       c_stride,
                                                                        float        alpha,
                                                                        _spe_fp16_   min_value,
                                                                        _spe_fp16_   max_value) {
    const float zero_value = 0.0f;
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_LEAKYRELU_MINMAX

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [bias] "r"(bias), [n] "r"(n), [kc] "r"(kc), [alpha] "f"(alpha),
          [zero] "f"(zero_value), [min] "f"(min_value), [max] "f"(max_value), [cs] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

/**
 * @brief FP16 GEMM kernel with no epilogue (NONE)
 *
 * Computes: C = A @ B
 * No bias addition, no clipping
 *
 * @param m     Number of output rows (up to 16)
 * @param n     Number of output columns (up to 32)
 * @param kc    Number of K iterations
 * @param a     Pointer to A matrix (packed format)
 * @param b     Pointer to B matrix (packed format)
 * @param c     Pointer to output C matrix
 * @param c_stride  Row stride of C matrix in bytes
 */
SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_none(size_t       m,
                                                       size_t       n,
                                                       size_t       kc,
                                                       const void * a,
                                                       const void * b,
                                                       int8_t *     c,
                                                       size_t       c_stride) {
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_NONE

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [n] "r"(n), [kc] "r"(kc), [cs] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

/**
 * @brief FP16 GEMM kernel with FP16 bias (half precision) and minmax clipping
 *
 * Computes: C = clip(A @ B + bias, min, max)
 * Where bias is FP16 format (half precision)
 *
 * @param m     Number of output rows (up to 16)
 * @param n     Number of output columns (up to 32)
 * @param kc    Number of K iterations
 * @param a     Pointer to A matrix (packed format)
 * @param b     Pointer to B matrix (packed format)
 * @param bias  Pointer to FP16 bias vector (can be nullptr)
 * @param c     Pointer to output C matrix
 * @param c_stride  Row stride of C matrix in bytes
 * @param min_value Minimum clipping value (FP16)
 * @param max_value Maximum clipping value (FP16)
 */
SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_hp_bias_minmax(size_t       m,
                                                                 size_t       n,
                                                                 size_t       kc,
                                                                 const void * a,
                                                                 const void * b,
                                                                 const void * bias,
                                                                 int8_t *     c,
                                                                 size_t       c_stride,
                                                                 _spe_fp16_   min_value,
                                                                 _spe_fp16_   max_value) {
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_HP_BIAS_MINMAX

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [bias] "r"(bias), [n] "r"(n), [kc] "r"(kc), [min] "f"(min_value),
          [max] "f"(max_value), [cs] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

/**
 * @brief FP16 GEMM kernel with FP32 bias, minmax clipping, and inplace add
 *
 * Computes: C = clip(A @ B + bias + C_old, min, max)
 * Where C_old is the existing value at output location (residual connection)
 *
 * @param m     Number of output rows (up to 16)
 * @param n     Number of output columns (up to 32)
 * @param kc    Number of K iterations
 * @param a     Pointer to A matrix (packed format)
 * @param b     Pointer to B matrix (packed format)
 * @param bias  Pointer to FP32 bias vector (can be nullptr)
 * @param c     Pointer to output C matrix (also contains input for inplace add)
 * @param c_stride  Row stride of C matrix in bytes
 * @param min_value Minimum clipping value (FP16)
 * @param max_value Maximum clipping value (FP16)
 */
SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_bias_minmax_inplace_add(size_t       m,
                                                                          size_t       n,
                                                                          size_t       kc,
                                                                          const void * a,
                                                                          const void * b,
                                                                          const void * bias,
                                                                          int8_t *     c,
                                                                          size_t       c_stride,
                                                                          _spe_fp16_   min_value,
                                                                          _spe_fp16_   max_value) {
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX_INPLACE

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [bias] "r"(bias), [n] "r"(n), [kc] "r"(kc), [min] "f"(min_value),
          [max] "f"(max_value), [cs] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_bias_minmax_add(size_t       m,
                                                                  size_t       n,
                                                                  size_t       kc,
                                                                  const void * a,
                                                                  const void * b,
                                                                  const void * bias,
                                                                  const void * out_rhs,
                                                                  size_t       out_rhs_stride,
                                                                  int8_t *     c,
                                                                  size_t       c_stride,
                                                                  _spe_fp16_   min_value,
                                                                  _spe_fp16_   max_value) {
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX_INPLACE_IMPL(_BIAS, "%[out_rhs]", "%[out_rhs_s]", _N, _M, _TMP_VL, _TMP_KC, _A0)

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [bias] "r"(bias), [out_rhs] "r"(out_rhs), [out_rhs_s] "r"(out_rhs_stride), [n] "r"(n),
          [kc] "r"(kc), [min] "f"(min_value), [max] "f"(max_value), [cs] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

/**
 * @brief FP16 GEMM kernel with no epilogue (NONE)
 *
 * Computes: C = A @ B * f_scalar
 * No bias addition, no clipping
 *
 * @param m     Number of output rows (up to 16)
 * @param n     Number of output columns (up to 32)
 * @param kc    Number of K iterations
 * @param a     Pointer to A matrix (packed format)
 * @param b     Pointer to B matrix (packed format)
 * @param c     Pointer to output C matrix
 * @param c_stride  Row stride of C matrix in bytes
 * @param f_scalar  f_scalar
 */
SPINE_FORCE_INLINE void _spe_hpgemm_impl_m16n32k8_mulscalar(size_t       m,
                                                            size_t       n,
                                                            size_t       kc,
                                                            const void * a,
                                                            const void * b,
                                                            int8_t *     c,
                                                            size_t       c_stride,
                                                            _spe_fp16_   f_scalar) {
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT

        MMT4D_FP16_M16N32K8_COMPUTE_LOOP

        MMT4D_FP16_M16N32K8_POSTPROCESS_MULSCALAR

        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+r"(c), [m] "+r"(m)
        : [a] "r"(a), [b] "r"(b), [n] "r"(n), [kc] "r"(kc), [cs] "r"(c_stride), [fscalar] "f"(f_scalar)
        : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4");
}

}  // namespace mlir::speir::spekernel::ime2

#endif  // SPE_MMT4D_INNER_KERNEL_IME2_H
