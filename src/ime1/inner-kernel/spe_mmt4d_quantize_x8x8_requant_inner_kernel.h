// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x8x8_asm.h"

namespace mlir::speir::spekernel::ime1 {

/* ============================================================================
 *  HP (FP16) bias_clip kernels
 * ============================================================================ */

// --- m4n16k8 s8 hp ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m4n16k8_exact_rq_hp_bias_clip(void *     lhs,
                                                                                 void *     rhs,
                                                                                 void *     out,
                                                                                 void *     scale,
                                                                                 void *     bias,
                                                                                 int64_t    kc,
                                                                                 int64_t    k,
                                                                                 int64_t    valid_m,
                                                                                 int64_t    valid_n,
                                                                                 int64_t    out_stride,
                                                                                 _spe_fp16_ max_f,
                                                                                 _spe_fp16_ min_f) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M4N16K8_PREPROCESS

        MMT4D_QUANTIZE_S8_M4N16K8_COMPUTE

        MMT4D_QUANTIZE_M4N16K8_POSTPROCESS_HP

        MMT4D_QUANTIZE_M4N16K8_STORE_HP
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [scale] "r"(scale), [bias] "r"(bias),
          [fmax] "f"((_spe_fp16_) max_f), [fmin] "f"((_spe_fp16_) min_f),
          [out_stride1] "r"(out_stride), [out] "r"(out)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m8n16k8 s8 hp ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_hp_bias_clip(void *     lhs,
                                                                                 void *     rhs,
                                                                                 void *     out,
                                                                                 void *     scale,
                                                                                 void *     bias,
                                                                                 int64_t    kc,
                                                                                 int64_t    k,
                                                                                 int64_t    valid_m,
                                                                                 int64_t    valid_n,
                                                                                 int64_t    out_stride,
                                                                                 _spe_fp16_ max_f,
                                                                                 _spe_fp16_ min_f) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM

        MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP

        MMT4D_QUANTIZE_M8N16K8_STORE_HP
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [scale] "r"(scale), [bias] "r"(bias),
          [fmax] "f"((_spe_fp16_) max_f), [fmin] "f"((_spe_fp16_) min_f),
          [out_stride1] "r"(out_stride), [out] "r"(out)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m16n8k8 s8 hp ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n8k8_exact_rq_hp_bias_clip(void *     lhs,
                                                                                 void *     rhs,
                                                                                 void *     out,
                                                                                 void *     scale,
                                                                                 void *     bias,
                                                                                 int64_t    kc,
                                                                                 int64_t    k,
                                                                                 int64_t    valid_m,
                                                                                 int64_t    valid_n,
                                                                                 int64_t    out_stride,
                                                                                 _spe_fp16_ max_f,
                                                                                 _spe_fp16_ min_f) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M16N8K8_PREPROCESS

        MMT4D_QUANTIZE_S8_M16N8K8_COMPUTE

        MMT4D_QUANTIZE_M16N8K8_POSTPROCESS_HP

        MMT4D_QUANTIZE_M16N8K8_STORE_HP
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [scale] "r"(scale), [bias] "r"(bias),
          [fmax] "f"((_spe_fp16_) max_f), [fmin] "f"((_spe_fp16_) min_f),
          [out_stride1] "r"(out_stride), [out] "r"(out)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

/* ============================================================================
 *  HP (FP16) bias_clip_inplaceadd kernel
 * ============================================================================ */

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_hp_bias_clip_inplaceadd(void *     lhs,
                                                                                            void *     rhs,
                                                                                            void *     out,
                                                                                            void *     scale,
                                                                                            void *     bias,
                                                                                            int64_t    kc,
                                                                                            int64_t    k,
                                                                                            int64_t    valid_m,
                                                                                            int64_t    valid_n,
                                                                                            int64_t    out_stride,
                                                                                            int32_t    rhs_zero_point,
                                                                                            float      rhs_scale,
                                                                                            int32_t    out_zero_point,
                                                                                            float      out_scale,
                                                                                            _spe_fp16_ max_f,
                                                                                            _spe_fp16_ min_f) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM

        MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP

        MMT4D_QUANTIZE_M8N16K8_STORE_INPLACE_ADD
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [scale] "r"(scale), [bias] "r"(bias),
          [fmax] "f"((_spe_fp16_) max_f), [fmin] "f"((_spe_fp16_) min_f),
          [out_stride1] "r"(out_stride), [out] "r"(out),
          [rhs_zp] "f"((_spe_fp16_)(rhs_zero_point)),
          [rhs_scale] "f"((_spe_fp16_)(rhs_scale)),
          [out_zp] "f"((_spe_fp16_)(out_zero_point)),
          [out_scale] "f"((_spe_fp16_)(out_scale))
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_hp_bias_clip_add(const void * lhs,
                                                                                     const void * rhs,
                                                                                     const void * out_rhs,
                                                                                     void *       out,
                                                                                     const void * scale,
                                                                                     const void * bias,
                                                                                     int64_t      kc,
                                                                                     int64_t      valid_m,
                                                                                     int64_t      valid_n,
                                                                                     int64_t      out_rhs_stride,
                                                                                     int64_t      out_stride,
                                                                                     int32_t      rhs_zero_point,
                                                                                     float        rhs_scale,
                                                                                     int32_t      out_zero_point,
                                                                                     float        out_scale,
                                                                                     _spe_fp16_   max_f,
                                                                                     _spe_fp16_   min_f) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM

        MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP

        MMT4D_QUANTIZE_M8N16K8_STORE_ADD
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [scale] "r"(scale), [bias] "r"(bias),
          [fmax] "f"((_spe_fp16_) max_f), [fmin] "f"((_spe_fp16_) min_f),
          [out_rhs] "m"(out_rhs), [out_rhs_stride] "m"(out_rhs_stride),
          [out_stride1] "r"(out_stride), [out] "r"(out),
          [rhs_zp] "f"((_spe_fp16_)(rhs_zero_point)),
          [rhs_scale] "f"((_spe_fp16_)(rhs_scale)),
          [out_zp] "f"((_spe_fp16_)(out_zero_point)),
          [out_scale] "f"((_spe_fp16_)(out_scale))
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31");
    // clang-format on
}

/* ============================================================================
 *  INT colrow_bias_clip kernels  (s8 & u8 pairs)
 * ============================================================================ */

// --- m8n8k8 s8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n8k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                    void *  rhs,
                                                                                    void *  out,
                                                                                    void *  cols_sum,
                                                                                    void *  rows_sum,
                                                                                    void *  scale,
                                                                                    void *  bias,
                                                                                    int64_t kc,
                                                                                    int64_t valid_m,
                                                                                    int64_t valid_n,
                                                                                    int64_t out_stride,
                                                                                    int32_t zp_i32,
                                                                                    int32_t max_i,
                                                                                    int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N8K8_PREPROCESS

        MMT4D_QUANTIZE_S8_M8N8K8_COMPUTE

        MMT4D_QUANTIZE_M8N8K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M8N8K8_STORE_INT_S8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m), [colsum] "r"(cols_sum),
          [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(zp_i32), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m8n8k8 u8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u8u8u8_m8n8k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                    void *  rhs,
                                                                                    void *  out,
                                                                                    void *  cols_sum,
                                                                                    void *  rows_sum,
                                                                                    void *  scale,
                                                                                    void *  bias,
                                                                                    int64_t kc,
                                                                                    int64_t valid_m,
                                                                                    int64_t valid_n,
                                                                                    int64_t out_stride,
                                                                                    int32_t zp_i32,
                                                                                    int32_t max_i,
                                                                                    int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N8K8_PREPROCESS

        MMT4D_QUANTIZE_U8_M8N8K8_COMPUTE

        MMT4D_QUANTIZE_M8N8K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M8N8K8_STORE_INT_U8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m), [colsum] "r"(cols_sum),
          [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(zp_i32), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m8n16k8 s8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                     void *  rhs,
                                                                                     void *  out,
                                                                                     void *  cols_sum,
                                                                                     void *  rows_sum,
                                                                                     void *  scale,
                                                                                     void *  bias,
                                                                                     int64_t kc,
                                                                                     int64_t valid_m,
                                                                                     int64_t valid_n,
                                                                                     int64_t out_stride,
                                                                                     int32_t out_zp,
                                                                                     int32_t max_i,
                                                                                     int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_COLSUM

        MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M8N16K8_STORE_INT_S8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m), [colsum] "r"(cols_sum),
          [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(out_zp), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_colrow_bias_clip_inplaceadd(
    const int8_t *  lhs,
    const int8_t *  rhs,
    int8_t *        out,
    const int32_t * cols_sum,
    const int32_t * rows_sum,
    const float *   scale,
    const float *   bias,
    int64_t         kc,
    int64_t         valid_m,
    int64_t         valid_n,
    int64_t         out_stride,
    float           min_f,
    float           max_f,
    float           out_scale,
    float           rhs_out_scale,
    float           tail_zp) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_COLSUM
        MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32_INPLACE_ADD
        MMT4D_QUANTIZE_M8N16K8_STORE_INT_S8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [row_sum] "r"(rows_sum), [scale] "r"(scale), [bias] "r"(bias),
          [fmin] "f"(min_f), [fmax] "f"(max_f), [out_scale] "f"(out_scale), [rhs_out_scale] "f"(rhs_out_scale),
          [tail_zp] "f"(tail_zp), [out_stride1] "r"(out_stride), [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31");
    // clang-format on
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_colrow_bias_clip_add(const int8_t *  lhs,
                                                                                         const int8_t *  rhs,
                                                                                         const int8_t *  out_rhs,
                                                                                         int8_t *        out,
                                                                                         const int32_t * cols_sum,
                                                                                         const int32_t * rows_sum,
                                                                                         const float *   scale,
                                                                                         const float *   bias,
                                                                                         int64_t         kc,
                                                                                         int64_t         valid_m,
                                                                                         int64_t         valid_n,
                                                                                         int64_t         out_rhs_stride,
                                                                                         int64_t         out_stride,
                                                                                         float           min_f,
                                                                                         float           max_f,
                                                                                         float           out_scale,
                                                                                         float           rhs_out_scale,
                                                                                         float           tail_zp) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_COLSUM
        MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32_ADD
        MMT4D_QUANTIZE_M8N16K8_STORE_INT_S8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [row_sum] "r"(rows_sum), [scale] "r"(scale), [bias] "r"(bias),
          [fmin] "f"(min_f), [fmax] "f"(max_f), [out_scale] "f"(out_scale), [rhs_out_scale] "f"(rhs_out_scale),
          [tail_zp] "f"(tail_zp), [out_rhs] "m"(out_rhs), [out_rhs_stride] "m"(out_rhs_stride),
          [out_stride1] "r"(out_stride), [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31");
    // clang-format on
}

// --- m8n16k8 u8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u8u8u8_m8n16k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                     void *  rhs,
                                                                                     void *  out,
                                                                                     void *  cols_sum,
                                                                                     void *  rows_sum,
                                                                                     void *  scale,
                                                                                     void *  bias,
                                                                                     int64_t kc,
                                                                                     int64_t valid_m,
                                                                                     int64_t valid_n,
                                                                                     int64_t out_stride,
                                                                                     int32_t out_zp,
                                                                                     int32_t max_i,
                                                                                     int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_COLSUM

        MMT4D_QUANTIZE_M8N16K8_COMPUTE_U8

        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M8N16K8_STORE_INT_U8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m), [colsum] "r"(cols_sum),
          [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(out_zp), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m16n8k8 s8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n8k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                     void *  rhs,
                                                                                     void *  out,
                                                                                     void *  cols_sum,
                                                                                     void *  rows_sum,
                                                                                     void *  scale,
                                                                                     void *  bias,
                                                                                     int64_t kc,
                                                                                     int64_t valid_m,
                                                                                     int64_t valid_n,
                                                                                     int64_t out_stride,
                                                                                     int32_t zp_i32,
                                                                                     int32_t max_i,
                                                                                     int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M16N8K8_PREPROCESS

        MMT4D_QUANTIZE_S8_M16N8K8_COMPUTE

        MMT4D_QUANTIZE_M16N8K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M16N8K8_STORE_INT_S8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(zp_i32), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m16n8k8 u8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u8u8u8_m16n8k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                     void *  rhs,
                                                                                     void *  out,
                                                                                     void *  cols_sum,
                                                                                     void *  rows_sum,
                                                                                     void *  scale,
                                                                                     void *  bias,
                                                                                     int64_t kc,
                                                                                     int64_t valid_m,
                                                                                     int64_t valid_n,
                                                                                     int64_t out_stride,
                                                                                     int32_t zp_i32,
                                                                                     int32_t max_i,
                                                                                     int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M16N8K8_PREPROCESS

        MMT4D_QUANTIZE_U8_M16N8K8_COMPUTE

        MMT4D_QUANTIZE_M16N8K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M16N8K8_STORE_INT_U8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(zp_i32), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m4n16k8 s8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m4n16k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                     void *  rhs,
                                                                                     void *  out,
                                                                                     void *  cols_sum,
                                                                                     void *  rows_sum,
                                                                                     void *  scale,
                                                                                     void *  bias,
                                                                                     int64_t kc,
                                                                                     int64_t valid_m,
                                                                                     int64_t valid_n,
                                                                                     int64_t out_stride,
                                                                                     int32_t zp_i32,
                                                                                     int32_t max_i,
                                                                                     int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M4N16K8_PREPROCESS

        MMT4D_QUANTIZE_S8_M4N16K8_COMPUTE

        MMT4D_QUANTIZE_M4N16K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M4N16K8_STORE_INT_S8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(zp_i32), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m4n16k8 u8 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_u8u8u8_m4n16k8_exact_rq_colrow_bias_clip(void *  lhs,
                                                                                     void *  rhs,
                                                                                     void *  out,
                                                                                     void *  cols_sum,
                                                                                     void *  rows_sum,
                                                                                     void *  scale,
                                                                                     void *  bias,
                                                                                     int64_t kc,
                                                                                     int64_t valid_m,
                                                                                     int64_t valid_n,
                                                                                     int64_t out_stride,
                                                                                     int32_t zp_i32,
                                                                                     int32_t max_i,
                                                                                     int32_t min_i) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M4N16K8_PREPROCESS

        MMT4D_QUANTIZE_U8_M4N16K8_COMPUTE

        MMT4D_QUANTIZE_M4N16K8_POSTPROCESS_INT_COLROW

        MMT4D_QUANTIZE_M4N16K8_STORE_INT_U8
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias),
          [out_zp] "r"(zp_i32), [fmax] "r"(max_i), [fmin] "r"(min_i),
          [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

/* ============================================================================
 *  INT colrow_none kernels  (s32 output, no requant)
 * ============================================================================ */

// --- m8n16k8 s8→s32 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s32_m8n16k8_exact_rq_colrow_none(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 int64_t kc,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t out_stride) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS_COLSUM

        MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_ROWSUM

        MMT4D_QUANTIZE_M8N16K8_STORE_E32
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [out_stride1] "r"(out_stride),
          [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

// --- m16n8k8 s8→s32 ---
SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s32_m16n8k8_exact_rq_colrow_none(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 int64_t kc,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t out_stride) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M16N8K8_PREPROCESS

        MMT4D_QUANTIZE_S8_M16N8K8_COMPUTE

        MMT4D_QUANTIZE_M16N8K8_POSTPROCESS_ROWSUM

        MMT4D_QUANTIZE_M16N8K8_STORE_E32
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m),
          [colsum] "r"(cols_sum), [out_stride1] "r"(out_stride),
          [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

/* ============================================================================
 *  HP col_hp_bias_clip kernel
 * ============================================================================ */

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m8n8k8_exact_rq_col_hp_bias_clip(void *     lhs,
                                                                                    void *     rhs,
                                                                                    void *     out,
                                                                                    void *     cols_sum,
                                                                                    void *     scale,
                                                                                    void *     bias,
                                                                                    int64_t    kc,
                                                                                    int64_t    valid_m,
                                                                                    int64_t    valid_n,
                                                                                    int64_t    out_stride,
                                                                                    int32_t    out_zp,
                                                                                    _spe_fp16_ max_f,
                                                                                    _spe_fp16_ min_f) {
    // clang-format off
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N8K8_PREPROCESS

        MMT4D_QUANTIZE_S8_M8N8K8_COMPUTE

        MMT4D_QUANTIZE_M8N8K8_POSTPROCESS_HP

        MMT4D_QUANTIZE_M8N8K8_STORE_HP
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc),
          [nb] "r"(valid_n), [mr] "r"(valid_m), [colsum] "r"(cols_sum),
          [scale] "r"(scale), [bias] "r"(bias), [out_zp] "r"(out_zp),
          [fmax] "f"((_spe_fp16_) max_f), [fmin] "f"((_spe_fp16_) min_f),
          [out_stride1] "r"(out_stride), [out] "r"(out)
        : "cc", "t0", "t1", "t2", "t3", "t4",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    // clang-format on
}

}  // namespace mlir::speir::spekernel::ime1
