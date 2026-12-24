// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_transb_asm.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m8n16k8_exact_bias_clip(size_t       m,
                                                                       size_t       n,
                                                                       size_t       kc,
                                                                       void *       a,
                                                                       const void * b,
                                                                       const void * bias,
                                                                       void *       c,
                                                                       size_t       c_stride,
                                                                       _spe_fp16_   min_value,
                                                                       _spe_fp16_   max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP16_M8N16K8_EXACT

      TRANSB_COMPUTE_FP16_M8N16K8_EXACT

      TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_BIAS_CLIP

      TRANSB_STORE_FP16_M8N16K8_EXACT
        // clang-format on
        : [A] "+&r"(a), [B] "+&r"(b), [C] "+&r"(c), [M] "+&r"(m), [kc] "+&r"(kc)
        : [BIAS] "r"(bias), [N] "r"(n), [MIN] "f"(min_value), [MAX] "f"(max_value), [CS] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5",
          "s6", "s7", "s0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1", "fa2", "fa3", "fa4",
          "fa5", "fa6", "fa7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m8n16k8_exact_bias_clip_add(size_t       m,
                                                                           size_t       n,
                                                                           size_t       kc,
                                                                           const void * a,
                                                                           const void * b,
                                                                           const void * bias,
                                                                           const void * out_rhs,
                                                                           size_t       out_rhs_stride,
                                                                           void *       c,
                                                                           size_t       c_stride,
                                                                           _spe_fp16_   min_value,
                                                                           _spe_fp16_   max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP16_M8N16K8_EXACT

      TRANSB_COMPUTE_FP16_M8N16K8_EXACT

      TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_BIAS_CLIP

      TRANSB_RESIDUAL_ADD_FP16_M8N16K8_EXACT

      TRANSB_STORE_FP16_M8N16K8_EXACT
        // clang-format on
        : [A] "+&r"(a), [B] "+&r"(b), [C] "+&r"(c), [M] "+&r"(m), [kc] "+&r"(kc)
        : [BIAS] "r"(bias), [N] "r"(n), [MIN] "f"(min_value), [MAX] "f"(max_value), [CS] "r"(c_stride),
          [RES] "m"(out_rhs), [RS] "m"(out_rhs_stride)
        : "memory", "cc", "t0", "t2", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5",
          "s6", "s7", "s0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1", "fa2", "fa3", "fa4",
          "fa5", "fa6", "fa7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m8n16k8_exact_none(size_t       m,
                                                                  size_t       n,
                                                                  size_t       kc,
                                                                  void *       a,
                                                                  const void * b,
                                                                  const void * bias,
                                                                  void *       c,
                                                                  size_t       c_stride,
                                                                  _spe_fp16_   min_value,
                                                                  _spe_fp16_   max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP16_M8N16K8_EXACT

      TRANSB_COMPUTE_FP16_M8N16K8_EXACT

      TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_NONE

      TRANSB_STORE_FP16_M8N16K8_EXACT
        // clang-format on
        : [A] "+&r"(a), [B] "+&r"(b), [C] "+&r"(c), [M] "+&r"(m), [kc] "+&r"(kc)
        : [BIAS] "r"(bias), [N] "r"(n), [MIN] "f"(min_value), [MAX] "f"(max_value), [CS] "r"(c_stride)
        : "memory", "cc", "t0", "t2", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5",
          "s6", "s7", "s0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1", "fa2", "fa3", "fa4",
          "fa5", "fa6", "fa7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m8n16k8_exact_mulscalar(size_t       m,
                                                                       size_t       n,
                                                                       size_t       kc,
                                                                       void *       a,
                                                                       const void * b,
                                                                       void *       c,
                                                                       size_t       c_stride,
                                                                       float        f_scalar) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP16_M8N16K8_EXACT

      TRANSB_COMPUTE_FP16_M8N16K8_EXACT

      TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_MULSCALAR

      TRANSB_STORE_FP16_M8N16K8_EXACT
        // clang-format on
        : [A] "+&r"(a), [B] "+&r"(b), [C] "+&r"(c), [M] "+&r"(m), [kc] "+&r"(kc)
        : [N] "r"(n), [CS] "r"(c_stride), [FSCALAR] "f"(f_scalar)
        : "memory", "cc", "t0", "t2", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5",
          "s6", "s7", "s0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1", "fa2", "fa3", "fa4",
          "fa5", "fa6", "fa7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m8n16k8_aligned_bias_clip(size_t        m,
                                                                         size_t        n,
                                                                         size_t        kc,
                                                                         size_t        nc,
                                                                         const void *  a,
                                                                         const int64_t a_offset,
                                                                         const void *  b,
                                                                         void *        bias,
                                                                         const int64_t bias_offset,
                                                                         void *        c,
                                                                         const int64_t c_offset,
                                                                         float         min_value,
                                                                         float         max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP16_M8N16K8_ALIGNED_BIAS_CLIP

      TRANSB_COMPUTE_FP16_M8N16K8

      TRANSB_POSTPROCESS_FP16_M8N16K8_ALIGNED_BIAS_CLIP

      TRANSB_STORE_FP16_M8N16K8_ALIGNED_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t4",
          "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7", "fs8", "fs9");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m8n16k8_aligned_none(size_t        m,
                                                                    size_t        n,
                                                                    size_t        kc,
                                                                    size_t        nc,
                                                                    const void *  a,
                                                                    const int64_t a_offset,
                                                                    const void *  b,
                                                                    void *        bias,
                                                                    const int64_t bias_offset,
                                                                    void *        c,
                                                                    const int64_t c_offset,
                                                                    float         min_value,
                                                                    float         max_value) {
    __asm__ volatile(
        // clang-format off
        TRANSB_PREPROCESS_FP16_M8N16K8_ALIGNED_BIAS_CLIP

        TRANSB_COMPUTE_FP16_M8N16K8

        TRANSB_POSTPROCESS_FP16_M8N16K8_ALIGNED_NONE

        TRANSB_STORE_FP16_M8N16K8_ALIGNED_NONE
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t4",
          "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7", "fs8", "fs9");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m4n16k8_aligned_bias_clip(size_t        m,
                                                                         size_t        n,
                                                                         size_t        kc,
                                                                         size_t        nc,
                                                                         const void *  a,
                                                                         const int64_t a_offset,
                                                                         const void *  b,
                                                                         void *        bias,
                                                                         const int64_t bias_offset,
                                                                         void *        c,
                                                                         const int64_t c_offset,
                                                                         float         min_value,
                                                                         float         max_value) {
    __asm__ volatile(
        // clang-format off
        TRANSB_PREPROCESS_FP16_M4N16K8_ALIGNED_BIAS_CLIP

        TRANSB_COMPUTE_FP16_M4N16K8

        TRANSB_POSTPROCESS_FP16_M4N16K8_ALIGNED_BIAS_CLIP

        TRANSB_STORE_FP16_M4N16K8_ALIGNED_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t4",
          "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp16_m4n16k8_exact_bias_clip(size_t        m,
                                                                       size_t        n,
                                                                       size_t        kc,
                                                                       size_t        nc,
                                                                       const void *  a,
                                                                       const int64_t a_offset,
                                                                       const void *  b,
                                                                       void *        bias,
                                                                       const int64_t bias_offset,
                                                                       void *        c,
                                                                       const int64_t c_offset,
                                                                       const int64_t out_stride,
                                                                       float         min_value,
                                                                       float         max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP16_M4N16K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP16_M4N16K8

      TRANSB_POSTPROCESS_FP16_M4N16K8_EXACT_BIAS_CLIP

      TRANSB_STORE_FP16_M4N16K8_EXACT_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value),
          [ostride1] "r"(out_stride)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n16k8_exact_bias_clip(size_t        m,
                                                                       size_t        n,
                                                                       size_t        kc,
                                                                       size_t        nc,
                                                                       const void *  a,
                                                                       const int64_t a_offset,
                                                                       const void *  b,
                                                                       void *        bias,
                                                                       const int64_t bias_offset,
                                                                       void *        c,
                                                                       const int64_t c_offset,
                                                                       const int64_t out_stride,
                                                                       float         min_value,
                                                                       float         max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M8N16K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M8N16K8

      TRANSB_POSTPROCESS_FP32_M8N16K8_EXACT_BIAS_CLIP

      TRANSB_STORE_FP32_M8N16K8_EXACT_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value),
          [ostride1] "r"(out_stride)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n16k8_exact_bias_clip_add(size_t        m,
                                                                           size_t        n,
                                                                           size_t        kc,
                                                                           const void *  a,
                                                                           const int64_t a_offset,
                                                                           const void *  b,
                                                                           const void *  bias,
                                                                           const int64_t bias_offset,
                                                                           const void *  out_rhs,
                                                                           const int64_t out_rhs_stride,
                                                                           void *        c,
                                                                           const int64_t c_offset,
                                                                           const int64_t out_stride,
                                                                           float         min_value,
                                                                           float         max_value) {
    const size_t nc = 1;
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M8N16K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M8N16K8

      TRANSB_POSTSTORE_FP32_M8N16K8_EXACT_BIAS_CLIP_ADD
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value),
          [ostride1] "r"(out_stride), [out_rhs] "m"(out_rhs), [out_rhs_s] "m"(out_rhs_stride)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n16k8_aligned_bias_clip(size_t        m,
                                                                         size_t        n,
                                                                         size_t        kc,
                                                                         size_t        nc,
                                                                         const void *  a,
                                                                         const int64_t a_offset,
                                                                         const void *  b,
                                                                         void *        bias,
                                                                         const int64_t bias_offset,
                                                                         void *        c,
                                                                         const int64_t c_offset,
                                                                         float         min_value,
                                                                         float         max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M8N16K8_ALIGNED_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M8N16K8

      TRANSB_POSTPROCESS_FP32_M8N16K8_ALIGNED_BIAS_CLIP

      TRANSB_STORE_FP32_M8N16K8_ALIGNED_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t4",
          "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n16k8_aligned_none(size_t        m,
                                                                    size_t        n,
                                                                    size_t        kc,
                                                                    size_t        nc,
                                                                    const void *  a,
                                                                    const int64_t a_offset,
                                                                    const void *  b,
                                                                    void *        bias,
                                                                    const int64_t bias_offset,
                                                                    void *        c,
                                                                    const int64_t c_offset,
                                                                    float         min_value,
                                                                    float         max_value) {
    __asm__ volatile(
        // clang-format off
        TRANSB_PREPROCESS_FP32_M8N16K8_ALIGNED_BIAS_CLIP

        TRANSB_COMPUTE_FP32_M8N16K8

        TRANSB_POSTPROCESS_FP32_M8N16K8_ALIGNED_NONE

        TRANSB_STORE_FP32_M8N16K8_ALIGNED_NONE
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t4",
          "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n16k8_exact_none(size_t        m,
                                                                  size_t        n,
                                                                  size_t        kc,
                                                                  size_t        nc,
                                                                  const void *  a,
                                                                  const int64_t a_offset,
                                                                  const void *  b,
                                                                  void *        bias,
                                                                  const int64_t bias_offset,
                                                                  void *        c,
                                                                  const int64_t c_offset,
                                                                  const int64_t out_stride,
                                                                  float         min_value,
                                                                  float         max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M8N16K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M8N16K8

      TRANSB_POSTPROCESS_FP32_M8N16K8_EXACT_NONE

      TRANSB_STORE_FP32_M8N16K8_EXACT_NONE
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value),
          [ostride1] "r"(out_stride)
        : "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5", "ft0", "ft1",
          "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m4n16k8_exact_bias_clip(size_t        m,
                                                                       size_t        n,
                                                                       size_t        kc,
                                                                       size_t        nc,
                                                                       const void *  a,
                                                                       const int64_t a_offset,
                                                                       const void *  b,
                                                                       void *        bias,
                                                                       const int64_t bias_offset,
                                                                       void *        c,
                                                                       const int64_t c_offset,
                                                                       const int64_t out_stride,
                                                                       float         min_value,
                                                                       float         max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M4N16K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M4N16K8

      TRANSB_POSTPROCESS_FP32_M4N16K8_EXACT_BIAS_CLIP

      TRANSB_STORE_FP32_M4N16K8_EXACT_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value),
          [ostride1] "r"(out_stride)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m4n16k8_aligned_bias_clip(size_t        m,
                                                                         size_t        n,
                                                                         size_t        kc,
                                                                         size_t        nc,
                                                                         const void *  a,
                                                                         const int64_t a_offset,
                                                                         const void *  b,
                                                                         void *        bias,
                                                                         const int64_t bias_offset,
                                                                         void *        c,
                                                                         const int64_t c_offset,
                                                                         float         min_value,
                                                                         float         max_value) {
    __asm__ volatile(
        // clang-format off
        TRANSB_PREPROCESS_FP32_M4N16K8_ALIGNED_BIAS_CLIP

        TRANSB_COMPUTE_FP32_M4N16K8

        TRANSB_POSTPROCESS_FP32_M4N16K8_ALIGNED_BIAS_CLIP

        TRANSB_STORE_FP32_M4N16K8_ALIGNED_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t4",
          "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n32k8_exact_bias_clip(size_t        m,
                                                                       size_t        n,
                                                                       size_t        kc,
                                                                       size_t        nc,
                                                                       const void *  a,
                                                                       const int64_t a_offset,
                                                                       const void *  b,
                                                                       void *        bias,
                                                                       const int64_t bias_offset,
                                                                       void *        c,
                                                                       const int64_t c_offset,
                                                                       const int64_t out_stride,
                                                                       float         min_value,
                                                                       float         max_value) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M8N32K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M8N16K8

      TRANSB_POSTPROCESS_FP32_M8N32K8_EXACT_BIAS_CLIP

      TRANSB_STORE_FP32_M8N32K8_EXACT_BIAS_CLIP
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value),
          [ostride1] "r"(out_stride)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n32k8_exact_bias_clip_add(size_t        m,
                                                                           size_t        n,
                                                                           size_t        kc,
                                                                           const void *  a,
                                                                           const int64_t a_offset,
                                                                           const void *  b,
                                                                           const void *  bias,
                                                                           const int64_t bias_offset,
                                                                           const void *  out_rhs,
                                                                           const int64_t out_rhs_stride,
                                                                           void *        c,
                                                                           const int64_t c_offset,
                                                                           const int64_t out_stride,
                                                                           float         min_value,
                                                                           float         max_value) {
    const size_t nc = 1;
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M8N32K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M8N16K8

      TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_BIAS_CLIP_ADD
        // clang-format on
        : [out] "+&r"(c), [bias] "+&r"(bias)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [bias_off] "r"(bias_offset), [min_f] "f"(min_value), [max_f] "f"(max_value),
          [ostride1] "r"(out_stride), [out_rhs] "m"(out_rhs), [out_rhs_s] "m"(out_rhs_stride)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n32k8_exact_none(size_t        m,
                                                                  size_t        n,
                                                                  size_t        kc,
                                                                  size_t        nc,
                                                                  const void *  a,
                                                                  const int64_t a_offset,
                                                                  const void *  b,
                                                                  void *        c,
                                                                  const int64_t c_offset,
                                                                  const int64_t out_stride) {
    __asm__ volatile(
        // clang-format off
      TRANSB_PREPROCESS_FP32_M8N32K8_EXACT_BIAS_CLIP

      TRANSB_COMPUTE_FP32_M8N16K8

      TRANSB_POSTPROCESS_FP32_M8N32K8_EXACT_NONE

      TRANSB_STORE_FP32_M8N32K8_EXACT_NONE
        // clang-format on
        : [out] "+&r"(c)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [ostride1] "r"(out_stride)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n32k8_exact_mulscalar(size_t        m,
                                                                       size_t        n,
                                                                       size_t        kc,
                                                                       size_t        nc,
                                                                       const void *  a,
                                                                       const int64_t a_offset,
                                                                       const void *  b,
                                                                       void *        c,
                                                                       const int64_t c_offset,
                                                                       const int64_t out_stride,
                                                                       float         f_scalar) {
    __asm__ volatile(
        // clang-format off
        TRANSB_PREPROCESS_FP32_M8N32K8_EXACT_BIAS_CLIP

        TRANSB_COMPUTE_FP32_M8N16K8

        TRANSB_POSTPROCESS_FP32_M8N32K8_EXACT_MULSCALAR

        TRANSB_STORE_FP32_M8N32K8_EXACT_MULSCALAR
        // clang-format on
        : [out] "+&r"(c)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [ostride1] "r"(out_stride), [FSCALAR] "f"(f_scalar)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

SPINE_FORCE_INLINE void _spe_mmt4d_transb_fp32_m8n16k8_exact_mulscalar(size_t        m,
                                                                       size_t        n,
                                                                       size_t        kc,
                                                                       size_t        nc,
                                                                       const void *  a,
                                                                       const int64_t a_offset,
                                                                       const void *  b,
                                                                       void *        c,
                                                                       const int64_t c_offset,
                                                                       const int64_t out_stride,
                                                                       float         f_scalar) {
    __asm__ volatile(
        // clang-format off
        TRANSB_PREPROCESS_FP32_M8N16K8_EXACT_BIAS_CLIP

        TRANSB_COMPUTE_FP32_M8N16K8

        TRANSB_POSTPROCESS_FP32_M8N16K8_EXACT_MULSCALAR

        TRANSB_STORE_FP32_M8N16K8_EXACT_MULSCALAR
        // clang-format on
        : [out] "+&r"(c)
        : [inA0] "r"(a), [inB] "r"(b), [Nb] "r"(n), [Kc] "r"(kc), [dst_offset] "r"(c_offset), [aoffset] "r"(a_offset),
          [nc] "r"(nc), [mblock] "r"(m), [ostride1] "r"(out_stride), [FSCALAR] "f"(f_scalar)
        : "memory", "cc", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "t0", "t1", "t2", "t3", "t5",
          "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6",
          "fs7");
}

}  // namespace mlir::speir::spekernel::rvv
