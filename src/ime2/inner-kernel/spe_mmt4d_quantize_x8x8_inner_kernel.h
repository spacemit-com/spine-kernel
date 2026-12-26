// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_asm.h"

#include <algorithm>
#include <cstddef>

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip(const void * lhs,
                                                                                      const void * rhs,
                                                                                      const void * col_sum,
                                                                                      const void * bias,
                                                                                      const void * row_sum,
                                                                                      const void * scale,
                                                                                      void *       out,
                                                                                      int64_t      out_stride,
                                                                                      int64_t      kc,
                                                                                      int64_t      mr,
                                                                                      int64_t      nr,
                                                                                      int32_t      out_zp,
                                                                                      int32_t      min,
                                                                                      int32_t      max) {
    __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

                         MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM

                             MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_RQ

                                 MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32
                     : [mr] "+r"(mr)
                     : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [zp] "r"(out_zp), [scale] "r"(scale), [out] "r"(out),
                       [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum),
                       [min] "r"(min), [max] "r"(max), [nr] "r"(nr)
                     : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_prelu_clip(const void * lhs,
                                                                                            const void * rhs,
                                                                                            const void * col_sum,
                                                                                            const void * bias,
                                                                                            const void * row_sum,
                                                                                            const void * scale,
                                                                                            void *       out,
                                                                                            int64_t      out_stride,
                                                                                            int64_t      kc,
                                                                                            int64_t      mr,
                                                                                            int64_t      nr,
                                                                                            float        alpha,
                                                                                            float        min_f,
                                                                                            float        max_f,
                                                                                            float        out_scale,
                                                                                            int32_t      out_zp) {
    constexpr int32_t min_s8 = -128;
    constexpr int32_t max_s8 = 127;
    const float       zero   = 0.0f;

    __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

                         MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM

                             MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_PRELU_RQ

                                 MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32
                     : [mr] "+r"(mr)
                     : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [zp] "r"(out_zp), [scale] "r"(scale), [out] "r"(out),
                       [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum),
                       [min] "r"(min_s8), [max] "r"(max_s8), [nr] "r"(nr), [prelu_alpha] "f"(alpha),
                       [prelu_zero] "f"(zero), [min_f] "f"(min_f), [max_f] "f"(max_f), [out_scale] "f"(out_scale)
                     : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s32_m16n32k16_row_sum(const void * lhs,
                                                                      const void * rhs,
                                                                      const void * col_sum,
                                                                      const void * row_sum,
                                                                      void *       out,
                                                                      int64_t      out_stride,
                                                                      int64_t      kc,
                                                                      int64_t      mr,
                                                                      int64_t      nr) {
    __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

                         MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM

                             MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_I32_LAYOUT

                                 MMT4D_QUANTIZE_X8X8_STORE_S32_M16N32
                     : [mr] "+r"(mr)
                     : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [out] "r"(out), [os0] "r"(out_stride),
                       [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [nr] "r"(nr)
                     : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8f32_m16n32k16_dq_col_row_sum_bias_clip(const void * lhs,
                                                                                       const void * rhs,
                                                                                       const void * col_sum,
                                                                                       const void * bias,
                                                                                       const void * row_sum,
                                                                                       const void * scale,
                                                                                       void *       out,
                                                                                       int64_t      out_stride,
                                                                                       int64_t      kc,
                                                                                       int64_t      mr,
                                                                                       int64_t      nr,
                                                                                       float        min_f,
                                                                                       float        max_f) {
    __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

                         MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM

                             MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ

                                 MMT4D_QUANTIZE_X8X8_STORE_S32_M16N32
                     : [mr] "+r"(mr)
                     : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [scale] "r"(scale), [out] "r"(out),
                       [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum),
                       [min_f] "f"(min_f), [max_f] "f"(max_f), [nr] "r"(nr)
                     : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

// C is already clipped and in row order. Convert to the residual type
// before adding it. Load only live columns before the possibly aliased store.
template <typename Out>
SPINE_FORCE_INLINE void mmt4d_dequant_add(const void * lhs,
                                          const void * rhs,
                                          const void * cols,
                                          const void * bias,
                                          const void * rows,
                                          const void * scale,
                                          const Out *  res,
                                          int64_t      rs,
                                          Out *        out,
                                          int64_t      os,
                                          int64_t      kc,
                                          int64_t      mr,
                                          int64_t      nr,
                                          float        lo,
                                          float        hi) {
    // clang-format off
#define SPE_DQ_ADD(POST, TYPE, LOAD, STORE) \
    __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS \
                     MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM \
                     POST \
                     "vsetvli t0, %[nr], " TYPE ", ta, ma\n\t" \
                     ".irp v, v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31\n\t" \
                     LOAD " v0, (%[res])\n\t" \
                     "add %[res], %[res], %[rs]\n\t" \
                     "vfadd.vv v0, \\v, v0\n\t" \
                     STORE " v0, (%[out])\n\t" \
                     "add %[out], %[out], %[os0]\n\t" \
                     "addi %[mr], %[mr], -1\n\t" \
                     "beqz %[mr], 9f\n\t" \
                     ".endr\n\t9:\n\t" \
                     : [mr] "+&r"(mr), [res] "+&r"(res), [out] "+&r"(out) \
                     : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [scale] "r"(scale), [rs] "r"(rs), \
                       [os0] "r"(os), [bias] "r"(bias), [rowsum] "r"(rows), [col_sum] "r"(cols), \
                       [min_f] "f"(lo), [max_f] "f"(hi), [nr] "r"(nr) \
                     : "memory","cc","t0","t1","t2","t3","t4","s1","s2","s3","s4","s5","s6","s7","s8", \
                       "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
                       "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31")
    // clang-format on
    if constexpr (std::is_same_v<Out, float>) {
        SPE_DQ_ADD(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ, "e32, m1", "vle32.v", "vse32.v");
    } else {
        SPE_DQ_ADD(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ_F16, "e16, mf2", "vle16.v", "vse16.v");
    }
#undef SPE_DQ_ADD
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8f16_m16n32k16_dq_col_row_sum_bias_clip(const void * lhs,
                                                                                       const void * rhs,
                                                                                       const void * col_sum,
                                                                                       const void * bias,
                                                                                       const void * row_sum,
                                                                                       const void * scale,
                                                                                       void *       out,
                                                                                       int64_t      out_stride,
                                                                                       int64_t      kc,
                                                                                       int64_t      mr,
                                                                                       int64_t      nr,
                                                                                       float        min_f,
                                                                                       float        max_f) {
    __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

                         MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM

                             MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ_F16

                                 MMT4D_QUANTIZE_X8X8_STORE_F16_M16N32
                     : [mr] "+r"(mr)
                     : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [scale] "r"(scale), [out] "r"(out),
                       [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum),
                       [min_f] "f"(min_f), [max_f] "f"(max_f), [nr] "r"(nr)
                     : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_add_clip(const void * lhs,
                                                                                          const void * rhs,
                                                                                          const void * col_sum,
                                                                                          const void * bias,
                                                                                          const void * row_sum,
                                                                                          const void * scale,
                                                                                          const void * out_rhs,
                                                                                          int64_t      out_rhs_stride,
                                                                                          void *       out,
                                                                                          int64_t      out_stride,
                                                                                          int64_t      kc,
                                                                                          int64_t      mr,
                                                                                          int64_t      nr,
                                                                                          float        min_f,
                                                                                          float        max_f,
                                                                                          float rhs_scale_mul_out_scale,
                                                                                          float f32_tail_zp,
                                                                                          float out_scale) {
    __asm__ volatile(
        MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

            MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM

                MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_ADD

                    MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32
        : [mr] "+r"(mr)
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [scale] "r"(scale), [out_rhs] "m"(out_rhs),
          [out_rhs_stride] "m"(out_rhs_stride), [out] "r"(out), [os0] "r"(out_stride), [bias] "r"(bias),
          [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [min_f] "f"(min_f), [max_f] "f"(max_f), [nr] "r"(nr),
          [tail_zp] "f"(f32_tail_zp), [out_scale] "f"(out_scale), [rhs_out_scale] "f"(rhs_scale_mul_out_scale)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n16_k16x2_rq_col_row_sum_bias_clip_mloop(const int8_t *  lhs,
                                                                                               const int8_t *  rhs_k0,
                                                                                               const int8_t *  rhs_k1,
                                                                                               const int32_t * col_sum,
                                                                                               const float *   bias,
                                                                                               const int8_t *  rows_sum,
                                                                                               const float *   scale,
                                                                                               int8_t *        out,
                                                                                               int64_t lhs_stride0,
                                                                                               int64_t out_stride0,
                                                                                               int64_t out_stride1,
                                                                                               int64_t rows_sum_stride0,
                                                                                               int64_t m,
                                                                                               int32_t out_zp,
                                                                                               int32_t min,
                                                                                               int32_t max) {
    const int64_t                    num_m_blocks                 = m / 16;
    alignas(64) static const int32_t zero_row_sum_bcast[128 * 16] = {};
    alignas(64) int32_t              row_sum_bcast[128 * 16];
    const int32_t *                  row_sum_bcast_ptr = zero_row_sum_bcast;
    if (rows_sum) {
        row_sum_bcast_ptr = row_sum_bcast;
        for (int64_t mb = 0; mb < num_m_blocks; ++mb) {
            const int32_t * rs = reinterpret_cast<const int32_t *>(rows_sum + mb * rows_sum_stride0);
            for (int r = 0; r < 8; ++r) {
                int32_t v = rs[r];
                for (int c = 0; c < 8; ++c) {
                    row_sum_bcast[mb * 128 + r * 8 + c] = v;
                }
            }
            for (int r = 0; r < 8; ++r) {
                int32_t v = rs[8 + r];
                for (int c = 0; c < 8; ++c) {
                    row_sum_bcast[mb * 128 + 64 + r * 8 + c] = v;
                }
            }
        }
    }

    alignas(64) int32_t col_sum_bcast_first8[64];
    alignas(64) int32_t col_sum_bcast_next8[64];
    alignas(64) float   scale_bcast_first8[64];
    alignas(64) float   bias_bcast_first8[64];
    alignas(64) float   scale_bcast_next8[64];
    alignas(64) float   bias_bcast_next8[64];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            col_sum_bcast_first8[r * 8 + c] = col_sum[c];
            col_sum_bcast_next8[r * 8 + c]  = col_sum[8 + c];

            float s0                      = scale[c];
            scale_bcast_first8[r * 8 + c] = s0;
            bias_bcast_first8[r * 8 + c]  = bias ? bias[c] : 0.0f;

            float s1                     = scale[8 + c];
            scale_bcast_next8[r * 8 + c] = s1;
            bias_bcast_next8[r * 8 + c]  = bias ? bias[8 + c] : 0.0f;
        }
    }

    struct AsmParams {
        const int8_t *  lhs;
        const int8_t *  rhs_k0;
        const int8_t *  rhs_k1;
        const float *   scale_bcast_first8;
        const float *   bias_bcast_first8;
        const int32_t * row_sum_bcast;
        const float *   scale_bcast_next8;
        int8_t *        out;
        int64_t         lhs_stride0;
        int64_t         out_stride0;
        int64_t         out_stride1;
        const float *   bias_bcast_next8;
        int64_t         m;
        int32_t         out_zp;
        int32_t         min;
        int32_t         max;
        const int32_t * col_sum_bcast_first8;
        const int32_t * col_sum_bcast_next8;
    };

    static_assert(offsetof(AsmParams, out_zp) == 104);
    static_assert(offsetof(AsmParams, min) == 108);
    static_assert(offsetof(AsmParams, max) == 112);
    static_assert(offsetof(AsmParams, col_sum_bcast_first8) == 120);
    static_assert(offsetof(AsmParams, col_sum_bcast_next8) == 128);

    AsmParams params{ lhs,
                      rhs_k0,
                      rhs_k1,
                      scale_bcast_first8,
                      bias_bcast_first8,
                      row_sum_bcast_ptr,
                      scale_bcast_next8,
                      out,
                      lhs_stride0,
                      out_stride0,
                      out_stride1,
                      bias_bcast_next8,
                      m,
                      out_zp,
                      min,
                      max,
                      col_sum_bcast_first8,
                      col_sum_bcast_next8 };

    __asm__ volatile(
        "mv              t6, %[params]                           "
        "\n\t" MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_PRELOAD_RHS
        "vsetvli        t0, zero, e32, m2, tu, mu                \n\t"
        "ld              a2, 24(t6)                              \n\t"
        "vle32.v        v14, (a2)                                \n\t"
        "ld              a2, 32(t6)                              \n\t"
        "vle32.v        v28, (a2)                                \n\t"
        "ld              a2, 48(t6)                              \n\t"
        "vle32.v        v12, (a2)                                \n\t"
        "ld              a2, 88(t6)                              \n\t"
        "vle32.v        v30, (a2)                                \n\t"
        "ld              a2, 120(t6)                             \n\t"
        "vle32.v        v4, (a2)                                 \n\t"
        "ld              a2, 128(t6)                             \n\t"
        "vle32.v        v6, (a2)                                 \n\t"
        "ld              t1, 0(t6)                               \n\t"
        "ld              t2, 56(t6)                              \n\t"
        "ld              t3, 40(t6)                              \n\t"
        "ld              t4, 96(t6)                              \n\t"
        "beqz            t4, K32_N16_DONE%=                      \n\t"
        "K32_N16_M_LOOP%=:                                       \n\t"
        "li              t5, 16                                  "
        "\n"
        "\t" MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_COMPUTE_ROWSUM MMT4D_QUANTIZE_X8X8_S16x16x16_K32_BLOCK_RQ_STORE_FULL_M16
        "ld              s7, 64(t6)                              \n\t"
        "add             t1, t1, s7                              \n\t"
        "ld              s7, 72(t6)                              \n\t"
        "add             t2, t2, s7                              \n\t"
        "sub             t4, t4, t5                              \n\t"
        "bgtz            t4, K32_N16_M_LOOP%=                    \n\t"
        "K32_N16_DONE%=:                                         \n\t"
        :
        : [params] "r"(&params)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a2", "a3", "a4", "s1", "s2", "s3", "s4", "s5",
          "s6", "s7", "ft0", "ft1", "ft2");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip_k32_mloop_baseline(
    const int8_t *  lhs,
    const int8_t *  rhs,
    const int32_t * col_sum,
    const float *   bias,
    const int8_t *  rows_sum,
    const float *   scale,
    int8_t *        out,
    int64_t         lhs_stride0,
    int64_t         out_stride0,
    int64_t         out_stride1,
    int64_t         rows_sum_stride0,
    int64_t         m,
    int64_t         nr,
    int32_t         out_zp,
    int32_t         min,
    int32_t         max) {
    if (nr != 32) {
        return;
    }

    auto * loop_lhs      = lhs;
    auto * loop_out      = out;
    auto * loop_rows_sum = rows_sum;
    for (int64_t mi = 0; mi < m; mi += 16, loop_lhs += lhs_stride0, loop_out += out_stride0) {
        int64_t count_m = std::min<int64_t>(m - mi, 16);
        auto *  row_ptr = rows_sum ? loop_rows_sum : nullptr;
        _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip(
            loop_lhs, rhs, col_sum, bias, row_ptr, scale, loop_out, out_stride1, 2, count_m, nr, out_zp, min, max);
        if (loop_rows_sum) {
            loop_rows_sum += rows_sum_stride0;
        }
    }
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip_k32_n16x2_post_mloop(
    const int8_t *  lhs,
    const int8_t *  rhs,
    const int32_t * col_sum,
    const float *   bias,
    const float *   scale,
    const int8_t *  rows_sum,
    int8_t *        out,
    int64_t         lhs_stride0,
    int64_t         out_stride0,
    int64_t         out_stride1,
    int64_t         rows_sum_stride0,
    int64_t         m,
    int64_t         nr,
    int32_t         out_zp,
    int32_t         min,
    int32_t         max) {
    if (nr != 32) {
        return;
    }

    constexpr int64_t kc            = 2;
    auto *            loop_lhs      = lhs;
    auto *            loop_out      = out;
    auto *            loop_rows_sum = rows_sum;
    for (int64_t mi = 0; mi < m; mi += 16, loop_lhs += lhs_stride0, loop_out += out_stride0) {
        int64_t count_m = std::min<int64_t>(m - mi, 16);
        auto *  row_ptr = rows_sum ? loop_rows_sum : nullptr;
        __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

                             MMT4D_QUANTIZE_X8X8_S16x32x16_K32_STAGE_COMPUTE_N16X2

                                 MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_ADD_ROWSUM

                                     MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_RQ

                                         MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32
                         : [mr] "+r"(count_m)
                         : [a] "r"(loop_lhs), [b] "r"(rhs), [k] "r"(kc), [zp] "r"(out_zp), [scale] "r"(scale),
                           [out] "r"(loop_out), [os0] "r"(out_stride1), [bias] "r"(bias), [rowsum] "r"(row_ptr),
                           [col_sum] "r"(col_sum), [min] "r"(min), [max] "r"(max), [nr] "r"(nr)
                         : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
                           "s8");
        if (loop_rows_sum) {
            loop_rows_sum += rows_sum_stride0;
        }
    }
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip_k32_n16resident_mloop(
    const int8_t *  lhs,
    const int8_t *  rhs,
    const int32_t * col_sum,
    const float *   bias,
    const int8_t *  rows_sum,
    const float *   scale,
    int8_t *        out,
    int64_t         lhs_stride0,
    int64_t         out_stride0,
    int64_t         out_stride1,
    int64_t         rows_sum_stride0,
    int64_t         m,
    int64_t         nr,
    int32_t         out_zp,
    int32_t         min,
    int32_t         max) {
    constexpr int64_t nb          = 32;
    constexpr int64_t kb          = 16;
    constexpr int64_t n16         = 16;
    constexpr int64_t rhs_kc_size = nb * kb;

    if (nr != nb) {
        return;
    }

    for (int64_t n = 0; n < nb; n += n16) {
        const int64_t  n_panel = n / 8;
        const int8_t * rhs_k0  = rhs + n_panel * 8 * kb;
        const int8_t * rhs_k1  = rhs + rhs_kc_size + n_panel * 8 * kb;

        _spe_mmt4d_quantize_s8s8s8_m16n16_k16x2_rq_col_row_sum_bias_clip_mloop(
            lhs, rhs_k0, rhs_k1, col_sum + n, bias ? bias + n : nullptr, rows_sum, scale + n, out + n, lhs_stride0,
            out_stride0, out_stride1, rows_sum_stride0, m, out_zp, min, max);
    }
}

}  // namespace mlir::speir::spekernel::ime2
