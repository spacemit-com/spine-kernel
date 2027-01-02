// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x8x8_asm.h"

namespace mlir::speir::spekernel::ime1 {

// HP accumulators are narrowed before bias and clipping. Widen only the
// completed half values for a float destination, including the partial tile.
template <typename Out>
SPINE_FORCE_INLINE void mmt4d_hp_dequant(const void * lhs,
                                         const void * rhs,
                                         const void * bias,
                                         const void * scale,
                                         Out *        out,
                                         int64_t      stride,
                                         int64_t      kc,
                                         int64_t      mr,
                                         int64_t      nr,
                                         _spe_fp16_   lo,
                                         _spe_fp16_   hi) {
    // clang-format off
#define SPE_DQ_COMPUTE \
    MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8 \
    MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP \
    "vsetvli t0, %[nb], e16, m1, tu, mu\n\t"
#define SPE_DQ_ARGS \
    : [out] "+&r"(out), [mr] "+&r"(mr) \
    : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [nb] "r"(nr), [scale] "r"(scale), [bias] "r"(bias), \
      [fmax] "f"(hi), [fmin] "f"(lo), [out_stride1] "r"(stride) \
    : "memory","cc","t0","t1","t2","t3","t4","s1","s2","s3","s4","s5","s6","s7","s8", \
      "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
      "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
    if constexpr(std::is_same_v<Out,float>) {
        __asm__ volatile(SPE_DQ_COMPUTE
            ".irp reg, v0,v2,v4,v6,v8,v10,v12,v14\n\t"
            "vfwcvt.f.f.v v16, \\reg\n\t"
            "vse32.v v16, (%[out])\n\t"
            "addi %[mr], %[mr], -1\n\t"
            "add %[out], %[out], %[out_stride1]\n\t"
            "beqz %[mr], 9f\n\t"
            ".endr\n\t9:\n\t" SPE_DQ_ARGS);
    } else {
        __asm__ volatile(SPE_DQ_COMPUTE MMT4D_QUANTIZE_M8N16K8_STORE_F16 SPE_DQ_ARGS);
    }
#undef SPE_DQ_ARGS
#undef SPE_DQ_COMPUTE
    // clang-format on
}

// Eight rows remain in v0,v2,...,v14 after clipping. Use v16:v17 for
// the widened HP result and v18:v19 for one residual row. Load before
// storing to support exact aliasing, limiting both accesses to mr and nr.
template <bool HP, typename Out, typename Bound>
SPINE_FORCE_INLINE void mmt4d_dequant_add(const void * lhs,
                                          const void * rhs,
                                          const void * cols,
                                          const void * rows,
                                          const void * scale,
                                          const void * bias,
                                          const Out *  residual,
                                          Out *        out,
                                          int64_t      kc,
                                          int64_t      mr,
                                          int64_t      nr,
                                          int64_t      rs,
                                          int64_t      os,
                                          Bound        lo,
                                          Bound        hi) {
    // clang-format off
#define SPE_IME1_DQ_ADD(COMPUTE, CONVERT, REG, LOAD, STORE) \
    __asm__ volatile( \
        COMPUTE \
        ".irp row, v0,v2,v4,v6,v8,v10,v12,v14\n\t" \
        CONVERT \
        LOAD " v18, (%[res])\n\t" \
        "vfadd.vv v18, " REG ", v18\n\t" \
        STORE " v18, (%[out])\n\t" \
        "addi %[mr], %[mr], -1\n\t" \
        "beqz %[mr], 9f\n\t" \
        "add %[res], %[res], %[rs]\n\t" \
        "add %[out], %[out], %[os]\n\t" \
        ".endr\n\t9:\n\t" \
        : [res] "+&r"(residual), [out] "+&r"(out), [mr] "+&r"(mr) \
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [nb] "r"(nr), [scale] "r"(scale), [bias] "r"(bias), \
          [colsum] "r"(cols), [row_sum] "r"(rows), [fmin] "f"(lo), [fmax] "f"(hi), [rs] "r"(rs), [os] "r"(os) \
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", \
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31")
#define SPE_IME1_DQ \
    MMT4D_QUANTIZE_M8N16K8_PREPROCESS MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8 MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32
#define SPE_IME1_HP_DQ \
    MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8 MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP
    if constexpr (HP && std::is_same_v<Out, float>) {
        SPE_IME1_DQ_ADD(SPE_IME1_HP_DQ,
                        "vsetvli t0, %[nb], e16, m1, ta, ma\n\t"
                        "vfwcvt.f.f.v v16, \\row\n\t"
                        "vsetvli t0, %[nb], e32, m2, ta, ma\n\t",
                        "v16", "vle32.v", "vse32.v");
    } else if constexpr (HP) {
        SPE_IME1_DQ_ADD(SPE_IME1_HP_DQ "vsetvli t0, %[nb], e16, m1, ta, ma\n\t",
                        "", "\\row", "vle16.v", "vse16.v");
    } else if constexpr (std::is_same_v<Out, float>) {
        SPE_IME1_DQ_ADD(SPE_IME1_DQ, "", "\\row", "vle32.v", "vse32.v");
    } else {
        SPE_IME1_DQ_ADD(SPE_IME1_DQ MMT4D_QUANTIZE_M8N16K8_NARROW_F16, "", "\\row", "vle16.v", "vse16.v");
    }
#undef SPE_IME1_HP_DQ
#undef SPE_IME1_DQ
#undef SPE_IME1_DQ_ADD
    // clang-format on
}

static inline void _spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 void *  scale,
                                                                                 void *  bias,
                                                                                 int64_t kc,
                                                                                 int64_t k,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t acc_stride,
                                                                                 int64_t out_stride,
                                                                                 float   zp_f32,
                                                                                 float   max_f,
                                                                                 float   min_f) {
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS

            MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

                MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32

                    MMT4D_QUANTIZE_M8N16K8_STORE_F32
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [ld_acc] "r"(acc_stride), [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "f"(zp_f32),
          [fmax] "f"(max_f), [fmin] "f"(min_f), [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "v0", "v1",
          "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

static inline __attribute__((noinline)) void _spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip_smallm(
    void *  lhs,
    void *  rhs,
    void *  out,
    void *  cols_sum,
    void *  rows_sum,
    void *  scale,
    void *  bias,
    int64_t kc,
    int64_t k,
    int64_t valid_m,
    int64_t valid_n,
    int64_t acc_stride,
    int64_t out_stride,
    float   zp_f32,
    float   max_f,
    float   min_f) {
    // clang-format off
    __asm__ volatile(
        // Precondition: 1 <= valid_m <= 4.  One 4-stage pipelined K loop for both the single-row and the
        // two-to-four-row case (the accumulators v16..v23 are identical); the rows are selected and stored
        // after the loop.  spe_mmt4d_quantize_v2 calls this function only when mr <= 4; everything else
        // goes to the untouched M8 inline function.
        MMT4D_QUANTIZE_M8N16K8_SMALLM_COMPUTE_S8(dqs)
        MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_LO("v16", "v18", "v20", "v22")
        "li                   t0, 1                            \n\t"
        "beq                  %[mr], t0, L_dqs_single%=        \n\t"
        "mv                   " _SM_OUT ", %[out]                       \n\t"
        MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32(dqm, 0, 0, "v2", "v2", "(" _SM_OUT ")")
        "add                  " _SM_OUT ", " _SM_OUT ", %[out_stride1]           \n\t"
        MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_HI("v16", "v18", "v20", "v22")
        MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32(dqm, 1, 4, "v2", "v2", "(" _SM_OUT ")")
        "li                   t0, 2                            \n\t"
        "beq                  %[mr], t0, L_dqs_done%=          \n\t"
        "add                  " _SM_OUT ", " _SM_OUT ", %[out_stride1]           \n\t"
        MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_LO("v17", "v19", "v21", "v23")
        MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32(dqm, 2, 8, "v2", "v2", "(" _SM_OUT ")")
        "li                   t0, 3                            \n\t"
        "beq                  %[mr], t0, L_dqs_done%=          \n\t"
        "add                  " _SM_OUT ", " _SM_OUT ", %[out_stride1]           \n\t"
        MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_HI("v17", "v19", "v21", "v23")
        MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32(dqm, 3, 12, "v2", "v2", "(" _SM_OUT ")")
        "L_dqs_done%=:                                         \n\t"
        "j                    L_dqs_end%=                      \n\t"
        "L_dqs_single%=:                                       \n\t"
        MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32(dqs, 0, 0, "v18", "v20", "(%[out])")
        "L_dqs_end%=:                                          \n\t"
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [ld_acc] "r"(acc_stride), [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "f"(zp_f32),
          [fmax] "f"(max_f), [fmin] "f"(min_f), [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "v0", "v1",
          "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    // clang-format on
}

static inline void _spe_mmt4d_quantize_s8s8f16_m8n16k8_exact_dq_colrow_bias_clip(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 void *  scale,
                                                                                 void *  bias,
                                                                                 int64_t kc,
                                                                                 int64_t k,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t acc_stride,
                                                                                 int64_t out_stride,
                                                                                 float   zp_f32,
                                                                                 float   max_f,
                                                                                 float   min_f) {
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS

            MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

                MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32

                    MMT4D_QUANTIZE_M8N16K8_NARROW_F16 MMT4D_QUANTIZE_M8N16K8_STORE_F16
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [ld_acc] "r"(acc_stride), [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "f"(zp_f32),
          [fmax] "f"(max_f), [fmin] "f"(min_f), [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "v0", "v1",
          "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

static inline void _spe_mmt4d_quantize_u8u8f32_m8n16k8_exact_dq_colrow_bias_clip(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 void *  scale,
                                                                                 void *  bias,
                                                                                 int64_t kc,
                                                                                 int64_t k,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t acc_stride,
                                                                                 int64_t out_stride,
                                                                                 float   zp_f32,
                                                                                 float   max_f,
                                                                                 float   min_f) {
    __asm__ volatile(

        MMT4D_QUANTIZE_M8N16K8_PREPROCESS

            MMT4D_QUANTIZE_M8N16K8_COMPUTE_U8

                MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32

                    MMT4D_QUANTIZE_M8N16K8_STORE_F32
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [ld_acc] "r"(acc_stride), [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "f"(zp_f32),
          [fmax] "f"(max_f), [fmin] "f"(min_f), [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

}  // namespace mlir::speir::spekernel::ime1
