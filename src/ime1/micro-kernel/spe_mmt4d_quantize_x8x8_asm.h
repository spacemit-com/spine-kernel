// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef SPE_MMT4D_QUANTIZE_X8X8_ASM_IME1
// Preserve the fixed-column assembly macro layout.
// clang-format off
#define SPE_MMT4D_QUANTIZE_X8X8_ASM_IME1

#include "spe_kernel_asm_common.h"

// clang-format off

/* ============================================================================
 * Scalar Register Aliases
 * ============================================================================
 * Register lifecycle per kernel phase:
 *
 *   INIT    phase: t0=tmp_vl/loop_cnt, t1-t4=A row ptrs (A0-A3),
 *                  s1-s8=B col ptrs (B0-B7)
 *   COMPUTE phase: t0=loop counter,   t1-t4=A ptrs (walking),
 *                  s1-s8=B ptrs (walking)
 *   SLIDE   phase: t0=mask vector (e32,m1 tmp)
 *   POSTPROCESS:   t0-t3=row_sum scalar temps, t3=vl tmp
 *   STORE   phase: t1=row counter, t2=output ptr
 *
 * NOTE: _TMP_MB/_TMP_NB were removed — they aliased t1 (same as _A0),
 *       causing documentation confusion. Use _A0 throughout or hardcode.
 * ============================================================================
 */

/* I/O parameter operand aliases */
#define _A          "%[a]"           // Base pointer to A matrix
#define _B          "%[b]"           // Base pointer to B matrix
#define _OUT        "%[out]"         // Base pointer to output C matrix
#define _K          "%[k]"           // K dimension (total iterations)
#define _KC         "%[kc]"          // KC dimension (tiled K count)
#define _MR         "%[mr]"          // Valid M rows (<= tile height)
#define _NB         "%[nb]"          // Valid N columns (<= tile width)
#define _COLSUM     "%[colsum]"      // Column sum pointer (for asymmetric quant)
#define _ROWSUM     "%[row_sum]"     // Row sum pointer   (for asymmetric quant)
#define _SCALE      "%[scale]"       // Per-channel scale pointer
#define _BIAS       "%[bias]"        // Bias pointer (may be null)
#define _OUT_ZP     "%[out_zp]"      // Output zero point
#define _FMAX       "%[fmax]"        // FP clip max value
#define _FMIN       "%[fmin]"        // FP clip min value
#define _OUT_STRIDE "%[out_stride1]" // Output row stride in bytes
#define _RHS_ZP     "%[rhs_zp]"     // RHS zero point (HP inplace add)
#define _RHS_SCALE  "%[rhs_scale]"  // RHS scale      (HP inplace add)
#define _OUT_SCALE  "%[out_scale]"  // Output scale    (HP inplace add)
#define _ACC_BUF    "%[acc_buf]"    // Accumulator buffer pointer
#define _LD_ACC     "%[ld_acc]"     // Accumulator buffer leading dim

/* Scalar register aliases — A pointers (COMPUTE phase) */
#define _A0         "t1"    // Pointer to A tile row 0
#define _A1         "t2"    // Pointer to A tile row 1
#define _A2         "t3"    // Pointer to A tile row 2
#define _A3         "t4"    // Pointer to A tile row 3

/* Scalar register aliases — B pointers (COMPUTE phase) */
#define _B0         "s1"    // Pointer to B tile col 0
#define _B1         "s2"    // Pointer to B tile col 1
#define _B2         "s3"    // Pointer to B tile col 2
#define _B3         "s4"    // Pointer to B tile col 3
#define _B4         "s5"    // Pointer to B tile col 4
#define _B5         "s6"    // Pointer to B tile col 5
#define _B6         "s7"    // Pointer to B tile col 6
#define _B7         "s8"    // Pointer to B tile col 7

/* Scalar register aliases — temporaries */
#define _TMP_VL     "t0"    // Temporary: vsetvli result / loop counter
/* Scalar register aliases — small-M paths (mr <= 4) of the M8N16K8 dequant kernel */
#define _SM_OUT      "t2"    // Output row pointer (t2, unused by the 4-row compute pipeline)

// ========== MMT4D QUANTIZE M8N16K8 Modular Macros ==========

// PREPROCESS: Initialize pointers and load col_sum
#define MMT4D_QUANTIZE_M8N16K8_PREPROCESS                                                        \
  M8N16K8_COLSUM_CODE                                                                            \
    "vsetvli          " _A2 ", zero, e32, m1, tu, mu                      \n\t"

// COMPUTE: Main computation loop (reuse existing GEMM body)
#define MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8                                                        \
    GEMM_s8s8s8_M8N16_BODY

#define MMT4D_QUANTIZE_M8N16K8_COMPUTE_U8                                                        \
    "mv               " _A0 ", " _A "                                     \n\t"                  \
    "addi             " _A1 ", " _A ", 4*8                                \n\t"                  \
    "add              " _A2 ", " _A ", 4*8*2                              \n\t"                  \
    "addi             " _A3 ", " _A ", 4*8*3                              \n\t"                  \
    "mv               " _B0 ", " _B "                                     \n\t"                  \
    "addi             " _B1 ", " _B ", 4*8                                \n\t"                  \
    "addi             " _B2 ", " _B ", 4*8*2                              \n\t"                  \
    "addi             " _B3 ", " _B ", 4*8*3                              \n\t"                  \
    "addi             " _B4 ", " _B ", 4*8*4                              \n\t"                  \
    "addi             " _B5 ", " _B ", 4*8*5                              \n\t"                  \
    "addi             " _B6 ", " _B ", 4*8*6                              \n\t"                  \
    "addi             " _B7 ", " _B ", 4*8*7                              \n\t"                  \
    "srli             " _TMP_VL ", " _K ", 2                              \n\t"                  \
    "blez             " _TMP_VL ", M8x32x16_TAIL%=                        \n\t"                  \
    MMT4D_QUANTIZE_U8_8x8x16_I                                                                   \
    "addi             " _TMP_VL ", " _TMP_VL ", -1                        \n\t"                  \
    "blez             " _TMP_VL ", M8x32x16_MAINLOOP_TAIL%=               \n\t"                  \
    ".align 4                                                             \n\t"                  \
    "M8x32x16_MAINLOOP%=:                                                 \n\t"                  \
    MMT4D_QUANTIZE_U8_8x8x16_M2                                                                  \
    MMT4D_QUANTIZE_U8_8x8x16_M3                                                                  \
    MMT4D_QUANTIZE_U8_8x8x16_M4                                                                  \
    MMT4D_QUANTIZE_U8_8x8x16_M1                                                                  \
    "addi             " _TMP_VL ", " _TMP_VL ", -1                        \n\t"                  \
    "bgtz             " _TMP_VL ", M8x32x16_MAINLOOP%=                    \n\t"                  \
    "M8x32x16_MAINLOOP_TAIL%=:                                            \n\t"                  \
    MMT4D_QUANTIZE_U8_8x8x16_E2                                                                  \
    MMT4D_QUANTIZE_U8_8x8x16_E3                                                                  \
    MMT4D_QUANTIZE_U8_8x8x16_E4                                                                  \
    "M8x32x16_TAIL%=:                                                     \n\t"                  \
    "andi             " _TMP_VL ", " _K ", 3                              \n\t"                  \
    "blez             " _TMP_VL ", M8x16_SAVERESULT%=                     \n\t"                  \
    "vsetvli          " _A2 ", zero, e8, m1, tu, mu                       \n\t"                  \
    "M8x16_TAILLOOP%=:                                                    \n\t"                  \
    "vle8.v           v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ",  2*4*8                            \n\t"                  \
    "vle8.v           v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A1 ", " _A1 ",  2*4*8                            \n\t"                  \
    "vle8.v           v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ",  4*4*8                            \n\t"                  \
    "vle8.v           v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ",  4*4*8                            \n\t"                  \
    "vle8.v           v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ",  4*4*8                            \n\t"                  \
    "vle8.v           v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ",  4*4*8                            \n\t"                  \
    "smt.vmadotu      v16, v8, v0                                         \n\t"                  \
    "smt.vmadotu      v18, v8, v1                                         \n\t"                  \
    "smt.vmadotu      v20, v8, v2                                         \n\t"                  \
    "smt.vmadotu      v22, v8, v3                                         \n\t"                  \
    "smt.vmadotu      v24, v9, v0                                         \n\t"                  \
    "smt.vmadotu      v26, v9, v1                                         \n\t"                  \
    "smt.vmadotu      v28, v9, v2                                         \n\t"                  \
    "smt.vmadotu      v30, v9, v3                                         \n\t"                  \
    "addi             " _TMP_VL ", " _TMP_VL ", -1                        \n\t"                  \
    "bgtz             " _TMP_VL ", M8x16_TAILLOOP%=                       \n\t"                  \
    "M8x16_SAVERESULT%=:                                                  \n\t"                  \
    SLIDE_M8x16

// Row sum, scale, bias and clip computation shared by the F32 and F16
// postprocess paths. Kept separate from the stores so that POSTPROCESS_F16
// can reuse the computation and narrow afterwards.
#define M8N16K8_ROWSUM_SCALE_BIAS_CLIP_CODE                                                      \
  "beqz             " _ROWSUM ", L_finishRows%=                           \n\t"                  \
  "lw               " _TMP_VL ", 0(" _ROWSUM ")                           \n\t"                  \
  "vadd.vx          v0, v0, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 4(" _ROWSUM ")                           \n\t"                  \
  "vadd.vx          v2, v2, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 8(" _ROWSUM ")                           \n\t"                  \
  "vadd.vx          v4, v4, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 12(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v6, v6, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 16(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v8, v8, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 20(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v10, v10, " _TMP_VL "                                 \n\t"                  \
  "lw               " _TMP_VL ", 24(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v12, v12, " _TMP_VL "                                 \n\t"                  \
  "lw               " _TMP_VL ", 28(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v14, v14, " _TMP_VL "                                 \n\t"                  \
  "L_finishRows%=:                                                        \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v8, v8                                                \n\t"                  \
  "vfcvt.f.x.v      v10, v10                                              \n\t"                  \
  "vfcvt.f.x.v      v12, v12                                              \n\t"                  \
  "vfcvt.f.x.v      v14, v14                                              \n\t"                  \
  "vle32.v          v18, (" _SCALE ")                                     \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v8, v8, v18                                           \n\t"                  \
  "vfmul.vv         v10, v10, v18                                         \n\t"                  \
  "vfmul.vv         v12, v12, v18                                         \n\t"                  \
  "vfmul.vv         v14, v14, v18                                         \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v8, v8, v20                                           \n\t"                  \
  "vfadd.vv         v10, v10, v20                                         \n\t"                  \
  "vfadd.vv         v12, v12, v20                                         \n\t"                  \
  "vfadd.vv         v14, v14, v20                                         \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfmax.vf         v0, v0, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v0, v0, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v2, v2, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v2, v2, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v4, v4, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v4, v4, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v6, v6, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v6, v6, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v8, v8, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v8, v8, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v10, v10, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v10, v10, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v12, v12, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v12, v12, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v14, v14, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v14, v14, " _FMAX "                                   \n\t"

// POSTPROCESS: Row sum, scale, bias, clip operations
#define MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32                                                   \
    "vsetvli          " _A2 ", " _NB ", e32, m2, tu, mu                   \n\t"                  \
    M8N16K8_ROWSUM_SCALE_BIAS_CLIP_CODE

// VL is the logical column count at e32,m2. The byte load has EMUL=mf2.
// Match IME2's two FP32 FMAs before the single integer rounding and saturating store.
#define M8N16K8_F32_RESIDUAL_ADD_ROW(REG, PTR, STRIDE)                       \
    "vle8.v      v20, (" PTR ")                                     \n\t"    \
    "vsext.vf4   v18, v20                                           \n\t"    \
    "vfcvt.f.x.v v18, v18                                           \n\t"    \
    "vfmadd.vf   " REG ", %[out_scale], v16                         \n\t"    \
    "vfmacc.vf   " REG ", %[rhs_out_scale], v18                     \n\t"    \
    "vfcvt.x.f.v " REG ", " REG "                                   \n\t"    \
    "addi        " _A0 ", " _A0 ", -1                               \n\t"    \
    "beqz        " _A0 ", L_finishInplaceAdd%=                      \n\t"    \
    "add         " PTR ", " PTR ", " STRIDE "                       \n\t"

#define MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32_ADD                           \
    MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32                                   \
    "vfmv.v.f    v16, %[tail_zp]                                    \n\t"    \
    "mv          " _A0 ", " _MR "                                   \n\t"    \
    "ld          " _A1 ", %[out_rhs]                                \n\t"    \
    "ld          " _A3 ", %[out_rhs_stride]                         \n\t"    \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v0", _A1, _A3)                             \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v2", _A1, _A3)                             \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v4", _A1, _A3)                             \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v6", _A1, _A3)                             \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v8", _A1, _A3)                             \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v10", _A1, _A3)                            \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v12", _A1, _A3)                            \
    M8N16K8_F32_RESIDUAL_ADD_ROW("v14", _A1, _A3)                            \
    "L_finishInplaceAdd%=:                                          \n\t"

// STORE macros below preserve valid M/N and byte row strides.

#define MMT4D_QUANTIZE_M8N16K8_STORE_F16                                                         \
    M8N16K8_SAVE_E16_CODE

// ========== MMT4D QUANTIZE M8N16K8 small-M (mr <= 4) Modular Macros ==========
// Shared by the one-row and two-to-four-row paths of the INT8 -> FP32 dequant
// kernel. Each path instantiates the macros with its own label tag, so the two
// machine-code paths stay separate.

// COMPUTE: four K8 tiles per iteration. IME1 computes four rows per A register, so
// only the first 32 bytes of each 64-byte packed LHS tile are read. The pairs
// v16:v17, v18:v19, v20:v21 and v22:v23 accumulate four adjacent column groups.
// `tag` prefixes the loop, remainder and extract labels. Like the M8N16K8 macros
// above, these rely on the IME1 vector length of 256 bits (a precondition of the
// IME1 backend): one 128-byte RHS tile fills v0..v3 (vl4re8.v), and each
// accumulator pair holds four rows of four INT32 lanes each, consecutive rows in
// the low and high half of a register.
#define MMT4D_QUANTIZE_M8N16K8_SMALLM_COMPUTE_S8(tag)                                            \
    "vsetvli          " _TMP_VL ", zero, e32, m8, ta, ma                  \n\t"                  \
    "vmv.v.i          v16, 0                                              \n\t"                  \
    "vsetvli          " _TMP_VL ", zero, e32, m1, tu, mu                  \n\t"                  \
    "mv               " _A0 ",  " _A "                                    \n\t"                  \
    "addi             " _A2 ",  " _A ", 8*8                               \n\t"                  \
    "mv               " _B0 ",  " _B "                                    \n\t"                  \
    "addi             " _B1 ",  " _B ", 4*8                               \n\t"                  \
    "addi             " _B2 ",  " _B ", 4*8*2                             \n\t"                  \
    "addi             " _B3 ",  " _B ", 4*8*3                             \n\t"                  \
    "addi             " _B4 ",  " _B ", 4*8*4                             \n\t"                  \
    "addi             " _B5 ",  " _B ", 4*8*5                             \n\t"                  \
    "addi             " _B6 ",  " _B ", 4*8*6                             \n\t"                  \
    "addi             " _B7 ",  " _B ", 4*8*7                             \n\t"                  \
    "srli             " _TMP_VL ",  " _K ",       2                       \n\t"                  \
    "blez             " _TMP_VL ",  L_" #tag "_tail%=                     \n\t"                  \
    MMT4D_QUANTIZE_S8_4x8x16_I(2*8*8)                                                            \
    "addi             " _TMP_VL ", " _TMP_VL ", -1                        \n\t"                  \
    "blez             " _TMP_VL ", L_" #tag "_mainloop_tail%=             \n\t"                  \
    ".align 4                                                             \n\t"                  \
    "L_" #tag "_mainloop%=:                                               \n\t"                  \
    MMT4D_QUANTIZE_S8_4x8x16_M2(2*8*8)                                                           \
    MMT4D_QUANTIZE_S8_4x8x16_M3                                                                  \
    MMT4D_QUANTIZE_S8_4x8x16_M4(2*8*8)                                                           \
    MMT4D_QUANTIZE_S8_4x8x16_M1                                                                  \
    "addi             " _TMP_VL ", " _TMP_VL ", -1                        \n\t"                  \
    "bgtz             " _TMP_VL ", L_" #tag "_mainloop%=                  \n\t"                  \
    "L_" #tag "_mainloop_tail%=:                                          \n\t"                  \
    MMT4D_QUANTIZE_S8_4x8x16_E2                                                                  \
    MMT4D_QUANTIZE_S8_4x8x16_E3                                                                  \
    MMT4D_QUANTIZE_S8_4x8x16_E4                                                                  \
    "L_" #tag "_tail%=:                                                   \n\t"                  \
    "andi             " _TMP_VL ", " _K ",         3                      \n\t"                  \
    "blez             " _TMP_VL ", L_" #tag "_extract%=                   \n\t"                  \
    "vsetvli          " _A2 ", zero, e8,  m1, tu, mu                      \n\t"                  \
    "L_" #tag "_tailloop%=:                                               \n\t"                  \
    "vle8.v           v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 8*8                               \n\t"                  \
    "vle8.v           v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ",  4*4*8                            \n\t"                  \
    "vle8.v           v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ",  4*4*8                            \n\t"                  \
    "vle8.v           v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ",  4*4*8                            \n\t"                  \
    "vle8.v           v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ",  4*4*8                            \n\t"                  \
    "smt.vmadot       v16, v8, v0                                         \n\t"                  \
    "smt.vmadot       v18, v8, v1                                         \n\t"                  \
    "smt.vmadot       v20, v8, v2                                         \n\t"                  \
    "smt.vmadot       v22, v8, v3                                         \n\t"                  \
    "addi             " _TMP_VL ", " _TMP_VL ", -1                        \n\t"                  \
    "bgtz             " _TMP_VL ", L_" #tag "_tailloop%=                  \n\t"                  \
    "L_" #tag "_extract%=:                                                \n\t"                  \

// SELECT_LO / SELECT_HI: move one accumulated row into v0:v1 (e32, m2). The low halves
// of the accumulator pairs hold rows 0 and 2, the high halves rows 1 and 3; r0..r3 name
// the four pairs (v16/v18/v20/v22 for rows 0 and 1, v17/v19/v21/v23 for rows 2 and 3).

#define MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_LO(r0, r1, r2, r3)                                  \
    "vsetvli          " _TMP_VL ", zero, e32, m1, tu, mu                  \n\t"                  \
    "vmv.v.v          v0, " r0"                                           \n\t"                  \
    "vmv.v.v          v1, " r2"                                           \n\t"                  \
    "vslideup.vi      v0, " r1 ", 4                                       \n\t"                  \
    "vslideup.vi      v1, " r3 ", 4                                       \n\t"                  \

#define MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_HI(r0, r1, r2, r3)                                  \
    "vsetvli          " _TMP_VL ", zero, e32, m1, tu, mu                  \n\t"                  \
    "vslidedown.vi    v0, " r0 ", 4                                       \n\t"                  \
    "vslidedown.vi    v2, " r1 ", 4                                       \n\t"                  \
    "vslideup.vi      v0, v2, 4                                           \n\t"                  \
    "vslidedown.vi    v1, " r2 ", 4                                       \n\t"                  \
    "vslidedown.vi    v2, " r3 ", 4                                       \n\t"                  \
    "vslideup.vi      v1, v2, 4                                           \n\t"                  \

// POSTPROCESS_F32 (one row): column sum, optional row sum (the 4-byte entry `off`),
// scale, optional bias, clip, and the store to `out`. `tmp` and `bias_tmp` are scratch
// vector registers; `row` keeps the two optional-path labels unique per row.
#define MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32(tag, row, off, tmp, bias_tmp, out)         \
    "vsetvli          " _TMP_VL ", " _NB ", e32, m2, tu, mu               \n\t"                  \
    "vle32.v          " tmp ", (" _COLSUM ")                              \n\t"                  \
    "vadd.vv          v0, v0, " tmp"                                      \n\t"                  \
    "beqz             " _ROWSUM ", L_" #tag "_norow" #row "%=             \n\t"                  \
    "lw               " _TMP_VL ", " #off "(" _ROWSUM ")                  \n\t"                  \
    "vadd.vx          v0, v0, " _TMP_VL"                                  \n\t"                  \
    "L_" #tag "_norow" #row "%=:                                          \n\t"                  \
    "vfcvt.f.x.v      v0, v0                                              \n\t"                  \
    "vle32.v          " tmp ", (" _SCALE ")                               \n\t"                  \
    "vfmul.vv         v0, v0, " tmp"                                      \n\t"                  \
    "beqz             " _BIAS ", L_" #tag "_nobias" #row "%=              \n\t"                  \
    "vle32.v          " bias_tmp ", (" _BIAS ")                           \n\t"                  \
    "vfadd.vv         v0, v0, " bias_tmp"                                 \n\t"                  \
    "L_" #tag "_nobias" #row "%=:                                         \n\t"                  \
    "vfmax.vf         v0, v0, " _FMIN"                                    \n\t"                  \
    "vfmin.vf         v0, v0, " _FMAX"                                    \n\t"                  \
    "vse32.v          v0, " out"                                          \n\t"                  \

// TODO implement
#define MMT4D_QUANTIZE_U8_8x8x16_I                                                               \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"                  \
    "vle32.v          v11, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v13, (" _A1 ")                                      \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"                  \
    "smt.vmadotu      v16, v8, v0                                         \n\t"                  \
    "smt.vmadotu      v24, v9, v0                                         \n\t"                  \
    "vle32.v          v15, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v8, v1                                         \n\t"                  \
    "smt.vmadotu      v26, v9, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v8, v2                                         \n\t"                  \
    "smt.vmadotu      v28, v9, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v8, v3                                         \n\t"                  \
    "smt.vmadotu      v30, v9, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"
#define MMT4D_QUANTIZE_U8_8x8x16_M1                                                              \
    "smt.vmadotu      v16, v8, v0                                         \n\t"                  \
    "smt.vmadotu      v24, v9, v0                                         \n\t"                  \
    "vle32.v          v15, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v8, v1                                         \n\t"                  \
    "smt.vmadotu      v26, v9, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v8, v2                                         \n\t"                  \
    "smt.vmadotu      v28, v9, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v8, v3                                         \n\t"                  \
    "smt.vmadotu      v30, v9, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"
#define MMT4D_QUANTIZE_U8_8x8x16_M2                                                              \
    "smt.vmadotu      v16, v10, v4                                        \n\t"                  \
    "smt.vmadotu      v24, v11, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v10, v5                                        \n\t"                  \
    "smt.vmadotu      v26, v11, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v10, v6                                        \n\t"                  \
    "smt.vmadotu      v28, v11, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v10, v7                                        \n\t"                  \
    "smt.vmadotu      v30, v11, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"
#define MMT4D_QUANTIZE_U8_8x8x16_M3                                                              \
    "smt.vmadotu      v16, v12, v0                                        \n\t"                  \
    "smt.vmadotu      v24, v13, v0                                        \n\t"                  \
    "vle32.v          v11, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v12, v1                                        \n\t"                  \
    "smt.vmadotu      v26, v13, v1                                        \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v12, v2                                        \n\t"                  \
    "smt.vmadotu      v28, v13, v2                                        \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v12, v3                                        \n\t"                  \
    "smt.vmadotu      v30, v13, v3                                        \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"
#define MMT4D_QUANTIZE_U8_8x8x16_M4                                                              \
    "smt.vmadotu      v16, v14, v4                                        \n\t"                  \
    "smt.vmadotu      v24, v15, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v14, v5                                        \n\t"                  \
    "smt.vmadotu      v26, v15, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v14, v6                                        \n\t"                  \
    "smt.vmadotu      v28, v15, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v14, v7                                        \n\t"                  \
    "smt.vmadotu      v30, v15, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v13, (" _A1 ")                                      \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"
#define MMT4D_QUANTIZE_U8_8x8x16_E2                                                              \
    "smt.vmadotu      v16, v10, v4                                        \n\t"                  \
    "smt.vmadotu      v24, v11, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v10, v5                                        \n\t"                  \
    "smt.vmadotu      v26, v11, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v10, v6                                        \n\t"                  \
    "smt.vmadotu      v28, v11, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v10, v7                                        \n\t"                  \
    "smt.vmadotu      v30, v11, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"
#define MMT4D_QUANTIZE_U8_8x8x16_E3                                                              \
    "smt.vmadotu      v16, v12, v0                                        \n\t"                  \
    "smt.vmadotu      v24, v13, v0                                        \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v12, v1                                        \n\t"                  \
    "smt.vmadotu      v26, v13, v1                                        \n\t"                  \
    "smt.vmadotu      v20, v12, v2                                        \n\t"                  \
    "smt.vmadotu      v28, v13, v2                                        \n\t"                  \
    "smt.vmadotu      v22, v12, v3                                        \n\t"                  \
    "smt.vmadotu      v30, v13, v3                                        \n\t"
#define MMT4D_QUANTIZE_U8_8x8x16_E4                                                              \
    "smt.vmadotu      v16, v14, v4                                        \n\t"                  \
    "smt.vmadotu      v24, v15, v4                                        \n\t"                  \
    "smt.vmadotu      v18, v14, v5                                        \n\t"                  \
    "smt.vmadotu      v26, v15, v5                                        \n\t"                  \
    "smt.vmadotu      v20, v14, v6                                        \n\t"                  \
    "smt.vmadotu      v28, v15, v6                                        \n\t"                  \
    "smt.vmadotu      v22, v14, v7                                        \n\t"                  \
    "smt.vmadotu      v30, v15, v7                                        \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_I                                                               \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"                  \
    "vle32.v          v11, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v13, (" _A1 ")                                      \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"                  \
    "smt.vmadot       v16, v8, v0                                         \n\t"                  \
    "smt.vmadot       v24, v9, v0                                         \n\t"                  \
    "vle32.v          v15, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "smt.vmadot       v18, v8, v1                                         \n\t"                  \
    "smt.vmadot       v26, v9, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v8, v2                                         \n\t"                  \
    "smt.vmadot       v28, v9, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v8, v3                                         \n\t"                  \
    "smt.vmadot       v30, v9, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_M1                                                              \
    "smt.vmadot       v16, v8, v0                                         \n\t"                  \
    "smt.vmadot       v24, v9, v0                                         \n\t"                  \
    "vle32.v          v15, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "smt.vmadot       v18, v8, v1                                         \n\t"                  \
    "smt.vmadot       v26, v9, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v8, v2                                         \n\t"                  \
    "smt.vmadot       v28, v9, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v8, v3                                         \n\t"                  \
    "smt.vmadot       v30, v9, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_M2                                                              \
    "smt.vmadot       v16, v10, v4                                        \n\t"                  \
    "smt.vmadot       v24, v11, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v18, v10, v5                                        \n\t"                  \
    "smt.vmadot       v26, v11, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v10, v6                                        \n\t"                  \
    "smt.vmadot       v28, v11, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v10, v7                                        \n\t"                  \
    "smt.vmadot       v30, v11, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_M3                                                              \
    "smt.vmadot       v16, v12, v0                                        \n\t"                  \
    "smt.vmadot       v24, v13, v0                                        \n\t"                  \
    "vle32.v          v11, (" _A3 ")                                      \n\t"                  \
    "addi             " _A3 ", " _A3 ", 4*4*8                             \n\t"                  \
    "smt.vmadot       v18, v12, v1                                        \n\t"                  \
    "smt.vmadot       v26, v13, v1                                        \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v12, v2                                        \n\t"                  \
    "smt.vmadot       v28, v13, v2                                        \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v12, v3                                        \n\t"                  \
    "smt.vmadot       v30, v13, v3                                        \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_M4                                                              \
    "smt.vmadot       v16, v14, v4                                        \n\t"                  \
    "smt.vmadot       v24, v15, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v18, v14, v5                                        \n\t"                  \
    "smt.vmadot       v26, v15, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v14, v6                                        \n\t"                  \
    "smt.vmadot       v28, v15, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v14, v7                                        \n\t"                  \
    "smt.vmadot       v30, v15, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", 4*4*8                             \n\t"                  \
    "vle32.v          v13, (" _A1 ")                                      \n\t"                  \
    "addi             " _A1 ", " _A1 ", 4*4*8                             \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 4*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_E2                                                              \
    "smt.vmadot       v16, v10, v4                                        \n\t"                  \
    "smt.vmadot       v24, v11, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v18, v10, v5                                        \n\t"                  \
    "smt.vmadot       v26, v11, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v10, v6                                        \n\t"                  \
    "smt.vmadot       v28, v11, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v10, v7                                        \n\t"                  \
    "smt.vmadot       v30, v11, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_E3                                                              \
    "smt.vmadot       v16, v12, v0                                        \n\t"                  \
    "smt.vmadot       v24, v13, v0                                        \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v18, v12, v1                                        \n\t"                  \
    "smt.vmadot       v26, v13, v1                                        \n\t"                  \
    "smt.vmadot       v20, v12, v2                                        \n\t"                  \
    "smt.vmadot       v28, v13, v2                                        \n\t"                  \
    "smt.vmadot       v22, v12, v3                                        \n\t"                  \
    "smt.vmadot       v30, v13, v3                                        \n\t"

#define MMT4D_QUANTIZE_S8_8x8x16_E4                                                              \
    "smt.vmadot       v16, v14, v4                                        \n\t"                  \
    "smt.vmadot       v24, v15, v4                                        \n\t"                  \
    "smt.vmadot       v18, v14, v5                                        \n\t"                  \
    "smt.vmadot       v26, v15, v5                                        \n\t"                  \
    "smt.vmadot       v20, v14, v6                                        \n\t"                  \
    "smt.vmadot       v28, v15, v6                                        \n\t"                  \
    "smt.vmadot       v22, v14, v7                                        \n\t"                  \
    "smt.vmadot       v30, v15, v7                                        \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_I(astride)                                                      \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", " #astride "                      \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", " #astride "                      \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", " #astride "                      \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", " #astride "                      \n\t"                  \
    "smt.vmadot       v16, v8, v0                                         \n\t"                  \
    "smt.vmadot       v18, v8, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v8, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v8, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_M1                                                              \
    "smt.vmadot       v16, v8, v0                                         \n\t"                  \
    "smt.vmadot       v18, v8, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v8, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v8, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_M2(astride)                                                     \
    "smt.vmadot       v16, v10, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadot        v18, v10, v5                                       \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v10, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v10, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", " #astride "                      \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", " #astride "                      \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_M3                                                              \
    "smt.vmadot       v16, v12, v0                                        \n\t"                  \
    "smt.vmadot       v18, v12, v1                                        \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v12, v2                                        \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v12, v3                                        \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_M4(astride)                                                     \
    "smt.vmadot       v16, v14, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v18, v14, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v14, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v14, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", " #astride "                      \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", " #astride "                      \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_E2                                                              \
    "smt.vmadot       v16, v10, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v18, v10, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v20, v10, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v22, v10, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_E3                                                              \
    "smt.vmadot       v16, v12, v0                                        \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "smt.vmadot       v18, v12, v1                                        \n\t"                  \
    "smt.vmadot       v20, v12, v2                                        \n\t"                  \
    "smt.vmadot       v22, v12, v3                                        \n\t"

#define MMT4D_QUANTIZE_S8_4x8x16_E4                                                              \
    "smt.vmadot       v16, v14, v4                                        \n\t"                  \
    "smt.vmadot       v18, v14, v5                                        \n\t"                  \
    "smt.vmadot       v20, v14, v6                                        \n\t"                  \
    "smt.vmadot       v22, v14, v7                                        \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_I                                                               \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 2*4*8                             \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 2*4*8                             \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", 2*4*8                             \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 2*4*8                             \n\t"                  \
    "smt.vmadotu      v16, v8, v0                                         \n\t"                  \
    "smt.vmadotu      v18, v8, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v8, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v8, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_M1                                                              \
    "smt.vmadotu      v16, v8, v0                                         \n\t"                  \
    "smt.vmadotu      v18, v8, v1                                         \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v8, v2                                         \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v8, v3                                         \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_M2                                                              \
    "smt.vmadotu      v16, v10, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v10, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v10, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v10, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 2*4*8                             \n\t"                  \
    "vle32.v          v10, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 2*4*8                             \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_M3                                                              \
    "smt.vmadotu      v16, v12, v0                                        \n\t"                  \
    "smt.vmadotu      v18, v12, v1                                        \n\t"                  \
    "vle32.v          v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v12, v2                                        \n\t"                  \
    "vle32.v          v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v12, v3                                        \n\t"                  \
    "vle32.v          v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_M4                                                              \
    "smt.vmadotu      v16, v14, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v14, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v14, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v14, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "vle32.v          v12, (" _A0 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", 2*4*8                             \n\t"                  \
    "vle32.v          v14, (" _A2 ")                                      \n\t"                  \
    "addi             " _A2 ", " _A2 ", 2*4*8                             \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_E2                                                              \
    "smt.vmadotu      v16, v10, v4                                        \n\t"                  \
    "vle32.v          v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v10, v5                                        \n\t"                  \
    "vle32.v          v4, (" _B4 ")                                       \n\t"                  \
    "addi             " _B4 ", " _B4 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v20, v10, v6                                        \n\t"                  \
    "vle32.v          v5, (" _B5 ")                                       \n\t"                  \
    "addi             " _B5 ", " _B5 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v22, v10, v7                                        \n\t"                  \
    "vle32.v          v6, (" _B6 ")                                       \n\t"                  \
    "addi             " _B6 ", " _B6 ", 8*4*8                             \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_E3                                                              \
    "smt.vmadotu      v16, v12, v0                                        \n\t"                  \
    "vle32.v          v7, (" _B7 ")                                       \n\t"                  \
    "addi             " _B7 ", " _B7 ", 8*4*8                             \n\t"                  \
    "smt.vmadotu      v18, v12, v1                                        \n\t"                  \
    "smt.vmadotu      v20, v12, v2                                        \n\t"                  \
    "smt.vmadotu      v22, v12, v3                                        \n\t"

#define MMT4D_QUANTIZE_U8_4x8x16_E4                                                              \
    "smt.vmadotu      v16, v14, v4                                        \n\t"                  \
    "smt.vmadotu      v18, v14, v5                                        \n\t"                  \
    "smt.vmadotu      v20, v14, v6                                        \n\t"                  \
    "smt.vmadotu      v22, v14, v7                                        \n\t"

#define INT_M8x16_TAILLOOP                                                                       \
    "vle8.v           v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 2*4*8                             \n\t"                  \
    "vle8.v           v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A1 ", " _A1 ", 2*4*8                             \n\t"                  \
    "vle8.v           v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 4*4*8                             \n\t"                  \
    "vle8.v           v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 4*4*8                             \n\t"                  \
    "vle8.v           v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 4*4*8                             \n\t"                  \
    "vle8.v           v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 4*4*8                             \n\t"                  \
    "smt.vmadot       v16, v8, v0                                         \n\t"                  \
    "smt.vmadot       v18, v8, v1                                         \n\t"                  \
    "smt.vmadot       v20, v8, v2                                         \n\t"                  \
    "smt.vmadot       v22, v8, v3                                         \n\t"                  \
    "smt.vmadot       v24, v9, v0                                         \n\t"                  \
    "smt.vmadot       v26, v9, v1                                         \n\t"                  \
    "smt.vmadot       v28, v9, v2                                         \n\t"                  \
    "smt.vmadot       v30, v9, v3                                         \n\t"

/* U8 (unsigned) variant of INT_M8x16_TAILLOOP — uses smt.vmadotu */
#define INT_U8_M8x16_TAILLOOP                                                                    \
    "vle8.v           v8, (" _A0 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", 2*4*8                             \n\t"                  \
    "vle8.v           v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A1 ", " _A1 ", 2*4*8                             \n\t"                  \
    "vle8.v           v0, (" _B0 ")                                       \n\t"                  \
    "addi             " _B0 ", " _B0 ", 4*4*8                             \n\t"                  \
    "vle8.v           v1, (" _B1 ")                                       \n\t"                  \
    "addi             " _B1 ", " _B1 ", 4*4*8                             \n\t"                  \
    "vle8.v           v2, (" _B2 ")                                       \n\t"                  \
    "addi             " _B2 ", " _B2 ", 4*4*8                             \n\t"                  \
    "vle8.v           v3, (" _B3 ")                                       \n\t"                  \
    "addi             " _B3 ", " _B3 ", 4*4*8                             \n\t"                  \
    "smt.vmadotu      v16, v8, v0                                         \n\t"                  \
    "smt.vmadotu      v18, v8, v1                                         \n\t"                  \
    "smt.vmadotu      v20, v8, v2                                         \n\t"                  \
    "smt.vmadotu      v22, v8, v3                                         \n\t"                  \
    "smt.vmadotu      v24, v9, v0                                         \n\t"                  \
    "smt.vmadotu      v26, v9, v1                                         \n\t"                  \
    "smt.vmadotu      v28, v9, v2                                         \n\t"                  \
    "smt.vmadotu      v30, v9, v3                                         \n\t"

#define SLIDE_M8x16                                                                              \
    "vsetvli          " _TMP_VL ", zero, e32, m1, tu, mu                  \n\t"                  \
    "vmv.v.i          v0, 15                                              \n\t"                  \
    SPE_ASM_MV(SPE_ASM_ZIP((SPE_ASM_VPR(v1, v15, 1)),                                            \
                           (v20, v18, v22, v17, v21, v19, v23,                                   \
                            v24, v28, v26, v30, v25, v29, v27, v31)))                            \
    "vslideup.vi      v1, v22, 4                                          \n\t"                  \
    "vslideup.vi      v4, v19, 4                                          \n\t"                  \
    "vslideup.vi      v5, v23, 4                                          \n\t"                  \
    "vslideup.vi      v8, v26, 4                                          \n\t"                  \
    "vslideup.vi      v9, v30, 4                                          \n\t"                  \
    "vslideup.vi      v12, v27, 4                                         \n\t"                  \
    "vslideup.vi      v13, v31, 4                                         \n\t"                  \
    "vslidedown.vi    v2, v16, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v3, v20, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v6, v17, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v7, v21, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v10, v24, 4, v0.t                                   \n\t"                  \
    "vslidedown.vi    v11, v28, 4, v0.t                                   \n\t"                  \
    "vslidedown.vi    v14, v25, 4, v0.t                                   \n\t"                  \
    "vslidedown.vi    v15, v29, 4, v0.t                                   \n\t"                  \
    SPE_ASM_MV((v0, v16))                                                                        \
    "vslideup.vi      v0, v18, 4                                          \n\t"

#define setAddrM8x16                                                                             \
    "mv               " _A0 ", " _A "                                     \n\t"                  \
    "addi             " _A1 ", " _A ", 4*8                                \n\t"                  \
    "add              " _A2 ", " _A ", 4*8*2                              \n\t"                  \
    "addi             " _A3 ", " _A ", 4*8*3                              \n\t"                  \
    "mv               " _B0 ", " _B "                                     \n\t"                  \
    "addi             " _B1 ", " _B ", 4*8                                \n\t"                  \
    "addi             " _B2 ", " _B ", 4*8*2                              \n\t"                  \
    "addi             " _B3 ", " _B ", 4*8*3                              \n\t"                  \
    "addi             " _B4 ", " _B ", 4*8*4                              \n\t"                  \
    "addi             " _B5 ", " _B ", 4*8*5                              \n\t"                  \
    "addi             " _B6 ", " _B ", 4*8*6                              \n\t"                  \
    "addi             " _B7 ", " _B ", 4*8*7                              \n\t"

#define M8x16_SAVETOBUF_BODY                                                                     \
    "slli             " _A2 ", " _LD_ACC ", 2                             \n\t"                  \
    "vsetvli          " _TMP_VL ", " _NB ", e32, m2, tu, mu               \n\t"                  \
    "vse32.v          v0, (" _ACC_BUF ")                                  \n\t"                  \
    "addi             " _A0 ", " _MR ", -1                                \n\t"                  \
    "add              " _A1 ", " _ACC_BUF ", " _A2 "                      \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse32.v          v2, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _A2 "                           \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse32.v          v4, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _A2 "                           \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse32.v          v6, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _A2 "                           \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse32.v          v8, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _A2 "                           \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse32.v          v10, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _A2 "                           \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse32.v          v12, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _A2 "                           \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse32.v          v14, (" _A1 ")                                      \n\t"

// clang-format off
#define GEMM_s8s8s8_M8N16_BODY                                                                   \
  setAddrM8x16                                                                                   \
  "srli             " _TMP_VL ", " _K ", 2                                \n\t"                  \
  "blez             " _TMP_VL ", M8x32x16_TAIL%=                          \n\t"                  \
  MMT4D_QUANTIZE_S8_8x8x16_I                                                                     \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "blez             " _TMP_VL ", M8x32x16_MAINLOOP_TAIL%=                 \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M8x32x16_MAINLOOP%=:                                                   \n\t"                  \
  MMT4D_QUANTIZE_S8_8x8x16_M2                                                                    \
  MMT4D_QUANTIZE_S8_8x8x16_M3                                                                    \
  MMT4D_QUANTIZE_S8_8x8x16_M4                                                                    \
  MMT4D_QUANTIZE_S8_8x8x16_M1                                                                    \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x32x16_MAINLOOP%=                      \n\t"                  \
  "M8x32x16_MAINLOOP_TAIL%=:                                              \n\t"                  \
  MMT4D_QUANTIZE_S8_8x8x16_E2                                                                    \
  MMT4D_QUANTIZE_S8_8x8x16_E3                                                                    \
  MMT4D_QUANTIZE_S8_8x8x16_E4                                                                    \
  "M8x32x16_TAIL%=:                                                       \n\t"                  \
  "andi             " _TMP_VL ", " _K ", 3                                \n\t"                  \
  "blez             " _TMP_VL ", M8x16_SAVERESULT%=                       \n\t"                  \
  "vsetvli          " _A2 ", zero, e8, m1, tu, mu                         \n\t"                  \
  "M8x16_TAILLOOP%=:                                                      \n\t"                  \
  INT_M8x16_TAILLOOP                                                                             \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x16_TAILLOOP%=                         \n\t"                  \
  "M8x16_SAVERESULT%=:                                                    \n\t"                  \
   SLIDE_M8x16                                                                                   \
  "M8x16_SAVE%=:                                                          \n\t"
// clang-format on

// Preserve the fixed-column assembly macro layout.
// clang-format off
#define M8N16K8_COLSUM_CODE                                                                      \
    "vsetvli          " _A2 ", zero, e32, m2, tu, mu                      \n\t"                  \
    "vle32.v          v2, (" _COLSUM ")                                   \n\t"                  \
    "vsetvli          " _A2 ", zero, e32, m1, tu, mu                      \n\t"                  \
    SPE_ASM_MV(                                                                                  \
        SPE_ASM_PRODUCT(SPE_ASM_VPR(v16, v17, v18, v19, v24, v25, v26, v27), SPE_ASM_VPR(v2)),   \
        SPE_ASM_PRODUCT(SPE_ASM_VPR(v20, v21, v22, v23, v28, v29, v30, v31), SPE_ASM_VPR(v3)))   \
    "vmv.v.i          v0,  15                                             \n\t"                  \
    "vslideup.vi      v16, v2, 4                                          \n\t"                  \
    "vslideup.vi      v17, v2, 4                                          \n\t"                  \
    "vslideup.vi      v24, v2, 4                                          \n\t"                  \
    "vslideup.vi      v25, v2, 4                                          \n\t"                  \
    "vslideup.vi      v20, v3, 4                                          \n\t"                  \
    "vslideup.vi      v21, v3, 4                                          \n\t"                  \
    "vslideup.vi      v28, v3, 4                                          \n\t"                  \
    "vslideup.vi      v29, v3, 4                                          \n\t"                  \
    "vslidedown.vi    v18, v2, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v19, v2, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v26, v2, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v27, v2, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v22, v3, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v23, v3, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v30, v3, 4, v0.t                                    \n\t"                  \
    "vslidedown.vi    v31, v3, 4, v0.t                                    \n\t"

#define M8N16K8_SCALE_BIAS_ZP_MINMAX_CODE                                       \
    "vsetvli          " _A2                                                     \
    ", zero, e32, m2, tu, mu                      \n\t"                         \
    "vfcvt.f.x.v      v0, v0                                              \n\t" \
    "vfcvt.f.x.v      v2, v2                                              \n\t" \
    "vfcvt.f.x.v      v4, v4                                              \n\t" \
    "vfcvt.f.x.v      v6, v6                                              \n\t" \
    "vfcvt.f.x.v      v8, v8                                              \n\t" \
    "vfcvt.f.x.v      v10, v10                                            \n\t" \
    "vfcvt.f.x.v      v12, v12                                            \n\t" \
    "vfcvt.f.x.v      v14, v14                                            \n\t" \
    "vle32.v          v18, (" _SCALE                                            \
    ")                                   \n\t"                                  \
    "vfmul.vv         v0, v0, v18                                         \n\t" \
    "vfmul.vv         v2, v2, v18                                         \n\t" \
    "vfmul.vv         v4, v4, v18                                         \n\t" \
    "vfmul.vv         v6, v6, v18                                         \n\t" \
    "vfmul.vv         v8, v8, v18                                         \n\t" \
    "vfmul.vv         v10, v10, v18                                       \n\t" \
    "vfmul.vv         v12, v12, v18                                       \n\t" \
    "vfmul.vv         v14, v14, v18                                       \n\t" \
    "beqz             " _BIAS                                                   \
    ", L_finishBias%=                           \n\t"                           \
    "vle32.v          v20, (" _BIAS                                             \
    ")                                    \n\t"                                 \
    "vfadd.vv         v0, v0, v20                                         \n\t" \
    "vfadd.vv         v2, v2, v20                                         \n\t" \
    "vfadd.vv         v4, v4, v20                                         \n\t" \
    "vfadd.vv         v6, v6, v20                                         \n\t" \
    "vfadd.vv         v8, v8, v20                                         \n\t" \
    "vfadd.vv         v10, v10, v20                                       \n\t" \
    "vfadd.vv         v12, v12, v20                                       \n\t" \
    "vfadd.vv         v14, v14, v20                                       \n\t" \
    "L_finishBias%=:                                                      \n\t" \
    "vfcvt.x.f.v      v0, v0                                              \n\t" \
    "vfcvt.x.f.v      v2, v2                                              \n\t" \
    "vfcvt.x.f.v      v4, v4                                              \n\t" \
    "vfcvt.x.f.v      v6, v6                                              \n\t" \
    "vfcvt.x.f.v      v8, v8                                              \n\t" \
    "vfcvt.x.f.v      v10, v10                                            \n\t" \
    "vfcvt.x.f.v      v12, v12                                            \n\t" \
    "vfcvt.x.f.v      v14, v14                                            \n\t" \
    "vadd.vx          v0,  v0,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v2,  v2,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v4,  v4,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v6,  v6,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v8,  v8,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v10, v10, " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v12, v12, " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v14, v14, " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vmax.vx          v0, v0, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v0, v0, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v2, v2, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v2, v2, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v4, v4, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v4, v4, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v6, v6, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v6, v6, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v8, v8, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v8, v8, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v10, v10, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vmin.vx          v10, v10, " _FMAX                                         \
    "                                 \n\t"                                     \
    "vmax.vx          v12, v12, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vmin.vx          v12, v12, " _FMAX                                         \
    "                                 \n\t"                                     \
    "vmax.vx          v14, v14, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vmin.vx          v14, v14, " _FMAX "                                 \n\t"

#define M8N16K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE                                \
    "vsetvli          " _A2                                                     \
    ", zero, e32, m2, tu, mu                      \n\t"                         \
    "beqz             " _ROWSUM                                                 \
    ", L_finishRows%=                         \n\t"                             \
    "lw               " _TMP_VL ", 0(" _ROWSUM                                  \
    ")                         \n\t"                                            \
    "vadd.vx          v0, v0, " _TMP_VL                                         \
    "                                 \n\t"                                     \
    "lw               " _TMP_VL ", 4(" _ROWSUM                                  \
    ")                         \n\t"                                            \
    "vadd.vx          v2, v2, " _TMP_VL                                         \
    "                                 \n\t"                                     \
    "lw               " _TMP_VL ", 8(" _ROWSUM                                  \
    ")                         \n\t"                                            \
    "vadd.vx          v4, v4, " _TMP_VL                                         \
    "                                 \n\t"                                     \
    "lw               " _TMP_VL ", 12(" _ROWSUM                                 \
    ")                        \n\t"                                             \
    "vadd.vx          v6, v6, " _TMP_VL                                         \
    "                                 \n\t"                                     \
    "lw               " _TMP_VL ", 16(" _ROWSUM                                 \
    ")                        \n\t"                                             \
    "vadd.vx          v8, v8, " _TMP_VL                                         \
    "                                 \n\t"                                     \
    "lw               " _TMP_VL ", 20(" _ROWSUM                                 \
    ")                        \n\t"                                             \
    "vadd.vx          v10, v10, " _TMP_VL                                       \
    "                               \n\t"                                       \
    "lw               " _TMP_VL ", 24(" _ROWSUM                                 \
    ")                        \n\t"                                             \
    "vadd.vx          v12, v12, " _TMP_VL                                       \
    "                               \n\t"                                       \
    "lw               " _TMP_VL ", 28(" _ROWSUM                                 \
    ")                        \n\t"                                             \
    "vadd.vx          v14, v14, " _TMP_VL                                       \
    "                               \n\t"                                       \
    "L_finishRows%=:                                                      \n\t" \
    "vfcvt.f.x.v      v0, v0                                              \n\t" \
    "vfcvt.f.x.v      v2, v2                                              \n\t" \
    "vfcvt.f.x.v      v4, v4                                              \n\t" \
    "vfcvt.f.x.v      v6, v6                                              \n\t" \
    "vfcvt.f.x.v      v8, v8                                              \n\t" \
    "vfcvt.f.x.v      v10, v10                                            \n\t" \
    "vfcvt.f.x.v      v12, v12                                            \n\t" \
    "vfcvt.f.x.v      v14, v14                                            \n\t" \
    "vle32.v          v18, (" _SCALE                                            \
    ")                                   \n\t"                                  \
    "vfmul.vv         v0, v0, v18                                         \n\t" \
    "vfmul.vv         v2, v2, v18                                         \n\t" \
    "vfmul.vv         v4, v4, v18                                         \n\t" \
    "vfmul.vv         v6, v6, v18                                         \n\t" \
    "vfmul.vv         v8, v8, v18                                         \n\t" \
    "vfmul.vv         v10, v10, v18                                       \n\t" \
    "vfmul.vv         v12, v12, v18                                       \n\t" \
    "vfmul.vv         v14, v14, v18                                       \n\t" \
    "beqz             " _BIAS                                                   \
    ", L_finishBias%=                           \n\t"                           \
    "vle32.v          v20, (" _BIAS                                             \
    ")                                    \n\t"                                 \
    "vfadd.vv         v0, v0, v20                                         \n\t" \
    "vfadd.vv         v2, v2, v20                                         \n\t" \
    "vfadd.vv         v4, v4, v20                                         \n\t" \
    "vfadd.vv         v6, v6, v20                                         \n\t" \
    "vfadd.vv         v8, v8, v20                                         \n\t" \
    "vfadd.vv         v10, v10, v20                                       \n\t" \
    "vfadd.vv         v12, v12, v20                                       \n\t" \
    "vfadd.vv         v14, v14, v20                                       \n\t" \
    "L_finishBias%=:                                                      \n\t" \
    "vfcvt.x.f.v      v0, v0                                              \n\t" \
    "vfcvt.x.f.v      v2, v2                                              \n\t" \
    "vfcvt.x.f.v      v4, v4                                              \n\t" \
    "vfcvt.x.f.v      v6, v6                                              \n\t" \
    "vfcvt.x.f.v      v8, v8                                              \n\t" \
    "vfcvt.x.f.v      v10, v10                                            \n\t" \
    "vfcvt.x.f.v      v12, v12                                            \n\t" \
    "vfcvt.x.f.v      v14, v14                                            \n\t" \
    "vadd.vx          v0,  v0,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v2,  v2,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v4,  v4,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v6,  v6,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v8,  v8,  " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v10, v10, " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v12, v12, " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vadd.vx          v14, v14, " _OUT_ZP                                       \
    "                               \n\t"                                       \
    "vmax.vx          v0, v0, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v0, v0, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v2, v2, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v2, v2, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v4, v4, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v4, v4, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v6, v6, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v6, v6, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v8, v8, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vmin.vx          v8, v8, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vmax.vx          v10, v10, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vmin.vx          v10, v10, " _FMAX                                         \
    "                                 \n\t"                                     \
    "vmax.vx          v12, v12, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vmin.vx          v12, v12, " _FMAX                                         \
    "                                 \n\t"                                     \
    "vmax.vx          v14, v14, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vmin.vx          v14, v14, " _FMAX "                                 \n\t"

#define M8N16K8_ROWSUM_CODE                             \
    "vsetvli          " _A2                             \
    ", zero, e32, m2, tu, mu                      \n\t" \
    "beqz             " _ROWSUM                         \
    ", L_finishRows%=                         \n\t"     \
    "lw               " _TMP_VL ", 0(" _ROWSUM          \
    ")                         \n\t"                    \
    "vadd.vx          v0, v0, " _TMP_VL                 \
    "                                 \n\t"             \
    "lw               " _TMP_VL ", 4(" _ROWSUM          \
    ")                         \n\t"                    \
    "vadd.vx          v2, v2, " _TMP_VL                 \
    "                                 \n\t"             \
    "lw               " _TMP_VL ", 8(" _ROWSUM          \
    ")                         \n\t"                    \
    "vadd.vx          v4, v4, " _TMP_VL                 \
    "                                 \n\t"             \
    "lw               " _TMP_VL ", 12(" _ROWSUM         \
    ")                        \n\t"                     \
    "vadd.vx          v6, v6, " _TMP_VL                 \
    "                                 \n\t"             \
    "lw               " _TMP_VL ", 16(" _ROWSUM         \
    ")                        \n\t"                     \
    "vadd.vx          v8, v8, " _TMP_VL                 \
    "                                 \n\t"             \
    "lw               " _TMP_VL ", 20(" _ROWSUM         \
    ")                        \n\t"                     \
    "vadd.vx          v10, v10, " _TMP_VL               \
    "                               \n\t"               \
    "lw               " _TMP_VL ", 24(" _ROWSUM         \
    ")                        \n\t"                     \
    "vadd.vx          v12, v12, " _TMP_VL               \
    "                               \n\t"               \
    "lw               " _TMP_VL ", 28(" _ROWSUM         \
    ")                        \n\t"                     \
    "vadd.vx          v14, v14, " _TMP_VL               \
    "                               \n\t"               \
    "L_finishRows%=:                                                      \n\t"

#define M8N16K8_SAVE_E8_CODE                            \
    "vse8.v           v0, (" _OUT                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _MR                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _OUT ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse8.v           v1, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse8.v           v2, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse8.v           v3, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse8.v           v4, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse8.v           v5, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse8.v           v6, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse8.v           v7, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "QUIT%=:                                                              \n\t"

#define M8N16K8_SAVE_E16_CODE                           \
    "vse16.v          v0, (" _OUT                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _MR                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _OUT ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse16.v          v2, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse16.v          v4, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse16.v          v6, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse16.v          v8, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse16.v          v10, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse16.v          v12, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse16.v          v14, (" _A1                       \
    ")                                      \n\t"       \
    "QUIT%=:                                                              \n\t"

#define M8N16K8_SAVE_E32_CODE                           \
    "vsetvli          " _A2 ", " _NB                    \
    ", e32, m2, tu, mu                   \n\t"          \
    "vse32.v          v0, (" _OUT                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _MR                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _OUT ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v2, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v4, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v6, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v8, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v10, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v12, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v14, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "QUIT%=:                                                              \n\t"

#define MMT4D_QUANTIZE_16x8x8_I                    \
    "vle32.v          v8, (" _A0                   \
    ")                                       \n\t" \
    "addi             " _A0 ", " _A0               \
    ", 2*4*8                             \n\t"     \
    "vle32.v          v9, (" _A2                   \
    ")                                       \n\t" \
    "addi             " _A2 ", " _A2               \
    ", 2*4*8                             \n\t"     \
    "vle32.v          v10, (" _A0                  \
    ")                                      \n\t"  \
    "addi             " _A0 ", " _A0               \
    ", 2*4*8                             \n\t"     \
    "vle32.v          v11, (" _A2                  \
    ")                                      \n\t"  \
    "addi             " _A2 ", " _A2               \
    ", 2*4*8                             \n\t"     \
    "vle32.v          v0, (" _B0                   \
    ")                                       \n\t" \
    "addi             " _B0 ", " _B0 ", 2*4*8                             \n\t"

#define MMT4D_QUANTIZE_16x8x8_L                                                 \
    "vle32.v          v1, (" _B1                                                \
    ")                                       \n\t"                              \
    "addi             " _B1 ", " _B1                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadot       v16, v8, v0                                         \n\t" \
    "smt.vmadot       v18, v8, v1                                         \n\t" \
    "vle32.v          v8, (" _A0                                                \
    ")                                       \n\t"                              \
    "addi             " _A0 ", " _A0                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadot       v20, v9, v0                                         \n\t" \
    "smt.vmadot       v22, v9,  v1                                        \n\t" \
    "vle32.v          v9, (" _A2                                                \
    ")                                       \n\t"                              \
    "addi             " _A2 ", " _A2                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadot       v24, v10, v0                                        \n\t" \
    "smt.vmadot       v26, v10, v1                                        \n\t" \
    "vle32.v          v10, (" _A0                                               \
    ")                                      \n\t"                               \
    "addi             " _A0 ", " _A0                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadot       v28, v11, v0                                        \n\t" \
    "vle32.v          v0, (" _B0                                                \
    ")                                       \n\t"                              \
    "addi             " _B0 ", " _B0                                            \
    ",  2*4*8                            \n\t"                                  \
    "smt.vmadot       v30, v11, v1                                        \n\t" \
    "vle32.v          v11, (" _A2                                               \
    ")                                      \n\t"                               \
    "addi             " _A2 ", " _A2 ",  2*4*8                            \n\t"

#define M16N8_SLIDE_CODE                                                        \
    "M16x8_SAVERESULT%=:                                                  \n\t" \
    "vsetvli          " _TMP_VL                                                 \
    ",  zero, e32, m1, tu, mu                 \n\t"                             \
    "vmv.v.i          v0, 15                                              \n\t" \
    SPE_ASM_MV(SPE_ASM_ZIP((SPE_ASM_VPR(v2, v9, 1)),                            \
                           (v16, v18, v17, v19, v20, v22, v21, v23)))           \
    "vslideup.vi      v2, v18, 4                                          \n\t" \
    "vslideup.vi      v4, v19, 4                                          \n\t" \
    "vslideup.vi      v6, v22, 4                                          \n\t" \
    "vslideup.vi      v8, v23, 4                                          \n\t" \
    "vslidedown.vi    v3, v16, 4, v0.t                                    \n\t" \
    "vslidedown.vi    v5, v17, 4, v0.t                                    \n\t" \
    "vslidedown.vi    v7, v20, 4, v0.t                                    \n\t" \
    "vslidedown.vi    v9, v21, 4, v0.t                                    \n\t" \
    SPE_ASM_MV(SPE_ASM_ZIP((SPE_ASM_VPR(v10, v17, 1)),                          \
                           (v24, v26, v25, v27, v28, v30, v29, v31)))           \
    "vslideup.vi      v10, v26, 4                                         \n\t" \
    "vslideup.vi      v12, v27, 4                                         \n\t" \
    "vslideup.vi      v14, v30, 4                                         \n\t" \
    "vslideup.vi      v16, v31, 4                                         \n\t" \
    "vslidedown.vi    v11, v24, 4, v0.t                                   \n\t" \
    "vslidedown.vi    v13, v25, 4, v0.t                                   \n\t" \
    "vslidedown.vi    v15, v28, 4, v0.t                                   \n\t" \
    "vslidedown.vi    v17, v29, 4, v0.t                                   \n\t"

// clang-format off
#define M16N8K8_SCALE_BIAS_ZP_MINMAX_CODE                                                        \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vle32.v          v18, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0, v2, v18                                           \n\t"                  \
  "vadd.vv          v1, v3, v18                                           \n\t"                  \
  "vadd.vv          v2, v4, v18                                           \n\t"                  \
  "vadd.vv          v3, v5, v18                                           \n\t"                  \
  "vadd.vv          v4, v6, v18                                           \n\t"                  \
  "vadd.vv          v5, v7, v18                                           \n\t"                  \
  "vadd.vv          v6, v8, v18                                           \n\t"                  \
  "vadd.vv          v7, v9, v18                                           \n\t"                  \
  "vadd.vv          v8, v10, v18                                          \n\t"                  \
  "vadd.vv          v9, v11, v18                                          \n\t"                  \
  "vadd.vv          v10, v12, v18                                         \n\t"                  \
  "vadd.vv          v11, v13, v18                                         \n\t"                  \
  "vadd.vv          v12, v14, v18                                         \n\t"                  \
  "vadd.vv          v13, v15, v18                                         \n\t"                  \
  "vadd.vv          v14, v16, v18                                         \n\t"                  \
  "vadd.vv          v15, v17, v18                                         \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v1, v1                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v3, v3                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v5, v5                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v7, v7                                                \n\t"                  \
  "vfcvt.f.x.v      v8, v8                                                \n\t"                  \
  "vfcvt.f.x.v      v9, v9                                                \n\t"                  \
  "vfcvt.f.x.v      v10, v10                                              \n\t"                  \
  "vfcvt.f.x.v      v11, v11                                              \n\t"                  \
  "vfcvt.f.x.v      v12, v12                                              \n\t"                  \
  "vfcvt.f.x.v      v13, v13                                              \n\t"                  \
  "vfcvt.f.x.v      v14, v14                                              \n\t"                  \
  "vfcvt.f.x.v      v15, v15                                              \n\t"                  \
  "vle32.v          v18, (" _SCALE ")                                     \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v1, v1, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v3, v3, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v5, v5, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v7, v7, v18                                           \n\t"                  \
  "vfmul.vv         v8, v8, v18                                           \n\t"                  \
  "vfmul.vv         v9, v9, v18                                           \n\t"                  \
  "vfmul.vv         v10, v10, v18                                         \n\t"                  \
  "vfmul.vv         v11, v11, v18                                         \n\t"                  \
  "vfmul.vv         v12, v12, v18                                         \n\t"                  \
  "vfmul.vv         v13, v13, v18                                         \n\t"                  \
  "vfmul.vv         v14, v14, v18                                         \n\t"                  \
  "vfmul.vv         v15, v15, v18                                         \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v1, v1, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v3, v3, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v5, v5, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v7, v7, v20                                           \n\t"                  \
  "vfadd.vv         v8, v8, v20                                           \n\t"                  \
  "vfadd.vv         v9, v9, v20                                           \n\t"                  \
  "vfadd.vv         v10, v10, v20                                         \n\t"                  \
  "vfadd.vv         v11, v11, v20                                         \n\t"                  \
  "vfadd.vv         v12, v12, v20                                         \n\t"                  \
  "vfadd.vv         v13, v13, v20                                         \n\t"                  \
  "vfadd.vv         v14, v14, v20                                         \n\t"                  \
  "vfadd.vv         v15, v15, v20                                         \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfcvt.x.f.v      v0, v0                                                \n\t"                  \
  "vfcvt.x.f.v      v1, v1                                                \n\t"                  \
  "vfcvt.x.f.v      v2, v2                                                \n\t"                  \
  "vfcvt.x.f.v      v3, v3                                                \n\t"                  \
  "vfcvt.x.f.v      v4, v4                                                \n\t"                  \
  "vfcvt.x.f.v      v5, v5                                                \n\t"                  \
  "vfcvt.x.f.v      v6, v6                                                \n\t"                  \
  "vfcvt.x.f.v      v7, v7                                                \n\t"                  \
  "vfcvt.x.f.v      v8, v8                                                \n\t"                  \
  "vfcvt.x.f.v      v9, v9                                                \n\t"                  \
  "vfcvt.x.f.v      v10, v10                                              \n\t"                  \
  "vfcvt.x.f.v      v11, v11                                              \n\t"                  \
  "vfcvt.x.f.v      v12, v12                                              \n\t"                  \
  "vfcvt.x.f.v      v13, v13                                              \n\t"                  \
  "vfcvt.x.f.v      v14, v14                                              \n\t"                  \
  "vfcvt.x.f.v      v15, v15                                              \n\t"                  \
  "vadd.vx          v0,  v0,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v1,  v1,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v2,  v2,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v3,  v3,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v4,  v4,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v5,  v5,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v6,  v6,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v7,  v7,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v8,  v8,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v9,  v9,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v10, v10, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v11, v11, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v12, v12, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v13, v13, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v14, v14, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v15, v15, " _OUT_ZP "                                 \n\t"                  \
  "vmax.vx          v0, v0, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v0, v0, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v1, v1, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v1, v1, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v2, v2, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v2, v2, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v3, v3, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v3, v3, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v4, v4, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v4, v4, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v5, v5, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v5, v5, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v6, v6, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v6, v6, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v7, v7, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v7, v7, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v8, v8, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v8, v8, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v9, v9, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v9, v9, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v10, v10, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v10, v10, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v11, v11, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v11, v11, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v12, v12, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v12, v12, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v13, v13, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v13, v13, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v14, v14, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v14, v14, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v15, v15, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v15, v15, " _FMAX "                                   \n\t"
// clang-format on

// clang-format off
#define M16N8K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE                                                 \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vle32.v          v18, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0, v2, v18                                           \n\t"                  \
  "vadd.vv          v1, v3, v18                                           \n\t"                  \
  "vadd.vv          v2, v4, v18                                           \n\t"                  \
  "vadd.vv          v3, v5, v18                                           \n\t"                  \
  "vadd.vv          v4, v6, v18                                           \n\t"                  \
  "vadd.vv          v5, v7, v18                                           \n\t"                  \
  "vadd.vv          v6, v8, v18                                           \n\t"                  \
  "vadd.vv          v7, v9, v18                                           \n\t"                  \
  "vadd.vv          v8, v10, v18                                          \n\t"                  \
  "vadd.vv          v9, v11, v18                                          \n\t"                  \
  "vadd.vv          v10, v12, v18                                         \n\t"                  \
  "vadd.vv          v11, v13, v18                                         \n\t"                  \
  "vadd.vv          v12, v14, v18                                         \n\t"                  \
  "vadd.vv          v13, v15, v18                                         \n\t"                  \
  "vadd.vv          v14, v16, v18                                         \n\t"                  \
  "vadd.vv          v15, v17, v18                                         \n\t"                  \
  "beqz             " _ROWSUM ", L_finishRows%=                           \n\t"                  \
  "lw               " _TMP_VL ", 0(" _ROWSUM ")                           \n\t"                  \
  "lw               " _A0 ", 4(" _ROWSUM ")                               \n\t"                  \
  "lw               " _A1 ", 8(" _ROWSUM ")                               \n\t"                  \
  "lw               " _A2 ", 12(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v0, v0, " _TMP_VL "                                   \n\t"                  \
  "vadd.vx          v1, v1, " _A0 "                                       \n\t"                  \
  "vadd.vx          v2, v2, " _A1 "                                       \n\t"                  \
  "vadd.vx          v3, v3, " _A2 "                                       \n\t"                  \
  "lw               " _TMP_VL ", 16(" _ROWSUM ")                          \n\t"                  \
  "lw               " _A0 ", 20(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A1 ", 24(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A2 ", 28(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v4, v4, " _TMP_VL "                                   \n\t"                  \
  "vadd.vx          v5, v5, " _A0 "                                       \n\t"                  \
  "vadd.vx          v6, v6, " _A1 "                                       \n\t"                  \
  "vadd.vx          v7, v7, " _A2 "                                       \n\t"                  \
  "lw               " _TMP_VL ", 32(" _ROWSUM ")                          \n\t"                  \
  "lw               " _A0 ", 36(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A1 ", 40(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A2 ", 44(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v8, v8, " _TMP_VL "                                   \n\t"                  \
  "vadd.vx          v9, v9, " _A0 "                                       \n\t"                  \
  "vadd.vx          v10, v10, " _A1 "                                     \n\t"                  \
  "vadd.vx          v11, v11, " _A2 "                                     \n\t"                  \
  "lw               " _TMP_VL ", 48(" _ROWSUM ")                          \n\t"                  \
  "lw               " _A0 ", 52(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A1 ", 56(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A2 ", 60(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v12, v12, " _TMP_VL "                                 \n\t"                  \
  "vadd.vx          v13, v13, " _A0 "                                     \n\t"                  \
  "vadd.vx          v14, v14, " _A1 "                                     \n\t"                  \
  "vadd.vx          v15, v15, " _A2 "                                     \n\t"                  \
  "L_finishRows%=:                                                        \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v1, v1                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v3, v3                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v5, v5                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v7, v7                                                \n\t"                  \
  "vfcvt.f.x.v      v8, v8                                                \n\t"                  \
  "vfcvt.f.x.v      v9, v9                                                \n\t"                  \
  "vfcvt.f.x.v      v10, v10                                              \n\t"                  \
  "vfcvt.f.x.v      v11, v11                                              \n\t"                  \
  "vfcvt.f.x.v      v12, v12                                              \n\t"                  \
  "vfcvt.f.x.v      v13, v13                                              \n\t"                  \
  "vfcvt.f.x.v      v14, v14                                              \n\t"                  \
  "vfcvt.f.x.v      v15, v15                                              \n\t"                  \
  "vle32.v          v18, (" _SCALE ")                                     \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v1, v1, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v3, v3, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v5, v5, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v7, v7, v18                                           \n\t"                  \
  "vfmul.vv         v8, v8, v18                                           \n\t"                  \
  "vfmul.vv         v9, v9, v18                                           \n\t"                  \
  "vfmul.vv         v10, v10, v18                                         \n\t"                  \
  "vfmul.vv         v11, v11, v18                                         \n\t"                  \
  "vfmul.vv         v12, v12, v18                                         \n\t"                  \
  "vfmul.vv         v13, v13, v18                                         \n\t"                  \
  "vfmul.vv         v14, v14, v18                                         \n\t"                  \
  "vfmul.vv         v15, v15, v18                                         \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v1, v1, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v3, v3, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v5, v5, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v7, v7, v20                                           \n\t"                  \
  "vfadd.vv         v8, v8, v20                                           \n\t"                  \
  "vfadd.vv         v9, v9, v20                                           \n\t"                  \
  "vfadd.vv         v10, v10, v20                                         \n\t"                  \
  "vfadd.vv         v11, v11, v20                                         \n\t"                  \
  "vfadd.vv         v12, v12, v20                                         \n\t"                  \
  "vfadd.vv         v13, v13, v20                                         \n\t"                  \
  "vfadd.vv         v14, v14, v20                                         \n\t"                  \
  "vfadd.vv         v15, v15, v20                                         \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfcvt.x.f.v      v0, v0                                                \n\t"                  \
  "vfcvt.x.f.v      v1, v1                                                \n\t"                  \
  "vfcvt.x.f.v      v2, v2                                                \n\t"                  \
  "vfcvt.x.f.v      v3, v3                                                \n\t"                  \
  "vfcvt.x.f.v      v4, v4                                                \n\t"                  \
  "vfcvt.x.f.v      v5, v5                                                \n\t"                  \
  "vfcvt.x.f.v      v6, v6                                                \n\t"                  \
  "vfcvt.x.f.v      v7, v7                                                \n\t"                  \
  "vfcvt.x.f.v      v8, v8                                                \n\t"                  \
  "vfcvt.x.f.v      v9, v9                                                \n\t"                  \
  "vfcvt.x.f.v      v10, v10                                              \n\t"                  \
  "vfcvt.x.f.v      v11, v11                                              \n\t"                  \
  "vfcvt.x.f.v      v12, v12                                              \n\t"                  \
  "vfcvt.x.f.v      v13, v13                                              \n\t"                  \
  "vfcvt.x.f.v      v14, v14                                              \n\t"                  \
  "vfcvt.x.f.v      v15, v15                                              \n\t"                  \
  "vadd.vx          v0,  v0,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v1,  v1,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v2,  v2,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v3,  v3,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v4,  v4,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v5,  v5,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v6,  v6,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v7,  v7,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v8,  v8,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v9,  v9,  " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v10, v10, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v11, v11, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v12, v12, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v13, v13, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v14, v14, " _OUT_ZP "                                 \n\t"                  \
  "vadd.vx          v15, v15, " _OUT_ZP "                                 \n\t"                  \
  "vmax.vx          v0, v0, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v0, v0, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v1, v1, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v1, v1, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v2, v2, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v2, v2, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v3, v3, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v3, v3, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v4, v4, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v4, v4, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v5, v5, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v5, v5, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v6, v6, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v6, v6, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v7, v7, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v7, v7, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v8, v8, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v8, v8, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v9, v9, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v9, v9, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v10, v10, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v10, v10, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v11, v11, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v11, v11, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v12, v12, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v12, v12, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v13, v13, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v13, v13, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v14, v14, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v14, v14, " _FMAX "                                   \n\t"                  \
  "vmax.vx          v15, v15, " _FMIN "                                   \n\t"                  \
  "vmin.vx          v15, v15, " _FMAX "                                   \n\t"
// clang-format on

// clang-format off
#define M16N8K8_ROWSUM_CODE                                                                      \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vle32.v          v18, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0, v2, v18                                           \n\t"                  \
  "vadd.vv          v1, v3, v18                                           \n\t"                  \
  "vadd.vv          v2, v4, v18                                           \n\t"                  \
  "vadd.vv          v3, v5, v18                                           \n\t"                  \
  "vadd.vv          v4, v6, v18                                           \n\t"                  \
  "vadd.vv          v5, v7, v18                                           \n\t"                  \
  "vadd.vv          v6, v8, v18                                           \n\t"                  \
  "vadd.vv          v7, v9, v18                                           \n\t"                  \
  "vadd.vv          v8, v10, v18                                          \n\t"                  \
  "vadd.vv          v9, v11, v18                                          \n\t"                  \
  "vadd.vv          v10, v12, v18                                         \n\t"                  \
  "vadd.vv          v11, v13, v18                                         \n\t"                  \
  "vadd.vv          v12, v14, v18                                         \n\t"                  \
  "vadd.vv          v13, v15, v18                                         \n\t"                  \
  "vadd.vv          v14, v16, v18                                         \n\t"                  \
  "vadd.vv          v15, v17, v18                                         \n\t"                  \
  "beqz             " _ROWSUM ", L_finishRows%=                           \n\t"                  \
  "lw               " _TMP_VL ", 0(" _ROWSUM ")                           \n\t"                  \
  "lw               " _A0 ", 4(" _ROWSUM ")                               \n\t"                  \
  "lw               " _A1 ", 8(" _ROWSUM ")                               \n\t"                  \
  "lw               " _A2 ", 12(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v0, v0, " _TMP_VL "                                   \n\t"                  \
  "vadd.vx          v1, v1, " _A0 "                                       \n\t"                  \
  "vadd.vx          v2, v2, " _A1 "                                       \n\t"                  \
  "vadd.vx          v3, v3, " _A2 "                                       \n\t"                  \
  "lw               " _TMP_VL ", 16(" _ROWSUM ")                          \n\t"                  \
  "lw               " _A0 ", 20(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A1 ", 24(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A2 ", 28(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v4, v4, " _TMP_VL "                                   \n\t"                  \
  "vadd.vx          v5, v5, " _A0 "                                       \n\t"                  \
  "vadd.vx          v6, v6, " _A1 "                                       \n\t"                  \
  "vadd.vx          v7, v7, " _A2 "                                       \n\t"                  \
  "lw               " _TMP_VL ", 32(" _ROWSUM ")                          \n\t"                  \
  "lw               " _A0 ", 36(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A1 ", 40(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A2 ", 44(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v8, v8, " _TMP_VL "                                   \n\t"                  \
  "vadd.vx          v9, v9, " _A0 "                                       \n\t"                  \
  "vadd.vx          v10, v10, " _A1 "                                     \n\t"                  \
  "vadd.vx          v11, v11, " _A2 "                                     \n\t"                  \
  "lw               " _TMP_VL ", 48(" _ROWSUM ")                          \n\t"                  \
  "lw               " _A0 ", 52(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A1 ", 56(" _ROWSUM ")                              \n\t"                  \
  "lw               " _A2 ", 60(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v12, v12, " _TMP_VL "                                 \n\t"                  \
  "vadd.vx          v13, v13, " _A0 "                                     \n\t"                  \
  "vadd.vx          v14, v14, " _A1 "                                     \n\t"                  \
  "vadd.vx          v15, v15, " _A2 "                                     \n\t"                  \
  "L_finishRows%=:                                                        \n\t"
// clang-format on

// Preserve the fixed-column assembly macro layout.
// clang-format off
#define M16N8K8_SAVE_E8_CODE                                                                     \
    "vse8.v           v0, (" _OUT ")                                      \n\t"                  \
    "addi             " _A0 ", " _MR ", -1                                \n\t"                  \
    "add              " _A1 ", " _OUT ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v1, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v2, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v3, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v4, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v5, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v6, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v7, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v8, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v9, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v10, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ",  " _A0 ", -1                               \n\t"                  \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ",  QUIT%=                                    \n\t"                  \
    "vse8.v           v11, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ",  " _A0 ", -1                               \n\t"                  \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ",  QUIT%=                                    \n\t"                  \
    "vse8.v           v12, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ",  " _A0 ", -1                               \n\t"                  \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ",  QUIT%=                                    \n\t"                  \
    "vse8.v           v13, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ",  " _A0 ", -1                               \n\t"                  \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ",  QUIT%=                                    \n\t"                  \
    "vse8.v           v14, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ",  " _A0 ", -1                               \n\t"                  \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ",  QUIT%=                                    \n\t"                  \
    "vse8.v           v15, (" _A1 ")                                      \n\t"                  \
    "addi             " _A0 ",  " _A0 ", -1                               \n\t"                  \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ",  QUIT%=                                    \n\t"                  \
    "QUIT%=:                                                              \n\t"

#define M16N8K8_SAVE_E32_CODE                           \
    "vsetvli          " _A2 ", " _NB                    \
    ", e32, m1, tu, mu                   \n\t"          \
    "vse32.v          v0, (" _OUT                       \
    ")                                      \n\t"       \
    "addi             " _A0 ", " _MR                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _OUT ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v1, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v2, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v3, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v4, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v5, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v6, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v7, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v8, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v9, (" _A1                        \
    ")                                       \n\t"      \
    "addi             " _A0 ", " _A0                    \
    ", -1                                \n\t"          \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE   \
    "                   \n\t"                           \
    "blez             " _A0                             \
    ", QUIT%=                                     \n\t" \
    "vse32.v          v10, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ",  " _A0                   \
    ", -1                               \n\t"           \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ",  QUIT%=                                    \n\t" \
    "vse32.v          v11, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ",  " _A0                   \
    ", -1                               \n\t"           \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ",  QUIT%=                                    \n\t" \
    "vse32.v          v12, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ",  " _A0                   \
    ", -1                               \n\t"           \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ",  QUIT%=                                    \n\t" \
    "vse32.v          v13, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ",  " _A0                   \
    ", -1                               \n\t"           \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ",  QUIT%=                                    \n\t" \
    "vse32.v          v14, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ",  " _A0                   \
    ", -1                               \n\t"           \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ",  QUIT%=                                    \n\t" \
    "vse32.v          v15, (" _A1                       \
    ")                                      \n\t"       \
    "addi             " _A0 ",  " _A0                   \
    ", -1                               \n\t"           \
    "add              " _A1 ",  " _A1 ", " _OUT_STRIDE  \
    "                  \n\t"                            \
    "blez             " _A0                             \
    ",  QUIT%=                                    \n\t" \
    "QUIT%=:                                                              \n\t"

#define MMT4D_QUANTIZE_U8_16x8x16_L                                             \
    "vle32.v          v1, (" _B1                                                \
    ")                                       \n\t"                              \
    "addi             " _B1 ", " _B1                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadotu      v16, v8, v0                                         \n\t" \
    "smt.vmadotu      v18, v8, v1                                         \n\t" \
    "vle32.v          v8, (" _A0                                                \
    ")                                       \n\t"                              \
    "addi             " _A0 ", " _A0                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadotu      v20, v9, v0                                         \n\t" \
    "smt.vmadotu      v22, v9,  v1                                        \n\t" \
    "vle32.v          v9, (" _A2                                                \
    ")                                       \n\t"                              \
    "addi             " _A2 ", " _A2                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadotu      v24, v10, v0                                        \n\t" \
    "smt.vmadotu      v26, v10, v1                                        \n\t" \
    "vle32.v          v10, (" _A0                                               \
    ")                                      \n\t"                               \
    "addi             " _A0 ", " _A0                                            \
    ", 2*4*8                             \n\t"                                  \
    "smt.vmadotu      v28, v11, v0                                        \n\t" \
    "vle32.v          v0, (" _B0                                                \
    ")                                       \n\t"                              \
    "addi             " _B0 ", " _B0                                            \
    ",  2*4*8                            \n\t"                                  \
    "smt.vmadotu      v30, v11, v1                                        \n\t" \
    "vle32.v          v11, (" _A2                                               \
    ")                                      \n\t"                               \
    "addi             " _A2 ", " _A2 ",  2*4*8                            \n\t"

#define M4N16_SLIDE_CODE                                                        \
    "M4x16_SAVERESULT%=:                                                  \n\t" \
    "vsetvli          " _TMP_VL                                                 \
    ", zero, e32, m1, tu, mu                  \n\t"                             \
    "vmv.v.i          v0, 15                                              \n\t" \
    SPE_ASM_MV(SPE_ASM_ZIP((SPE_ASM_VPR(v1, v7, 1)),                            \
                           (v20, v18, v22, v17, v21, v19, v23)))                \
    "vslideup.vi      v1, v22, 4                                          \n\t" \
    "vslideup.vi      v4, v19, 4                                          \n\t" \
    "vslideup.vi      v5, v23, 4                                          \n\t" \
    "vslidedown.vi    v2, v16, 4, v0.t                                    \n\t" \
    "vslidedown.vi    v3, v20, 4, v0.t                                    \n\t" \
    "vslidedown.vi    v6, v17, 4, v0.t                                    \n\t" \
    "vslidedown.vi    v7, v21, 4, v0.t                                    \n\t" \
    SPE_ASM_MV((v0, v16))                                                       \
    "vslideup.vi      v0, v18, 4                                          \n\t" \
    "M4x16_SAVE%=:                                                        \n\t"

// clang-format off
#define M4N168K8_SCALE_BIAS_ZP_MINMAX_CODE                                                       \
  "vsetvli          " _A2 ", zero, e32, m2, tu, mu                        \n\t"                  \
  "vle32.v          v16, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0,  v0, v16                                          \n\t"                  \
  "vadd.vv          v2,  v2, v16                                          \n\t"                  \
  "vadd.vv          v4,  v4, v16                                          \n\t"                  \
  "vadd.vv          v6,  v6, v16                                          \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vle32.v          v18,  (" _SCALE ")                                    \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20,  (" _BIAS ")                                     \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfcvt.x.f.v     v0, v0                                                 \n\t"                  \
  "vfcvt.x.f.v     v2, v2                                                 \n\t"                  \
  "vfcvt.x.f.v     v4, v4                                                 \n\t"                  \
  "vfcvt.x.f.v     v6, v6                                                 \n\t"                  \
  "vadd.vx          v0, v0, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v2, v2, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v4, v4, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v6, v6, " _OUT_ZP "                                   \n\t"                  \
  "vmax.vx          v0, v0, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v0, v0, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v2, v2, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v2, v2, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v4, v4, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v4, v4, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v6, v6, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v6, v6, " _FMAX "                                     \n\t"
// clang-format on

// clang-format off
#define M4N168K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE                                                \
  "vsetvli          " _A2 ", zero, e32, m2, tu, mu                        \n\t"                  \
  "vle32.v          v16, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0,  v0, v16                                          \n\t"                  \
  "vadd.vv          v2,  v2, v16                                          \n\t"                  \
  "vadd.vv          v4,  v4, v16                                          \n\t"                  \
  "vadd.vv          v6,  v6, v16                                          \n\t"                  \
  "beqz             " _ROWSUM ", L_finishRows%=                           \n\t"                  \
  "lw               " _TMP_VL ", 0(" _ROWSUM ")                           \n\t"                  \
  "lw               " _A0 ", 4(" _ROWSUM ")                               \n\t"                  \
  "lw               " _A1 ", 8(" _ROWSUM ")                               \n\t"                  \
  "lw               " _A2 ", 12(" _ROWSUM ")                              \n\t"                  \
  "vadd.vx          v0, v0, " _TMP_VL "                                   \n\t"                  \
  "vadd.vx          v2, v2, " _A0 "                                       \n\t"                  \
  "vadd.vx          v4, v4, " _A1 "                                       \n\t"                  \
  "vadd.vx          v6, v6, " _A2 "                                       \n\t"                  \
  "L_finishRows%=:                                                        \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vle32.v          v18,  (" _SCALE ")                                    \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20,  (" _BIAS ")                                     \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfcvt.x.f.v      v0, v0                                                \n\t"                  \
  "vfcvt.x.f.v      v2, v2                                                \n\t"                  \
  "vfcvt.x.f.v      v4, v4                                                \n\t"                  \
  "vfcvt.x.f.v      v6, v6                                                \n\t"                  \
  "vadd.vx          v0, v0, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v2, v2, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v4, v4, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v6, v6, " _OUT_ZP "                                   \n\t"                  \
  "vmax.vx          v0, v0, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v0, v0, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v2, v2, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v2, v2, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v4, v4, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v4, v4, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v6, v6, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v6, v6, " _FMAX "                                     \n\t"
// clang-format on

// Preserve the fixed-column assembly macro layout.
// clang-format off
#define M4N16K8_SAVE_CODE                                                                        \
    "vse8.v           v0, (" _OUT ")                                      \n\t"                  \
    "addi             " _A0 ", " _MR ", -1                                \n\t"                  \
    "add              " _A1 ", " _OUT ", " _OUT_STRIDE "                  \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v1, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v2, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"                  \
    "vse8.v           v3, (" _A1 ")                                       \n\t"                  \
    "addi             " _A0 ", " _A0 ", -1                                \n\t"                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                   \n\t"                  \
    "blez             " _A0 ", QUIT%=                                     \n\t"

#define M8N16K8_CLIP_MIN_MAX_CODE                                               \
    "vfcvt.f.x.v      v0, v0                                              \n\t" \
    "vfcvt.f.x.v      v2, v2                                              \n\t" \
    "vfcvt.f.x.v      v4, v4                                              \n\t" \
    "vfcvt.f.x.v      v6, v6                                              \n\t" \
    "vfcvt.f.x.v      v8, v8                                              \n\t" \
    "vfcvt.f.x.v      v10, v10                                            \n\t" \
    "vfcvt.f.x.v      v12, v12                                            \n\t" \
    "vfcvt.f.x.v      v14, v14                                            \n\t" \
    "vle32.v          v18, (" _SCALE                                            \
    ")                                   \n\t"                                  \
    "vfmul.vv         v0, v0, v18                                         \n\t" \
    "vfmul.vv         v2, v2, v18                                         \n\t" \
    "vfmul.vv         v4, v4, v18                                         \n\t" \
    "vfmul.vv         v6, v6, v18                                         \n\t" \
    "vfmul.vv         v8, v8, v18                                         \n\t" \
    "vfmul.vv         v10, v10, v18                                       \n\t" \
    "vfmul.vv         v12, v12, v18                                       \n\t" \
    "vfmul.vv         v14, v14, v18                                       \n\t" \
    "beqz             " _BIAS                                                   \
    ", L_finishBias%=                           \n\t"                           \
    "vle32.v          v20, (" _BIAS                                             \
    ")                                    \n\t"                                 \
    "vfadd.vv         v0, v0, v20                                         \n\t" \
    "vfadd.vv         v2, v2, v20                                         \n\t" \
    "vfadd.vv         v4, v4, v20                                         \n\t" \
    "vfadd.vv         v6, v6, v20                                         \n\t" \
    "vfadd.vv         v8, v8, v20                                         \n\t" \
    "vfadd.vv         v10, v10, v20                                       \n\t" \
    "vfadd.vv         v12, v12, v20                                       \n\t" \
    "vfadd.vv         v14, v14, v20                                       \n\t" \
    "L_finishBias%=:                                                      \n\t" \
    "vfmax.vf         v0, v0, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vfmin.vf         v0, v0, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vfmax.vf         v2, v2, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vfmin.vf         v2, v2, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vfmax.vf         v4, v4, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vfmin.vf         v4, v4, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vfmax.vf         v6, v6, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vfmin.vf         v6, v6, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vfmax.vf         v8, v8, " _FMIN                                           \
    "                                   \n\t"                                   \
    "vfmin.vf         v8, v8, " _FMAX                                           \
    "                                   \n\t"                                   \
    "vfmax.vf         v10, v10, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vfmin.vf         v10, v10, " _FMAX                                         \
    "                                 \n\t"                                     \
    "vfmax.vf         v12, v12, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vfmin.vf         v12, v12, " _FMAX                                         \
    "                                 \n\t"                                     \
    "vfmax.vf         v14, v14, " _FMIN                                         \
    "                                 \n\t"                                     \
    "vfmin.vf         v14, v14, " _FMAX                                         \
    "                                 \n\t"                                     \
    "vse32.v          v0, (" _OUT                                               \
    ")                                      \n\t"                               \
    "addi             " _A0 ", " _MR                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _OUT ", " _OUT_STRIDE                          \
    "                  \n\t"                                                    \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "vse32.v          v2, (" _A1                                                \
    ")                                       \n\t"                              \
    "addi             " _A0 ", " _A0                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE                           \
    "                   \n\t"                                                   \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "vse32.v          v4, (" _A1                                                \
    ")                                       \n\t"                              \
    "addi             " _A0 ", " _A0                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE                           \
    "                   \n\t"                                                   \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "vse32.v          v6, (" _A1                                                \
    ")                                       \n\t"                              \
    "addi             " _A0 ", " _A0                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE                           \
    "                   \n\t"                                                   \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "vse32.v          v8, (" _A1                                                \
    ")                                       \n\t"                              \
    "addi             " _A0 ", " _A0                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE                           \
    "                   \n\t"                                                   \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "vse32.v          v10, (" _A1                                               \
    ")                                      \n\t"                               \
    "addi             " _A0 ", " _A0                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE                           \
    "                   \n\t"                                                   \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "vse32.v          v12, (" _A1                                               \
    ")                                      \n\t"                               \
    "addi             " _A0 ", " _A0                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE                           \
    "                   \n\t"                                                   \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "vse32.v          v14, (" _A1                                               \
    ")                                      \n\t"                               \
    "addi             " _A0 ", " _A0                                            \
    ", -1                                \n\t"                                  \
    "add              " _A1 ", " _A1 ", " _OUT_STRIDE                           \
    "                   \n\t"                                                   \
    "blez             " _A0                                                     \
    ", QUIT%=                                     \n\t"                         \
    "QUIT%=:                                                              \n\t"

// clang-format off
#define M4N8K8_SLIDE_CODE                                                                        \
  "M8x8_SAVERESULT%=:                                                     \n\t"                  \
  "vsetvli          " _TMP_VL ", zero, e32, m1, tu, mu                    \n\t"                  \
  "vmv.v.i          v0, 15                                                \n\t"                  \
  SPE_ASM_MV(SPE_ASM_ZIP((SPE_ASM_VPR(v2, v9, 1)),                                               \
                         (v16, v18, v17, v19, v20, v22, v21, v23)))                              \
  "vslideup.vi      v2, v18, 4                                            \n\t"                  \
  "vslideup.vi      v4, v19, 4                                            \n\t"                  \
  "vslideup.vi      v6, v22, 4                                            \n\t"                  \
  "vslideup.vi      v8, v23, 4                                            \n\t"                  \
  "vslidedown.vi    v3, v16, 4, v0.t                                      \n\t"                  \
  "vslidedown.vi    v5, v17, 4, v0.t                                      \n\t"                  \
  "vslidedown.vi    v7, v20, 4, v0.t                                      \n\t"                  \
  "vslidedown.vi    v9, v21, 4, v0.t                                      \n\t"                  \

#define M4N8K8_SCALE_BIAS_ZP_MINMAX_CODE                                                         \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vle32.v          v18, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0, v2, v18                                           \n\t"                  \
  "vadd.vv          v1, v3, v18                                           \n\t"                  \
  "vadd.vv          v2, v4, v18                                           \n\t"                  \
  "vadd.vv          v3, v5, v18                                           \n\t"                  \
  "vadd.vv          v4, v6, v18                                           \n\t"                  \
  "vadd.vv          v5, v7, v18                                           \n\t"                  \
  "vadd.vv          v6, v8, v18                                           \n\t"                  \
  "vadd.vv          v7, v9, v18                                           \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v1, v1                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v3, v3                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v5, v5                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v7, v7                                                \n\t"                  \
  "vle32.v          v18, (" _SCALE ")                                     \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v1, v1, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v3, v3, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v5, v5, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v7, v7, v18                                           \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v1, v1, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v3, v3, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v5, v5, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v7, v7, v20                                           \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfcvt.x.f.v      v0, v0                                                \n\t"                  \
  "vfcvt.x.f.v      v1, v1                                                \n\t"                  \
  "vfcvt.x.f.v      v2, v2                                                \n\t"                  \
  "vfcvt.x.f.v      v3, v3                                                \n\t"                  \
  "vfcvt.x.f.v      v4, v4                                                \n\t"                  \
  "vfcvt.x.f.v      v5, v5                                                \n\t"                  \
  "vfcvt.x.f.v      v6, v6                                                \n\t"                  \
  "vfcvt.x.f.v      v7, v7                                                \n\t"                  \
  "vadd.vx          v0, v0, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v1, v1, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v2, v2, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v3, v3, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v4, v4, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v5, v5, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v6, v6, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v7, v7, " _OUT_ZP "                                   \n\t"                  \
  "vmax.vx          v0, v0, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v0, v0, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v1, v1, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v1, v1, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v2, v2, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v2, v2, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v3, v3, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v3, v3, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v4, v4, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v4, v4, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v5, v5, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v5, v5, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v6, v6, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v6, v6, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v7, v7, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v7, v7, " _FMAX "                                     \n\t"

#define M4N8K8_SAVE_CODE                                                                         \
  "vse8.v           v0, (" _OUT ")                                        \n\t"                  \
  "addi             " _A0 ", " _MR ", -1                                  \n\t"                  \
  "add              " _A1 ", " _OUT ", " _OUT_STRIDE "                    \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v1, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v2, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v3, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v4, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v5, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v6, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v7, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "QUIT%=:                                                                \n\t"

#define M8N8K8_HEAD_CODE                                                                         \
  "vsetvli          " _A2 ",  zero, e32, m1, tu, mu                       \n\t"                  \
  SPE_ASM_MV(SPE_ASM_PRODUCT(SPE_ASM_VPR(v16, v23, 1), SPE_ASM_GPR(x0)))                         \
  "mv               " _A0 ", " _A "                                       \n\t"                  \
  "addi             " _A2 ", " _A ", 4*8                                  \n\t"                  \
  "mv               " _B0 ", " _B "                                       \n\t"                  \
  "addi             " _B1 ", " _B ", 4*8                                  \n\t"                  \
  "mv               " _TMP_VL ", " _K "                                   \n\t"                  \
  "vle32.v          v8, (" _A0 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ",  2*4*8                              \n\t"                  \
  "vle32.v          v9, (" _A2 ")                                         \n\t"                  \
  "addi             " _A2 ", " _A2 ",  2*4*8                              \n\t"                  \
  "vle32.v          v0, (" _B0 ")                                         \n\t"                  \
  "addi             " _B0 ", " _B0 ",  2*4*8                              \n\t"

#define M8N8K8_SLIDE_CODE                                                                        \
  "M8x8_SAVERESULT%=:                                                     \n\t"                  \
  "vsetvli          " _TMP_VL ", zero, e32, m1, tu, mu                    \n\t"                  \
  "vmv.v.i          v0, 15                                                \n\t"                  \
  SPE_ASM_MV(SPE_ASM_ZIP((SPE_ASM_VPR(v2, v9, 1)),                                               \
                         (v16, v18, v17, v19, v20, v22, v21, v23)))                              \
  "vslideup.vi      v2, v18, 4                                            \n\t"                  \
  "vslideup.vi      v4, v19, 4                                            \n\t"                  \
  "vslideup.vi      v6, v22, 4                                            \n\t"                  \
  "vslideup.vi      v8, v23, 4                                            \n\t"                  \
  "vslidedown.vi    v3, v16, 4, v0.t                                      \n\t"                  \
  "vslidedown.vi    v5, v17, 4, v0.t                                      \n\t"                  \
  "vslidedown.vi    v7, v20, 4, v0.t                                      \n\t"                  \
  "vslidedown.vi    v9, v21, 4, v0.t                                      \n\t"

#define M8N8K8_SCALE_BIAS_ZP_MINMAX_CODE                                                         \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vle32.v          v18, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0, v2, v18                                           \n\t"                  \
  "vadd.vv          v1, v3, v18                                           \n\t"                  \
  "vadd.vv          v2, v4, v18                                           \n\t"                  \
  "vadd.vv          v3, v5, v18                                           \n\t"                  \
  "vadd.vv          v4, v6, v18                                           \n\t"                  \
  "vadd.vv          v5, v7, v18                                           \n\t"                  \
  "vadd.vv          v6, v8, v18                                           \n\t"                  \
  "vadd.vv          v7, v9, v18                                           \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v1, v1                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v3, v3                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v5, v5                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v7, v7                                                \n\t"                  \
  "vle32.v          v18, (" _SCALE ")                                     \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v1, v1, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v3, v3, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v5, v5, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v7, v7, v18                                           \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v1, v1, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v3, v3, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v5, v5, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v7, v7, v20                                           \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfcvt.x.f.v      v0, v0                                                \n\t"                  \
  "vfcvt.x.f.v      v1, v1                                                \n\t"                  \
  "vfcvt.x.f.v      v2, v2                                                \n\t"                  \
  "vfcvt.x.f.v      v3, v3                                                \n\t"                  \
  "vfcvt.x.f.v      v4, v4                                                \n\t"                  \
  "vfcvt.x.f.v      v5, v5                                                \n\t"                  \
  "vfcvt.x.f.v      v6, v6                                                \n\t"                  \
  "vfcvt.x.f.v      v7, v7                                                \n\t"                  \
  "vadd.vx          v0, v0, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v1, v1, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v2, v2, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v3, v3, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v4, v4, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v5, v5, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v6, v6, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v7, v7, " _OUT_ZP "                                   \n\t"                  \
  "vmax.vx          v0, v0, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v0, v0, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v1, v1, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v1, v1, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v2, v2, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v2, v2, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v3, v3, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v3, v3, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v4, v4, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v4, v4, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v5, v5, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v5, v5, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v6, v6, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v6, v6, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v7, v7, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v7, v7, " _FMAX "                                     \n\t"

#define M8N8K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE                                                  \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vle32.v          v18, (" _COLSUM ")                                    \n\t"                  \
  "vadd.vv          v0, v2, v18                                           \n\t"                  \
  "vadd.vv          v1, v3, v18                                           \n\t"                  \
  "vadd.vv          v2, v4, v18                                           \n\t"                  \
  "vadd.vv          v3, v5, v18                                           \n\t"                  \
  "vadd.vv          v4, v6, v18                                           \n\t"                  \
  "vadd.vv          v5, v7, v18                                           \n\t"                  \
  "vadd.vv          v6, v8, v18                                           \n\t"                  \
  "vadd.vv          v7, v9, v18                                           \n\t"                  \
  "beqz             " _ROWSUM ", L_finishRows%=                           \n\t"                  \
  "lw               " _TMP_VL ", 0(" _ROWSUM ")                           \n\t"                  \
  "vadd.vx          v0, v0, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 4(" _ROWSUM ")                           \n\t"                  \
  "vadd.vx          v1, v1, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 8(" _ROWSUM ")                           \n\t"                  \
  "vadd.vx          v2, v2, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 12(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v3, v3, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 16(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v4, v4, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 20(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v5, v5, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 24(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v6, v6, " _TMP_VL "                                   \n\t"                  \
  "lw               " _TMP_VL ", 28(" _ROWSUM ")                          \n\t"                  \
  "vadd.vx          v7, v7, " _TMP_VL "                                   \n\t"                  \
  "L_finishRows%=:                                                        \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v1, v1                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v3, v3                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v5, v5                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v7, v7                                                \n\t"                  \
  "vle32.v          v18, (" _SCALE ")                                     \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v1, v1, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v3, v3, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v5, v5, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v7, v7, v18                                           \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle32.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v1, v1, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v3, v3, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v5, v5, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v7, v7, v20                                           \n\t"                  \
  "L_finishBias%=:                                                        \n\t"                  \
  "vfcvt.x.f.v      v0, v0                                                \n\t"                  \
  "vfcvt.x.f.v      v1, v1                                                \n\t"                  \
  "vfcvt.x.f.v      v2, v2                                                \n\t"                  \
  "vfcvt.x.f.v      v3, v3                                                \n\t"                  \
  "vfcvt.x.f.v      v4, v4                                                \n\t"                  \
  "vfcvt.x.f.v      v5, v5                                                \n\t"                  \
  "vfcvt.x.f.v      v6, v6                                                \n\t"                  \
  "vfcvt.x.f.v      v7, v7                                                \n\t"                  \
  "vadd.vx          v0, v0, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v1, v1, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v2, v2, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v3, v3, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v4, v4, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v5, v5, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v6, v6, " _OUT_ZP "                                   \n\t"                  \
  "vadd.vx          v7, v7, " _OUT_ZP "                                   \n\t"                  \
  "vmax.vx          v0, v0, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v0, v0, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v1, v1, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v1, v1, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v2, v2, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v2, v2, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v3, v3, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v3, v3, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v4, v4, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v4, v4, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v5, v5, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v5, v5, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v6, v6, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v6, v6, " _FMAX "                                     \n\t"                  \
  "vmax.vx          v7, v7, " _FMIN "                                     \n\t"                  \
  "vmin.vx          v7, v7, " _FMAX "                                     \n\t"

#define M8N8K8_SAVE_CODE                                                                         \
  "vse8.v           v0, (" _OUT ")                                        \n\t"                  \
  "addi             " _A0 ", " _MR ", -1                                  \n\t"                  \
  "add              " _A1 ", " _OUT ", " _OUT_STRIDE "                    \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v1, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v2, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v3, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v4, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v5, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v6, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse8.v           v7, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"

#define M8N16K8_NOCOLSUM_CODE                                                                    \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  SPE_ASM_MV(SPE_ASM_PRODUCT(                                                                    \
      SPE_ASM_VPR(v16, v17, v18, v19, v24, v25, v26, v27,                                        \
                  v20, v21, v22, v23, v28, v29, v30, v31), SPE_ASM_GPR(x0)))                     \
  "vmv.v.i          v0,  15                                               \n\t"

#define M8N16K8_HP_SCALE_BIAS_CODE                                                               \
  "vsetvli          " _A2 ", zero, e32, m2, tu, mu                        \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v8, v8                                                \n\t"                  \
  "vfcvt.f.x.v      v10, v10                                              \n\t"                  \
  "vfcvt.f.x.v      v12, v12                                              \n\t"                  \
  "vfcvt.f.x.v      v14, v14                                              \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vle16.v          v20, (" _SCALE ")                                     \n\t"                  \
  "vfwcvt.f.f.v     v18, v20                                              \n\t"                  \
  "vsetvli          " _A2 ", zero, e32, m2, tu, mu                        \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v8, v8, v18                                           \n\t"                  \
  "vfmul.vv         v10, v10, v18                                         \n\t"                  \
  "vfmul.vv         v12, v12, v18                                         \n\t"                  \
  "vfmul.vv         v14, v14, v18                                         \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vfncvt.f.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.f.f.w     v2, v2                                                \n\t"                  \
  "vfncvt.f.f.w     v4, v4                                                \n\t"                  \
  "vfncvt.f.f.w     v6, v6                                                \n\t"                  \
  "vfncvt.f.f.w     v8, v8                                                \n\t"                  \
  "vfncvt.f.f.w     v10, v10                                              \n\t"                  \
  "vfncvt.f.f.w     v12, v12                                              \n\t"                  \
  "vfncvt.f.f.w     v14, v14                                              \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle16.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v8, v8, v20                                           \n\t"                  \
  "vfadd.vv         v10, v10, v20                                         \n\t"                  \
  "vfadd.vv         v12, v12, v20                                         \n\t"                  \
  "vfadd.vv         v14, v14, v20                                         \n\t"                  \
  "L_finishBias%=:                                                        \n\t"

#define M8N16K8_HP_RESIDUAL_ADD_CODE(SRC_PTR, SRC_STRIDE)                                        \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  SPE_ASM_MV(SPE_ASM_PRODUCT(SPE_ASM_VPR(v16, v23, 1), SPE_ASM_GPR(x0)))                         \
  "vle8.v           v16, (" SRC_PTR ")                                    \n\t"                  \
  "addi             " _A0 ", " _MR ", -1                                  \n\t"                  \
  "add              " _A1 ", " SRC_PTR ", " SRC_STRIDE "                  \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "vle8.v           v17, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " SRC_STRIDE "                      \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "vle8.v           v18, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " SRC_STRIDE "                      \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "vle8.v           v19, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " SRC_STRIDE "                      \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "vle8.v           v20, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " SRC_STRIDE "                      \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "vle8.v           v21, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " SRC_STRIDE "                      \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "vle8.v           v22, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " SRC_STRIDE "                      \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "vle8.v           v23, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " SRC_STRIDE "                      \n\t"                  \
  "blez             " _A0 ", L_finishOZP%=                                \n\t"                  \
  "L_finishOZP%=:                                                         \n\t"                  \
  "vfwcvt.f.x.v     v24, v16                                              \n\t"                  \
  "vfwcvt.f.x.v     v25, v17                                              \n\t"                  \
  "vfwcvt.f.x.v     v26, v18                                              \n\t"                  \
  "vfwcvt.f.x.v     v27, v19                                              \n\t"                  \
  "vfwcvt.f.x.v     v28, v20                                              \n\t"                  \
  "vfwcvt.f.x.v     v29, v21                                              \n\t"                  \
  "vfwcvt.f.x.v     v30, v22                                              \n\t"                  \
  "vfwcvt.f.x.v     v31, v23                                              \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vfsub.vf         v24, v24, " _RHS_ZP "                                 \n\t"                  \
  "vfsub.vf         v25, v25, " _RHS_ZP "                                 \n\t"                  \
  "vfsub.vf         v26, v26, " _RHS_ZP "                                 \n\t"                  \
  "vfsub.vf         v27, v27, " _RHS_ZP "                                 \n\t"                  \
  "vfsub.vf         v28, v28, " _RHS_ZP "                                 \n\t"                  \
  "vfsub.vf         v29, v29, " _RHS_ZP "                                 \n\t"                  \
  "vfsub.vf         v30, v30, " _RHS_ZP "                                 \n\t"                  \
  "vfsub.vf         v31, v31, " _RHS_ZP "                                 \n\t"                  \
  "vfmul.vf         v24, v24, " _RHS_SCALE "                              \n\t"                  \
  "vfmul.vf         v25, v25, " _RHS_SCALE "                              \n\t"                  \
  "vfmul.vf         v26, v26, " _RHS_SCALE "                              \n\t"                  \
  "vfmul.vf         v27, v27, " _RHS_SCALE "                              \n\t"                  \
  "vfmul.vf         v28, v28, " _RHS_SCALE "                              \n\t"                  \
  "vfmul.vf         v29, v29, " _RHS_SCALE "                              \n\t"                  \
  "vfmul.vf         v30, v30, " _RHS_SCALE "                              \n\t"                  \
  "vfmul.vf         v31, v31, " _RHS_SCALE "                              \n\t"                  \
  "vfadd.vv         v0 , v24, v0                                          \n\t"                  \
  "vfadd.vv         v2 , v25, v2                                          \n\t"                  \
  "vfadd.vv         v4 , v26, v4                                          \n\t"                  \
  "vfadd.vv         v6 , v27, v6                                          \n\t"                  \
  "vfadd.vv         v8 , v28, v8                                          \n\t"                  \
  "vfadd.vv         v10, v29, v10                                         \n\t"                  \
  "vfadd.vv         v12, v30, v12                                         \n\t"                  \
  "vfadd.vv         v14, v31, v14                                         \n\t"                  \
  "vfmul.vf         v0 , v0 , " _OUT_SCALE "                              \n\t"                  \
  "vfmul.vf         v2 , v2 , " _OUT_SCALE "                              \n\t"                  \
  "vfmul.vf         v4 , v4 , " _OUT_SCALE "                              \n\t"                  \
  "vfmul.vf         v6 , v6 , " _OUT_SCALE "                              \n\t"                  \
  "vfmul.vf         v8 , v8 , " _OUT_SCALE "                              \n\t"                  \
  "vfmul.vf         v10, v10, " _OUT_SCALE "                              \n\t"                  \
  "vfmul.vf         v12, v12, " _OUT_SCALE "                              \n\t"                  \
  "vfmul.vf         v14, v14, " _OUT_SCALE "                              \n\t"                  \
  "vfadd.vf         v0 , v0 , " _OUT_ZP "                                 \n\t"                  \
  "vfadd.vf         v2 , v2 , " _OUT_ZP "                                 \n\t"                  \
  "vfadd.vf         v4 , v4 , " _OUT_ZP "                                 \n\t"                  \
  "vfadd.vf         v6 , v6 , " _OUT_ZP "                                 \n\t"                  \
  "vfadd.vf         v8 , v8 , " _OUT_ZP "                                 \n\t"                  \
  "vfadd.vf         v10, v10, " _OUT_ZP "                                 \n\t"                  \
  "vfadd.vf         v12, v12, " _OUT_ZP "                                 \n\t"                  \
  "vfadd.vf         v14, v14, " _OUT_ZP "                                 \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vfncvt.x.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.x.f.w     v1, v2                                                \n\t"                  \
  "vfncvt.x.f.w     v2, v4                                                \n\t"                  \
  "vfncvt.x.f.w     v3, v6                                                \n\t"                  \
  "vfncvt.x.f.w     v4, v8                                                \n\t"                  \
  "vfncvt.x.f.w     v5, v10                                               \n\t"                  \
  "vfncvt.x.f.w     v6, v12                                               \n\t"                  \
  "vfncvt.x.f.w     v7, v14                                               \n\t"

#define M8N16K8_HP_ADD_CODE                                                                      \
  "ld               " _A3 ", %[out_rhs]                                   \n\t"                  \
  "ld               " _B0 ", %[out_rhs_stride]                            \n\t"                  \
  M8N16K8_HP_RESIDUAL_ADD_CODE(_A3, _B0)

#define M8N8K8_HP_SCALE_BIAS_CODE                                                                \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vfcvt.f.x.v      v0, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v1, v3                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v3, v5                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v5, v7                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v8                                                \n\t"                  \
  "vfcvt.f.x.v      v7, v9                                                \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "vle16.v          v20, (" _SCALE ")                                     \n\t"                  \
  "vfwcvt.f.f.v     v18, v20                                              \n\t"                  \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v1, v1, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v3, v3, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v5, v5, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v7, v7, v18                                           \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "vfncvt.f.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.f.f.w     v1, v1                                                \n\t"                  \
  "vfncvt.f.f.w     v2, v2                                                \n\t"                  \
  "vfncvt.f.f.w     v3, v3                                                \n\t"                  \
  "vfncvt.f.f.w     v4, v4                                                \n\t"                  \
  "vfncvt.f.f.w     v5, v5                                                \n\t"                  \
  "vfncvt.f.f.w     v6, v6                                                \n\t"                  \
  "vfncvt.f.f.w     v7, v7                                                \n\t"                  \
  "beqz             " _BIAS ", L_finishBias%=                             \n\t"                  \
  "vle16.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v1, v1, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v3, v3, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v5, v5, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v7, v7, v20                                           \n\t"                  \
  "L_finishBias%=:                                                        \n\t"

#define M4N16K8_HP_SCALE_BIAS_CODE                                                               \
  "vsetvli          " _A2 ", zero, e32, m2, tu, mu                        \n\t"                  \
  "vfcvt.f.x.v      v0, v0                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v6                                                \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vle16.v          v20, (" _SCALE ")                                     \n\t"                  \
  "vfwcvt.f.f.v     v18, v20                                              \n\t"                  \
  "vsetvli          " _A2 ", zero, e32, m2, tu, mu                        \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vfncvt.f.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.f.f.w     v2, v2                                                \n\t"                  \
  "vfncvt.f.f.w     v4, v4                                                \n\t"                  \
  "vfncvt.f.f.w     v6, v6                                                \n\t"                  \
 "blez              " _BIAS ", L_finish_bias%=                            \n\t"                  \
  "vle16.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "L_finish_bias%=:                                                       \n\t"

#define M16N8K8_HP_SCALE_BIAS_CODE                                                               \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vfcvt.f.x.v      v0, v2                                                \n\t"                  \
  "vfcvt.f.x.v      v1, v3                                                \n\t"                  \
  "vfcvt.f.x.v      v2, v4                                                \n\t"                  \
  "vfcvt.f.x.v      v3, v5                                                \n\t"                  \
  "vfcvt.f.x.v      v4, v6                                                \n\t"                  \
  "vfcvt.f.x.v      v5, v7                                                \n\t"                  \
  "vfcvt.f.x.v      v6, v8                                                \n\t"                  \
  "vfcvt.f.x.v      v7, v9                                                \n\t"                  \
  "vfcvt.f.x.v      v8, v10                                               \n\t"                  \
  "vfcvt.f.x.v      v9, v11                                               \n\t"                  \
  "vfcvt.f.x.v      v10, v12                                              \n\t"                  \
  "vfcvt.f.x.v      v11, v13                                              \n\t"                  \
  "vfcvt.f.x.v      v12, v14                                              \n\t"                  \
  "vfcvt.f.x.v      v13, v15                                              \n\t"                  \
  "vfcvt.f.x.v      v14, v16                                              \n\t"                  \
  "vfcvt.f.x.v      v15, v17                                              \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "sh1add           " _A2 ", " _A2 ", " _SCALE "                          \n\t"                  \
  "vle16.v          v20, (" _SCALE ")                                     \n\t"                  \
  "vfwcvt.f.f.v     v18, v20                                              \n\t"                  \
  "vle16.v          v22, (" _SCALE ")                                     \n\t"                  \
  "vfwcvt.f.f.v     v20, v22                                              \n\t"                  \
  "vsetvli          " _A2 ", zero, e32, m1, tu, mu                        \n\t"                  \
  "vfmul.vv         v0, v0, v18                                           \n\t"                  \
  "vfmul.vv         v1, v1, v20                                           \n\t"                  \
  "vfmul.vv         v2, v2, v18                                           \n\t"                  \
  "vfmul.vv         v3, v3, v20                                           \n\t"                  \
  "vfmul.vv         v4, v4, v18                                           \n\t"                  \
  "vfmul.vv         v5, v5, v20                                           \n\t"                  \
  "vfmul.vv         v6, v6, v18                                           \n\t"                  \
  "vfmul.vv         v7, v7, v20                                           \n\t"                  \
  "vfmul.vv         v8, v8, v18                                           \n\t"                  \
  "vfmul.vv         v9, v9, v20                                           \n\t"                  \
  "vfmul.vv         v10, v10, v18                                         \n\t"                  \
  "vfmul.vv         v11, v11, v20                                         \n\t"                  \
  "vfmul.vv         v12, v12, v18                                         \n\t"                  \
  "vfmul.vv         v13, v13, v20                                         \n\t"                  \
  "vfmul.vv         v14, v14, v18                                         \n\t"                  \
  "vfmul.vv         v15, v15, v20                                         \n\t"                  \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "vfncvt.f.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.f.f.w     v1, v1                                                \n\t"                  \
  "vfncvt.f.f.w     v2, v2                                                \n\t"                  \
  "vfncvt.f.f.w     v3, v3                                                \n\t"                  \
  "vfncvt.f.f.w     v4, v4                                                \n\t"                  \
  "vfncvt.f.f.w     v5, v5                                                \n\t"                  \
  "vfncvt.f.f.w     v6, v6                                                \n\t"                  \
  "vfncvt.f.f.w     v7, v7                                                \n\t"                  \
  "vfncvt.f.f.w     v8, v8                                                \n\t"                  \
  "vfncvt.f.f.w     v9, v9                                                \n\t"                  \
  "vfncvt.f.f.w     v10, v10                                              \n\t"                  \
  "vfncvt.f.f.w     v11, v11                                              \n\t"                  \
  "vfncvt.f.f.w     v12, v12                                              \n\t"                  \
  "vfncvt.f.f.w     v13, v13                                              \n\t"                  \
  "vfncvt.f.f.w     v14, v14                                              \n\t"                  \
  "vfncvt.f.f.w     v15, v15                                              \n\t"                  \
 "blez              " _BIAS ", L_finish_bias%=                            \n\t"                  \
  "vle16.v          v20, (" _BIAS ")                                      \n\t"                  \
  "vfadd.vv         v0, v0, v20                                           \n\t"                  \
  "vfadd.vv         v1, v1, v20                                           \n\t"                  \
  "vfadd.vv         v2, v2, v20                                           \n\t"                  \
  "vfadd.vv         v3, v3, v20                                           \n\t"                  \
  "vfadd.vv         v4, v4, v20                                           \n\t"                  \
  "vfadd.vv         v5, v5, v20                                           \n\t"                  \
  "vfadd.vv         v6, v6, v20                                           \n\t"                  \
  "vfadd.vv         v7, v7, v20                                           \n\t"                  \
  "vfadd.vv         v8, v8, v20                                           \n\t"                  \
  "vfadd.vv         v9, v9, v20                                           \n\t"                  \
  "vfadd.vv         v10, v10, v20                                         \n\t"                  \
  "vfadd.vv         v11, v11, v20                                         \n\t"                  \
  "vfadd.vv         v12, v12, v20                                         \n\t"                  \
  "vfadd.vv         v13, v13, v20                                         \n\t"                  \
  "vfadd.vv         v14, v14, v20                                         \n\t"                  \
  "vfadd.vv         v15, v15, v20                                         \n\t"                  \
  "L_finish_bias%=:                                                       \n\t"

#define MMT4D_QUANTIZE_M8N16K8_STORE_F32 \
  "vse32.v          v0, (" _OUT ")                                        \n\t"                  \
  "addi             " _A0 ", " _MR ", -1                                  \n\t"                  \
  "add              " _A1 ", " _OUT ", " _OUT_STRIDE "                    \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse32.v          v2, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse32.v          v4, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse32.v          v6, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse32.v          v8, (" _A1 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse32.v          v10, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse32.v          v12, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "vse32.v          v14, (" _A1 ")                                        \n\t"                  \
  "addi             " _A0 ", " _A0 ", -1                                  \n\t"                  \
  "add              " _A1 ", " _A1 ", " _OUT_STRIDE "                     \n\t"                  \
  "blez             " _A0 ", QUIT%=                                       \n\t"                  \
  "QUIT%=:                                                                \n\t"

#define MMT4D_QUANTIZE_M8N16K8_NARROW_F16                                                       \
    "vsetvli          " _TMP_VL ", " _NB ", e16, m1, tu, mu                  \n\t"              \
    "vfncvt.f.f.w     v0, v0                                                \n\t"               \
    "vfncvt.f.f.w     v2, v2                                                \n\t"               \
    "vfncvt.f.f.w     v4, v4                                                \n\t"               \
    "vfncvt.f.f.w     v6, v6                                                \n\t"               \
    "vfncvt.f.f.w     v8, v8                                                \n\t"               \
    "vfncvt.f.f.w     v10, v10                                              \n\t"               \
    "vfncvt.f.f.w     v12, v12                                              \n\t"               \
    "vfncvt.f.f.w     v14, v14                                              \n\t"

// clang-format on

/* ============================================================================
 * Phase 2: Body macros (INIT + COMPUTE-LOOP + SLIDE)
 *
 * These macros compose the low-level I/O and computation macros into a single
 * reusable "body" that covers:
 *   1. Accumulator zero-init + pointer setup
 *   2. Software-pipelined K main-loop + KC%4 tail loop
 *   3. Output layout slide/unpack (results land in low-numbered regs)
 *
 * After expanding one of these macros, the next macro to call is a
 * POSTPROCESS macro (scale / bias / clip), followed by a STORE macro.
 * ============================================================================
 */

/* --------------------------------------------------------------------------
 * GEMM_u8u8u8_M8N16_BODY
 * U8 analogue of the existing GEMM_s8s8s8_M8N16_BODY.
 * Tile: mb=8, nb=16, kb=8 (packed as 4x8-element sub-tiles)
 * Uses: t0-t4 (loop/A-ptrs), s1-s8 (B-ptrs), v0-v15 (data), v16-v31 (acc)
 * -------------------------------------------------------------------------- */
// clang-format off
#define GEMM_u8u8u8_M8N16_BODY                                                                   \
  setAddrM8x16                                                                                   \
  "srli             " _TMP_VL ", " _K ", 2                                \n\t"                  \
  "blez             " _TMP_VL ", M8x32x16_TAIL%=                          \n\t"                  \
  MMT4D_QUANTIZE_U8_8x8x16_I                                                                     \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "blez             " _TMP_VL ", M8x32x16_MAINLOOP_TAIL%=                 \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M8x32x16_MAINLOOP%=:                                                   \n\t"                  \
  MMT4D_QUANTIZE_U8_8x8x16_M2                                                                    \
  MMT4D_QUANTIZE_U8_8x8x16_M3                                                                    \
  MMT4D_QUANTIZE_U8_8x8x16_M4                                                                    \
  MMT4D_QUANTIZE_U8_8x8x16_M1                                                                    \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x32x16_MAINLOOP%=                      \n\t"                  \
  "M8x32x16_MAINLOOP_TAIL%=:                                              \n\t"                  \
  MMT4D_QUANTIZE_U8_8x8x16_E2                                                                    \
  MMT4D_QUANTIZE_U8_8x8x16_E3                                                                    \
  MMT4D_QUANTIZE_U8_8x8x16_E4                                                                    \
  "M8x32x16_TAIL%=:                                                       \n\t"                  \
  "andi             " _TMP_VL ", " _K ", 3                                \n\t"                  \
  "blez             " _TMP_VL ", M8x16_SAVERESULT%=                       \n\t"                  \
  "vsetvli          " _A2 ", zero, e8, m1, tu, mu                         \n\t"                  \
  "M8x16_TAILLOOP%=:                                                      \n\t"                  \
  INT_U8_M8x16_TAILLOOP                                                                          \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x16_TAILLOOP%=                         \n\t"                  \
  "M8x16_SAVERESULT%=:                                                    \n\t"                  \
   SLIDE_M8x16                                                                                   \
  "M8x16_SAVE%=:                                                          \n\t"
// clang-format on

/* --------------------------------------------------------------------------
 * MMT4D_QUANTIZE M4N16K8 modular macros:
 *   PREPROCESS: zero accumulators (shared S8/U8)
 *   COMPUTE:    pointer setup + GEMM loop + slide
 *   BODY:       backward-compatible composite (PREPROCESS + COMPUTE)
 * Tile: mb=4, nb=16, kb=8
 * Results in v0-v7 after M4N16_SLIDE_CODE.
 * -------------------------------------------------------------------------- */
// clang-format off
/* 预处理 (Preprocess): 初始化累加器 — shared by S8 and U8 */
#define MMT4D_QUANTIZE_M4N16K8_PREPROCESS                                                        \
  "vsetvli          " _A2 ",  zero, e32, m1, tu, mu                       \n\t"                  \
  SPE_ASM_MV(SPE_ASM_PRODUCT(SPE_ASM_VPR(v16, v23, 1), SPE_ASM_GPR(x0)))

/* 核心计算 (Compute): S8 M4N16K8 — pointer setup + GEMM loop + slide */
#define MMT4D_QUANTIZE_S8_M4N16K8_COMPUTE                                                        \
  "mv               " _A0 ",  " _A "                                      \n\t"                  \
  "addi             " _A2 ",  " _A ", 4*8                                 \n\t"                  \
  "mv               " _B0 ",  " _B "                                      \n\t"                  \
  "addi             " _B1 ",  " _B ", 4*8                                 \n\t"                  \
  "addi             " _B2 ",  " _B ", 4*8*2                               \n\t"                  \
  "addi             " _B3 ",  " _B ", 4*8*3                               \n\t"                  \
  "addi             " _B4 ",  " _B ", 4*8*4                               \n\t"                  \
  "addi             " _B5 ",  " _B ", 4*8*5                               \n\t"                  \
  "addi             " _B6 ",  " _B ", 4*8*6                               \n\t"                  \
  "addi             " _B7 ",  " _B ", 4*8*7                               \n\t"                  \
  "srli             " _TMP_VL ",  " _K ",       2                         \n\t"                  \
  "blez             " _TMP_VL ",  M4x32x16_TAIL%=                         \n\t"                  \
  MMT4D_QUANTIZE_S8_4x8x16_I(2*4*8)                                                              \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "blez             " _TMP_VL ", M4x32x16_MAINLOOP_TAIL%=                 \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M4x32x16_MAINLOOP%=:                                                   \n\t"                  \
  MMT4D_QUANTIZE_S8_4x8x16_M2(2*4*8)                                                             \
  MMT4D_QUANTIZE_S8_4x8x16_M3                                                                    \
  MMT4D_QUANTIZE_S8_4x8x16_M4(2*4*8)                                                             \
  MMT4D_QUANTIZE_S8_4x8x16_M1                                                                    \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M4x32x16_MAINLOOP%=                      \n\t"                  \
  "M4x32x16_MAINLOOP_TAIL%=:                                              \n\t"                  \
  MMT4D_QUANTIZE_S8_4x8x16_E2                                                                    \
  MMT4D_QUANTIZE_S8_4x8x16_E3                                                                    \
  MMT4D_QUANTIZE_S8_4x8x16_E4                                                                    \
  "M4x32x16_TAIL%=:                                                       \n\t"                  \
  "andi             " _TMP_VL ", " _K ",         3                        \n\t"                  \
  "blez             " _TMP_VL ", M4x16_SAVERESULT%=                       \n\t"                  \
  "vsetvli          " _A2 ", zero, e8,  m1, tu, mu                        \n\t"                  \
  "M4x16_TAILLOOP%=:                                                      \n\t"                  \
  "vle8.v           v8, (" _A0 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", 1*4*8                               \n\t"                  \
  "vle8.v           v0, (" _B0 ")                                         \n\t"                  \
  "addi             " _B0 ", " _B0 ",  4*4*8                              \n\t"                  \
  "vle8.v           v1, (" _B1 ")                                         \n\t"                  \
  "addi             " _B1 ", " _B1 ",  4*4*8                              \n\t"                  \
  "vle8.v           v2, (" _B2 ")                                         \n\t"                  \
  "addi             " _B2 ", " _B2 ",  4*4*8                              \n\t"                  \
  "vle8.v           v3, (" _B3 ")                                         \n\t"                  \
  "addi             " _B3 ", " _B3 ",  4*4*8                              \n\t"                  \
  "smt.vmadot       v16, v8, v0                                           \n\t"                  \
  "smt.vmadot       v18, v8, v1                                           \n\t"                  \
  "smt.vmadot       v20, v8, v2                                           \n\t"                  \
  "smt.vmadot       v22, v8, v3                                           \n\t"                  \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M4x16_TAILLOOP%=                         \n\t"                  \
  M4N16_SLIDE_CODE

/* BODY — backward-compatible composite: PREPROCESS + COMPUTE */
#define MMT4D_QUANTIZE_S8_M4N16K8_BODY                                                           \
  MMT4D_QUANTIZE_M4N16K8_PREPROCESS                                                              \
  MMT4D_QUANTIZE_S8_M4N16K8_COMPUTE
// clang-format on

// clang-format off
/* 核心计算 (Compute): U8 M4N16K8 — pointer setup + GEMM loop + slide */
#define MMT4D_QUANTIZE_U8_M4N16K8_COMPUTE                                                        \
  "mv               " _A0 ",  " _A "                                      \n\t"                  \
  "addi             " _A2 ",  " _A ", 4*8                                 \n\t"                  \
  "mv               " _B0 ",  " _B "                                      \n\t"                  \
  "addi             " _B1 ",  " _B ", 4*8                                 \n\t"                  \
  "addi             " _B2 ",  " _B ", 4*8*2                               \n\t"                  \
  "addi             " _B3 ",  " _B ", 4*8*3                               \n\t"                  \
  "addi             " _B4 ",  " _B ", 4*8*4                               \n\t"                  \
  "addi             " _B5 ",  " _B ", 4*8*5                               \n\t"                  \
  "addi             " _B6 ",  " _B ", 4*8*6                               \n\t"                  \
  "addi             " _B7 ",  " _B ", 4*8*7                               \n\t"                  \
  "srli             " _TMP_VL ",  " _K ",       2                         \n\t"                  \
  "blez             " _TMP_VL ",  M4x32x16_TAIL%=                         \n\t"                  \
  MMT4D_QUANTIZE_U8_4x8x16_I                                                                     \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "blez             " _TMP_VL ", M4x32x16_MAINLOOP_TAIL%=                 \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M4x32x16_MAINLOOP%=:                                                   \n\t"                  \
  MMT4D_QUANTIZE_U8_4x8x16_M2                                                                    \
  MMT4D_QUANTIZE_U8_4x8x16_M3                                                                    \
  MMT4D_QUANTIZE_U8_4x8x16_M4                                                                    \
  MMT4D_QUANTIZE_U8_4x8x16_M1                                                                    \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M4x32x16_MAINLOOP%=                      \n\t"                  \
  "M4x32x16_MAINLOOP_TAIL%=:                                              \n\t"                  \
  MMT4D_QUANTIZE_U8_4x8x16_E2                                                                    \
  MMT4D_QUANTIZE_U8_4x8x16_E3                                                                    \
  MMT4D_QUANTIZE_U8_4x8x16_E4                                                                    \
  "M4x32x16_TAIL%=:                                                       \n\t"                  \
  "andi             " _TMP_VL ", " _K ",         3                        \n\t"                  \
  "blez             " _TMP_VL ", M4x16_SAVERESULT%=                       \n\t"                  \
  "vsetvli          " _A2 ", zero, e8,  m1, tu, mu                        \n\t"                  \
  "M4x16_TAILLOOP%=:                                                      \n\t"                  \
  "vle8.v           v8, (" _A0 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", 1*4*8                               \n\t"                  \
  "vle8.v           v0, (" _B0 ")                                         \n\t"                  \
  "addi             " _B0 ", " _B0 ",  4*4*8                              \n\t"                  \
  "vle8.v           v1, (" _B1 ")                                         \n\t"                  \
  "addi             " _B1 ", " _B1 ",  4*4*8                              \n\t"                  \
  "vle8.v           v2, (" _B2 ")                                         \n\t"                  \
  "addi             " _B2 ", " _B2 ",  4*4*8                              \n\t"                  \
  "vle8.v           v3, (" _B3 ")                                         \n\t"                  \
  "addi             " _B3 ", " _B3 ",  4*4*8                              \n\t"                  \
  "smt.vmadotu      v16, v8, v0                                           \n\t"                  \
  "smt.vmadotu      v18, v8, v1                                           \n\t"                  \
  "smt.vmadotu      v20, v8, v2                                           \n\t"                  \
  "smt.vmadotu      v22, v8, v3                                           \n\t"                  \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M4x16_TAILLOOP%=                         \n\t"                  \
  M4N16_SLIDE_CODE

/* BODY — backward-compatible composite: PREPROCESS + COMPUTE */
#define MMT4D_QUANTIZE_U8_M4N16K8_BODY                                                           \
  MMT4D_QUANTIZE_M4N16K8_PREPROCESS                                                              \
  MMT4D_QUANTIZE_U8_M4N16K8_COMPUTE
// clang-format on

/* --------------------------------------------------------------------------
 * MMT4D_QUANTIZE M16N8K8 modular macros:
 *   PREPROCESS: zero accumulators (shared S8/U8)
 *   COMPUTE:    pointer setup + GEMM loop + slide
 *   BODY:       backward-compatible composite (PREPROCESS + COMPUTE)
 * Tile: mb=16, nb=8, kb=8
 * Results in v0-v15 after M16N8_SLIDE_CODE.
 * -------------------------------------------------------------------------- */
// clang-format off
/* 预处理 (Preprocess): 初始化累加器 — shared by S8 and U8 */
#define MMT4D_QUANTIZE_M16N8K8_PREPROCESS                                                        \
  "vsetvli          " _A2 ",  zero, e32, m4, tu, mu                       \n\t"                  \
  SPE_ASM_MV(SPE_ASM_PRODUCT(SPE_ASM_VPR(v16, v28, 4), SPE_ASM_GPR(x0)))                         \
  "vsetvli          " _A2 ",  zero, e32, m1, tu, mu                       \n\t"

/* 核心计算 (Compute): S8 M16N8K8 — pointer setup + GEMM loop + slide */
#define MMT4D_QUANTIZE_S8_M16N8K8_COMPUTE                                                        \
  "mv               " _A0 ", " _A "                                       \n\t"                  \
  "addi             " _A2 ", " _A ", 4*8                                  \n\t"                  \
  "mv               " _B0 ", " _B "                                       \n\t"                  \
  "addi             " _B1 ", " _B ", 4*8                                  \n\t"                  \
  MMT4D_QUANTIZE_16x8x8_I                                                                        \
  "srli             " _TMP_VL ", " _K ", 2                                \n\t"                  \
  "blez             " _TMP_VL ", M16x32x8_TAIL%=                          \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M16x32x8_MAINLOOP%=:                                                   \n\t"                  \
  MMT4D_QUANTIZE_16x8x8_L                                                                        \
  MMT4D_QUANTIZE_16x8x8_L                                                                        \
  MMT4D_QUANTIZE_16x8x8_L                                                                        \
  MMT4D_QUANTIZE_16x8x8_L                                                                        \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M16x32x8_MAINLOOP%=                      \n\t"                  \
  "M16x32x8_MAINLOOP_TAIL%=:                                              \n\t"                  \
  "M16x32x8_TAIL%=:                                                       \n\t"                  \
  "andi             " _TMP_VL ", " _K ", 3                                \n\t"                  \
  "blez             " _TMP_VL ", M16x8_SAVERESULT%=                       \n\t"                  \
  "M8x16_TAILLOOP%=:                                                      \n\t"                  \
  MMT4D_QUANTIZE_16x8x8_L                                                                        \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x16_TAILLOOP%=                         \n\t"                  \
  M16N8_SLIDE_CODE

/* BODY — backward-compatible composite: PREPROCESS + COMPUTE */
#define MMT4D_QUANTIZE_S8_M16N8K8_BODY                                                           \
  MMT4D_QUANTIZE_M16N8K8_PREPROCESS                                                              \
  MMT4D_QUANTIZE_S8_M16N8K8_COMPUTE
// clang-format on

// clang-format off
/* 核心计算 (Compute): U8 M16N8K8 — pointer setup + GEMM loop + slide */
#define MMT4D_QUANTIZE_U8_M16N8K8_COMPUTE                                                        \
  "mv               " _A0 ", " _A "                                       \n\t"                  \
  "addi             " _A2 ", " _A ", 4*8                                  \n\t"                  \
  "mv               " _B0 ", " _B "                                       \n\t"                  \
  "addi             " _B1 ", " _B ", 4*8                                  \n\t"                  \
  MMT4D_QUANTIZE_16x8x8_I                                                                        \
  "srli             " _TMP_VL ", " _K ", 2                                \n\t"                  \
  "blez             " _TMP_VL ", M16x32x8_TAIL%=                          \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M16x32x8_MAINLOOP%=:                                                   \n\t"                  \
  MMT4D_QUANTIZE_U8_16x8x16_L                                                                    \
  MMT4D_QUANTIZE_U8_16x8x16_L                                                                    \
  MMT4D_QUANTIZE_U8_16x8x16_L                                                                    \
  MMT4D_QUANTIZE_U8_16x8x16_L                                                                    \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M16x32x8_MAINLOOP%=                      \n\t"                  \
  "M16x32x8_MAINLOOP_TAIL%=:                                              \n\t"                  \
  "M16x32x8_TAIL%=:                                                       \n\t"                  \
  "andi             " _TMP_VL ", " _K ", 3                                \n\t"                  \
  "blez             " _TMP_VL ", M16x8_SAVERESULT%=                       \n\t"                  \
  "M8x16_TAILLOOP%=:                                                      \n\t"                  \
  MMT4D_QUANTIZE_U8_16x8x16_L                                                                    \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x16_TAILLOOP%=                         \n\t"                  \
  M16N8_SLIDE_CODE

/* BODY — backward-compatible composite: PREPROCESS + COMPUTE */
#define MMT4D_QUANTIZE_U8_M16N8K8_BODY                                                           \
  MMT4D_QUANTIZE_M16N8K8_PREPROCESS                                                              \
  MMT4D_QUANTIZE_U8_M16N8K8_COMPUTE
// clang-format on

/* --------------------------------------------------------------------------
 * MMT4D_QUANTIZE M8N8K8 modular macros:
 *   PREPROCESS: zero accumulators (shared S8/U8)
 *   COMPUTE:    pointer setup + preload + GEMM loop + slide
 *   BODY:       backward-compatible composite (PREPROCESS + COMPUTE)
 * Tile: mb=8, nb=8, kb=8
 * Results in v0-v7 after M8N8K8_SLIDE_CODE.
 * -------------------------------------------------------------------------- */
// clang-format off
/* 预处理 (Preprocess): 初始化累加器 — shared by S8 and U8 */
#define MMT4D_QUANTIZE_M8N8K8_PREPROCESS                                                         \
  "vsetvli          " _A2 ",  zero, e32, m1, tu, mu                       \n\t"                  \
  SPE_ASM_MV(SPE_ASM_PRODUCT(SPE_ASM_VPR(v16, v23, 1), SPE_ASM_GPR(x0)))

/* 核心计算 (Compute): S8 M8N8K8 — pointer setup + preload + GEMM loop + slide */
#define MMT4D_QUANTIZE_S8_M8N8K8_COMPUTE                                                         \
  "mv               " _A0 ", " _A "                                       \n\t"                  \
  "addi             " _A2 ", " _A ", 4*8                                  \n\t"                  \
  "mv               " _B0 ", " _B "                                       \n\t"                  \
  "addi             " _B1 ", " _B ", 4*8                                  \n\t"                  \
  "mv               " _TMP_VL ", " _K "                                   \n\t"                  \
  "vle32.v          v8, (" _A0 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ",  2*4*8                              \n\t"                  \
  "vle32.v          v9, (" _A2 ")                                         \n\t"                  \
  "addi             " _A2 ", " _A2 ",  2*4*8                              \n\t"                  \
  "vle32.v          v0, (" _B0 ")                                         \n\t"                  \
  "addi             " _B0 ", " _B0 ",  2*4*8                              \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M8x8x8_MAINLOOP%=:                                                     \n\t"                  \
  "smt.vmadot       v16, v8, v0                                           \n\t"                  \
  "vle32.v          v1, (" _B1 ")                                         \n\t"                  \
  "addi             " _B1 ", " _B1 ", 2*4*8                               \n\t"                  \
  "smt.vmadot       v18, v8, v1                                           \n\t"                  \
  "vle32.v          v8, (" _A0 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", 2*4*8                               \n\t"                  \
  "smt.vmadot       v20, v9, v0                                           \n\t"                  \
  "vle32.v          v0, (" _B0 ")                                         \n\t"                  \
  "addi             " _B0 ", " _B0 ", 2*4*8                               \n\t"                  \
  "smt.vmadot       v22, v9, v1                                           \n\t"                  \
  "vle32.v          v9,  (" _A2 ")                                        \n\t"                  \
  "addi             " _A2 ",  " _A2 ",  2*4*8                             \n\t"                  \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x8x8_MAINLOOP%=                        \n\t"                  \
  M8N8K8_SLIDE_CODE

/* BODY — backward-compatible composite: PREPROCESS + COMPUTE */
#define MMT4D_QUANTIZE_S8_M8N8K8_BODY                                                            \
  MMT4D_QUANTIZE_M8N8K8_PREPROCESS                                                               \
  MMT4D_QUANTIZE_S8_M8N8K8_COMPUTE
// clang-format on

// clang-format off
/* 核心计算 (Compute): U8 M8N8K8 — pointer setup + preload + GEMM loop + slide */
#define MMT4D_QUANTIZE_U8_M8N8K8_COMPUTE                                                         \
  "mv               " _A0 ", " _A "                                       \n\t"                  \
  "addi             " _A2 ", " _A ", 4*8                                  \n\t"                  \
  "mv               " _B0 ", " _B "                                       \n\t"                  \
  "addi             " _B1 ", " _B ", 4*8                                  \n\t"                  \
  "mv               " _TMP_VL ", " _K "                                   \n\t"                  \
  "vle32.v          v8, (" _A0 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ",  2*4*8                              \n\t"                  \
  "vle32.v          v9, (" _A2 ")                                         \n\t"                  \
  "addi             " _A2 ", " _A2 ",  2*4*8                              \n\t"                  \
  "vle32.v          v0, (" _B0 ")                                         \n\t"                  \
  "addi             " _B0 ", " _B0 ",  2*4*8                              \n\t"                  \
  ".align 4                                                               \n\t"                  \
  "M8x8x8_MAINLOOP%=:                                                     \n\t"                  \
  "smt.vmadotu      v16, v8, v0                                           \n\t"                  \
  "vle32.v          v1, (" _B1 ")                                         \n\t"                  \
  "addi             " _B1 ", " _B1 ", 2*4*8                               \n\t"                  \
  "smt.vmadotu      v18, v8, v1                                           \n\t"                  \
  "vle32.v          v8, (" _A0 ")                                         \n\t"                  \
  "addi             " _A0 ", " _A0 ", 2*4*8                               \n\t"                  \
  "smt.vmadotu      v20, v9, v0                                           \n\t"                  \
  "vle32.v          v0, (" _B0 ")                                         \n\t"                  \
  "addi             " _B0 ", " _B0 ", 2*4*8                               \n\t"                  \
  "smt.vmadotu      v22, v9, v1                                           \n\t"                  \
  "vle32.v          v9,  (" _A2 ")                                        \n\t"                  \
  "addi             " _A2 ",  " _A2 ",  2*4*8                             \n\t"                  \
  "addi             " _TMP_VL ", " _TMP_VL ", -1                          \n\t"                  \
  "bgtz             " _TMP_VL ", M8x8x8_MAINLOOP%=                        \n\t"                  \
  M8N8K8_SLIDE_CODE

/* BODY — backward-compatible composite: PREPROCESS + COMPUTE */
#define MMT4D_QUANTIZE_U8_M8N8K8_BODY                                                            \
  MMT4D_QUANTIZE_M8N8K8_PREPROCESS                                                               \
  MMT4D_QUANTIZE_U8_M8N8K8_COMPUTE
// clang-format on

/* ============================================================================
 * Phase 2: Clip + Convert + Store macros
 *
 * (a) HP (half-precision) variants: FP16 vfmax/vfmin clip then vfncvt->INT8
 * (b) INT variants (S8 signed / U8 unsigned): vnclip / vnclipu double-narrow
 *
 * Naming convention:
 *   MMT4D_QUANTIZE_<SHAPE>_HP_CLIP_CVT_SAVE       -- FP16 pathway
 *   MMT4D_QUANTIZE_<SHAPE>_INT_CLIP_CVT_SAVE_S8   -- signed INT pathway
 *   MMT4D_QUANTIZE_<SHAPE>_INT_CLIP_CVT_SAVE_U8   -- unsigned INT pathway
 * ============================================================================
 */

/* ---- M8N16K8 HP ---------------------------------------------------------- */
// clang-format off
/* Clip only — leaves FP16 results in v0/v2/v4/v6/v8/v10/v12/v14 */
#define MMT4D_QUANTIZE_M8N16K8_HP_CLIP_ONLY                                                      \
  "vfmax.vf         v0, v0, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v0, v0, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v2, v2, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v2, v2, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v4, v4, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v4, v4, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v6, v6, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v6, v6, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v8, v8, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v8, v8, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v10, v10, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v10, v10, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v12, v12, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v12, v12, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v14, v14, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v14, v14, " _FMAX "                                   \n\t"
// clang-format on

// clang-format off
#define MMT4D_QUANTIZE_M8N16K8_HP_CLIP_CVT_SAVE                                                  \
  MMT4D_QUANTIZE_M8N16K8_HP_CLIP_ONLY                                                            \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vfncvt.x.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.x.f.w     v1, v2                                                \n\t"                  \
  "vfncvt.x.f.w     v2, v4                                                \n\t"                  \
  "vfncvt.x.f.w     v3, v6                                                \n\t"                  \
  "vfncvt.x.f.w     v4, v8                                                \n\t"                  \
  "vfncvt.x.f.w     v5, v10                                               \n\t"                  \
  "vfncvt.x.f.w     v6, v12                                               \n\t"                  \
  "vfncvt.x.f.w     v7, v14                                               \n\t"                  \
  M8N16K8_SAVE_E8_CODE
// clang-format on

/* ---- M4N16K8 HP ---------------------------------------------------------- */
// clang-format off
#define MMT4D_QUANTIZE_M4N16K8_HP_CLIP_CVT_SAVE                                                  \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vfmax.vf         v0, v0, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v0, v0, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v2, v2, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v2, v2, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v4, v4, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v4, v4, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v6, v6, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v6, v6, " _FMAX "                                     \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vfncvt.x.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.x.f.w     v1, v2                                                \n\t"                  \
  "vfncvt.x.f.w     v2, v4                                                \n\t"                  \
  "vfncvt.x.f.w     v3, v6                                                \n\t"                  \
  M4N16K8_SAVE_CODE                                                                              \
  "QUIT%=:                                                                \n\t"
// clang-format on

/* ---- M16N8K8 HP ---------------------------------------------------------- */
// clang-format off
#define MMT4D_QUANTIZE_M16N8K8_HP_CLIP_CVT_SAVE                                                  \
  "vfmax.vf         v0, v0, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v16, v0, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v1, v1, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v17, v1, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v2, v2, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v18, v2, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v3, v3, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v19, v3, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v4, v4, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v20, v4, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v5, v5, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v21, v5, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v6, v6, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v22, v6, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v7, v7, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v23, v7, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v8, v8, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v24, v8, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v9, v9, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v25, v9, " _FMAX "                                    \n\t"                  \
  "vfmax.vf         v10, v10, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v26, v10, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v11, v11, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v27, v11, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v12, v12, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v28, v12, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v13, v13, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v29, v13, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v14, v14, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v30, v14, " _FMAX "                                   \n\t"                  \
  "vfmax.vf         v15, v15, " _FMIN "                                   \n\t"                  \
  "vfmin.vf         v31, v15, " _FMAX "                                   \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vfncvt.x.f.w     v0, v16                                               \n\t"                  \
  "vfncvt.x.f.w     v1, v17                                               \n\t"                  \
  "vfncvt.x.f.w     v2, v18                                               \n\t"                  \
  "vfncvt.x.f.w     v3, v19                                               \n\t"                  \
  "vfncvt.x.f.w     v4, v20                                               \n\t"                  \
  "vfncvt.x.f.w     v5, v21                                               \n\t"                  \
  "vfncvt.x.f.w     v6, v22                                               \n\t"                  \
  "vfncvt.x.f.w     v7, v23                                               \n\t"                  \
  "vfncvt.x.f.w     v8, v24                                               \n\t"                  \
  "vfncvt.x.f.w     v9, v25                                               \n\t"                  \
  "vfncvt.x.f.w     v10, v26                                              \n\t"                  \
  "vfncvt.x.f.w     v11, v27                                              \n\t"                  \
  "vfncvt.x.f.w     v12, v28                                              \n\t"                  \
  "vfncvt.x.f.w     v13, v29                                              \n\t"                  \
  "vfncvt.x.f.w     v14, v30                                              \n\t"                  \
  "vfncvt.x.f.w     v15, v31                                              \n\t"                  \
  M16N8K8_SAVE_E8_CODE
// clang-format on

/* ---- M8N8K8 HP ----------------------------------------------------------- */
// clang-format off
#define MMT4D_QUANTIZE_M8N8K8_HP_CLIP_CVT_SAVE                                                   \
  "vfmax.vf         v0, v0, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v0, v0, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v1, v1, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v1, v1, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v2, v2, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v2, v2, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v3, v3, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v3, v3, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v4, v4, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v4, v4, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v5, v5, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v5, v5, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v6, v6, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v6, v6, " _FMAX "                                     \n\t"                  \
  "vfmax.vf         v7, v7, " _FMIN "                                     \n\t"                  \
  "vfmin.vf         v7, v7, " _FMAX "                                     \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf4, tu, mu                     \n\t"                  \
  "vfncvt.x.f.w     v0, v0                                                \n\t"                  \
  "vfncvt.x.f.w     v1, v1                                                \n\t"                  \
  "vfncvt.x.f.w     v2, v2                                                \n\t"                  \
  "vfncvt.x.f.w     v3, v3                                                \n\t"                  \
  "vfncvt.x.f.w     v4, v4                                                \n\t"                  \
  "vfncvt.x.f.w     v5, v5                                                \n\t"                  \
  "vfncvt.x.f.w     v6, v6                                                \n\t"                  \
  "vfncvt.x.f.w     v7, v7                                                \n\t"                  \
  M8N8K8_SAVE_CODE                                                                               \
  "QUIT%=:                                                                \n\t"
// clang-format on

/* ---- M8N16K8 INT S8/U8 --------------------------------------------------- */
// clang-format off
#define MMT4D_QUANTIZE_M8N16K8_INT_CLIP_CVT_SAVE_S8                                              \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vnclip.wx        v16, v0,   zero                                       \n\t"                  \
  "vnclip.wx        v17, v2,   zero                                       \n\t"                  \
  "vnclip.wx        v18, v4,   zero                                       \n\t"                  \
  "vnclip.wx        v19, v6,   zero                                       \n\t"                  \
  "vnclip.wx        v20, v8,   zero                                       \n\t"                  \
  "vnclip.wx        v21, v10,  zero                                       \n\t"                  \
  "vnclip.wx        v22, v12,  zero                                       \n\t"                  \
  "vnclip.wx        v23, v14,  zero                                       \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vnclip.wx        v0, v16, zero                                         \n\t"                  \
  "vnclip.wx        v1, v17, zero                                         \n\t"                  \
  "vnclip.wx        v2, v18, zero                                         \n\t"                  \
  "vnclip.wx        v3, v19, zero                                         \n\t"                  \
  "vnclip.wx        v4, v20, zero                                         \n\t"                  \
  "vnclip.wx        v5, v21, zero                                         \n\t"                  \
  "vnclip.wx        v6, v22, zero                                         \n\t"                  \
  "vnclip.wx        v7, v23, zero                                         \n\t"                  \
  M8N16K8_SAVE_E8_CODE
// clang-format on

// clang-format off
#define MMT4D_QUANTIZE_M8N16K8_INT_CLIP_CVT_SAVE_U8                                              \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vnclipu.wx       v16, v0,   zero                                       \n\t"                  \
  "vnclipu.wx       v17, v2,   zero                                       \n\t"                  \
  "vnclipu.wx       v18, v4,   zero                                       \n\t"                  \
  "vnclipu.wx       v19, v6,   zero                                       \n\t"                  \
  "vnclipu.wx       v20, v8,   zero                                       \n\t"                  \
  "vnclipu.wx       v21, v10,  zero                                       \n\t"                  \
  "vnclipu.wx       v22, v12,  zero                                       \n\t"                  \
  "vnclipu.wx       v23, v14,  zero                                       \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vnclipu.wx       v0, v16, zero                                         \n\t"                  \
  "vnclipu.wx       v1, v17, zero                                         \n\t"                  \
  "vnclipu.wx       v2, v18, zero                                         \n\t"                  \
  "vnclipu.wx       v3, v19, zero                                         \n\t"                  \
  "vnclipu.wx       v4, v20, zero                                         \n\t"                  \
  "vnclipu.wx       v5, v21, zero                                         \n\t"                  \
  "vnclipu.wx       v6, v22, zero                                         \n\t"                  \
  "vnclipu.wx       v7, v23, zero                                         \n\t"                  \
  M8N16K8_SAVE_E8_CODE
// clang-format on

/* ---- M4N16K8 INT S8/U8 --------------------------------------------------- */
// clang-format off
#define MMT4D_QUANTIZE_M4N16K8_INT_CLIP_CVT_SAVE_S8                                              \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vnclip.wx        v16, v0, zero                                         \n\t"                  \
  "vnclip.wx        v17, v2, zero                                         \n\t"                  \
  "vnclip.wx        v18, v4, zero                                         \n\t"                  \
  "vnclip.wx        v19, v6, zero                                         \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vnclip.wx        v0, v16, zero                                         \n\t"                  \
  "vnclip.wx        v1, v17, zero                                         \n\t"                  \
  "vnclip.wx        v2, v18, zero                                         \n\t"                  \
  "vnclip.wx        v3, v19, zero                                         \n\t"                  \
  M4N16K8_SAVE_CODE                                                                              \
  "QUIT%=:                                                                \n\t"
// clang-format on

// clang-format off
#define MMT4D_QUANTIZE_M4N16K8_INT_CLIP_CVT_SAVE_U8                                              \
  "vsetvli          " _A2 ", zero, e16, m1, tu, mu                        \n\t"                  \
  "vnclipu.wx       v16, v0, zero                                         \n\t"                  \
  "vnclipu.wx       v17, v2, zero                                         \n\t"                  \
  "vnclipu.wx       v18, v4, zero                                         \n\t"                  \
  "vnclipu.wx       v19, v6, zero                                         \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf2, tu, mu                     \n\t"                  \
  "vnclipu.wx       v0, v16, zero                                         \n\t"                  \
  "vnclipu.wx       v1, v17, zero                                         \n\t"                  \
  "vnclipu.wx       v2, v18, zero                                         \n\t"                  \
  "vnclipu.wx       v3, v19, zero                                         \n\t"                  \
  M4N16K8_SAVE_CODE                                                                              \
  "QUIT%=:                                                                \n\t"
// clang-format on

/* ---- M16N8K8 INT S8/U8 --------------------------------------------------- */
// clang-format off
#define MMT4D_QUANTIZE_M16N8K8_INT_CLIP_CVT_SAVE_S8                                              \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "vnclip.wx        v16, v0 , zero                                        \n\t"                  \
  "vnclip.wx        v17, v1 , zero                                        \n\t"                  \
  "vnclip.wx        v18, v2 , zero                                        \n\t"                  \
  "vnclip.wx        v19, v3 , zero                                        \n\t"                  \
  "vnclip.wx        v20, v4 , zero                                        \n\t"                  \
  "vnclip.wx        v21, v5 , zero                                        \n\t"                  \
  "vnclip.wx        v22, v6 , zero                                        \n\t"                  \
  "vnclip.wx        v23, v7 , zero                                        \n\t"                  \
  "vnclip.wx        v24, v8 , zero                                        \n\t"                  \
  "vnclip.wx        v25, v9 , zero                                        \n\t"                  \
  "vnclip.wx        v26, v10,  zero                                       \n\t"                  \
  "vnclip.wx        v27, v11,  zero                                       \n\t"                  \
  "vnclip.wx        v28, v12,  zero                                       \n\t"                  \
  "vnclip.wx        v29, v13,  zero                                       \n\t"                  \
  "vnclip.wx        v30, v14,  zero                                       \n\t"                  \
  "vnclip.wx        v31, v15,  zero                                       \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf4, tu, mu                     \n\t"                  \
  "vnclip.wx        v0, v16, zero                                         \n\t"                  \
  "vnclip.wx        v1, v17, zero                                         \n\t"                  \
  "vnclip.wx        v2, v18, zero                                         \n\t"                  \
  "vnclip.wx        v3, v19, zero                                         \n\t"                  \
  "vnclip.wx        v4, v20, zero                                         \n\t"                  \
  "vnclip.wx        v5, v21, zero                                         \n\t"                  \
  "vnclip.wx        v6, v22, zero                                         \n\t"                  \
  "vnclip.wx        v7, v23, zero                                         \n\t"                  \
  "vnclip.wx        v8, v24, zero                                         \n\t"                  \
  "vnclip.wx        v9, v25, zero                                         \n\t"                  \
  "vnclip.wx        v10, v26, zero                                        \n\t"                  \
  "vnclip.wx        v11, v27, zero                                        \n\t"                  \
  "vnclip.wx        v12, v28, zero                                        \n\t"                  \
  "vnclip.wx        v13, v29, zero                                        \n\t"                  \
  "vnclip.wx        v14, v30, zero                                        \n\t"                  \
  "vnclip.wx        v15, v31, zero                                        \n\t"                  \
  M16N8K8_SAVE_E8_CODE
// clang-format on

// clang-format off
#define MMT4D_QUANTIZE_M16N8K8_INT_CLIP_CVT_SAVE_U8                                              \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "vnclipu.wx       v16, v0 , zero                                        \n\t"                  \
  "vnclipu.wx       v17, v1 , zero                                        \n\t"                  \
  "vnclipu.wx       v18, v2 , zero                                        \n\t"                  \
  "vnclipu.wx       v19, v3 , zero                                        \n\t"                  \
  "vnclipu.wx       v20, v4 , zero                                        \n\t"                  \
  "vnclipu.wx       v21, v5 , zero                                        \n\t"                  \
  "vnclipu.wx       v22, v6 , zero                                        \n\t"                  \
  "vnclipu.wx       v23, v7 , zero                                        \n\t"                  \
  "vnclipu.wx       v24, v8 , zero                                        \n\t"                  \
  "vnclipu.wx       v25, v9 , zero                                        \n\t"                  \
  "vnclipu.wx       v26, v10,  zero                                       \n\t"                  \
  "vnclipu.wx       v27, v11,  zero                                       \n\t"                  \
  "vnclipu.wx       v28, v12,  zero                                       \n\t"                  \
  "vnclipu.wx       v29, v13,  zero                                       \n\t"                  \
  "vnclipu.wx       v30, v14,  zero                                       \n\t"                  \
  "vnclipu.wx       v31, v15,  zero                                       \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf4, tu, mu                     \n\t"                  \
  "vnclipu.wx       v0, v16, zero                                         \n\t"                  \
  "vnclipu.wx       v1, v17, zero                                         \n\t"                  \
  "vnclipu.wx       v2, v18, zero                                         \n\t"                  \
  "vnclipu.wx       v3, v19, zero                                         \n\t"                  \
  "vnclipu.wx       v4, v20, zero                                         \n\t"                  \
  "vnclipu.wx       v5, v21, zero                                         \n\t"                  \
  "vnclipu.wx       v6, v22, zero                                         \n\t"                  \
  "vnclipu.wx       v7, v23, zero                                         \n\t"                  \
  "vnclipu.wx       v8, v24, zero                                         \n\t"                  \
  "vnclipu.wx       v9, v25, zero                                         \n\t"                  \
  "vnclipu.wx       v10, v26, zero                                        \n\t"                  \
  "vnclipu.wx       v11, v27, zero                                        \n\t"                  \
  "vnclipu.wx       v12, v28, zero                                        \n\t"                  \
  "vnclipu.wx       v13, v29, zero                                        \n\t"                  \
  "vnclipu.wx       v14, v30, zero                                        \n\t"                  \
  "vnclipu.wx       v15, v31, zero                                        \n\t"                  \
  M16N8K8_SAVE_E8_CODE
// clang-format on

/* ---- M8N8K8 INT S8/U8 ---------------------------------------------------- */
// clang-format off
#define MMT4D_QUANTIZE_M8N8K8_INT_CLIP_CVT_SAVE_S8                                               \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "vnclip.wx        v16, v0, zero                                         \n\t"                  \
  "vnclip.wx        v17, v1, zero                                         \n\t"                  \
  "vnclip.wx        v18, v2, zero                                         \n\t"                  \
  "vnclip.wx        v19, v3, zero                                         \n\t"                  \
  "vnclip.wx        v20, v4, zero                                         \n\t"                  \
  "vnclip.wx        v21, v5, zero                                         \n\t"                  \
  "vnclip.wx        v22, v6, zero                                         \n\t"                  \
  "vnclip.wx        v23, v7, zero                                         \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf4, tu, mu                     \n\t"                  \
  "vnclip.wx        v0, v16, zero                                         \n\t"                  \
  "vnclip.wx        v1, v17, zero                                         \n\t"                  \
  "vnclip.wx        v2, v18, zero                                         \n\t"                  \
  "vnclip.wx        v3, v19, zero                                         \n\t"                  \
  "vnclip.wx        v4, v20, zero                                         \n\t"                  \
  "vnclip.wx        v5, v21, zero                                         \n\t"                  \
  "vnclip.wx        v6, v22, zero                                         \n\t"                  \
  "vnclip.wx        v7, v23, zero                                         \n\t"                  \
  M8N8K8_SAVE_CODE                                                                               \
  "QUIT%=:                                                                \n\t"
// clang-format on

// clang-format off
#define MMT4D_QUANTIZE_M8N8K8_INT_CLIP_CVT_SAVE_U8                                               \
  "vsetvli          " _A2 ", zero, e16, mf2, tu, mu                       \n\t"                  \
  "vnclipu.wx       v16, v0, zero                                         \n\t"                  \
  "vnclipu.wx       v17, v1, zero                                         \n\t"                  \
  "vnclipu.wx       v18, v2, zero                                         \n\t"                  \
  "vnclipu.wx       v19, v3, zero                                         \n\t"                  \
  "vnclipu.wx       v20, v4, zero                                         \n\t"                  \
  "vnclipu.wx       v21, v5, zero                                         \n\t"                  \
  "vnclipu.wx       v22, v6, zero                                         \n\t"                  \
  "vnclipu.wx       v23, v7, zero                                         \n\t"                  \
  "vsetvli          " _A2 ", " _NB ", e8, mf4, tu, mu                     \n\t"                  \
  "vnclipu.wx       v0, v16, zero                                         \n\t"                  \
  "vnclipu.wx       v1, v17, zero                                         \n\t"                  \
  "vnclipu.wx       v2, v18, zero                                         \n\t"                  \
  "vnclipu.wx       v3, v19, zero                                         \n\t"                  \
  "vnclipu.wx       v4, v20, zero                                         \n\t"                  \
  "vnclipu.wx       v5, v21, zero                                         \n\t"                  \
  "vnclipu.wx       v6, v22, zero                                         \n\t"                  \
  "vnclipu.wx       v7, v23, zero                                         \n\t"                  \
  M8N8K8_SAVE_CODE                                                                               \
  "QUIT%=:                                                                \n\t"
// clang-format on

/* ============================================================================
 * Unified 4-Phase Macro Aliases
 * ============================================================================
 * Each kernel's inline ASM is composed of exactly 4 macros:
 *   1. PREPROCESS  — initialize accumulators (zero / load col_sum)
 *   2. COMPUTE     — GEMM main loop (s8 or u8 variant)
 *   3. POSTPROCESS — scale, bias, rowsum, zp, clamp, etc.
 *   4. STORE       — narrow + save to output
 *
 * Naming convention:
 *   MMT4D_QUANTIZE_<tile>_PREPROCESS_<variant>
 *   MMT4D_QUANTIZE_<tile>_COMPUTE_<S8|U8>
 *   MMT4D_QUANTIZE_<tile>_POSTPROCESS_<variant>
 *   MMT4D_QUANTIZE_<tile>_STORE_<variant>
 * ============================================================================ */

// clang-format off

/* ---- M4N16K8 -------------------------------------------------------------- */

// PREPROCESS (already defined): MMT4D_QUANTIZE_M4N16K8_PREPROCESS
// COMPUTE   (already defined): MMT4D_QUANTIZE_S8_M4N16K8_COMPUTE
//                               MMT4D_QUANTIZE_U8_M4N16K8_COMPUTE

// POSTPROCESS
#define MMT4D_QUANTIZE_M4N16K8_POSTPROCESS_HP           M4N16K8_HP_SCALE_BIAS_CODE
#define MMT4D_QUANTIZE_M4N16K8_POSTPROCESS_INT_COLROW   M4N168K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE

// STORE
#define MMT4D_QUANTIZE_M4N16K8_STORE_HP                 MMT4D_QUANTIZE_M4N16K8_HP_CLIP_CVT_SAVE
#define MMT4D_QUANTIZE_M4N16K8_STORE_INT_S8             MMT4D_QUANTIZE_M4N16K8_INT_CLIP_CVT_SAVE_S8
#define MMT4D_QUANTIZE_M4N16K8_STORE_INT_U8             MMT4D_QUANTIZE_M4N16K8_INT_CLIP_CVT_SAVE_U8

/* ---- M8N16K8 -------------------------------------------------------------- */

// PREPROCESS
#define MMT4D_QUANTIZE_M8N16K8_PREPROCESS_COLSUM                                                 \
  M8N16K8_COLSUM_CODE                                                                            \
    "vsetvli          " _A2 ", zero, e32, m1, tu, mu                      \n\t"
#define MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM                                               \
  M8N16K8_NOCOLSUM_CODE                                                                          \
    "vsetvli          " _A2 ", zero, e32, m1, tu, mu                      \n\t"

// COMPUTE (already defined): MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8
//                             MMT4D_QUANTIZE_M8N16K8_COMPUTE_U8

// POSTPROCESS
#define MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP               M8N16K8_HP_SCALE_BIAS_CODE
#define MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_INT_COLROW       M8N16K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE
#define MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_ROWSUM           M8N16K8_ROWSUM_CODE
#define MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP                                               \
  M8N16K8_HP_SCALE_BIAS_CODE                                                                     \
    MMT4D_QUANTIZE_M8N16K8_HP_CLIP_ONLY

// STORE
#define MMT4D_QUANTIZE_M8N16K8_STORE_HP                     MMT4D_QUANTIZE_M8N16K8_HP_CLIP_CVT_SAVE
#define MMT4D_QUANTIZE_M8N16K8_STORE_INT_S8                 MMT4D_QUANTIZE_M8N16K8_INT_CLIP_CVT_SAVE_S8
#define MMT4D_QUANTIZE_M8N16K8_STORE_INT_U8                 MMT4D_QUANTIZE_M8N16K8_INT_CLIP_CVT_SAVE_U8
#define MMT4D_QUANTIZE_M8N16K8_STORE_E32                    M8N16K8_SAVE_E32_CODE
#define MMT4D_QUANTIZE_M8N16K8_STORE_ADD                                                         \
  M8N16K8_HP_ADD_CODE                                                                            \
    M8N16K8_SAVE_E8_CODE

/* ---- M8N8K8 --------------------------------------------------------------- */

// PREPROCESS (already defined): MMT4D_QUANTIZE_M8N8K8_PREPROCESS
// COMPUTE   (already defined): MMT4D_QUANTIZE_S8_M8N8K8_COMPUTE
//                               MMT4D_QUANTIZE_U8_M8N8K8_COMPUTE

// POSTPROCESS
#define MMT4D_QUANTIZE_M8N8K8_POSTPROCESS_HP                M8N8K8_HP_SCALE_BIAS_CODE
#define MMT4D_QUANTIZE_M8N8K8_POSTPROCESS_INT_COLROW        M8N8K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE

// STORE
#define MMT4D_QUANTIZE_M8N8K8_STORE_HP                      MMT4D_QUANTIZE_M8N8K8_HP_CLIP_CVT_SAVE
#define MMT4D_QUANTIZE_M8N8K8_STORE_INT_S8                  MMT4D_QUANTIZE_M8N8K8_INT_CLIP_CVT_SAVE_S8
#define MMT4D_QUANTIZE_M8N8K8_STORE_INT_U8                  MMT4D_QUANTIZE_M8N8K8_INT_CLIP_CVT_SAVE_U8

/* ---- M16N8K8 -------------------------------------------------------------- */

// PREPROCESS (already defined): MMT4D_QUANTIZE_M16N8K8_PREPROCESS
// COMPUTE   (already defined): MMT4D_QUANTIZE_S8_M16N8K8_COMPUTE
//                               MMT4D_QUANTIZE_U8_M16N8K8_COMPUTE

// POSTPROCESS
#define MMT4D_QUANTIZE_M16N8K8_POSTPROCESS_HP               M16N8K8_HP_SCALE_BIAS_CODE
#define MMT4D_QUANTIZE_M16N8K8_POSTPROCESS_INT_COLROW       M16N8K8_SCALE_BIAS_ROWSUM_ZP_MINMAX_CODE
#define MMT4D_QUANTIZE_M16N8K8_POSTPROCESS_ROWSUM           M16N8K8_ROWSUM_CODE

// STORE
#define MMT4D_QUANTIZE_M16N8K8_STORE_HP                     MMT4D_QUANTIZE_M16N8K8_HP_CLIP_CVT_SAVE
#define MMT4D_QUANTIZE_M16N8K8_STORE_INT_S8                 MMT4D_QUANTIZE_M16N8K8_INT_CLIP_CVT_SAVE_S8
#define MMT4D_QUANTIZE_M16N8K8_STORE_INT_U8                 MMT4D_QUANTIZE_M16N8K8_INT_CLIP_CVT_SAVE_U8
#define MMT4D_QUANTIZE_M16N8K8_STORE_E32                    M16N8K8_SAVE_E32_CODE

// clang-format on

#endif  // SPE_MMT4D_QUANTIZE_X8X8_ASM_IME1
