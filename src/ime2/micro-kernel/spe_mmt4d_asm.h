// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef MMT4D_ASM_IME2
#define MMT4D_ASM_IME2
// clang-format off


/**
 * Operator function: Compute mmt4d (FP16 Matrix Multiplication with 4D Tiling)
 * Supported arch info: rvv1.0, vlen=1024bit
 * Data layout: mb=16, nb=32, kb=8
 * A: [kc][mb][kb] - Left-hand side matrix (activations)
 * B: [kc][nb][kb] - Right-hand side matrix (weights)
 * C: Output matrix
 *
 * Vector register allocation:
 * A (activations):  v0-v7 (8 registers for loading A tiles)
 * B (weights):      v8-v15 (8 registers for loading B tiles)
 * C (accumulators): v16-v31 (16 registers for FP32 accumulation results)
 *   - v16,v17: acc[0][0], v18,v19: acc[0][1], v20,v21: acc[0][2], v22,v23: acc[0][3]
 *   - v24,v25: acc[1][0], v26,v27: acc[1][1], v28,v29: acc[1][2], v30,v31: acc[1][3]
 *
 * Supported epilogues:
 * (1) EPILOGUE_TYPE_NONE
 * (2) EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP (and residual add)
 * (3) EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP (and residual add)
 * (4) EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP
 * (5) EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP
 */

/* ============================================================================
 * Scalar Register Aliases
 * ============================================================================
 * These macros define aliases for scalar registers used in assembly code.
 * Using aliases makes the code more readable and reduces register conflicts.
 */

/* Pointer registers for matrix A */
#define _A0         "a1"    // Pointer to A tile row 0
#define _A1         "a2"    // Pointer to A tile row 1

/* Pointer registers for matrix B */
#define _B0         "s1"    // Pointer to B tile column 0
#define _B1         "s2"    // Pointer to B tile column 1
#define _B2         "s3"    // Pointer to B tile column 2
#define _B3         "s4"    // Pointer to B tile column 3

/* Temporary registers */
#define _TMP_VL     "t0"    // Temporary for vsetvli result
#define _TMP_KC     "t2"    // Loop counter for K dimension

/* Input/Output parameter aliases (lowercase for inline asm operands) */
#define _A          "%[a]"      // Base pointer to A matrix
#define _B          "%[b]"      // Base pointer to B matrix
#define _C          "%[c]"      // Base pointer to C matrix (output)
#define _M          "%[m]"      // Number of rows in output
#define _N          "%[n]"      // Number of columns in output
#define _KC         "%[kc]"     // K dimension iteration count
#define _CS         "%[cs]"     // C stride (row stride of output)
#define _MIN        "%[min]"    // Min value for clipping
#define _MAX        "%[max]"    // Max value for clipping
#define _BIAS       "%[bias]"   // Pointer to bias vector

#define _FSCALAR    "%[fscalar]"
#define _ALPHA      "%[alpha]"
#define _ZERO       "%[zero]"

/* ============================================================================
 * Initialization Stage: Zero accumulators and setup pointers
 * ============================================================================
 * Vector registers used: v16-v31 (accumulators zeroed)
 */

/* Initialize: Zero accumulators and setup A/B pointers */
#define MMT4D_FP16_M16N32K8_INIT_IMPL(A, A0, A1, B, B0, B1, B2, B3, KC, TMP_VL, TMP_KC)         \
    /* Zero accumulator registers v16-v31 */                                                    \
    "vsetvli            " TMP_VL ", zero, e32, m8, tu, mu       \n\t"                           \
    "vxor.vv            v16, v16, v16                           \n\t"                           \
    "vxor.vv            v24, v24, v24                           \n\t"                           \
    /* Set vtype for FP16 operations */                                                         \
    "vsetvli            " TMP_VL ", zero, e16, m1               \n\t"                           \
    /* Initialize A pointers: A0 = A, A1 = A + 8*8*2 */                                         \
    "addi               " A0 ", " A ", 0                        \n\t"                           \
    "addi               " A1 ", " A ", 8*8*2                    \n\t"                           \
    /* Initialize B pointers: B0-B3 for 4 column blocks */                                      \
    "addi               " B0 ", " B ", 0                        \n\t"                           \
    "addi               " B1 ", " B ", 8*8*2                    \n\t"                           \
    "addi               " B2 ", " B ", 8*8*4                    \n\t"                           \
    "addi               " B3 ", " B ", 8*8*6                    \n\t"                           \
    /* Calculate KC/4 for main loop */                                                          \
    "srli               " TMP_KC ", " KC ", 2                   \n\t"

#define MMT4D_FP16_M16N32K8_INIT                                                                \
    MMT4D_FP16_M16N32K8_INIT_IMPL(_A, _A0, _A1, _B, _B0, _B1, _B2, _B3, _KC, _TMP_VL, _TMP_KC)

/* ============================================================================
 * Main Compute Loop: Handles KC iterations with software pipelining
 * ============================================================================
 */

/* Main compute loop with KC/4 iterations, handles KC%4 tail */
#define MMT4D_FP16_M16N32K8_COMPUTE_LOOP_IMPL(KC, A0, A1, B0, B1, B2, B3, TMP_VL, TMP_KC)       \
    /* Check if KC >= 4, otherwise skip to tail */                                              \
    "blez               " TMP_KC ", TAIL_KC1%=                  \n\t"                           \
                                                                                                \
    /* Preload first tiles for software pipelining */                                           \
    MMT4D_FP16_PRELOAD_M16N32_IMPL(_A, A0, A1, _B, B0, B1, B2, B3, TMP_VL)                      \
                                                                                                \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", TAIL_KC4%=                  \n\t"                           \
                                                                                                \
    /* Main loop: process 4 K iterations per loop */                                            \
    "LOOP_KC4%=:                                                \n\t"                           \
    MMT4D_FP16_COMP_M16N32_M1_IMPL(A0, A1, B0, B1, B2, B3)                                      \
    MMT4D_FP16_COMP_M16N32_M2_IMPL(A0, A1, B0, B1, B2, B3)                                      \
    MMT4D_FP16_COMP_M16N32_M3_IMPL(A0, A1, B0, B1, B2, B3)                                      \
    MMT4D_FP16_COMP_M16N32_M4_IMPL(A0, A1, B0, B1, B2, B3)                                      \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "bnez               " TMP_KC ", LOOP_KC4%=                  \n\t"                           \
                                                                                                \
    /* Process last 4 iterations (epilogue without next tile preload) */                        \
    "TAIL_KC4%=:                                                \n\t"                           \
    MMT4D_FP16_COMP_M16N32_M1_IMPL(A0, A1, B0, B1, B2, B3)                                      \
    MMT4D_FP16_COMP_M16N32_E2_IMPL(B0, B1, B2, B3)                                              \
    MMT4D_FP16_COMP_M16N32_E3_IMPL(B3)                                                          \
    MMT4D_FP16_COMP_M16N32_E4                                                                   \
                                                                                                \
    /* Handle KC % 4 tail iterations */                                                         \
    "TAIL_KC1%=:                                                \n\t"                           \
    "andi               " TMP_KC ", " KC ", 3                   \n\t"                           \
    "blez               " TMP_KC ", POST_PROCESS%=              \n\t"                           \
    "vsetvli            " TMP_VL ", zero, e16, m1               \n\t"                           \
                                                                                                \
    /* Single K iteration loop for tail */                                                      \
    "LOOP_KC1%=:                                                \n\t"                           \
    "vle16.v            v6, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v7, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
    "vle16.v            v12, (" B0 ")                           \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "vle16.v            v13, (" B1 ")                           \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "vle16.v            v14, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"                           \
    "vle16.v            v15, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
    MMT4D_FP16_COMP_M16N32_E4                                                                   \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "bnez               " TMP_KC ", LOOP_KC1%=                  \n\t"                           \
                                                                                                \
    "POST_PROCESS%=:                                            \n\t"

#define MMT4D_FP16_M16N32K8_COMPUTE_LOOP                                                        \
    MMT4D_FP16_M16N32K8_COMPUTE_LOOP_IMPL(_KC, _A0, _A1, _B0, _B1, _B2, _B3, _TMP_VL, _TMP_KC)

/* ============================================================================
 * Postprocess Stage: Unpack accumulators to output layout
 * ============================================================================
 */

/* Unpack only (for NONE epilogue) */
#define MMT4D_FP16_M16N32K8_POSTPROCESS_UNPACK_IMPL(TMP_VL)                                     \
    "vsetvli            " TMP_VL ", zero, e32, m1               \n\t"                           \
    MMT4D_FP16_UNPACK_M16N32

#define MMT4D_FP16_M16N32K8_POSTPROCESS_UNPACK                                                  \
    MMT4D_FP16_M16N32K8_POSTPROCESS_UNPACK_IMPL(_TMP_VL)

/* Postprocess with FP32 bias and minmax clip */
#define MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX_IMPL(BIAS, N, M, TMP_VL, TMP_KC)            \
    "vsetvli            " TMP_VL ", zero, e32, m1               \n\t"                           \
    MMT4D_FP16_UNPACK_M16N32                                                                    \
    /* Check if bias is null */                                                                 \
    "beq                " BIAS ", zero, CLIP%=                  \n\t"                           \
    /* Load FP32 bias vector */                                                                 \
    "vsetvli            " TMP_VL ", " N ", e32, m1              \n\t"                           \
    "vle32.v            v0, (" BIAS ")                          \n\t"                           \
    MMT4D_FP16_ADD_BIAS_M16N32_IMPL(BIAS)                                                       \
    "CLIP%=:                                                    \n\t"                           \
    "vsetvli            " TMP_VL ", " N ", e16, mf2             \n\t"                           \
    "srli               " TMP_KC ", " M ", 4                    \n\t"                           \
    MMT4D_FP16_CONVERT_M16N32                                                                   \
    MMT4D_FP16_MINMAX_M16N32_IMPL(_MIN, _MAX)

#define MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX                                             \
    MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX_IMPL(_BIAS, _N, _M, _TMP_VL, _TMP_KC)

#define MMT4D_FP16_NEG_SLOPE_ONE(REG, ALPHA, ZERO)                                              \
    "vmflt.vf           v0, " REG ", " ZERO "                   \n\t"                           \
    "vfmul.vf           " REG ", " REG ", " ALPHA ", v0.t       \n\t"

#define MMT4D_FP16_NEG_SLOPE_M16N32_IMPL(ALPHA, ZERO, N, TMP_VL)                                \
    "vsetvli            " TMP_VL ", " N ", e32, m1              \n\t"                           \
    MMT4D_FP16_NEG_SLOPE_ONE("v16", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v17", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v18", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v19", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v20", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v21", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v22", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v23", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v24", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v25", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v26", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v27", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v28", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v29", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v30", ALPHA, ZERO)                                                \
    MMT4D_FP16_NEG_SLOPE_ONE("v31", ALPHA, ZERO)

#define MMT4D_FP16_PRELU_M16N32_IMPL(ALPHA, ZERO, N, TMP_VL)                                    \
    MMT4D_FP16_NEG_SLOPE_M16N32_IMPL(ALPHA, ZERO, N, TMP_VL)

#define MMT4D_FP16_PRELU_M16N32                                                                 \
    MMT4D_FP16_PRELU_M16N32_IMPL(_ALPHA, _ZERO, _N, _TMP_VL)

#define MMT4D_FP16_LEAKYRELU_M16N32_IMPL(ALPHA, ZERO, N, TMP_VL)                                \
    MMT4D_FP16_NEG_SLOPE_M16N32_IMPL(ALPHA, ZERO, N, TMP_VL)

#define MMT4D_FP16_LEAKYRELU_M16N32                                                             \
    MMT4D_FP16_LEAKYRELU_M16N32_IMPL(_ALPHA, _ZERO, _N, _TMP_VL)

/* Postprocess with FP32 bias, scalar FP32 PReLU, and minmax clip */
#define MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_PRELU_MINMAX_IMPL(BIAS, N, M, TMP_VL, TMP_KC)      \
    "vsetvli            " TMP_VL ", zero, e32, m1               \n\t"                           \
    MMT4D_FP16_UNPACK_M16N32                                                                    \
    "beq                " BIAS ", zero, PRELU%=                 \n\t"                           \
    "vsetvli            " TMP_VL ", " N ", e32, m1              \n\t"                           \
    "vle32.v            v0, (" BIAS ")                          \n\t"                           \
    MMT4D_FP16_ADD_BIAS_M16N32_IMPL(BIAS)                                                       \
    "PRELU%=:                                                   \n\t"                           \
    MMT4D_FP16_PRELU_M16N32                                                                     \
    "vsetvli            " TMP_VL ", " N ", e16, mf2             \n\t"                           \
    "srli               " TMP_KC ", " M ", 4                    \n\t"                           \
    MMT4D_FP16_CONVERT_M16N32                                                                   \
    MMT4D_FP16_MINMAX_M16N32_IMPL(_MIN, _MAX)

#define MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_PRELU_MINMAX                                       \
    MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_PRELU_MINMAX_IMPL(_BIAS, _N, _M, _TMP_VL, _TMP_KC)

/* Postprocess with FP32 bias, scalar FP32 LeakyRelu, and minmax clip */
#define MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_LEAKYRELU_MINMAX_IMPL(BIAS, N, M, TMP_VL, TMP_KC)  \
    "vsetvli            " TMP_VL ", zero, e32, m1               \n\t"                           \
    MMT4D_FP16_UNPACK_M16N32                                                                    \
    "beq                " BIAS ", zero, LEAKYRELU%=             \n\t"                           \
    "vsetvli            " TMP_VL ", " N ", e32, m1              \n\t"                           \
    "vle32.v            v0, (" BIAS ")                          \n\t"                           \
    MMT4D_FP16_ADD_BIAS_M16N32_IMPL(BIAS)                                                       \
    "LEAKYRELU%=:                                               \n\t"                           \
    MMT4D_FP16_LEAKYRELU_M16N32                                                                 \
    "vsetvli            " TMP_VL ", " N ", e16, mf2             \n\t"                           \
    "srli               " TMP_KC ", " M ", 4                    \n\t"                           \
    MMT4D_FP16_CONVERT_M16N32                                                                   \
    MMT4D_FP16_MINMAX_M16N32_IMPL(_MIN, _MAX)

#define MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_LEAKYRELU_MINMAX                                   \
    MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_LEAKYRELU_MINMAX_IMPL(_BIAS, _N, _M, _TMP_VL, _TMP_KC)

/* Postprocess with FP16 bias and minmax clip (HP = half precision bias) */
#define MMT4D_FP16_M16N32K8_POSTPROCESS_HP_BIAS_MINMAX_IMPL(BIAS, N, M, TMP_VL, TMP_KC)         \
    "vsetvli            " TMP_VL ", zero, e32, m1               \n\t"                           \
    MMT4D_FP16_UNPACK_M16N32                                                                    \
    "vsetvli            " TMP_VL ", " N ", e16, mf2             \n\t"                           \
    "srli               " TMP_KC ", " M ", 4                    \n\t"                           \
    /* Convert FP32 accumulators to FP16 first */                                               \
    MMT4D_FP16_CONVERT_M16N32                                                                   \
    /* Check if bias is null */                                                                 \
    "beq                " BIAS ", zero, MINMAX%=                \n\t"                           \
    /* Load FP16 bias vector */                                                                 \
    "vsetvli            " TMP_VL ", " N ", e16, mf2             \n\t"                           \
    "vle16.v            v0, (" BIAS ")                          \n\t"                           \
    MMT4D_FP16_ADD_BIAS_M16N32_IMPL(BIAS)                                                       \
    "MINMAX%=:                                                  \n\t"                           \
    MMT4D_FP16_MINMAX_M16N32_IMPL(_MIN, _MAX)

#define MMT4D_FP16_M16N32K8_POSTPROCESS_HP_BIAS_MINMAX                                          \
    MMT4D_FP16_M16N32K8_POSTPROCESS_HP_BIAS_MINMAX_IMPL(_BIAS, _N, _M, _TMP_VL, _TMP_KC)

/* Postprocess for none epilogue (no bias, no clip) */
#define MMT4D_FP16_M16N32K8_POSTPROCESS_NONE_IMPL(N, M, TMP_VL, TMP_KC)                         \
    "vsetvli            " TMP_VL ", zero, e32, m1               \n\t"                           \
    MMT4D_FP16_UNPACK_M16N32                                                                    \
    "vsetvli            " TMP_VL ", " N ", e32, m1              \n\t"                           \
    "CLIP%=:                                                    \n\t"                           \
    "vsetvli            " TMP_VL ", " N ", e16, mf2             \n\t"                           \
    "srli               " TMP_KC ", " M ", 4                    \n\t"                           \
    MMT4D_FP16_CONVERT_M16N32

#define MMT4D_FP16_M16N32K8_POSTPROCESS_NONE                                                    \
    MMT4D_FP16_M16N32K8_POSTPROCESS_NONE_IMPL(_N, _M, _TMP_VL, _TMP_KC)

#define MMT4D_FP16_MUL_SCALAR_M16N32_IMPL(FSCALAR, N, TMP_VL)                                   \
    "vsetvli            " TMP_VL ", " N ", e16, mf2             \n\t"                           \
    "vfmul.vf           v16, v16, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v17, v17, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v18, v18, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v19, v19, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v20, v20, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v21, v21, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v22, v22, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v23, v23, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v24, v24, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v25, v25, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v26, v26, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v27, v27, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v28, v28, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v29, v29, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v30, v30, " FSCALAR "                   \n\t"                           \
    "vfmul.vf           v31, v31, " FSCALAR "                   \n\t"
#define MMT4D_FP16_M16N32K8_POSTPROCESS_MULSCALAR                                               \
    MMT4D_FP16_M16N32K8_POSTPROCESS_NONE_IMPL(_N, _M, _TMP_VL, _TMP_KC) \
MMT4D_FP16_MUL_SCALAR_M16N32_IMPL(_FSCALAR, _N,  _TMP_VL)

/* ============================================================================
 * Store Stage: Save results to memory with M bounds checking
 * ============================================================================
 */

/* Store output with M bounds check */
#define MMT4D_FP16_M16N32K8_STORE_IMPL(C, CS, M, TMP_KC)                                        \
    "bnez               " TMP_KC ", STORE_M16%=                 \n\t"                           \
    MMT4D_FP16_SAVING_LT16_IMPL(C, CS, M)                                                       \
    "jal                x0, END%=                               \n\t"                           \
    "STORE_M16%=:                                               \n\t"                           \
    MMT4D_FP16_SAVING_M16_IMPL(C, CS)                                                           \
    "END%=:                                                     \n\t"

#define MMT4D_FP16_M16N32K8_STORE                                                               \
    MMT4D_FP16_M16N32K8_STORE_IMPL(_C, _CS, _M, _TMP_KC)

/* ============================================================================
 * Preprocess Stage: Initialize pointers and load first tiles
 * ============================================================================
 * Registers used (read):   A, B
 * Registers used (write):  A0, A1, B0, B1, B2, B3, TMP_VL
 * Vector registers used:   v0-v5 (A tiles), v8-v14 (B tiles)
 */
#define MMT4D_FP16_PRELOAD_M16N32_IMPL(A, A0, A1, B, B0, B1, B2, B3, TMP_VL)                    \
    /* Load first A tile: v0, v1 from A[0:8] and A[8:16] */                                     \
    "vle16.v            v0, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v1, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
                                                                                                \
    /* Load second A tile: v2, v3 */                                                            \
    "vle16.v            v2, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v3, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
                                                                                                \
    /* Load third A tile: v4, v5 */                                                             \
    "vle16.v            v4, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v5, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
                                                                                                \
    /* Load first B tile: v8, v9, v10, v11 for 4 columns */                                     \
    "vle16.v            v8, (" B0 ")                            \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "vle16.v            v9, (" B1 ")                            \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "vle16.v            v10, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"                           \
    "vle16.v            v11, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
                                                                                                \
    /* Load second B tile: v12, v13, v14 (v15 loaded in compute) */                             \
    "vle16.v            v12, (" B0 ")                           \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "vle16.v            v13, (" B1 ")                           \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "vle16.v            v14, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"

#define MMT4D_FP16_PRELOAD_M16N32                                                               \
    MMT4D_FP16_PRELOAD_M16N32_IMPL(_A, _A0, _A1, _B, _B0, _B1, _B2, _B3, _TMP_VL)

/* ============================================================================
 * Compute Stage: Main computation loops with software pipelining
 * ============================================================================
 * These macros implement the matrix multiply-accumulate operations.
 * Each M1-M4 macro computes one K iteration and preloads next data.
 * E2-E4 macros are for the epilogue (last iteration, no preload).
 *
 * Vector registers used:
 * - v0-v7:   A tiles (activations)
 * - v8-v15:  B tiles (weights)
 * - v16-v31: C accumulators (FP32, widened from FP16)
 */

/* Compute macro M1: Process A[v0,v1] x B[v8-v11], preload next A[v6,v7] and B[v15,v8-v10] */
#define MMT4D_FP16_COMP_M16N32_M1_IMPL(A0, A1, B0, B1, B2, B3)                                  \
    /* Load next A tile for pipelining */                                                       \
    "vle16.v            v6, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v7, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
                                                                                                \
    /* smt.vfwmadot: v16 += v0 * v8 (widening FP16->FP32) */                                    \
    "smt.vfwmadot       v16, v0, v8                             \n\t"                           \
    "vle16.v            v15, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v24, v1, v8                             \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v18, v0, v9                             \n\t"                           \
    "vle16.v            v8, (" B0 ")                            \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v26, v1, v9                             \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v20, v0, v10                            \n\t"                           \
    "vle16.v            v9, (" B1 ")                            \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v28, v1, v10                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v22, v0, v11                            \n\t"                           \
    "vle16.v            v10, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v30, v1, v11                            \n\t"

#define MMT4D_FP16_COMP_M16N32_M1                                                               \
    MMT4D_FP16_COMP_M16N32_M1_IMPL(_A0, _A1, _B0, _B1, _B2, _B3)

/* Compute macro M2: Process A[v2,v3] x B[v12-v15], preload next A[v0,v1] and B[v11-v14] */
#define MMT4D_FP16_COMP_M16N32_M2_IMPL(A0, A1, B0, B1, B2, B3)                                  \
    /* Load next A tile for pipelining */                                                       \
    "vle16.v            v0, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v1, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v16, v2, v12                            \n\t"                           \
    "vle16.v            v11, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v24, v3, v12                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v18, v2, v13                            \n\t"                           \
    "vle16.v            v12, (" B0 ")                           \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v26, v3, v13                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v20, v2, v14                            \n\t"                           \
    "vle16.v            v13, (" B1 ")                           \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v28, v3, v14                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v22, v2, v15                            \n\t"                           \
    "vle16.v            v14, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v30, v3, v15                            \n\t"

#define MMT4D_FP16_COMP_M16N32_M2                                                               \
    MMT4D_FP16_COMP_M16N32_M2_IMPL(_A0, _A1, _B0, _B1, _B2, _B3)

/* Compute macro M3: Process A[v4,v5] x B[v8-v11], preload next A[v2,v3] and B[v15,v8-v10] */
#define MMT4D_FP16_COMP_M16N32_M3_IMPL(A0, A1, B0, B1, B2, B3)                                  \
    /* Load next A tile for pipelining */                                                       \
    "vle16.v            v2, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v3, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v16, v4, v8                             \n\t"                           \
    "vle16.v            v15, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v24, v5, v8                             \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v18, v4, v9                             \n\t"                           \
    "vle16.v            v8, (" B0 ")                            \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v26, v5, v9                             \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v20, v4, v10                            \n\t"                           \
    "vle16.v            v9, (" B1 ")                            \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v28, v5, v10                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v22, v4, v11                            \n\t"                           \
    "vle16.v            v10, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v30, v5, v11                            \n\t"

#define MMT4D_FP16_COMP_M16N32_M3                                                               \
    MMT4D_FP16_COMP_M16N32_M3_IMPL(_A0, _A1, _B0, _B1, _B2, _B3)

/* Compute macro M4: Process A[v6,v7] x B[v12-v15], preload next A[v4,v5] and B[v11-v14] */
#define MMT4D_FP16_COMP_M16N32_M4_IMPL(A0, A1, B0, B1, B2, B3)                                  \
    /* Load next A tile for pipelining */                                                       \
    "vle16.v            v4, (" A0 ")                            \n\t"                           \
    "addi               " A0 ", " A0 ", 16*8*2                  \n\t"                           \
    "vle16.v            v5, (" A1 ")                            \n\t"                           \
    "addi               " A1 ", " A1 ", 16*8*2                  \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v16, v6, v12                            \n\t"                           \
    "vle16.v            v11, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v24, v7, v12                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v18, v6, v13                            \n\t"                           \
    "vle16.v            v12, (" B0 ")                           \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v26, v7, v13                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v20, v6, v14                            \n\t"                           \
    "vle16.v            v13, (" B1 ")                           \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v28, v7, v14                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v22, v6, v15                            \n\t"                           \
    "vle16.v            v14, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v30, v7, v15                            \n\t"

#define MMT4D_FP16_COMP_M16N32_M4                                                               \
    MMT4D_FP16_COMP_M16N32_M4_IMPL(_A0, _A1, _B0, _B1, _B2, _B3)

/* Compute macro E2: Epilogue version of M2 (no next A preload, only B preload) */
#define MMT4D_FP16_COMP_M16N32_E2_IMPL(B0, B1, B2, B3)                                          \
    "smt.vfwmadot       v16, v2, v12                            \n\t"                           \
    "vle16.v            v11, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v24, v3, v12                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v18, v2, v13                            \n\t"                           \
    "vle16.v            v12, (" B0 ")                           \n\t"                           \
    "addi               " B0 ", " B0 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v26, v3, v13                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v20, v2, v14                            \n\t"                           \
    "vle16.v            v13, (" B1 ")                           \n\t"                           \
    "addi               " B1 ", " B1 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v28, v3, v14                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v22, v2, v15                            \n\t"                           \
    "vle16.v            v14, (" B2 ")                           \n\t"                           \
    "addi               " B2 ", " B2 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v30, v3, v15                            \n\t"

#define MMT4D_FP16_COMP_M16N32_E2                                                               \
    MMT4D_FP16_COMP_M16N32_E2_IMPL(_B0, _B1, _B2, _B3)

/* Compute macro E3: Epilogue version of M3 (only B[v15] preload) */
#define MMT4D_FP16_COMP_M16N32_E3_IMPL(B3)                                                      \
    "smt.vfwmadot       v16, v4, v8                             \n\t"                           \
    "vle16.v            v15, (" B3 ")                           \n\t"                           \
    "addi               " B3 ", " B3 ", 32*8*2                  \n\t"                           \
    "smt.vfwmadot       v24, v5, v8                             \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v18, v4, v9                             \n\t"                           \
    "smt.vfwmadot       v26, v5, v9                             \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v20, v4, v10                            \n\t"                           \
    "smt.vfwmadot       v28, v5, v10                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v22, v4, v11                            \n\t"                           \
    "smt.vfwmadot       v30, v5, v11                            \n\t"

#define MMT4D_FP16_COMP_M16N32_E3                                                               \
    MMT4D_FP16_COMP_M16N32_E3_IMPL(_B3)

/* Compute macro E4: Final epilogue (no preload at all) */
#define MMT4D_FP16_COMP_M16N32_E4                                                               \
    "smt.vfwmadot       v16, v6, v12                            \n\t"                           \
    "smt.vfwmadot       v24, v7, v12                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v18, v6, v13                            \n\t"                           \
    "smt.vfwmadot       v26, v7, v13                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v20, v6, v14                            \n\t"                           \
    "smt.vfwmadot       v28, v7, v14                            \n\t"                           \
                                                                                                \
    "smt.vfwmadot       v22, v6, v15                            \n\t"                           \
    "smt.vfwmadot       v30, v7, v15                            \n\t"

/* ============================================================================
 * Post-process Stage: Unpack, add bias, convert, and clip
 * ============================================================================
 */

/* Unpack: Reorganize accumulator registers from compute layout to output layout */
#define MMT4D_FP16_UNPACK_M16N32                                                                \
    /* First level pack: group adjacent accumulators */                                         \
    "smt.vpack.vv       v0, v16, v18, 2                         \n\t"                           \
    "smt.vpack.vv       v2, v20, v22, 2                         \n\t"                           \
                                                                                                \
    "smt.vpack.vv       v4, v17, v19, 2                         \n\t"                           \
    "smt.vpack.vv       v6, v21, v23, 2                         \n\t"                           \
                                                                                                \
    "smt.vpack.vv       v8, v24, v26, 2                         \n\t"                           \
    "smt.vpack.vv       v10, v28, v30, 2                        \n\t"                           \
                                                                                                \
    "smt.vpack.vv       v12, v25, v27, 2                        \n\t"                           \
    "smt.vpack.vv       v14, v29, v31, 2                        \n\t"                           \
                                                                                                \
    /* Second level pack: final layout */                                                       \
    "smt.vpack.vv       v16, v0, v2, 3                          \n\t"                           \
    "smt.vpack.vv       v18, v1, v3, 3                          \n\t"                           \
                                                                                                \
    "smt.vpack.vv       v20, v4, v6, 3                          \n\t"                           \
    "smt.vpack.vv       v22, v5, v7, 3                          \n\t"                           \
                                                                                                \
    "smt.vpack.vv       v24, v8, v10, 3                         \n\t"                           \
    "smt.vpack.vv       v26, v9, v11, 3                         \n\t"                           \
                                                                                                \
    "smt.vpack.vv       v28, v12, v14, 3                        \n\t"                           \
    "smt.vpack.vv       v30, v13, v15, 3                        \n\t"

/* Add bias: Add FP32 bias vector to all accumulator rows */
#define MMT4D_FP16_ADD_BIAS_M16N32_IMPL(BIAS)                                                   \
    /* v0 contains the bias vector loaded before calling this macro */                          \
    "vfadd.vv           v16, v16, v0                            \n\t"                           \
    "vfadd.vv           v17, v17, v0                            \n\t"                           \
    "vfadd.vv           v18, v18, v0                            \n\t"                           \
    "vfadd.vv           v19, v19, v0                            \n\t"                           \
    "vfadd.vv           v20, v20, v0                            \n\t"                           \
    "vfadd.vv           v21, v21, v0                            \n\t"                           \
    "vfadd.vv           v22, v22, v0                            \n\t"                           \
    "vfadd.vv           v23, v23, v0                            \n\t"                           \
    "vfadd.vv           v24, v24, v0                            \n\t"                           \
    "vfadd.vv           v25, v25, v0                            \n\t"                           \
    "vfadd.vv           v26, v26, v0                            \n\t"                           \
    "vfadd.vv           v27, v27, v0                            \n\t"                           \
    "vfadd.vv           v28, v28, v0                            \n\t"                           \
    "vfadd.vv           v29, v29, v0                            \n\t"                           \
    "vfadd.vv           v30, v30, v0                            \n\t"                           \
    "vfadd.vv           v31, v31, v0                            \n\t"

#define MMT4D_FP16_ADD_BIAS_M16N32                                                              \
    MMT4D_FP16_ADD_BIAS_M16N32_IMPL(_BIAS)

/* Convert: Narrow FP32 accumulators to FP16 output */
#define MMT4D_FP16_CONVERT_M16N32                                                               \
    "vfncvt.f.f.w       v16, v16                                \n\t"                           \
    "vfncvt.f.f.w       v17, v17                                \n\t"                           \
    "vfncvt.f.f.w       v18, v18                                \n\t"                           \
    "vfncvt.f.f.w       v19, v19                                \n\t"                           \
    "vfncvt.f.f.w       v20, v20                                \n\t"                           \
    "vfncvt.f.f.w       v21, v21                                \n\t"                           \
    "vfncvt.f.f.w       v22, v22                                \n\t"                           \
    "vfncvt.f.f.w       v23, v23                                \n\t"                           \
    "vfncvt.f.f.w       v24, v24                                \n\t"                           \
    "vfncvt.f.f.w       v25, v25                                \n\t"                           \
    "vfncvt.f.f.w       v26, v26                                \n\t"                           \
    "vfncvt.f.f.w       v27, v27                                \n\t"                           \
    "vfncvt.f.f.w       v28, v28                                \n\t"                           \
    "vfncvt.f.f.w       v29, v29                                \n\t"                           \
    "vfncvt.f.f.w       v30, v30                                \n\t"                           \
    "vfncvt.f.f.w       v31, v31                                \n\t"

/* MinMax clip: Clamp FP16 values to [MIN, MAX] range */
#define MMT4D_FP16_MINMAX_M16N32_IMPL(MIN, MAX)                                                 \
    /* First apply max clipping */                                                              \
    "vfmin.vf           v16, v16, " MAX "                       \n\t"                           \
    "vfmin.vf           v17, v17, " MAX "                       \n\t"                           \
    "vfmin.vf           v18, v18, " MAX "                       \n\t"                           \
    "vfmin.vf           v19, v19, " MAX "                       \n\t"                           \
    "vfmin.vf           v20, v20, " MAX "                       \n\t"                           \
    "vfmin.vf           v21, v21, " MAX "                       \n\t"                           \
    "vfmin.vf           v22, v22, " MAX "                       \n\t"                           \
    "vfmin.vf           v23, v23, " MAX "                       \n\t"                           \
    "vfmin.vf           v24, v24, " MAX "                       \n\t"                           \
    "vfmin.vf           v25, v25, " MAX "                       \n\t"                           \
    "vfmin.vf           v26, v26, " MAX "                       \n\t"                           \
    "vfmin.vf           v27, v27, " MAX "                       \n\t"                           \
    "vfmin.vf           v28, v28, " MAX "                       \n\t"                           \
    "vfmin.vf           v29, v29, " MAX "                       \n\t"                           \
    "vfmin.vf           v30, v30, " MAX "                       \n\t"                           \
    "vfmin.vf           v31, v31, " MAX "                       \n\t"                           \
                                                                                                \
    /* Then apply min clipping */                                                               \
    "vfmax.vf           v16, v16, " MIN "                       \n\t"                           \
    "vfmax.vf           v17, v17, " MIN "                       \n\t"                           \
    "vfmax.vf           v18, v18, " MIN "                       \n\t"                           \
    "vfmax.vf           v19, v19, " MIN "                       \n\t"                           \
    "vfmax.vf           v20, v20, " MIN "                       \n\t"                           \
    "vfmax.vf           v21, v21, " MIN "                       \n\t"                           \
    "vfmax.vf           v22, v22, " MIN "                       \n\t"                           \
    "vfmax.vf           v23, v23, " MIN "                       \n\t"                           \
    "vfmax.vf           v24, v24, " MIN "                       \n\t"                           \
    "vfmax.vf           v25, v25, " MIN "                       \n\t"                           \
    "vfmax.vf           v26, v26, " MIN "                       \n\t"                           \
    "vfmax.vf           v27, v27, " MIN "                       \n\t"                           \
    "vfmax.vf           v28, v28, " MIN "                       \n\t"                           \
    "vfmax.vf           v29, v29, " MIN "                       \n\t"                           \
    "vfmax.vf           v30, v30, " MIN "                       \n\t"                           \
    "vfmax.vf           v31, v31, " MIN "                       \n\t"

#define MMT4D_FP16_MINMAX_M16N32                                                                \
    MMT4D_FP16_MINMAX_M16N32_IMPL(_MIN, _MAX)

/* ============================================================================
 * Store Stage: Save results to memory
 * ============================================================================
 */

/* Store M16: Store all 16 rows for full M=16 case */
#define MMT4D_FP16_SAVING_M16_IMPL(C, CS)                                                       \
    "vse16.v            v16, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v17, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v18, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v19, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v20, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v21, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v22, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v23, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v24, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v25, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v26, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v27, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v28, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v29, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v30, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "vse16.v            v31, (" C ")                            \n\t"

#define MMT4D_FP16_SAVING_M16                                                                   \
    MMT4D_FP16_SAVING_M16_IMPL(_C, _CS)

/* Store LT16: Store with M < 16, checking bounds on each row */
#define MMT4D_FP16_SAVING_LT16_IMPL(C, CS, M)                                                   \
    "vse16.v            v16, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v17, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v18, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v19, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v20, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v21, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v22, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v23, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v24, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v25, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v26, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v27, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v28, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v29, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v30, (" C ")                            \n\t"                           \
    "add                " C ", " C ", " CS "                    \n\t"                           \
    "addi               " M ", " M ", -1                        \n\t"                           \
    "blez               " M ", END%=                            \n\t"                           \
                                                                                                \
    "vse16.v            v31, (" C ")                            \n\t"                           \
    "jal                x0, END%=                               \n\t"

#define MMT4D_FP16_SAVING_LT16                                                                  \
    MMT4D_FP16_SAVING_LT16_IMPL(_C, _CS, _M)

/* ============================================================================
 * Post-Clip Residual Add: Load FP16 residual and add in FP16 (e16, mf2)
 * ============================================================================
 * Expects vsetvli already configured to (N, e16, mf2), v16..v31 holding
 * clipped FP16 outputs, and TMP_KC == (M >> 4). Preserves TMP_KC == (M >> 4)
 * on exit for the subsequent STORE stage.
 */
#define MMT4D_FP16_RESIDUAL_ADD_M16N32_IMPL(RES, RS, M, TMP_KC, A0)                             \
    "addi               " A0 ", " RES ", 0                      \n\t"                           \
    "bnez               " TMP_KC ", RES_ADD_M16%=               \n\t"                           \
    "addi               " TMP_KC ", " M ", 0                    \n\t"                           \
    "vle16.v            v0, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v16, v16, v0                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v1, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v17, v17, v1                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v2, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v18, v18, v2                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v3, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v19, v19, v3                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v4, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v20, v20, v4                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v5, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v21, v21, v5                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v6, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v22, v22, v6                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v7, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v23, v23, v7                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v8, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v24, v24, v8                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v9, (" A0 ")                            \n\t"                           \
    "vfadd.vv           v25, v25, v9                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v10, (" A0 ")                           \n\t"                           \
    "vfadd.vv           v26, v26, v10                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v11, (" A0 ")                           \n\t"                           \
    "vfadd.vv           v27, v27, v11                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v12, (" A0 ")                           \n\t"                           \
    "vfadd.vv           v28, v28, v12                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v13, (" A0 ")                           \n\t"                           \
    "vfadd.vv           v29, v29, v13                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "addi               " TMP_KC ", " TMP_KC ", -1              \n\t"                           \
    "blez               " TMP_KC ", RES_ADD_LT16_END%=          \n\t"                           \
    "vle16.v            v14, (" A0 ")                           \n\t"                           \
    "vfadd.vv           v30, v30, v14                           \n\t"                           \
    "RES_ADD_LT16_END%=:                                        \n\t"                           \
    "li                 " TMP_KC ", 0                           \n\t"                           \
    "jal                x0, RES_ADD_DONE%=                      \n\t"                           \
    "RES_ADD_M16%=:                                             \n\t"                           \
    "vle16.v            v0, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v1, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v2, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v3, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v4, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v5, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v6, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v7, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v8, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v9, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v10, (" A0 ")                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v11, (" A0 ")                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v12, (" A0 ")                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v13, (" A0 ")                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v14, (" A0 ")                           \n\t"                           \
    "add                " A0 ", " A0 ", " RS "                  \n\t"                           \
    "vle16.v            v15, (" A0 ")                           \n\t"                           \
    "vfadd.vv           v16, v16, v0                            \n\t"                           \
    "vfadd.vv           v17, v17, v1                            \n\t"                           \
    "vfadd.vv           v18, v18, v2                            \n\t"                           \
    "vfadd.vv           v19, v19, v3                            \n\t"                           \
    "vfadd.vv           v20, v20, v4                            \n\t"                           \
    "vfadd.vv           v21, v21, v5                            \n\t"                           \
    "vfadd.vv           v22, v22, v6                            \n\t"                           \
    "vfadd.vv           v23, v23, v7                            \n\t"                           \
    "vfadd.vv           v24, v24, v8                            \n\t"                           \
    "vfadd.vv           v25, v25, v9                            \n\t"                           \
    "vfadd.vv           v26, v26, v10                           \n\t"                           \
    "vfadd.vv           v27, v27, v11                           \n\t"                           \
    "vfadd.vv           v28, v28, v12                           \n\t"                           \
    "vfadd.vv           v29, v29, v13                           \n\t"                           \
    "vfadd.vv           v30, v30, v14                           \n\t"                           \
    "vfadd.vv           v31, v31, v15                           \n\t"                           \
    "RES_ADD_DONE%=:                                            \n\t"

// clang-format on
#endif
