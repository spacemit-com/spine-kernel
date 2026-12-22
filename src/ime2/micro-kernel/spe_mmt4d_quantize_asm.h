// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef MMT4D_QUANTIZE_ASM_IME2
#define MMT4D_QUANTIZE_ASM_IME2

#include "ime2/spe_kernel_asm.h"

// clang-format off

/* ============================================================================
 * Scalar Register Aliases
 * ============================================================================
*/

/* Temporary registers */
#define _TMP_VL     "t0"    // vsetvli VL return / loop temp
#define _TMP1       "t1"    // A sub-pointer / nr temp
#define _TMP_KC     "t2"    // K loop counter / A sub-pointer
#define _TMP3       "t3"    // A sub-pointer / store temp
#define _TMP_MR     "t4"    // M row counter / A sub-pointer
#define _TMP5       "t5"    // Branch constant (16)
#define _TMP6       "t6"    // Branch constant (24)

/* Saved registers – B-matrix sub-pointers / store stride pointers */
#define _B_SUB0     "s1"    // B sub-pointer 0 / store ptr
#define _B_SUB1     "s2"    // B sub-pointer 1 / store ptr
#define _B_SUB2     "s3"    // B sub-pointer 2 / store ptr
#define _B_SUB3     "s4"    // B sub-pointer 3
#define _B_SUB4     "s5"    // B sub-pointer 4
#define _B_SUB5     "s6"    // B sub-pointer 5
#define _B_SUB6     "s7"    // B sub-pointer 6
#define _B_SUB7     "s8"    // B sub-pointer 7

/* Argument registers – A-matrix row pointers / address calc */
#define _A_ROW0     "a1"    // A row 0 pointer / temp addr
#define _A_ROW1     "a2"    // A row 1 pointer / output secondary
#define _A_ROW2     "a3"    // A row 2 pointer
#define _A_ROW3     "a4"    // A row 3 pointer

/* Inline asm parameter aliases */
#define _DIM_MR       "%[mr]"             // M row count
#define _DIM_NR       "%[nr]"             // N column count
#define _OUT_PTR      "%[out]"            // Output pointer
#define _OUT_STRIDE   "%[os0]"            // Output stride
#define _C_ROW_STR    "%[crs]"            // C row stride
#define _MIN_F        "%[min_f]"          // Float min clamp
#define _MAX_F        "%[max_f]"          // Float max clamp
#define _OUT_SCALE    "%[out_scale]"      // Output scale
#define _PRELU_ALPHA  "%[prelu_alpha]"    // PReLU alpha
#define _PRELU_ZERO   "%[prelu_zero]"     // PReLU zero threshold
#define _RHS_SCALE    "%[rhs_out_scale]"  // RHS output scale
#define _LDC          "%[ldc]"            // Leading dimension of C
#define _MIN_VAL      "%[min]"            // Integer/fp16 min
#define _MAX_VAL      "%[max]"            // Integer/fp16 max
#define _SAT_MIN_VAL  "%[sat_min]"        // Final encoded INT8 saturation
#define _SAT_MAX_VAL  "%[sat_max]"
#define _ROWSUM_PTR   "%[rowsum]"         // Row sum pointer
#define _ZP_VAL       "%[zp]"             // Zero point
#define _IN_B         "%[b]"              // B matrix base pointer
#define _BIAS_PTR     "%[bias]"           // Bias pointer
#define _IN_A         "%[a]"              // A matrix base pointer
#define _DIM_KC       "%[kc]"             // K count
#define _OUT_ZP       "%[out_zp]"         // Output zero point
#define _IN_ZP        "%[in_zp]"          // Input zero point
#define _IN_SCALE     "%[in_scale]"       // Input scale
#define _TAIL_ZP      "%[tail_zp]"        // Tail zero point
#define _SCALE_PTR    "%[scale]"          // Scale pointer
#define _DIM_K        "%[k]"              // K dimension
#define _COL_SUM      "%[col_sum]"        // Column sum pointer

#define MMT4D_QUANTIZE_M32N32K16_PRELOAD_T                              \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "vle8.v           v4, (" _A_ROW3 ")                           \n\t" \
    "addi             " _A_ROW3 ", " _A_ROW3 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v11, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M32N32K16_PRELOAD                                \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "vle8.v           v4, (" _A_ROW3 ")                           \n\t" \
    "addi             " _A_ROW3 ", " _A_ROW3 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v15, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vle8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vle8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vle8.v           v8, (" _B_SUB3 ")                           \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M32N32K16_M1                                     \
    "smt.vmadot.hp    v16, v14, v15, v0, 0, i8                    \n\t" \
    "vle8.v           v5, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v14, v9, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v14, v10, v0, 2, i8                    \n\t" \
    "vle8.v           v12, (" _B_SUB1 ")                          \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v14, v8, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v2, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v13, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v2, v9, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v2, v10, v0, 2, i8                     \n\t" \
    "vle8.v           v14, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v2, v8, v0, 3, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v3, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v6, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v3, v9, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v3, v10, v0, 2, i8                     \n\t" \
    "vle8.v           v11, (" _A_ROW2 ")                          \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v3, v8, v0, 3, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v28, v4, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW3 ")                           \n\t" \
    "addi             " _A_ROW3 ", " _A_ROW3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v29, v4, v9, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v30, v4, v10, v0, 2, i8                     \n\t" \
    "vle8.v           v15, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v31, v4, v8, v0, 3, i8                      \n\t"

#define MMT4D_QUANTIZE_M32N32K16_M2                                     \
    "smt.vmadot.hp    v16, v5, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v3, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v5, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v5, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v5, v14, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v6, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v9, (" _B_SUB2 ")                           \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v6, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v6, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v10, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v6, v14, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v11, v7, v0, 0, i8                     \n\t" \
    "vle8.v           v4, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v11, v12, v0, 1, i8                    \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v11, v13, v0, 2, i8                    \n\t" \
    "vle8.v           v5, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v11, v14, v0, 3, i8                    \n\t" \
                                                                        \
    "smt.vmadot.hp    v28, v2, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v6, (" _A_ROW3 ")                           \n\t" \
    "addi             " _A_ROW3 ", " _A_ROW3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v29, v2, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v30, v2, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v11, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v31, v2, v14, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M32N32K16_M3                                     \
    "smt.vmadot.hp    v16, v3, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v3, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v3, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v3, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v4, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v4, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v4, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v4, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v5, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v3, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v5, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v5, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v4, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v5, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v28, v6, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v5, (" _A_ROW3 ")                           \n\t" \
    "addi             " _A_ROW3 ", " _A_ROW3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v29, v6, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v30, v6, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v15, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v31, v6, v10, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M32N32K16_M4                                     \
    "smt.vmadot.hp    v16, v2, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v2, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v2, v12, v0, 2, i8                     \n\t" \
    "vle8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v2, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v3, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v3, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v3, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v23, v3, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v4, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v4, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v4, v12, v0, 2, i8                     \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v4, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v28, v5, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v4, (" _A_ROW3 ")                           \n\t" \
    "addi             " _A_ROW3 ", " _A_ROW3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v29, v5, v7, v0, 1, i8                      \n\t" \
    "vle8.v           v8, (" _B_SUB3 ")                           \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "smt.vmadot.hp    v30, v5, v12, v0, 2, i8                     \n\t" \
    "vle8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v31, v5, v13, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M32N32K16_E3                                     \
    "smt.vmadot.hp    v16, v3, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v3, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v3, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v3, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v4, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v4, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v4, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v4, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v5, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v5, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v5, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v5, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v28, v6, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v4, (" _A_ROW3 ")                           \n\t" \
    "addi             " _A_ROW3 ", " _A_ROW3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v29, v6, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v30, v6, v9, v0, 2, i8                      \n\t" \
    "smt.vmadot.hp    v31, v6, v10, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M32N32K16_E4                                     \
    "smt.vmadot.hp    v16, v14, v11, v0, 0, i8                    \n\t" \
    "smt.vmadot.hp    v17, v14, v7, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v14, v12, v0, 2, i8                    \n\t" \
    "smt.vmadot.hp    v19, v14, v13, v0, 3, i8                    \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v2, v11, v0, 0, i8                     \n\t" \
    "smt.vmadot.hp    v21, v2, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v2, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v23, v2, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v3, v11, v0, 0, i8                     \n\t" \
    "smt.vmadot.hp    v25, v3, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v3, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v27, v3, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v28, v4, v11, v0, 0, i8                     \n\t" \
    "smt.vmadot.hp    v29, v4, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v30, v4, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v31, v4, v13, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M32N32K16_PRELOAD_T_M16                          \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v11, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M32N32K16_PRELOAD_M16                            \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v8, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vle8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vle8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vle8.v           v11, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M32N32K16_PRELOAD_T_M24                          \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v11, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M32N32K16_PRELOAD_M24                            \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v8, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vle8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vle8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vle8.v           v11, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M16N32K16_M1                                     \
    "smt.vmadot.hp    v16, v14, v8, v0, 0, i8                     \n\t" \
    "vle8.v           v5, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v14, v9, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v14, v10, v0, 2, i8                    \n\t" \
    "vle8.v           v12, (" _B_SUB1 ")                          \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v14, v11, v0, 3, i8                    \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v2, v8, v0, 0, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v2, v9, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v2, v10, v0, 2, i8                     \n\t" \
    "vle8.v           v14, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v2, v11, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v6, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v15, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M16N32K16_M2                                     \
    "smt.vmadot.hp    v16, v5, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v3, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v5, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v5, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v5, v14, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v6, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v9, (" _B_SUB2 ")                           \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v6, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v6, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v10, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v6, v14, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v4, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v11, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M16N32K16_M3                                     \
    "smt.vmadot.hp    v16, v3, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v3, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v3, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v3, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v4, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v4, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v4, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v4, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v3, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v8, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M16N32K16_M4                                     \
    "smt.vmadot.hp    v16, v2, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v2, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v2, v12, v0, 2, i8                     \n\t" \
    "vle8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v2, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v3, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v3, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v3, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v23, v3, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v11, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M16N32K16_E3                                     \
    "smt.vmadot.hp    v16, v3, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v3, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v3, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v3, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v4, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v4, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v4, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v4, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M16N32K16_E4                                     \
    "smt.vmadot.hp    v16, v14, v11, v0, 0, i8                    \n\t" \
    "smt.vmadot.hp    v17, v14, v7, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v14, v12, v0, 2, i8                    \n\t" \
    "smt.vmadot.hp    v19, v14, v13, v0, 3, i8                    \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v2, v11, v0, 0, i8                     \n\t" \
    "smt.vmadot.hp    v21, v2, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v2, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v23, v2, v13, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M24N32K16_M1                                     \
    "smt.vmadot.hp    v16, v14, v8, v0, 0, i8                     \n\t" \
    "vle8.v           v5, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v14, v9, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v14, v10, v0, 2, i8                    \n\t" \
    "vle8.v           v12, (" _B_SUB1 ")                          \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v14, v11, v0, 3, i8                    \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v2, v8, v0, 0, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v2, v9, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v2, v10, v0, 2, i8                     \n\t" \
    "vle8.v           v14, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v2, v11, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v3, v8, v0, 0, i8                      \n\t" \
    "vle8.v           v6, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v3, v9, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v3, v10, v0, 2, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v3, v11, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v15, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M24N32K16_M2                                     \
    "smt.vmadot.hp    v16, v5, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v3, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v5, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v5, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v5, v14, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v6, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v9, (" _B_SUB2 ")                           \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v6, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v6, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v10, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v6, v14, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v2, v7, v0, 0, i8                      \n\t" \
    "vle8.v           v4, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v2, v12, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v2, v13, v0, 2, i8                     \n\t" \
    "vle8.v           v5, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v2, v14, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v11, (" _B_SUB0 ")                          \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M24N32K16_M3                                     \
    "smt.vmadot.hp    v16, v3, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW0 ")                           \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v3, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v3, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v3, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v4, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v4, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v4, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v4, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v5, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v3, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v5, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v5, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v4, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v5, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v8, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M24N32K16_M4                                     \
    "smt.vmadot.hp    v16, v2, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v2, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v2, v12, v0, 2, i8                     \n\t" \
    "vle8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v2, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v3, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v3, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v3, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v23, v3, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v4, v11, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v4, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v4, v12, v0, 2, i8                     \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v4, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "vle8.v           v11, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "vle8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t"

#define MMT4D_QUANTIZE_M24N32K16_E3                                     \
    "smt.vmadot.hp    v16, v3, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v14, (" _A_ROW0 ")                          \n\t" \
    "addi             " _A_ROW0 ", " _A_ROW0 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v17, v3, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v3, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v7, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v19, v3, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v4, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v21, v4, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v4, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v23, v4, v10, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v5, v15, v0, 0, i8                     \n\t" \
    "vle8.v           v2, (" _A_ROW1 ")                           \n\t" \
    "addi             " _A_ROW1 ", " _A_ROW1 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v25, v5, v8, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v5, v9, v0, 2, i8                      \n\t" \
    "vle8.v           v3, (" _A_ROW2 ")                           \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 8*16*4            \n\t" \
    "smt.vmadot.hp    v27, v5, v10, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M24N32K16_E4                                     \
    "smt.vmadot.hp    v16, v14, v11, v0, 0, i8                    \n\t" \
    "smt.vmadot.hp    v17, v14, v7, v0, 1, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v18, v14, v12, v0, 2, i8                    \n\t" \
    "smt.vmadot.hp    v19, v14, v13, v0, 3, i8                    \n\t" \
                                                                        \
    "smt.vmadot.hp    v20, v2, v11, v0, 0, i8                     \n\t" \
    "smt.vmadot.hp    v21, v2, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v22, v2, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v23, v2, v13, v0, 3, i8                     \n\t" \
                                                                        \
    "smt.vmadot.hp    v24, v3, v11, v0, 0, i8                     \n\t" \
    "smt.vmadot.hp    v25, v3, v7, v0, 1, i8                      \n\t" \
                                                                        \
    "smt.vmadot.hp    v26, v3, v12, v0, 2, i8                     \n\t" \
    "smt.vmadot.hp    v27, v3, v13, v0, 3, i8                     \n\t"

#define MMT4D_QUANTIZE_M32N32_VSLIDEDOWN_P0                             \
    "vsetvli          " _TMP_VL ", zero, e64, m1, tu, mu          \n\t" \
    "vslidedown.vi    v0, v16, 4                                  \n\t" \
    "vslidedown.vi    v1, v16, 8                                  \n\t" \
    "vslidedown.vi    v2, v16, 12                                 \n\t" \
    "vslidedown.vi    v3, v17, 4                                  \n\t" \
    "vslidedown.vi    v4, v17, 8                                  \n\t" \
    "vslidedown.vi    v5, v17, 12                                 \n\t" \
    "vslidedown.vi    v6, v18, 4                                  \n\t" \
    "vslidedown.vi    v7, v18, 8                                  \n\t" \
    "vslidedown.vi    v8, v18, 12                                 \n\t" \
    "vslidedown.vi    v9, v19, 4                                  \n\t" \
    "vslidedown.vi    v10, v19, 8                                 \n\t" \
    "vslidedown.vi    v11, v19, 12                                \n\t"

#define MMT4D_QUANTIZE_M32N32_VSLIDEDOWN_P1                             \
    "vsetvli          " _TMP_VL ", zero, e64, m1, tu, mu          \n\t" \
    "vslidedown.vi    v0, v20, 4                                  \n\t" \
    "vslidedown.vi    v1, v20, 8                                  \n\t" \
    "vslidedown.vi    v2, v20, 12                                 \n\t" \
    "vslidedown.vi    v3, v21, 4                                  \n\t" \
    "vslidedown.vi    v4, v21, 8                                  \n\t" \
    "vslidedown.vi    v5, v21, 12                                 \n\t" \
    "vslidedown.vi    v6, v22, 4                                  \n\t" \
    "vslidedown.vi    v7, v22, 8                                  \n\t" \
    "vslidedown.vi    v8, v22, 12                                 \n\t" \
    "vslidedown.vi    v9, v23, 4                                  \n\t" \
    "vslidedown.vi    v10, v23, 8                                 \n\t" \
    "vslidedown.vi    v11, v23, 12                                \n\t"

#define MMT4D_QUANTIZE_M32N32_VSTORE_M16_P0                             \
    "vsetvli          " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu   \n\t" \
    "vse8.v           v16, (" _OUT_PTR ")                         \n\t" \
    "add              " _B_SUB0 ", " _OUT_PTR ", " _C_ROW_STR "   \n\t" \
    "vse8.v           v0, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v1, (" _B_SUB1 ")                           \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v2, (" _B_SUB2 ")                           \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
                                                                        \
    "vse8.v           v17, (" _B_SUB0 ")                          \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v3, (" _B_SUB1 ")                           \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v4, (" _B_SUB2 ")                           \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v5, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
                                                                        \
    "vse8.v           v18, (" _B_SUB1 ")                          \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v6, (" _B_SUB2 ")                           \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
                                                                        \
    "vse8.v           v19, (" _B_SUB2 ")                          \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v9, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v10, (" _B_SUB1 ")                          \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v11, (" _B_SUB2 ")                          \n\t"

#define MMT4D_QUANTIZE_M32N32_VSTORE_M16_P1                             \
    "vsetvli          " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu   \n\t" \
    "vse8.v           v20, (" _A_ROW1 ")                          \n\t" \
    "add              " _B_SUB0 ", " _A_ROW1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v0, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v1, (" _B_SUB1 ")                           \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v2, (" _B_SUB2 ")                           \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
                                                                        \
    "vse8.v           v21, (" _B_SUB0 ")                          \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v3, (" _B_SUB1 ")                           \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v4, (" _B_SUB2 ")                           \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v5, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
                                                                        \
    "vse8.v           v22, (" _B_SUB1 ")                          \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v6, (" _B_SUB2 ")                           \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
                                                                        \
    "vse8.v           v23, (" _B_SUB2 ")                          \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v9, (" _B_SUB0 ")                           \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v10, (" _B_SUB1 ")                          \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "vse8.v           v11, (" _B_SUB2 ")                          \n\t"

// Reconstruct one eight-byte segment per row without reading padded columns.
// a4 is the live row count (at most 16); v8..v15 are already zeroed.
// Scratch: v0/v1, t0/t2/t5/t6/a3. Preserve the M/store state in t4/a2/s1/s2.
#define MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL(dst, column, base, stride)  \
    "addi             " _TMP_KC ", " _DIM_NR ", -" column "      \n\t" \
    "blez             " _TMP_KC ", L_inplace_" dst "_done%=      \n\t" \
    "li               " _TMP5 ", 8                               \n\t" \
    "ble              " _TMP_KC ", " _TMP5 ", L_inplace_" dst "_count%= \n\t" \
    "mv               " _TMP_KC ", " _TMP5 "                     \n\t" \
    "L_inplace_" dst "_count%=:                                   \n\t" \
    "addi             " _A_ROW2 ", " base ", " column "          \n\t" \
    "li               " _TMP6 ", 0                               \n\t" \
    "L_inplace_" dst "_byte%=:                                    \n\t" \
    "vsetvli          " _TMP_VL ", " _A_ROW3 ", e8, mf8, tu, mu  \n\t" \
    "vlse8.v          v0, (" _A_ROW2 "), " stride "              \n\t" \
    "vsetvli          " _TMP_VL ", " _A_ROW3 ", e64, m1, tu, mu  \n\t" \
    "vzext.vf8        v1, v0                                      \n\t" \
    "vsll.vx          v1, v1, " _TMP6 "                           \n\t" \
    "vor.vv           " dst ", " dst ", v1                       \n\t" \
    "addi             " _A_ROW2 ", " _A_ROW2 ", 1                \n\t" \
    "addi             " _TMP6 ", " _TMP6 ", 8                    \n\t" \
    "addi             " _TMP_KC ", " _TMP_KC ", -1               \n\t" \
    "bnez             " _TMP_KC ", L_inplace_" dst "_byte%=      \n\t" \
    "L_inplace_" dst "_done%=:                                    \n\t"

#define MMT4D_QUANTIZE_FUSION_ADD_M32_IMPL(BASE0, BASE1, STRIDE)        \
    "vsetvli          " _TMP_VL ", zero, e8, m8, tu, mu           \n\t" \
    "vmv.v.i          v8, 0                                       \n\t" \
    "li               " _TMP_VL ", 32                             \n\t" \
    "beq              " _DIM_NR ", " _TMP_VL ", L_inplace_full_n%= \n\t" \
    "li               " _A_ROW3 ", 16                             \n\t" \
    "bge              " _DIM_MR ", " _A_ROW3 ", L_inplace_tail_first_count%= \n\t" \
    "mv               " _A_ROW3 ", " _DIM_MR "                    \n\t" \
    "L_inplace_tail_first_count%=:                                \n\t" \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v8", "0", BASE0, STRIDE)       \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v9", "8", BASE0, STRIDE)       \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v10", "16", BASE0, STRIDE)     \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v11", "24", BASE0, STRIDE)     \
    "addi             " _A_ROW3 ", " _DIM_MR ", -16               \n\t" \
    "blez             " _A_ROW3 ", L_inplace_load_done%=           \n\t" \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v12", "0", BASE1, STRIDE)      \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v13", "8", BASE1, STRIDE)      \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v14", "16", BASE1, STRIDE)     \
    MMT4D_QUANTIZE_LOAD_RESIDUAL_N_TAIL("v15", "24", BASE1, STRIDE)     \
    "j                L_inplace_load_done%=                       \n\t" \
    "L_inplace_full_n%=:                                          \n\t" \
    "li               " _TMP_VL ", 16                             \n\t" \
    "bge              " _DIM_MR ", " _TMP_VL ", L_inplace_first_count%= \n\t" \
    "mv               " _TMP_VL ", " _DIM_MR "                    \n\t" \
    "L_inplace_first_count%=:                                     \n\t" \
    "vsetvli          " _TMP_VL ", " _TMP_VL ", e64, m1, tu, mu  \n\t" \
    "vlsseg4e64.v     v8, (" BASE0 "), " STRIDE "                 \n\t" \
    "addi             " _TMP_VL ", " _DIM_MR ", -16             \n\t" \
    "blez             " _TMP_VL ", L_inplace_load_done%=          \n\t" \
    "vsetvli          " _TMP_VL ", " _TMP_VL ", e64, m1, tu, mu  \n\t" \
    "vlsseg4e64.v     v12, (" BASE1 "), " STRIDE "                \n\t" \
    "L_inplace_load_done%=:                                       \n\t" \
    "vsetvli          " _TMP_VL ", zero, e64, m1, tu, mu          \n\t" \
    "smt.vpack.vv     v0, v8, v9, 3                               \n\t" \
    "smt.vpack.vv     v2, v10, v11, 3                             \n\t" \
    "smt.vpack.vv     v4, v12, v13, 3                             \n\t" \
    "smt.vpack.vv     v6, v14, v15, 3                             \n\t" \
    "vmv.v.v          v8, v0                                      \n\t" \
    "vmv.v.v          v10, v1                                     \n\t" \
    "vmv.v.v          v9, v2                                      \n\t" \
    "vmv.v.v          v11, v3                                     \n\t" \
    "vmv.v.v          v12, v4                                     \n\t" \
    "vmv.v.v          v14, v5                                     \n\t" \
    "vmv.v.v          v13, v6                                     \n\t" \
    "vmv.v.v          v15, v7                                     \n\t" \
    "vsetvli          " _TMP_VL ", zero, e8, m4, tu, mu           \n\t" \
    "vfwcvt.f.x.v     v0, v8                                      \n\t" \
    "vfwcvt.f.x.v     v8, v12                                     \n\t" \
                                                                        \
    "vsetvli          " _TMP_VL ", zero, e16, m8, tu, mu          \n\t" \
    "vfmax.vf         v16, v16, " _MIN_VAL "                      \n\t" \
    "vfsub.vf         v0, v0, " _IN_ZP "                          \n\t" \
    "vfmax.vf         v24, v24, " _MIN_VAL "                      \n\t" \
    "vfsub.vf         v8, v8, " _IN_ZP "                          \n\t" \
    "vfmin.vf         v16, v16, " _MAX_VAL "                      \n\t" \
    "vfmul.vf         v0, v0, " _IN_SCALE "                       \n\t" \
    "vfmin.vf         v24, v24, " _MAX_VAL "                      \n\t" \
    "vfmul.vf         v8, v8, " _IN_SCALE "                       \n\t" \
                                                                        \
    "vfadd.vv         v16, v16, v0                                \n\t" \
    "vfadd.vv         v24, v24, v8                                \n\t" \
    "vfmul.vf         v16, v16, " _OUT_SCALE "                    \n\t" \
    "vfmul.vf         v24, v24, " _OUT_SCALE "                    \n\t" \
    "vfadd.vf         v16, v16, " _OUT_ZP "                       \n\t" \
    "vfadd.vf         v24, v24, " _OUT_ZP "                       \n\t" \
    "vfmax.vf         v16, v16, " _SAT_MIN_VAL "                      \n\t" \
    "vfmax.vf         v24, v24, " _SAT_MIN_VAL "                      \n\t" \
    "vfmin.vf         v16, v16, " _SAT_MAX_VAL "                      \n\t" \
    "vfmin.vf         v24, v24, " _SAT_MAX_VAL "                      \n\t" \
    "vsetvli          " _TMP_VL ", zero, e8, m4, tu, mu           \n\t" \
    "vfncvt.x.f.w     v16, v16                                    \n\t" \
    "vfncvt.x.f.w     v20, v24                                    \n\t"

#define MMT4D_QUANTIZE_FUSION_ADD_M32                                   \
    MMT4D_QUANTIZE_FUSION_ADD_M32_IMPL(_OUT_PTR, _A_ROW1, _C_ROW_STR)

#define MMT4D_QUANTIZE_M32N32_STORE_M_LT32                              \
                                                                        \
    MMT4D_QUANTIZE_M32N32_VSLIDEDOWN_P0                                 \
                                                                        \
    "vsetvli          " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu   \n\t" \
    "vse8.v           v16, (" _OUT_PTR ")                         \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _OUT_PTR ", " _C_ROW_STR "   \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v0, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v1, (" _B_SUB1 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v2, (" _B_SUB2 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
                                                                        \
    "vse8.v           v17, (" _B_SUB0 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v3, (" _B_SUB1 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v4, (" _B_SUB2 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v5, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
                                                                        \
    "vse8.v           v18, (" _B_SUB1 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v6, (" _B_SUB2 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
                                                                        \
    "vse8.v           v19, (" _B_SUB2 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v9, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v10, (" _B_SUB1 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v11, (" _B_SUB2 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
                                                                        \
        MMT4D_QUANTIZE_M32N32_VSLIDEDOWN_P1                             \
                                                                        \
    "vsetvli          " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu   \n\t" \
    "vse8.v           v20, (" _A_ROW1 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _A_ROW1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v0, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v1, (" _B_SUB1 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v2, (" _B_SUB2 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
                                                                        \
    "vse8.v           v21, (" _B_SUB0 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v3, (" _B_SUB1 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v4, (" _B_SUB2 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v5, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
                                                                        \
    "vse8.v           v22, (" _B_SUB1 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v6, (" _B_SUB2 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v7, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
                                                                        \
    "vse8.v           v23, (" _B_SUB2 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB0 ", " _B_SUB2 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v9, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v10, (" _B_SUB1 ")                          \n\t" \
    "addi             " _TMP_MR ", " _TMP_MR ", -1                \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _C_ROW_STR "    \n\t" \
    "blez             " _TMP_MR ", QUIT%=                         \n\t" \
    "vse8.v           v11, (" _B_SUB2 ")                          \n\t"

#define MMT4D_QUANTIZE_FUSION_ADD_2xM32N16                              \
    "vsetvli          " _TMP_VL ", x0, e8, m1, tu, mu             \n\t" \
    "vle8.v           v8, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vle8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vle8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "addi             " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vle8.v           v11, (" _B_SUB3 ")                          \n\t" \
    "addi             " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
    "vle8.v           v12, (" _B_SUB0 ")                          \n\t" \
    "vle8.v           v13, (" _B_SUB1 ")                          \n\t" \
    "vle8.v           v14, (" _B_SUB2 ")                          \n\t" \
    "vle8.v           v15, (" _B_SUB3 ")                          \n\t" \
    "vsetvli          " _TMP_VL ", x0, e8, m4, tu, mu             \n\t" \
    "vfwcvt.f.x.v     v0, v8                                      \n\t" \
    "vfwcvt.f.x.v     v8, v12                                     \n\t" \
                                                                        \
    "vsetvli          " _TMP_VL ", x0, e16, m8, tu, mu            \n\t" \
    "vfmax.vf         v16, v16, " _MIN_VAL "                      \n\t" \
    "vfsub.vf         v0, v0, " _IN_ZP "                          \n\t" \
    "vfmax.vf         v24, v24, " _MIN_VAL "                      \n\t" \
    "vfsub.vf         v8, v8, " _IN_ZP "                          \n\t" \
    "vfmin.vf         v16, v16, " _MAX_VAL "                      \n\t" \
    "vfmul.vf         v0, v0, " _IN_SCALE "                       \n\t" \
    "vfmin.vf         v24, v24, " _MAX_VAL "                      \n\t" \
    "vfmul.vf         v8, v8, " _IN_SCALE "                       \n\t" \
                                                                        \
    "vfadd.vv         v16, v16, v0                                \n\t" \
    "vfadd.vv         v24, v24, v8                                \n\t" \
    "vfmul.vf         v16, v16, " _OUT_SCALE "                    \n\t" \
    "vfmul.vf         v24, v24, " _OUT_SCALE "                    \n\t" \
    "vfadd.vf         v16, v16, " _OUT_ZP "                       \n\t" \
    "vfadd.vf         v24, v24, " _OUT_ZP "                       \n\t" \
    "vfmax.vf         v16, v16, " _MIN_VAL "                      \n\t" \
    "vfmax.vf         v24, v24, " _MIN_VAL "                      \n\t" \
    "vfmin.vf         v16, v16, " _MAX_VAL "                      \n\t" \
    "vfmin.vf         v24, v24, " _MAX_VAL "                      \n\t" \
    "vsetvli          " _TMP_VL ", zero, e8, m4, tu, mu           \n\t"

#define MMT4D_QUANTIZE_VSTORE_2xM32N16_REORDER                          \
    "vse8.v           v8, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vse8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vse8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "add              " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vse8.v           v13, (" _B_SUB3 ")                          \n\t" \
    "add              " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "vse8.v           v10, (" _B_SUB0 ")                          \n\t" \
    "vse8.v           v11, (" _B_SUB1 ")                          \n\t" \
    "vse8.v           v14, (" _B_SUB2 ")                          \n\t" \
    "vse8.v           v15, (" _B_SUB3 ")                          \n\t"

#define MMT4D_QUANTIZE_VSTORE_2xM32N16_INORDER                          \
    "vse8.v           v8, (" _B_SUB0 ")                           \n\t" \
    "addi             " _B_SUB0 ", " _B_SUB0 ", 8*16*4            \n\t" \
    "vse8.v           v9, (" _B_SUB1 ")                           \n\t" \
    "addi             " _B_SUB1 ", " _B_SUB1 ", 8*16*4            \n\t" \
    "vse8.v           v10, (" _B_SUB2 ")                          \n\t" \
    "add              " _B_SUB2 ", " _B_SUB2 ", 8*16*4            \n\t" \
    "vse8.v           v11, (" _B_SUB3 ")                          \n\t" \
    "add              " _B_SUB3 ", " _B_SUB3 ", 8*16*4            \n\t" \
                                                                        \
    "vse8.v           v12, (" _B_SUB0 ")                          \n\t" \
    "vse8.v           v13, (" _B_SUB1 ")                          \n\t" \
    "vse8.v           v14, (" _B_SUB2 ")                          \n\t" \
    "vse8.v           v15, (" _B_SUB3 ")                          \n\t"

// NO HP

#define MMT4D_QUANTIZE_X8X8_16x32x16_I                                  \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 4*128                   \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 4*128               \n\t" \
                                                                        \
    "vle32.v        v4, (" _TMP3 ")                               \n\t" \
    "addi           " _TMP3 ", " _TMP3 ", 4*128                   \n\t" \
    "vle32.v        v5, (" _TMP_MR ")                             \n\t" \
    "addi           " _TMP_MR ", " _TMP_MR ", 4*128               \n\t" \
                                                                        \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 8*128               \n\t" \
                                                                        \
    "vle32.v        v12, (" _B_SUB4 ")                            \n\t" \
    "addi           " _B_SUB4 ", " _B_SUB4 ", 8*128               \n\t" \
    "vle32.v        v13, (" _B_SUB5 ")                            \n\t" \
    "addi           " _B_SUB5 ", " _B_SUB5 ", 8*128               \n\t" \
    "vle32.v        v14, (" _B_SUB6 ")                            \n\t" \
    "addi           " _B_SUB6 ", " _B_SUB6 ", 8*128               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadotu    v16, v2, v8, i8                               \n\t" \
    "smt.vmadotu    v18, v3, v8, i8                               \n\t" \
    "smt.vmadotu    v20, v2, v9, i8                               \n\t" \
    "smt.vmadotu    v22, v3, v9, i8                               \n\t" \
    "smt.vmadotu    v24, v2, v10, i8                              \n\t" \
    "smt.vmadotu    v26, v3, v10, i8                              \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "smt.vmadotu    v28, v2, v11, i8                              \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "smt.vmadotu    v30, v3, v11, i8                              \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_16x32x16_M2                                 \
    "smt.vmadotu    v16, v4, v12, i8                              \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadotu    v18, v5, v12, i8                              \n\t" \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 4*128                   \n\t" \
    "smt.vmadotu    v20, v4, v13, i8                              \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 4*128               \n\t" \
    "smt.vmadotu    v22, v5, v13, i8                              \n\t" \
    "vle32.v        v6, (" _TMP3 ")                               \n\t" \
    "addi           " _TMP3 ", " _TMP3 ", 4*128                   \n\t" \
    "smt.vmadotu    v24, v4, v14, i8                              \n\t" \
    "vle32.v        v7, (" _TMP_MR ")                             \n\t" \
    "addi           " _TMP_MR ", " _TMP_MR ", 4*128               \n\t" \
                                                                        \
    "smt.vmadotu    v26, v5, v14, i8                              \n\t" \
    "vle32.v        v12, (" _B_SUB4 ")                            \n\t" \
    "addi           " _B_SUB4 ", " _B_SUB4 ", 8*128               \n\t" \
    "smt.vmadotu    v28, v4, v15, i8                              \n\t" \
    "vle32.v        v13, (" _B_SUB5 ")                            \n\t" \
    "addi           " _B_SUB5 ", " _B_SUB5 ", 8*128               \n\t" \
    "smt.vmadotu    v30, v5, v15, i8                              \n\t" \
    "vle32.v        v14, (" _B_SUB6 ")                            \n\t" \
    "addi           " _B_SUB6 ", " _B_SUB6 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_16x32x16_M3                                 \
    "smt.vmadotu    v16, v2, v8, i8                               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadotu    v18, v3, v8, i8                               \n\t" \
    "smt.vmadotu    v20, v2, v9, i8                               \n\t" \
    "smt.vmadotu    v22, v3, v9, i8                               \n\t" \
    "smt.vmadotu    v24, v2, v10, i8                              \n\t" \
                                                                        \
    "smt.vmadotu    v26, v3, v10, i8                              \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "smt.vmadotu    v28, v2, v11, i8                              \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "smt.vmadotu    v30, v3, v11, i8                              \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_16x32x16_M4                                 \
    "smt.vmadotu    v16, v6, v12, i8                              \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadotu    v18, v7, v12, i8                              \n\t" \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 4*128                   \n\t" \
    "smt.vmadotu    v20, v6, v13, i8                              \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 4*128               \n\t" \
    "smt.vmadotu    v22, v7, v13, i8                              \n\t" \
    "vle32.v        v4, (" _TMP3 ")                               \n\t" \
    "addi           " _TMP3 ", " _TMP3 ", 4*128                   \n\t" \
    "smt.vmadotu    v24, v6, v14, i8                              \n\t" \
    "vle32.v        v5, (" _TMP_MR ")                             \n\t" \
    "addi           " _TMP_MR ", " _TMP_MR ", 4*128               \n\t" \
                                                                        \
    "smt.vmadotu    v26, v7, v14, i8                              \n\t" \
    "vle32.v        v12, (" _B_SUB4 ")                            \n\t" \
    "addi           " _B_SUB4 ", " _B_SUB4 ", 8*128               \n\t" \
    "smt.vmadotu    v28, v6, v15, i8                              \n\t" \
    "vle32.v        v13, (" _B_SUB5 ")                            \n\t" \
    "addi           " _B_SUB5 ", " _B_SUB5 ", 8*128               \n\t" \
    "smt.vmadotu    v30, v7, v15, i8                              \n\t" \
    "vle32.v        v14, (" _B_SUB6 ")                            \n\t" \
    "addi           " _B_SUB6 ", " _B_SUB6 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_16x32x16_M1                                 \
    "smt.vmadotu    v16, v2, v8, i8                               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadotu    v18, v3, v8, i8                               \n\t" \
    "smt.vmadotu    v20, v2, v9, i8                               \n\t" \
    "smt.vmadotu    v22, v3, v9, i8                               \n\t" \
    "smt.vmadotu    v24, v2, v10, i8                              \n\t" \
    "smt.vmadotu    v26, v3, v10, i8                              \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "smt.vmadotu    v28, v2, v11, i8                              \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "smt.vmadotu    v30, v3, v11, i8                              \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_16x32x16_E3                                 \
    "smt.vmadotu    v16, v2, v8, i8                               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
    "smt.vmadotu    v18, v3, v8, i8                               \n\t" \
    "smt.vmadotu    v20, v2, v9, i8                               \n\t" \
    "smt.vmadotu    v22, v3, v9, i8                               \n\t" \
    "smt.vmadotu    v24, v2, v10, i8                              \n\t" \
    "smt.vmadotu    v26, v3, v10, i8                              \n\t" \
    "smt.vmadotu    v28, v2, v11, i8                              \n\t" \
    "smt.vmadotu    v30, v3, v11, i8                              \n\t"

#define MMT4D_QUANTIZE_X8X8_16x32x16_E4                                 \
    "smt.vmadotu    v16, v6, v12, i8                              \n\t" \
    "smt.vmadotu    v18, v7, v12, i8                              \n\t" \
    "smt.vmadotu    v20, v6, v13, i8                              \n\t" \
    "smt.vmadotu    v22, v7, v13, i8                              \n\t" \
    "smt.vmadotu    v24, v6, v14, i8                              \n\t" \
    "smt.vmadotu    v26, v7, v14, i8                              \n\t" \
    "smt.vmadotu    v28, v6, v15, i8                              \n\t" \
    "smt.vmadotu    v30, v7, v15, i8                              \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_I                                 \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 4*128                   \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 4*128               \n\t" \
                                                                        \
    "vle32.v        v4, (" _TMP3 ")                               \n\t" \
    "addi           " _TMP3 ", " _TMP3 ", 4*128                   \n\t" \
    "vle32.v        v5, (" _TMP_MR ")                             \n\t" \
    "addi           " _TMP_MR ", " _TMP_MR ", 4*128               \n\t" \
                                                                        \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 8*128               \n\t" \
                                                                        \
    "vle32.v        v12, (" _B_SUB4 ")                            \n\t" \
    "addi           " _B_SUB4 ", " _B_SUB4 ", 8*128               \n\t" \
    "vle32.v        v13, (" _B_SUB5 ")                            \n\t" \
    "addi           " _B_SUB5 ", " _B_SUB5 ", 8*128               \n\t" \
    "vle32.v        v14, (" _B_SUB6 ")                            \n\t" \
    "addi           " _B_SUB6 ", " _B_SUB6 ", 8*128               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadot     v16, v2, v8, i8                               \n\t" \
    "smt.vmadot     v18, v2, v9, i8                               \n\t" \
    "smt.vmadot     v20, v2, v10, i8                              \n\t" \
    "smt.vmadot     v22, v2, v11, i8                              \n\t" \
    "smt.vmadot     v24, v3, v8, i8                               \n\t" \
    "smt.vmadot     v26, v3, v9, i8                               \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "smt.vmadot     v28, v3, v10, i8                              \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "smt.vmadot     v30, v3, v11, i8                              \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_M2                                \
    "smt.vmadot     v16, v4, v12, i8                              \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadot     v18, v4, v13, i8                              \n\t" \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 4*128                   \n\t" \
    "smt.vmadot     v20, v4, v14, i8                              \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 4*128               \n\t" \
    "smt.vmadot     v22, v4, v15, i8                              \n\t" \
    "vle32.v        v6, (" _TMP3 ")                               \n\t" \
    "addi           " _TMP3 ", " _TMP3 ", 4*128                   \n\t" \
    "smt.vmadot     v24, v5, v12, i8                              \n\t" \
    "vle32.v        v7, (" _TMP_MR ")                             \n\t" \
    "addi           " _TMP_MR ", " _TMP_MR ", 4*128               \n\t" \
                                                                        \
    "smt.vmadot     v26, v5, v13, i8                              \n\t" \
    "vle32.v        v12, (" _B_SUB4 ")                            \n\t" \
    "addi           " _B_SUB4 ", " _B_SUB4 ", 8*128               \n\t" \
    "smt.vmadot     v28, v5, v14, i8                              \n\t" \
    "vle32.v        v13, (" _B_SUB5 ")                            \n\t" \
    "addi           " _B_SUB5 ", " _B_SUB5 ", 8*128               \n\t" \
    "smt.vmadot     v30, v5, v15, i8                              \n\t" \
    "vle32.v        v14, (" _B_SUB6 ")                            \n\t" \
    "addi           " _B_SUB6 ", " _B_SUB6 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_M3                                \
    "smt.vmadot     v16, v2, v8, i8                               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadot     v18, v2, v9, i8                               \n\t" \
    "smt.vmadot     v20, v2, v10, i8                              \n\t" \
    "smt.vmadot     v22, v2, v11, i8                              \n\t" \
    "smt.vmadot     v24, v3, v8, i8                               \n\t" \
                                                                        \
    "smt.vmadot     v26, v3, v9, i8                               \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "smt.vmadot     v28, v3, v10, i8                              \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "smt.vmadot     v30, v3, v11, i8                              \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_M4                                \
    "smt.vmadot     v16, v6, v12, i8                              \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 8*128               \n\t" \
                                                                        \
    "smt.vmadot     v18, v6, v13, i8                              \n\t" \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 4*128                   \n\t" \
    "smt.vmadot     v20, v6, v14, i8                              \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 4*128               \n\t" \
    "smt.vmadot     v22, v6, v15, i8                              \n\t" \
    "vle32.v        v4, (" _TMP3 ")                               \n\t" \
    "addi           " _TMP3 ", " _TMP3 ", 4*128                   \n\t" \
    "smt.vmadot     v24, v7, v12, i8                              \n\t" \
    "vle32.v        v5, (" _TMP_MR ")                             \n\t" \
    "addi           " _TMP_MR ", " _TMP_MR ", 4*128               \n\t" \
                                                                        \
    "smt.vmadot     v26, v7, v13, i8                              \n\t" \
    "vle32.v        v12, (" _B_SUB4 ")                            \n\t" \
    "addi           " _B_SUB4 ", " _B_SUB4 ", 8*128               \n\t" \
    "smt.vmadot     v28, v7, v14, i8                              \n\t" \
    "vle32.v        v13, (" _B_SUB5 ")                            \n\t" \
    "addi           " _B_SUB5 ", " _B_SUB5 ", 8*128               \n\t" \
    "smt.vmadot     v30, v7, v15, i8                              \n\t" \
    "vle32.v        v14, (" _B_SUB6 ")                            \n\t" \
    "addi           " _B_SUB6 ", " _B_SUB6 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_M1                                \
    "smt.vmadot     v16, v2, v8, i8                               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
    "smt.vmadot     v18, v2, v9, i8                               \n\t" \
    "smt.vmadot     v20, v2, v10, i8                              \n\t" \
    "smt.vmadot     v22, v2, v11, i8                              \n\t" \
                                                                        \
    "smt.vmadot     v24, v3, v8, i8                               \n\t" \
    "smt.vmadot     v26, v3, v9, i8                               \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 8*128               \n\t" \
    "smt.vmadot     v28, v3, v10, i8                              \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 8*128               \n\t" \
    "smt.vmadot     v30, v3, v11, i8                              \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 8*128               \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_E3                                \
    "smt.vmadot     v16, v2, v8, i8                               \n\t" \
    "vle32.v        v15, (" _B_SUB7 ")                            \n\t" \
    "addi           " _B_SUB7 ", " _B_SUB7 ", 8*128               \n\t" \
    "smt.vmadot     v18, v2, v9, i8                               \n\t" \
    "smt.vmadot     v20, v2, v10, i8                              \n\t" \
    "smt.vmadot     v22, v2, v11, i8                              \n\t" \
    "smt.vmadot     v24, v3, v8, i8                               \n\t" \
    "smt.vmadot     v26, v3, v9, i8                               \n\t" \
    "smt.vmadot     v28, v3, v10, i8                              \n\t" \
    "smt.vmadot     v30, v3, v11, i8                              \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_E4                                \
    SPE_ASM_MM(i8, i8, i32,                                             \
        SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),                         \
                    (SPE_ASM_PRODUCT(SPE_ASM_VPR(v6, v7),               \
                                     SPE_ASM_VPR(v12, v15, 1)))))

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS                  \
    "vsetvli        " _TMP_VL ", x0, e32, m1, tu, mu              \n\t" \
                                                                        \
    "vle32.v        v0, (" _COL_SUM ")                            \n\t" \
    "smt.vpack.vv   v2, v0, v0, 2                                 \n\t" \
    "smt.vpack.vv   v16, v2, v2, 3                                \n\t" \
    "smt.vpack.vv   v20, v3, v3, 3                                \n\t" \
                                                                        \
    "vor.vv         v18, v17, v17                                 \n\t" \
    "vor.vv         v22, v21, v21                                 \n\t" \
                                                                        \
    "vmv.v.v        v17, v16                                      \n\t" \
    "vmv.v.v        v24, v16                                      \n\t" \
    "vmv.v.v        v25, v16                                      \n\t" \
                                                                        \
    "vmv.v.v        v19, v18                                      \n\t" \
    "vmv.v.v        v26, v18                                      \n\t" \
    "vmv.v.v        v27, v18                                      \n\t" \
                                                                        \
    "vmv.v.v        v21, v20                                      \n\t" \
    "vmv.v.v        v28, v20                                      \n\t" \
    "vmv.v.v        v29, v20                                      \n\t" \
                                                                        \
    "vmv.v.v        v23, v22                                      \n\t" \
    "vmv.v.v        v30, v22                                      \n\t" \
    "vmv.v.v        v31, v22                                      \n\t" \
                                                                        \
    "addi           " _B_SUB0 ", " _IN_B ", 0                     \n\t" \
    "addi           " _B_SUB1 ", " _IN_B ", 128                   \n\t" \
    "addi           " _B_SUB2 ", " _IN_B ", 2*128                 \n\t" \
    "addi           " _B_SUB3 ", " _IN_B ", 3*128                 \n\t" \
    "addi           " _B_SUB4 ", " _IN_B ", 4*128                 \n\t" \
    "addi           " _B_SUB5 ", " _IN_B ", 5*128                 \n\t" \
    "addi           " _B_SUB6 ", " _IN_B ", 6*128                 \n\t" \
    "addi           " _B_SUB7 ", " _IN_B ", 7*128                 \n\t" \
                                                                        \
    "addi           " _TMP1 ", " _IN_A ", 0                       \n\t" \
    "addi           " _TMP_KC ", " _IN_A ", 128                   \n\t" \
    "add            " _TMP3 ", " _IN_A ", 2*128                   \n\t" \
    "addi           " _TMP_MR ", " _IN_A ", 3*128                 \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM              \
    "srli           " _TMP_VL ", " _DIM_K ", 2                    \n\t" \
    "blez           " _TMP_VL ", M16x32x16_TAIL%=                 \n\t" \
                                                                        \
    MMT4D_QUANTIZE_X8X8_S16x32x16_I                                     \
                                                                        \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "blez           " _TMP_VL ", M16x32x16_MAINLOOP_TAIL%=        \n\t" \
                                                                        \
    ".align 4                                                     \n\t" \
    "M16x32x16_MAINLOOP%=:                                        \n\t" \
                                                                        \
    MMT4D_QUANTIZE_X8X8_S16x32x16_M2                                    \
    MMT4D_QUANTIZE_X8X8_S16x32x16_M3                                    \
    MMT4D_QUANTIZE_X8X8_S16x32x16_M4                                    \
    MMT4D_QUANTIZE_X8X8_S16x32x16_M1                                    \
                                                                        \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "bgtz           " _TMP_VL ", M16x32x16_MAINLOOP%=             \n\t" \
                                                                        \
    "M16x32x16_MAINLOOP_TAIL%=:                                   \n\t" \
                                                                        \
    MMT4D_QUANTIZE_X8X8_S16x32x16_M2                                    \
    MMT4D_QUANTIZE_X8X8_S16x32x16_E3                                    \
    MMT4D_QUANTIZE_X8X8_S16x32x16_E4                                    \
                                                                        \
    "M16x32x16_TAIL%=:                                            \n\t" \
                                                                        \
    "andi           " _TMP_VL ", " _DIM_K ", 3                    \n\t" \
    "blez           " _TMP_VL ", M16x32_SAVERESULT%=              \n\t" \
                                                                        \
    ".align 4                                                     \n\t" \
    "M16x32_TAILLOOP%=:                                           \n\t" \
                                                                        \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 2*128                   \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 2*128               \n\t" \
                                                                        \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 4*128               \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 4*128               \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 4*128               \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 4*128               \n\t" \
                                                                        \
    SPE_ASM_MM(i8, i8, i32,                                             \
        SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),                         \
                    (SPE_ASM_PRODUCT(SPE_ASM_VPR(v2, v3),               \
                                     SPE_ASM_VPR(v8, v11, 1)))))        \
                                                                        \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "bgtz           " _TMP_VL ", M16x32_TAILLOOP%=                \n\t" \
                                                                        \
    "M16x32_SAVERESULT%=:                                         \n\t" \
                                                                        \
    "blez           " _ROWSUM_PTR ", ROWSUM_END%=                 \n\t" \
    "lw             " _B_SUB0 ", 0(" _ROWSUM_PTR ")               \n\t" \
    "lw             " _B_SUB1 ", 4(" _ROWSUM_PTR ")               \n\t" \
    "lw             " _B_SUB2 ", 8(" _ROWSUM_PTR ")               \n\t" \
    "lw             " _B_SUB3 ", 12(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB4 ", 16(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB5 ", 20(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB6 ", 24(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB7 ", 28(" _ROWSUM_PTR ")              \n\t" \
    "vmv.v.x        v0, " _B_SUB0 "                               \n\t" \
    "vmv.v.x        v1, " _B_SUB1 "                               \n\t" \
    "vmv.v.x        v2, " _B_SUB2 "                               \n\t" \
    "vmv.v.x        v3, " _B_SUB3 "                               \n\t" \
    "vmv.v.x        v4, " _B_SUB4 "                               \n\t" \
    "vmv.v.x        v5, " _B_SUB5 "                               \n\t" \
    "vmv.v.x        v6, " _B_SUB6 "                               \n\t" \
    "vmv.v.x        v7, " _B_SUB7 "                               \n\t" \
    "smt.vpack.vv   v8, v0, v1, 2                                 \n\t" \
    "smt.vpack.vv   v10, v2, v3, 2                                \n\t" \
    "smt.vpack.vv   v12, v8, v10, 3                               \n\t" \
                                                                        \
    "smt.vpack.vv   v8, v4, v5, 2                                 \n\t" \
    "smt.vpack.vv   v10, v6, v7, 2                                \n\t" \
    "smt.vpack.vv   v14, v8, v10, 3                               \n\t" \
                                                                        \
    "lw             " _B_SUB0 ", 32(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB1 ", 36(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB2 ", 40(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB3 ", 44(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB4 ", 48(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB5 ", 52(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB6 ", 56(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB7 ", 60(" _ROWSUM_PTR ")              \n\t" \
    "vmv.v.x        v0, " _B_SUB0 "                               \n\t" \
    "vmv.v.x        v1, " _B_SUB1 "                               \n\t" \
    "vmv.v.x        v2, " _B_SUB2 "                               \n\t" \
    "vmv.v.x        v3, " _B_SUB3 "                               \n\t" \
    "vmv.v.x        v4, " _B_SUB4 "                               \n\t" \
    "vmv.v.x        v5, " _B_SUB5 "                               \n\t" \
    "vmv.v.x        v6, " _B_SUB6 "                               \n\t" \
    "vmv.v.x        v7, " _B_SUB7 "                               \n\t" \
    "smt.vpack.vv   v8, v0, v1, 2                                 \n\t" \
    "smt.vpack.vv   v10, v2, v3, 2                                \n\t" \
    "smt.vpack.vv   v0, v8, v10, 3                                \n\t" \
                                                                        \
    "smt.vpack.vv   v8, v4, v5, 2                                 \n\t" \
    "smt.vpack.vv   v10, v6, v7, 2                                \n\t" \
    "smt.vpack.vv   v2, v8, v10, 3                                \n\t" \
                                                                        \
    "vadd.vv        v16, v16, v12                                 \n\t" \
    "vadd.vv        v18, v18, v12                                 \n\t" \
    "vadd.vv        v20, v20, v12                                 \n\t" \
    "vadd.vv        v22, v22, v12                                 \n\t" \
                                                                        \
    "vadd.vv        v17, v17, v14                                 \n\t" \
    "vadd.vv        v19, v19, v14                                 \n\t" \
    "vadd.vv        v21, v21, v14                                 \n\t" \
    "vadd.vv        v23, v23, v14                                 \n\t" \
                                                                        \
    "vadd.vv        v24, v24, v0                                  \n\t" \
    "vadd.vv        v26, v26, v0                                  \n\t" \
    "vadd.vv        v28, v28, v0                                  \n\t" \
    "vadd.vv        v30, v30, v0                                  \n\t" \
                                                                        \
    "vadd.vv        v25, v25, v2                                  \n\t" \
    "vadd.vv        v27, v27, v2                                  \n\t" \
    "vadd.vv        v29, v29, v2                                  \n\t" \
    "vadd.vv        v31, v31, v2                                  \n\t" \
                                                                        \
    "ROWSUM_END%=:                                                \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS  \
    "vfcvt.f.x.v    v16, v16                                      \n\t" \
    "vfcvt.f.x.v    v17, v17                                      \n\t" \
    "vfcvt.f.x.v    v18, v18                                      \n\t" \
    "vfcvt.f.x.v    v19, v19                                      \n\t" \
    "vfcvt.f.x.v    v20, v20                                      \n\t" \
    "vfcvt.f.x.v    v21, v21                                      \n\t" \
    "vfcvt.f.x.v    v22, v22                                      \n\t" \
    "vfcvt.f.x.v    v23, v23                                      \n\t" \
    "vfcvt.f.x.v    v24, v24                                      \n\t" \
    "vfcvt.f.x.v    v25, v25                                      \n\t" \
    "vle32.v        v0, (" _SCALE_PTR ")                          \n\t" \
    "vfcvt.f.x.v    v26, v26                                      \n\t" \
    "vfcvt.f.x.v    v27, v27                                      \n\t" \
    "vfcvt.f.x.v    v28, v28                                      \n\t" \
    "vfcvt.f.x.v    v29, v29                                      \n\t" \
    "vfcvt.f.x.v    v30, v30                                      \n\t" \
    "vfcvt.f.x.v    v31, v31                                      \n\t" \
                                                                        \
    "smt.vpack.vv   v2, v0, v0, 2                                 \n\t" \
    "smt.vpack.vv   v4, v2, v2, 3                                 \n\t" \
    "smt.vpack.vv   v6, v3, v3, 3                                 \n\t" \
                                                                        \
    "vfmul.vv       v16, v4, v16                                  \n\t" \
    "vfmul.vv       v17, v4, v17                                  \n\t" \
    "vfmul.vv       v24, v4, v24                                  \n\t" \
    "vfmul.vv       v25, v4, v25                                  \n\t" \
    "vfmul.vv       v18, v5, v18                                  \n\t" \
    "vfmul.vv       v19, v5, v19                                  \n\t" \
    "vfmul.vv       v26, v5, v26                                  \n\t" \
    "vfmul.vv       v27, v5, v27                                  \n\t" \
    "vfmul.vv       v20, v6, v20                                  \n\t" \
    "vfmul.vv       v21, v6, v21                                  \n\t" \
    "vfmul.vv       v28, v6, v28                                  \n\t" \
    "vfmul.vv       v29, v6, v29                                  \n\t" \
    "vfmul.vv       v22, v7, v22                                  \n\t" \
    "vfmul.vv       v23, v7, v23                                  \n\t" \
    "vfmul.vv       v30, v7, v30                                  \n\t" \
    "vfmul.vv       v31, v7, v31                                  \n\t" \
                                                                        \
    "blez           " _BIAS_PTR ", NARROW%=                       \n\t" \
    "vle32.v        v0, (" _BIAS_PTR ")                           \n\t" \
                                                                        \
    "smt.vpack.vv   v2, v0, v0, 2                                 \n\t" \
    "smt.vpack.vv   v4, v2, v2, 3                                 \n\t" \
    "smt.vpack.vv   v6, v3, v3, 3                                 \n\t" \
                                                                        \
    "vfadd.vv       v16, v4, v16                                  \n\t" \
    "vfadd.vv       v17, v4, v17                                  \n\t" \
    "vfadd.vv       v24, v4, v24                                  \n\t" \
    "vfadd.vv       v25, v4, v25                                  \n\t" \
    "vfadd.vv       v18, v5, v18                                  \n\t" \
    "vfadd.vv       v19, v5, v19                                  \n\t" \
    "vfadd.vv       v26, v5, v26                                  \n\t" \
    "vfadd.vv       v27, v5, v27                                  \n\t" \
    "vfadd.vv       v20, v6, v20                                  \n\t" \
    "vfadd.vv       v21, v6, v21                                  \n\t" \
    "vfadd.vv       v28, v6, v28                                  \n\t" \
    "vfadd.vv       v29, v6, v29                                  \n\t" \
    "vfadd.vv       v22, v7, v22                                  \n\t" \
    "vfadd.vv       v23, v7, v23                                  \n\t" \
    "vfadd.vv       v30, v7, v30                                  \n\t" \
    "vfadd.vv       v31, v7, v31                                  \n\t" \
                                                                        \
    "NARROW%=:                                                    \n\t"

#define MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE(REG)                          \
    "vmflt.vf       v0, " REG ", " _PRELU_ZERO "                  \n\t" \
    "vfmul.vf       " REG ", " REG ", " _PRELU_ALPHA ", v0.t      \n\t"

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_PRELU_M16N32                \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v16")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v17")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v18")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v19")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v20")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v21")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v22")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v23")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v24")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v25")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v26")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v27")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v28")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v29")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v30")                            \
    MMT4D_QUANTIZE_X8X8_F32_PRELU_ONE("v31")

#define MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE(REG)                         \
    "vfmax.vf       " REG ", " REG ", " _MIN_F "                   \n\t"\
    "vfmin.vf       " REG ", " REG ", " _MAX_F "                   \n\t"

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_MINMAX_M16N32               \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v16")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v17")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v18")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v19")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v20")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v21")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v22")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v23")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v24")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v25")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v26")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v27")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v28")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v29")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v30")                           \
    MMT4D_QUANTIZE_X8X8_F32_MINMAX_ONE("v31")

#define MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE(REG)                  \
    "vfmul.vf       " REG ", " REG ", " _OUT_SCALE "                \n\t"

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_REQUANT_SCALE_M16N32        \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v16")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v17")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v18")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v19")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v20")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v21")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v22")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v23")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v24")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v25")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v26")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v27")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v28")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v29")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v30")                    \
    MMT4D_QUANTIZE_X8X8_F32_REQUANT_SCALE_ONE("v31")

#define MMT4D_QUANTIZE_X8X8_POSTPACK_I32_LAYOUT_M16N32                  \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    "smt.vpack.vv   v0, v16, v18, 2                               \n\t" \
    "smt.vpack.vv   v2, v20, v22, 2                               \n\t" \
    "smt.vpack.vv   v4, v17, v19, 2                               \n\t" \
    "smt.vpack.vv   v6, v21, v23, 2                               \n\t" \
                                                                        \
    "smt.vpack.vv   v8 , v24, v26, 2                              \n\t" \
    "smt.vpack.vv   v10, v28, v30, 2                              \n\t" \
    "smt.vpack.vv   v12, v25, v27, 2                              \n\t" \
    "smt.vpack.vv   v14, v29, v31, 2                              \n\t" \
                                                                        \
    "smt.vpack.vv   v16, v0, v2, 3                                \n\t" \
    "smt.vpack.vv   v18, v1, v3, 3                                \n\t" \
    "smt.vpack.vv   v20, v4, v6, 3                                \n\t" \
    "smt.vpack.vv   v22, v5, v7, 3                                \n\t" \
                                                                        \
    "smt.vpack.vv   v24, v8, v10, 3                               \n\t" \
    "smt.vpack.vv   v26, v9, v11, 3                               \n\t" \
    "smt.vpack.vv   v28, v12, v14, 3                              \n\t" \
    "smt.vpack.vv   v30, v13, v15, 3                              \n\t"

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_RQ_CLIP_PACK_NCLIP_IMPL(POSTPACK_LAYOUT) \
    "vsetvli        " _TMP_VL ", zero, e32, m2, tu, mu            \n\t" \
    "vfcvt.x.f.v    v0 , v16                                      \n\t" \
    "vfcvt.x.f.v    v2 , v18                                      \n\t" \
    "vfcvt.x.f.v    v4 , v20                                      \n\t" \
    "vfcvt.x.f.v    v6 , v22                                      \n\t" \
    "vfcvt.x.f.v    v8 , v24                                      \n\t" \
    "vfcvt.x.f.v    v10, v26                                      \n\t" \
    "vfcvt.x.f.v    v12, v28                                      \n\t" \
    "vfcvt.x.f.v    v14, v30                                      \n\t" \
                                                                        \
    "vsadd.vx       v0 , v0 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v2 , v2 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v4 , v4 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v6 , v6 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v8 , v8 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v10, v10, " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v12, v12, " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v14, v14, " _ZP_VAL "                         \n\t" \
    "vmax.vx        v0 , v0 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v2 , v2 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v4 , v4 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v6 , v6 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v8 , v8 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v10, v10, " _MIN_VAL "                        \n\t" \
    "vmax.vx        v12, v12, " _MIN_VAL "                        \n\t" \
    "vmax.vx        v14, v14, " _MIN_VAL "                        \n\t" \
    "vmin.vx        v16, v0 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v18, v2 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v20, v4 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v22, v6 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v24, v8 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v26, v10, " _MAX_VAL "                        \n\t" \
    "vmin.vx        v28, v12, " _MAX_VAL "                        \n\t" \
    "vmin.vx        v30, v14, " _MAX_VAL "                        \n\t" \
                                                                        \
    POSTPACK_LAYOUT                                                       \
                                                                        \
    "vsetvli        " _TMP_VL ", zero, e16, mf2, tu, mu           \n\t" \
    "vnclip.wi      v16, v16, 0                                   \n\t" \
    "vnclip.wi      v17, v17, 0                                   \n\t" \
    "vnclip.wi      v18, v18, 0                                   \n\t" \
    "vnclip.wi      v19, v19, 0                                   \n\t" \
    "vnclip.wi      v20, v20, 0                                   \n\t" \
    "vnclip.wi      v21, v21, 0                                   \n\t" \
    "vnclip.wi      v22, v22, 0                                   \n\t" \
    "vnclip.wi      v23, v23, 0                                   \n\t" \
    "vnclip.wi      v24, v24, 0                                   \n\t" \
    "vnclip.wi      v25, v25, 0                                   \n\t" \
    "vnclip.wi      v26, v26, 0                                   \n\t" \
    "vnclip.wi      v27, v27, 0                                   \n\t" \
    "vnclip.wi      v28, v28, 0                                   \n\t" \
    "vnclip.wi      v29, v29, 0                                   \n\t" \
    "vnclip.wi      v30, v30, 0                                   \n\t" \
    "vnclip.wi      v31, v31, 0                                   \n\t" \
    "vsetvli        " _TMP_VL ", zero, e8, mf4, tu, mu            \n\t" \
    "vnclip.wi      v16, v16, 0                                   \n\t" \
    "vnclip.wi      v17, v17, 0                                   \n\t" \
    "vnclip.wi      v18, v18, 0                                   \n\t" \
    "vnclip.wi      v19, v19, 0                                   \n\t" \
    "vnclip.wi      v20, v20, 0                                   \n\t" \
    "vnclip.wi      v21, v21, 0                                   \n\t" \
    "vnclip.wi      v22, v22, 0                                   \n\t" \
    "vnclip.wi      v23, v23, 0                                   \n\t" \
    "vnclip.wi      v24, v24, 0                                   \n\t" \
    "vnclip.wi      v25, v25, 0                                   \n\t" \
    "vnclip.wi      v26, v26, 0                                   \n\t" \
    "vnclip.wi      v27, v27, 0                                   \n\t" \
    "vnclip.wi      v28, v28, 0                                   \n\t" \
    "vnclip.wi      v29, v29, 0                                   \n\t" \
    "vnclip.wi      v30, v30, 0                                   \n\t" \
    "vnclip.wi      v31, v31, 0                                   \n\t"

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_RQ_CLIP_PACK_NCLIP              \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_RQ_CLIP_PACK_NCLIP_IMPL(             \
        MMT4D_QUANTIZE_X8X8_POSTPACK_I32_LAYOUT_M16N32)

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_DQ_CLIP_PACK                    \
    "vsetvli        " _TMP_VL ", zero, e32, m2, tu, mu            \n\t" \
    "vfmax.vf       v16, v16, " _MIN_F "                          \n\t" \
    "vfmax.vf       v18, v18, " _MIN_F "                          \n\t" \
    "vfmax.vf       v20, v20, " _MIN_F "                          \n\t" \
    "vfmax.vf       v22, v22, " _MIN_F "                          \n\t" \
    "vfmax.vf       v24, v24, " _MIN_F "                          \n\t" \
    "vfmax.vf       v26, v26, " _MIN_F "                          \n\t" \
    "vfmax.vf       v28, v28, " _MIN_F "                          \n\t" \
    "vfmax.vf       v30, v30, " _MIN_F "                          \n\t" \
                                                                        \
    "vfmin.vf       v16, v16, " _MAX_F "                          \n\t" \
    "vfmin.vf       v18, v18, " _MAX_F "                          \n\t" \
    "vfmin.vf       v20, v20, " _MAX_F "                          \n\t" \
    "vfmin.vf       v22, v22, " _MAX_F "                          \n\t" \
    "vfmin.vf       v24, v24, " _MAX_F "                          \n\t" \
    "vfmin.vf       v26, v26, " _MAX_F "                          \n\t" \
    "vfmin.vf       v28, v28, " _MAX_F "                          \n\t" \
    "vfmin.vf       v30, v30, " _MAX_F "                          \n\t" \
                                                                        \
    MMT4D_QUANTIZE_X8X8_POSTPACK_I32_LAYOUT_M16N32

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_PRE_ACCUM        \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    "vfmax.vf       v16, v16, " _MIN_F "                          \n\t" \
    "vfmax.vf       v17, v17, " _MIN_F "                          \n\t" \
    "vfmax.vf       v24, v24, " _MIN_F "                          \n\t" \
    "vfmax.vf       v25, v25, " _MIN_F "                          \n\t" \
    "vfmax.vf       v18, v18, " _MIN_F "                          \n\t" \
    "vfmax.vf       v19, v19, " _MIN_F "                          \n\t" \
    "vfmax.vf       v26, v26, " _MIN_F "                          \n\t" \
    "vfmax.vf       v27, v27, " _MIN_F "                          \n\t" \
    "vfmax.vf       v20, v20, " _MIN_F "                          \n\t" \
    "vfmax.vf       v21, v21, " _MIN_F "                          \n\t" \
    "vfmax.vf       v28, v28, " _MIN_F "                          \n\t" \
    "vfmax.vf       v29, v29, " _MIN_F "                          \n\t" \
    "vfmax.vf       v22, v22, " _MIN_F "                          \n\t" \
    "vfmax.vf       v23, v23, " _MIN_F "                          \n\t" \
    "vfmax.vf       v30, v30, " _MIN_F "                          \n\t" \
    "vfmax.vf       v31, v31, " _MIN_F "                          \n\t" \
                                                                        \
    "vfmin.vf       v16, v16, " _MAX_F "                          \n\t" \
    "vfmin.vf       v17, v17, " _MAX_F "                          \n\t" \
    "vfmin.vf       v24, v24, " _MAX_F "                          \n\t" \
    "vfmin.vf       v25, v25, " _MAX_F "                          \n\t" \
    "vfmin.vf       v18, v18, " _MAX_F "                          \n\t" \
    "vfmin.vf       v19, v19, " _MAX_F "                          \n\t" \
    "vfmin.vf       v26, v26, " _MAX_F "                          \n\t" \
    "vfmin.vf       v27, v27, " _MAX_F "                          \n\t" \
    "vfmin.vf       v20, v20, " _MAX_F "                          \n\t" \
    "vfmin.vf       v21, v21, " _MAX_F "                          \n\t" \
    "vfmin.vf       v28, v28, " _MAX_F "                          \n\t" \
    "vfmin.vf       v29, v29, " _MAX_F "                          \n\t" \
    "vfmin.vf       v22, v22, " _MAX_F "                          \n\t" \
    "vfmin.vf       v23, v23, " _MAX_F "                          \n\t" \
    "vfmin.vf       v30, v30, " _MAX_F "                          \n\t" \
    "vfmin.vf       v31, v31, " _MAX_F "                          \n\t" \
                                                                        \
    "vfmv.v.f       v0 , " _TAIL_ZP "                             \n\t" \
    "vfmadd.vf      v16, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v17, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v24, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v25, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v18, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v19, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v26, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v27, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v20, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v21, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v28, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v29, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v22, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v23, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v30, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v31, " _OUT_SCALE ", v0                       \n\t"

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_RESIDUAL_LOADC_ACCUM(SRC_PTR, SRC_STRIDE) \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu     \n\t" \
    "vle8.v         v0, (" SRC_PTR ")                             \n\t" \
    "addi           " _TMP_VL ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " SRC_PTR ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_0%=                          \n\t" \
                                                                        \
    "vle8.v         v1, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_0%=                          \n\t" \
                                                                        \
    "vle8.v         v2, (" _B_SUB1 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_0%=                          \n\t" \
                                                                        \
    "vle8.v         v3, (" _B_SUB2 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_0%=                          \n\t" \
                                                                        \
    "vle8.v         v4, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_0%=                          \n\t" \
                                                                        \
    "vle8.v         v5, (" _B_SUB1 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_0%=                          \n\t" \
                                                                        \
    "vle8.v         v6, (" _B_SUB2 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_0%=                          \n\t" \
                                                                        \
    "vle8.v         v7, (" _B_SUB0 ")                             \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " SRC_STRIDE "      \n\t" \
                                                                        \
    "CMP_0%=:                                                     \n\t" \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
                                                                        \
    "vsext.vf4      v8 , v0                                       \n\t" \
    "vsext.vf4      v9 , v1                                       \n\t" \
    "vsext.vf4      v10, v2                                       \n\t" \
    "vsext.vf4      v11, v3                                       \n\t" \
    "vsext.vf4      v12, v4                                       \n\t" \
    "vsext.vf4      v13, v5                                       \n\t" \
    "vsext.vf4      v14, v6                                       \n\t" \
    "vsext.vf4      v15, v7                                       \n\t" \
    "vfcvt.f.x.v    v0, v8                                        \n\t" \
    "vfcvt.f.x.v    v1, v9                                        \n\t" \
    "vfcvt.f.x.v    v2, v10                                       \n\t" \
    "vfcvt.f.x.v    v3, v11                                       \n\t" \
    "vfcvt.f.x.v    v4, v12                                       \n\t" \
    "vfcvt.f.x.v    v5, v13                                       \n\t" \
    "vfcvt.f.x.v    v6, v14                                       \n\t" \
    "vfcvt.f.x.v    v7, v15                                       \n\t" \
                                                                        \
    "smt.vpack.vv   v8, v0, v1, 2                                 \n\t" \
    "smt.vpack.vv   v10, v2, v3, 2                                \n\t" \
    "smt.vpack.vv   v0, v8, v10, 3                                \n\t" \
    "smt.vpack.vv   v2, v9, v11, 3                                \n\t" \
                                                                        \
    "smt.vpack.vv   v8, v4, v5, 2                                 \n\t" \
    "smt.vpack.vv   v10, v6, v7, 2                                \n\t" \
    "smt.vpack.vv   v4, v8, v10, 3                                \n\t" \
    "smt.vpack.vv   v6, v9, v11, 3                                \n\t" \
                                                                        \
    "vfmacc.vf      v16, " _RHS_SCALE ", v0                       \n\t" \
    "vfmacc.vf      v17, " _RHS_SCALE ", v4                       \n\t" \
    "vfmacc.vf      v18, " _RHS_SCALE ", v1                       \n\t" \
    "vfmacc.vf      v19, " _RHS_SCALE ", v5                       \n\t" \
    "vfmacc.vf      v20, " _RHS_SCALE ", v2                       \n\t" \
    "vfmacc.vf      v21, " _RHS_SCALE ", v6                       \n\t" \
    "vfmacc.vf      v22, " _RHS_SCALE ", v3                       \n\t" \
    "vfmacc.vf      v23, " _RHS_SCALE ", v7                       \n\t" \
                                                                        \
    "addi           " _TMP_VL ", " _DIM_MR ", -8                 \n\t" \
    "blez           " _TMP_VL ", CMP_1_END%=                      \n\t" \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu     \n\t" \
    "addi           " _TMP_VL ", " _DIM_MR ", -8                 \n\t" \
    "vle8.v         v8, (" _B_SUB1 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
                                                                        \
    "vle8.v         v9, (" _B_SUB2 ")                             \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
                                                                        \
    "vle8.v         v10, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
                                                                        \
    "vle8.v         v11, (" _B_SUB1 ")                            \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
                                                                        \
    "vle8.v         v12, (" _B_SUB2 ")                            \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
                                                                        \
    "vle8.v         v13, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
                                                                        \
    "vle8.v         v14, (" _B_SUB1 ")                            \n\t" \
    "addi           " _TMP_VL ", " _TMP_VL ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " SRC_STRIDE "      \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
                                                                        \
    "vle8.v         v15, (" _B_SUB2 ")                            \n\t" \
                                                                        \
    "CMP_1%=:                                                     \n\t" \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    "vsext.vf4      v0, v8                                        \n\t" \
    "vsext.vf4      v1, v9                                        \n\t" \
    "vsext.vf4      v2, v10                                       \n\t" \
    "vsext.vf4      v3, v11                                       \n\t" \
    "vsext.vf4      v4, v12                                       \n\t" \
    "vsext.vf4      v5, v13                                       \n\t" \
    "vsext.vf4      v6, v14                                       \n\t" \
    "vsext.vf4      v7, v15                                       \n\t" \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    "vfcvt.f.x.v    v8 , v0                                       \n\t" \
    "vfcvt.f.x.v    v9 , v1                                       \n\t" \
    "vfcvt.f.x.v    v10, v2                                       \n\t" \
    "vfcvt.f.x.v    v11, v3                                       \n\t" \
    "vfcvt.f.x.v    v12, v4                                       \n\t" \
    "vfcvt.f.x.v    v13, v5                                       \n\t" \
    "vfcvt.f.x.v    v14, v6                                       \n\t" \
    "vfcvt.f.x.v    v15, v7                                       \n\t" \
                                                                        \
    "smt.vpack.vv   v0, v8, v9, 2                                 \n\t" \
    "smt.vpack.vv   v2, v10, v11, 2                               \n\t" \
    "smt.vpack.vv   v8, v0, v2, 3                                 \n\t" \
    "smt.vpack.vv   v10, v1, v3, 3                                \n\t" \
                                                                        \
    "smt.vpack.vv   v0, v12, v13, 2                               \n\t" \
    "smt.vpack.vv   v2, v14, v15, 2                               \n\t" \
    "smt.vpack.vv   v12, v0, v2, 3                                \n\t" \
    "smt.vpack.vv   v14, v1, v3, 3                                \n\t" \
                                                                        \
    "vfmacc.vf      v24, " _RHS_SCALE ", v8                       \n\t" \
    "vfmacc.vf      v25, " _RHS_SCALE ", v12                      \n\t" \
    "vfmacc.vf      v26, " _RHS_SCALE ", v9                       \n\t" \
    "vfmacc.vf      v27, " _RHS_SCALE ", v13                      \n\t" \
    "vfmacc.vf      v28, " _RHS_SCALE ", v10                      \n\t" \
    "vfmacc.vf      v29, " _RHS_SCALE ", v14                      \n\t" \
    "vfmacc.vf      v30, " _RHS_SCALE ", v11                      \n\t" \
    "vfmacc.vf      v31, " _RHS_SCALE ", v15                      \n\t"

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_LOADC_ACCUM      \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_RESIDUAL_LOADC_ACCUM(_OUT_PTR, _OUT_STRIDE)

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_ADD_LOADC_ACCUM             \
    "ld             " _B_SUB3 ", %[out_rhs]                       \n\t" \
    "ld             " _B_SUB4 ", %[out_rhs_stride]                \n\t" \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_RESIDUAL_LOADC_ACCUM(_B_SUB3, _B_SUB4)

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_NEARBYINT_PACK_NCLIP \
    "CMP_1_END%=:                                                 \n\t" \
    "vfcvt.x.f.v    v0, v16                                       \n\t" \
    "vfcvt.x.f.v    v1, v17                                       \n\t" \
    "vfcvt.x.f.v    v2, v18                                       \n\t" \
    "vfcvt.x.f.v    v3, v19                                       \n\t" \
    "vfcvt.x.f.v    v4, v20                                       \n\t" \
    "vfcvt.x.f.v    v5, v21                                       \n\t" \
    "vfcvt.x.f.v    v6, v22                                       \n\t" \
    "vfcvt.x.f.v    v7, v23                                       \n\t" \
    "vfcvt.x.f.v    v8 ,v24                                       \n\t" \
    "vfcvt.x.f.v    v9 ,v25                                       \n\t" \
    "vfcvt.x.f.v    v10,v26                                       \n\t" \
    "vfcvt.x.f.v    v11,v27                                       \n\t" \
    "vfcvt.x.f.v    v12,v28                                       \n\t" \
    "vfcvt.x.f.v    v13,v29                                       \n\t" \
    "vfcvt.x.f.v    v14,v30                                       \n\t" \
    "vfcvt.x.f.v    v15,v31                                       \n\t" \
                                                                        \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    "smt.vpack.vv   v16, v0, v2, 2                                \n\t" \
    "smt.vpack.vv   v18, v4, v6, 2                                \n\t" \
    "smt.vpack.vv   v20, v1, v3, 2                                \n\t" \
    "smt.vpack.vv   v22, v5, v7, 2                                \n\t" \
                                                                        \
    "smt.vpack.vv   v24 , v8, v10, 2                              \n\t" \
    "smt.vpack.vv   v26, v12, v14, 2                              \n\t" \
    "smt.vpack.vv   v28, v9, v11, 2                               \n\t" \
    "smt.vpack.vv   v30, v13, v15, 2                              \n\t" \
                                                                        \
    "smt.vpack.vv   v0, v16, v18, 3                               \n\t" \
    "smt.vpack.vv   v2, v17, v19, 3                               \n\t" \
    "smt.vpack.vv   v4, v20, v22, 3                               \n\t" \
    "smt.vpack.vv   v6, v21, v23, 3                               \n\t" \
                                                                        \
    "smt.vpack.vv   v8, v24, v26, 3                               \n\t" \
    "smt.vpack.vv   v10, v25, v27, 3                              \n\t" \
    "smt.vpack.vv   v12, v28, v30, 3                              \n\t" \
    "smt.vpack.vv   v14, v29, v31, 3                              \n\t" \
                                                                        \
    "vsetvli        " _TMP_VL ", zero, e16, mf2, tu, mu           \n\t" \
    "vnclip.wi      v16, v0 , 0                                   \n\t" \
    "vnclip.wi      v17, v1 , 0                                   \n\t" \
    "vnclip.wi      v18, v2 , 0                                   \n\t" \
    "vnclip.wi      v19, v3 , 0                                   \n\t" \
    "vnclip.wi      v20, v4 , 0                                   \n\t" \
    "vnclip.wi      v21, v5 , 0                                   \n\t" \
    "vnclip.wi      v22, v6 , 0                                   \n\t" \
    "vnclip.wi      v23, v7 , 0                                   \n\t" \
    "vnclip.wi      v24, v8 , 0                                   \n\t" \
    "vnclip.wi      v25, v9 , 0                                   \n\t" \
    "vnclip.wi      v26, v10, 0                                   \n\t" \
    "vnclip.wi      v27, v11, 0                                   \n\t" \
    "vnclip.wi      v28, v12, 0                                   \n\t" \
    "vnclip.wi      v29, v13, 0                                   \n\t" \
    "vnclip.wi      v30, v14, 0                                   \n\t" \
    "vnclip.wi      v31, v15, 0                                   \n\t" \
    "vsetvli        " _TMP_VL ", zero, e8, mf4, tu, mu            \n\t" \
    "vnclip.wi      v16, v16, 0                                   \n\t" \
    "vnclip.wi      v17, v17, 0                                   \n\t" \
    "vnclip.wi      v18, v18, 0                                   \n\t" \
    "vnclip.wi      v19, v19, 0                                   \n\t" \
    "vnclip.wi      v20, v20, 0                                   \n\t" \
    "vnclip.wi      v21, v21, 0                                   \n\t" \
    "vnclip.wi      v22, v22, 0                                   \n\t" \
    "vnclip.wi      v23, v23, 0                                   \n\t" \
    "vnclip.wi      v24, v24, 0                                   \n\t" \
    "vnclip.wi      v25, v25, 0                                   \n\t" \
    "vnclip.wi      v26, v26, 0                                   \n\t" \
    "vnclip.wi      v27, v27, 0                                   \n\t" \
    "vnclip.wi      v28, v28, 0                                   \n\t" \
    "vnclip.wi      v29, v29, 0                                   \n\t" \
    "vnclip.wi      v30, v30, 0                                   \n\t" \
    "vnclip.wi      v31, v31, 0                                   \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_I32_LAYOUT      \
    MMT4D_QUANTIZE_X8X8_POSTPACK_I32_LAYOUT_M16N32

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_RQ              \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_RQ_CLIP_PACK_NCLIP

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_PRELU_RQ        \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_PRELU_M16N32                    \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_MINMAX_M16N32                   \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_REQUANT_SCALE_M16N32            \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_RQ_CLIP_PACK_NCLIP

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ              \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_DQ_CLIP_PACK

#define MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_TO_F16_M16N32               \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e16, mf2, tu, mu    \n\t" \
    "vfncvt.f.f.w   v16, v16                                      \n\t" \
    "vfncvt.f.f.w   v17, v17                                      \n\t" \
    "vfncvt.f.f.w   v18, v18                                      \n\t" \
    "vfncvt.f.f.w   v19, v19                                      \n\t" \
    "vfncvt.f.f.w   v20, v20                                      \n\t" \
    "vfncvt.f.f.w   v21, v21                                      \n\t" \
    "vfncvt.f.f.w   v22, v22                                      \n\t" \
    "vfncvt.f.f.w   v23, v23                                      \n\t" \
    "vfncvt.f.f.w   v24, v24                                      \n\t" \
    "vfncvt.f.f.w   v25, v25                                      \n\t" \
    "vfncvt.f.f.w   v26, v26                                      \n\t" \
    "vfncvt.f.f.w   v27, v27                                      \n\t" \
    "vfncvt.f.f.w   v28, v28                                      \n\t" \
    "vfncvt.f.f.w   v29, v29                                      \n\t" \
    "vfncvt.f.f.w   v30, v30                                      \n\t" \
    "vfncvt.f.f.w   v31, v31                                      \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ_F16          \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ                  \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_TO_F16_M16N32

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_INPLACEADD      \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_PRE_ACCUM            \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_LOADC_ACCUM          \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_NEARBYINT_PACK_NCLIP

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_ADD             \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_PRE_ACCUM            \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_ADD_LOADC_ACCUM                 \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_INPLACEADD_NEARBYINT_PACK_NCLIP

#define MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32                             \
    "addi           " _TMP_VL ", " _DIM_MR ", -16                 \n\t" \
    "addi           " _TMP1 ", " _DIM_NR ", -32                   \n\t" \
    "add            " _TMP_VL ",  " _TMP_VL ", " _TMP1 "          \n\t" \
    "bltz           " _TMP_VL ", TAIL%=                           \n\t" \
                                                                        \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu     \n\t" \
    "vse8.v         v16, (" _OUT_PTR ")                           \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "vse8.v         v17, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v18, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v19, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v20, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v21, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v22, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v23, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v24, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v25, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v26, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v27, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v28, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v29, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v30, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse8.v         v31, (" _B_SUB2 ")                            \n\t" \
    "j             QUIT%=                                         \n\t" \
                                                                        \
    "TAIL%=:                                                      \n\t" \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e8, mf4, tu, mu     \n\t" \
    "vse8.v         v16, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v17, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v18, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v19, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v20, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v21, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v22, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v23, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v24, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v25, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v26, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v27, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v28, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v29, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v30, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse8.v         v31, (" _B_SUB2 ")                            \n\t" \
                                                                        \
    "QUIT%=:                                                      \n\t"

#define MMT4D_QUANTIZE_X8X8_STORE_S32_M16N32                            \
    "addi           " _TMP_VL ", " _DIM_MR ", -16                 \n\t" \
    "addi           " _TMP1 ", " _DIM_NR ", -32                   \n\t" \
    "add            " _TMP_VL ",  " _TMP_VL ", " _TMP1 "          \n\t" \
    "bltz           " _TMP_VL ", TAIL%=                           \n\t" \
                                                                        \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e32, m1, tu, mu     \n\t" \
    "vse32.v        v16, (" _OUT_PTR ")                           \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "vse32.v        v17, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v18, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v19, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v20, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v21, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v22, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v23, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v24, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v25, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v26, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v27, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v28, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v29, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v30, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse32.v        v31, (" _B_SUB2 ")                            \n\t" \
    "j             QUIT%=                                         \n\t" \
                                                                        \
    "TAIL%=:                                                      \n\t" \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e32, m1, tu, mu     \n\t" \
    "vse32.v        v16, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v17, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v18, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v19, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v20, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v21, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v22, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v23, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v24, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v25, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v26, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v27, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v28, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v29, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v30, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
                                                                        \
    "vse32.v        v31, (" _B_SUB2 ")                            \n\t" \
                                                                        \
    "QUIT%=:                                                      \n\t"

#define MMT4D_QUANTIZE_X8X8_STORE_F16_M16N32                            \
    "addi           " _TMP_VL ", " _DIM_MR ", -16                 \n\t" \
    "addi           " _TMP1 ", " _DIM_NR ", -32                   \n\t" \
    "add            " _TMP_VL ", " _TMP_VL ", " _TMP1 "           \n\t" \
    "bltz           " _TMP_VL ", TAIL_F16%=                       \n\t" \
                                                                        \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e16, mf2, tu, mu    \n\t" \
    "vse16.v        v16, (" _OUT_PTR ")                           \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "vse16.v        v17, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v18, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v19, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v20, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v21, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v22, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v23, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v24, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v25, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v26, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v27, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v28, (" _B_SUB2 ")                            \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v29, (" _B_SUB0 ")                            \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v30, (" _B_SUB1 ")                            \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "vse16.v        v31, (" _B_SUB2 ")                            \n\t" \
    "j              QUIT_F16%=                                    \n\t" \
                                                                        \
    "TAIL_F16%=:                                                  \n\t" \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e16, mf2, tu, mu    \n\t" \
    "vse16.v        v16, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v17, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v18, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v19, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v20, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v21, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v22, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v23, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v24, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v25, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v26, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v27, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v28, (" _B_SUB2 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB0 ", " _B_SUB2 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v29, (" _B_SUB0 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v30, (" _B_SUB1 ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "     \n\t" \
    "blez           " _DIM_MR ", QUIT_F16%=                       \n\t" \
                                                                        \
    "vse16.v        v31, (" _B_SUB2 ")                            \n\t" \
                                                                        \
    "QUIT_F16%=:                                                  \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS           \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS

#define MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE              \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM

#define MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS_COMPUTE   \
    MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS               \
    MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE

#define MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_RQ_REPACK\
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    "vsetvli        " _TMP_VL ", zero, e32, m2, tu, mu            \n\t" \
    "vfcvt.x.f.v    v0 , v16                                      \n\t" \
    "vfcvt.x.f.v    v2 , v18                                      \n\t" \
    "vfcvt.x.f.v    v4 , v20                                      \n\t" \
    "vfcvt.x.f.v    v6 , v22                                      \n\t" \
    "vfcvt.x.f.v    v8 , v24                                      \n\t" \
    "vfcvt.x.f.v    v10, v26                                      \n\t" \
    "vfcvt.x.f.v    v12, v28                                      \n\t" \
    "vfcvt.x.f.v    v14, v30                                      \n\t" \
    "vsadd.vx       v0 , v0 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v2 , v2 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v4 , v4 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v6 , v6 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v8 , v8 , " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v10, v10, " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v12, v12, " _ZP_VAL "                         \n\t" \
    "vsadd.vx       v14, v14, " _ZP_VAL "                         \n\t" \
    "vmax.vx        v0 , v0 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v2 , v2 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v4 , v4 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v6 , v6 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v8 , v8 , " _MIN_VAL "                        \n\t" \
    "vmax.vx        v10, v10, " _MIN_VAL "                        \n\t" \
    "vmax.vx        v12, v12, " _MIN_VAL "                        \n\t" \
    "vmax.vx        v14, v14, " _MIN_VAL "                        \n\t" \
    "vmin.vx        v16, v0 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v18, v2 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v20, v4 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v22, v6 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v24, v8 , " _MAX_VAL "                        \n\t" \
    "vmin.vx        v26, v10, " _MAX_VAL "                        \n\t" \
    "vmin.vx        v28, v12, " _MAX_VAL "                        \n\t" \
    "vmin.vx        v30, v14, " _MAX_VAL "                        \n\t" \
    "vsetvli        " _TMP_VL ", zero, e16, m4, tu, mu            \n\t" \
    "vnclip.wi      v16, v16, 0                                   \n\t" \
    "vnclip.wi      v20, v24, 0                                   \n\t" \
    "vsetvli        " _TMP_VL ", zero, e8, m2, tu, mu             \n\t" \
    "vnclip.wi      v0, v16, 0                                    \n\t" \
    "vnclip.wi      v2, v20, 0                                    \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ_REPACK\
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    "vsetvli        " _TMP_VL ", zero, e32, m2, tu, mu            \n\t" \
    "vfmax.vf       v16, v16, " _MIN_F "                          \n\t" \
    "vfmax.vf       v18, v18, " _MIN_F "                          \n\t" \
    "vfmax.vf       v20, v20, " _MIN_F "                          \n\t" \
    "vfmax.vf       v22, v22, " _MIN_F "                          \n\t" \
    "vfmax.vf       v24, v24, " _MIN_F "                          \n\t" \
    "vfmax.vf       v26, v26, " _MIN_F "                          \n\t" \
    "vfmax.vf       v28, v28, " _MIN_F "                          \n\t" \
    "vfmax.vf       v30, v30, " _MIN_F "                          \n\t" \
    "vfmin.vf       v16, v16, " _MAX_F "                          \n\t" \
    "vfmin.vf       v18, v18, " _MAX_F "                          \n\t" \
    "vfmin.vf       v20, v20, " _MAX_F "                          \n\t" \
    "vfmin.vf       v22, v22, " _MAX_F "                          \n\t" \
    "vfmin.vf       v24, v24, " _MAX_F "                          \n\t" \
    "vfmin.vf       v26, v26, " _MAX_F "                          \n\t" \
    "vfmin.vf       v28, v28, " _MAX_F "                          \n\t" \
    "vfmin.vf       v30, v30, " _MAX_F "                          \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_INPLACEADD_REPACK \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    "vfmax.vf       v16, v16, " _MIN_F "                          \n\t" \
    "vfmax.vf       v17, v17, " _MIN_F "                          \n\t" \
    "vfmax.vf       v24, v24, " _MIN_F "                          \n\t" \
    "vfmax.vf       v25, v25, " _MIN_F "                          \n\t" \
    "vfmax.vf       v18, v18, " _MIN_F "                          \n\t" \
    "vfmax.vf       v19, v19, " _MIN_F "                          \n\t" \
    "vfmax.vf       v26, v26, " _MIN_F "                          \n\t" \
    "vfmax.vf       v27, v27, " _MIN_F "                          \n\t" \
    "vfmax.vf       v20, v20, " _MIN_F "                          \n\t" \
    "vfmax.vf       v21, v21, " _MIN_F "                          \n\t" \
    "vfmax.vf       v28, v28, " _MIN_F "                          \n\t" \
    "vfmax.vf       v29, v29, " _MIN_F "                          \n\t" \
    "vfmax.vf       v22, v22, " _MIN_F "                          \n\t" \
    "vfmax.vf       v23, v23, " _MIN_F "                          \n\t" \
    "vfmax.vf       v30, v30, " _MIN_F "                          \n\t" \
    "vfmax.vf       v31, v31, " _MIN_F "                          \n\t" \
    "vfmin.vf       v16, v16, " _MAX_F "                          \n\t" \
    "vfmin.vf       v17, v17, " _MAX_F "                          \n\t" \
    "vfmin.vf       v24, v24, " _MAX_F "                          \n\t" \
    "vfmin.vf       v25, v25, " _MAX_F "                          \n\t" \
    "vfmin.vf       v18, v18, " _MAX_F "                          \n\t" \
    "vfmin.vf       v19, v19, " _MAX_F "                          \n\t" \
    "vfmin.vf       v26, v26, " _MAX_F "                          \n\t" \
    "vfmin.vf       v27, v27, " _MAX_F "                          \n\t" \
    "vfmin.vf       v20, v20, " _MAX_F "                          \n\t" \
    "vfmin.vf       v21, v21, " _MAX_F "                          \n\t" \
    "vfmin.vf       v28, v28, " _MAX_F "                          \n\t" \
    "vfmin.vf       v29, v29, " _MAX_F "                          \n\t" \
    "vfmin.vf       v22, v22, " _MAX_F "                          \n\t" \
    "vfmin.vf       v23, v23, " _MAX_F "                          \n\t" \
    "vfmin.vf       v30, v30, " _MAX_F "                          \n\t" \
    "vfmin.vf       v31, v31, " _MAX_F "                          \n\t" \
    "vfmv.v.f       v0 , " _TAIL_ZP "                             \n\t" \
    "vfmadd.vf      v16, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v17, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v24, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v25, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v18, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v19, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v26, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v27, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v20, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v21, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v28, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v29, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v22, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v23, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v30, " _OUT_SCALE ", v0                       \n\t" \
    "vfmadd.vf      v31, " _OUT_SCALE ", v0                       \n\t" \
    "addi           " _TMP_MR ", " _DIM_NR ", 7                   \n\t" \
    "srli           " _TMP_MR ", " _TMP_MR ", 3                   \n\t" \
    "slli           " _TMP_MR ", " _TMP_MR ", 6                   \n\t" \
    "vsetvli        " _TMP_VL ", " _TMP_MR ", e8, m2, tu, mu      \n\t" \
    "vle8.v         v0, (" _OUT_PTR ")                            \n\t" \
    "CMP_0%=:                                                     \n\t" \
    "vfwcvt.f.x.v   v8, v0                                        \n\t" \
    "vsetvli        " _TMP_VL ", zero, e16, m4, tu, mu            \n\t" \
    "vfwcvt.f.f.v   v0, v8                                        \n\t" \
    "vsetvli        " _B_SUB0 ", zero, e32, m1, tu, mu            \n\t" \
    "vfmacc.vf      v16, " _RHS_SCALE ", v0                       \n\t" \
    "vfmacc.vf      v17, " _RHS_SCALE ", v1                       \n\t" \
    "vfmacc.vf      v18, " _RHS_SCALE ", v2                       \n\t" \
    "vfmacc.vf      v19, " _RHS_SCALE ", v3                       \n\t" \
    "vfmacc.vf      v20, " _RHS_SCALE ", v4                       \n\t" \
    "vfmacc.vf      v21, " _RHS_SCALE ", v5                       \n\t" \
    "vfmacc.vf      v22, " _RHS_SCALE ", v6                       \n\t" \
    "vfmacc.vf      v23, " _RHS_SCALE ", v7                       \n\t" \
    "vsetvli        " _TMP_VL ", " _TMP_MR ", e8, m2, tu, mu      \n\t" \
    "addi           " _TMP_VL ", " _DIM_MR ", -8                  \n\t" \
    "blez           " _TMP_VL ", CMP_1%=                          \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "vle8.v         v0, (" _B_SUB0 ")                             \n\t" \
    "CMP_1%=:                                                     \n\t" \
    "vfwcvt.f.x.v   v8, v0                                        \n\t" \
    "vsetvli        " _TMP_VL ", zero, e16, m4, tu, mu            \n\t" \
    "vfwcvt.f.f.v   v0, v8                                        \n\t" \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    "vfmacc.vf      v24, " _RHS_SCALE ", v0                       \n\t" \
    "vfmacc.vf      v25, " _RHS_SCALE ", v1                       \n\t" \
    "vfmacc.vf      v26, " _RHS_SCALE ", v2                       \n\t" \
    "vfmacc.vf      v27, " _RHS_SCALE ", v3                       \n\t" \
    "vfmacc.vf      v28, " _RHS_SCALE ", v4                       \n\t" \
    "vfmacc.vf      v29, " _RHS_SCALE ", v5                       \n\t" \
    "vfmacc.vf      v30, " _RHS_SCALE ", v6                       \n\t" \
    "vfmacc.vf      v31, " _RHS_SCALE ", v7                       \n\t" \
    "vfcvt.x.f.v    v0, v16                                       \n\t" \
    "vfcvt.x.f.v    v1, v17                                       \n\t" \
    "vfcvt.x.f.v    v2, v18                                       \n\t" \
    "vfcvt.x.f.v    v3, v19                                       \n\t" \
    "vfcvt.x.f.v    v4, v20                                       \n\t" \
    "vfcvt.x.f.v    v5, v21                                       \n\t" \
    "vfcvt.x.f.v    v6, v22                                       \n\t" \
    "vfcvt.x.f.v    v7, v23                                       \n\t" \
    "vfcvt.x.f.v    v8 ,v24                                       \n\t" \
    "vfcvt.x.f.v    v9 ,v25                                       \n\t" \
    "vfcvt.x.f.v    v10,v26                                       \n\t" \
    "vfcvt.x.f.v    v11,v27                                       \n\t" \
    "vfcvt.x.f.v    v12,v28                                       \n\t" \
    "vfcvt.x.f.v    v13,v29                                       \n\t" \
    "vfcvt.x.f.v    v14,v30                                       \n\t" \
    "vfcvt.x.f.v    v15,v31                                       \n\t" \
    "vsetvli        " _TMP_VL ", zero, e16, m4, tu, mu            \n\t" \
    "vnclip.wi      v16, v0, 0                                    \n\t" \
    "vnclip.wi      v20, v8, 0                                    \n\t" \
    "vsetvli        " _TMP_VL ", zero, e8, m2, tu, mu             \n\t" \
    "vnclip.wi      v0, v16, 0                                    \n\t" \
    "vnclip.wi      v2, v20, 0                                    \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_STORE_S8_M16N32_TWO_ROWS             \
    "addi           " _TMP_MR ", " _DIM_NR ", 7                   \n\t" \
    "srli           " _TMP_MR ", " _TMP_MR ", 3                   \n\t" \
    "slli           " _TMP_MR ", " _TMP_MR ", 6                   \n\t" \
    "vsetvli        " _TMP_VL ", " _TMP_MR ", e8, m2, tu, mu      \n\t" \
    "vse8.v         v0, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -8                  \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse8.v         v2, (" _B_SUB0 ")                             \n\t" \
    "QUIT%=:                                                      \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_STORE_S32_M16N32_TWO_ROWS            \
    "addi           " _TMP_MR ", " _DIM_NR ", 7                   \n\t" \
    "srli           " _TMP_MR ", " _TMP_MR ", 3                   \n\t" \
    "slli           " _TMP_MR ", " _TMP_MR ", 6                   \n\t" \
    "vsetvli        " _TMP_VL ", " _TMP_MR ", e32, m8, tu, mu     \n\t" \
    "vse32.v        v16, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -8                  \n\t" \
    "add            " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "    \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse32.v        v24, (" _B_SUB0 ")                            \n\t" \
    "QUIT%=:                                                      \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PREPROCESS                  \
    "vsetvli        " _TMP_VL ", zero, e16, mf2, tu, mu           \n\t" \
    "vle16.v        v0, (" _SCALE_PTR ")                          \n\t" \
    "addi           " _TMP_MR ", " _DIM_MR ", 0                   \n\t" \
                                                                        \
    "srli           " _TMP_KC ", " _DIM_KC ", 2                   \n\t" \
                                                                        \
    "addi           " _A_ROW0 ", " _IN_A ", 0                     \n\t" \
    "addi           " _A_ROW1 ", " _IN_A ", 8*16                  \n\t" \
    "addi           " _A_ROW2 ", " _IN_A ", 8*16*2                \n\t" \
    "addi           " _A_ROW3 ", " _IN_A ", 8*16*3                \n\t" \
                                                                        \
    "addi           " _B_SUB0 ", " _IN_B ", 0                     \n\t" \
    "addi           " _B_SUB1 ", " _IN_B ", 8*16                  \n\t" \
    "addi           " _B_SUB2 ", " _IN_B ", 8*16*2                \n\t" \
    "addi           " _B_SUB3 ", " _IN_B ", 8*16*3                \n\t" \
                                                                        \
    "vsetvli        " _TMP_VL ", x0, e8, m1, tu, mu               \n\t" \
    "vxor.vv        v6, v4, v4                                    \n\t" \
    "smt.vpack.vv   v8, v6, v6, 2                                 \n\t" \
                                                                        \
    "smt.vpack.vv   v16, v8, v8, 3                                \n\t" \
    "smt.vpack.vv   v18, v9, v9, 3                                \n\t" \
                                                                        \
    "smt.vpack.vv   v20, v8, v8, 3                                \n\t" \
    "smt.vpack.vv   v22, v9, v9, 3                                \n\t" \
                                                                        \
    "smt.vpack.vv   v24, v8, v8, 3                                \n\t" \
    "smt.vpack.vv   v26, v9, v9, 3                                \n\t" \
                                                                        \
    "smt.vpack.vv   v28, v8, v8, 3                                \n\t" \
    "smt.vpack.vv   v30, v9, v9, 3                                \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_COMPUTE                     \
    "li             " _TMP5 ", 16                                 \n\t" \
    "li             " _TMP6 ", 24                                 \n\t" \
                                                                        \
    "ble            " _DIM_MR ", " _TMP5 ", _Branch_M16N32K16%=   \n\t" \
    "ble            " _DIM_MR ", " _TMP6 ", _Branch_M24N32K16%=   \n\t" \
    "j              _Branch_M32N32K16%=                           \n\t" \
                                                                        \
    "_Branch_M16N32K16%=:                                         \n\t" \
                                                                        \
    "blez           " _TMP_KC ", M16N32K16_TAIL%=                 \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_M16                                \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
                                                                        \
    "blez           " _TMP_KC ", M16N32K16_MAIN_LPND%=            \n\t" \
    "M16N32K16_MAINLOOP%=:                                        \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M16N32K16_M1 MMT4D_QUANTIZE_M16N32K16_M2             \
                                                                        \
    MMT4D_QUANTIZE_M16N32K16_M3 MMT4D_QUANTIZE_M16N32K16_M4             \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "bgtz           " _TMP_KC ", M16N32K16_MAINLOOP%=             \n\t" \
    "M16N32K16_MAIN_LPND%=:                                       \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M16N32K16_M1 MMT4D_QUANTIZE_M16N32K16_M2             \
                                                                        \
    MMT4D_QUANTIZE_M16N32K16_E3 MMT4D_QUANTIZE_M16N32K16_E4             \
                                                                        \
    "M16N32K16_TAIL%=:                                            \n\t" \
                                                                        \
    "andi           " _TMP_KC ", " _DIM_KC ", 3                   \n\t" \
    "blez           " _TMP_KC ", POST_PROCESS%=                   \n\t" \
                                                                        \
    "M16N32K16_TAIL_LPST%=:                                       \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_T_M16 MMT4D_QUANTIZE_M16N32K16_E4  \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "bgtz           " _TMP_KC ", M16N32K16_TAIL_LPST%=            \n\t" \
    "j              POST_PROCESS%=                                \n\t" \
                                                                        \
    "_Branch_M24N32K16%=:                                         \n\t" \
                                                                        \
    "blez           " _TMP_KC ", M24N32K16_TAIL%=                 \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_M24                                \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
                                                                        \
    "blez           " _TMP_KC ", M24N32K16_MAIN_LPND%=            \n\t" \
    "M24N32K16_MAINLOOP%=:                                        \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M24N32K16_M1 MMT4D_QUANTIZE_M24N32K16_M2             \
                                                                        \
    MMT4D_QUANTIZE_M24N32K16_M3 MMT4D_QUANTIZE_M24N32K16_M4             \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "bgtz           " _TMP_KC ", M24N32K16_MAINLOOP%=             \n\t" \
    "M24N32K16_MAIN_LPND%=:                                       \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M24N32K16_M1 MMT4D_QUANTIZE_M24N32K16_M2             \
                                                                        \
    MMT4D_QUANTIZE_M24N32K16_E3 MMT4D_QUANTIZE_M24N32K16_E4             \
                                                                        \
    "M24N32K16_TAIL%=:                                            \n\t" \
                                                                        \
    "andi           " _TMP_KC ", " _DIM_KC ", 3                   \n\t" \
    "blez           " _TMP_KC ", POST_PROCESS%=                   \n\t" \
                                                                        \
    "M24N32K16_TAIL_LPST%=:                                       \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_T_M24 MMT4D_QUANTIZE_M24N32K16_E4  \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "bgtz           " _TMP_KC ", M24N32K16_TAIL_LPST%=            \n\t" \
    "j              POST_PROCESS%=                                \n\t" \
                                                                        \
    "_Branch_M32N32K16%=:                                         \n\t" \
                                                                        \
    "blez           " _TMP_KC ", M32N32K16_TAIL%=                 \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD                                    \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
                                                                        \
    "blez           " _TMP_KC ", M32N32K16_MAINLOOP_TAIL%=        \n\t" \
                                                                        \
    "M32N32K16_MAINLOOP%=:                                        \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_M1 MMT4D_QUANTIZE_M32N32K16_M2             \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_M3 MMT4D_QUANTIZE_M32N32K16_M4             \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "bgtz           " _TMP_KC ", M32N32K16_MAINLOOP%=             \n\t" \
                                                                        \
    "M32N32K16_MAINLOOP_TAIL%=:                                   \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_M1 MMT4D_QUANTIZE_M32N32K16_M2             \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_E3 MMT4D_QUANTIZE_M32N32K16_E4             \
                                                                        \
    "M32N32K16_TAIL%=:                                            \n\t" \
                                                                        \
    "andi           " _TMP_KC ", " _DIM_KC ", 3                   \n\t" \
    "blez           " _TMP_KC ", POST_PROCESS%=                   \n\t" \
                                                                        \
    "M32N32K16_TAILLOOP%=:                                        \n\t" \
                                                                        \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_T MMT4D_QUANTIZE_M32N32K16_E4      \
                                                                        \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "bgtz           " _TMP_KC ", M32N32K16_TAILLOOP%=             \n\t" \
                                                                        \
    "POST_PROCESS%=:                                              \n\t"

// ==================================================================
// MMT4D_REPACK_QUANTIZE_X8X8_HP  POSTPROCESS / STORE  sub-stage macros
// ==================================================================

// Add-bias fragment (used by rq_bias_clip, rq_bias_clip_inplaceadd)
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS                    \
    "blez           " _BIAS_PTR ", L_finish_bias%=                \n\t" \
    "vsetvli        " _TMP_VL ", zero, e16, mf2, tu, mu           \n\t" \
    "vle16.v        v4, (" _BIAS_PTR ")                           \n\t" \
    "vsetvli        " _TMP_VL ", x0, e8, m1, tu, mu               \n\t" \
    "smt.vpack.vv   v6, v4, v4, 1                                 \n\t" \
    "smt.vpack.vv   v8, v6, v6, 2                                 \n\t" \
    "smt.vpack.vv   v0, v8, v8, 3                                 \n\t" \
    "smt.vpack.vv   v2, v9, v9, 3                                 \n\t" \
    "vsetvli        " _TMP_VL ", x0, e16, m1, tu, mu              \n\t" \
    "vfadd.vv       v16, v16, v0                                  \n\t" \
    "vfadd.vv       v17, v17, v1                                  \n\t" \
    "vfadd.vv       v18, v18, v2                                  \n\t" \
    "vfadd.vv       v19, v19, v3                                  \n\t" \
    "vfadd.vv       v20, v20, v0                                  \n\t" \
    "vfadd.vv       v21, v21, v1                                  \n\t" \
    "vfadd.vv       v22, v22, v2                                  \n\t" \
    "vfadd.vv       v23, v23, v3                                  \n\t" \
    "vfadd.vv       v24, v24, v0                                  \n\t" \
    "vfadd.vv       v25, v25, v1                                  \n\t" \
    "vfadd.vv       v26, v26, v2                                  \n\t" \
    "vfadd.vv       v27, v27, v3                                  \n\t" \
    "vfadd.vv       v28, v28, v0                                  \n\t" \
    "vfadd.vv       v29, v29, v1                                  \n\t" \
    "vfadd.vv       v30, v30, v2                                  \n\t" \
    "vfadd.vv       v31, v31, v3                                  \n\t" \
    "L_finish_bias%=:                                             \n\t"

// Integer clamp + narrow to s8
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_RQ_INT_NARROW               \
    "vsetvli        " _TMP_VL ", zero, e16, m8, tu, mu            \n\t" \
    "vfcvt.x.f.v    v16, v16                                      \n\t" \
    "vfcvt.x.f.v    v24, v24                                      \n\t" \
    "vmax.vx        v16, v16, " _MIN_VAL "                        \n\t" \
    "vmax.vx        v24, v24, " _MIN_VAL "                        \n\t" \
    "vmin.vx        v16, v16, " _MAX_VAL "                        \n\t" \
    "vmin.vx        v24, v24, " _MAX_VAL "                        \n\t" \
    "vsetvli        " _TMP_VL ", zero, e8, m2, tu, mu             \n\t" \
    "vnclip.wx      v0, v16, zero                                 \n\t" \
    "vnclip.wx      v4, v20, zero                                 \n\t" \
    "vnclip.wx      v8, v24, zero                                 \n\t" \
    "vnclip.wx      v12, v28, zero                                \n\t"

// Store setup: compute repack row count and vl
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_SETUP_S8              \
    "addi           " _TMP_MR ", " _DIM_NR ", 7                   \n\t" \
    "srli           " _TMP_MR ", " _TMP_MR ", 3                   \n\t" \
    "slli           " _TMP_MR ", " _TMP_MR ", 6                   \n\t" \
    "addi           " _TMP_KC ", " _DIM_MR ", 7                   \n\t" \
    "srli           " _TMP_KC ", " _TMP_KC ", 3                   \n\t"

// Repack s8 store (4 rows, using %[out] + %[os0] stride)
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_REPACK_STORE_S8             \
    "vsetvli        " _TMP_VL ", " _TMP_MR ", e8, m2, tu, mu      \n\t" \
    "vse8.v         v0, (" _OUT_PTR ")                            \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _OUT_STRIDE "   \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "beqz           " _TMP_KC ", STORE_END%=                      \n\t" \
    "vse8.v         v4, (" _OUT_PTR ")                            \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _OUT_STRIDE "   \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "beqz           " _TMP_KC ", STORE_END%=                      \n\t" \
    "vse8.v         v8, (" _OUT_PTR ")                            \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _OUT_STRIDE "   \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", -1                  \n\t" \
    "beqz           " _TMP_KC ", STORE_END%=                      \n\t" \
    "vse8.v         v12, (" _OUT_PTR ")                           \n\t" \
    "STORE_END%=:                                                 \n\t"

// Pack f16 results for repack output layout
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PACK_F16                    \
    "smt.vpack.vv     v0, v16, v17, 1                             \n\t" \
    "smt.vpack.vv     v2, v20, v21, 1                             \n\t" \
    "smt.vpack.vv     v4, v24, v25, 1                             \n\t" \
    "smt.vpack.vv     v6, v28, v29, 1                             \n\t" \
    "smt.vpack.vv     v8, v18, v19, 1                             \n\t" \
    "smt.vpack.vv     v10, v22, v23, 1                            \n\t" \
    "smt.vpack.vv     v12, v26, v27, 1                            \n\t" \
    "smt.vpack.vv     v14, v30, v31, 1                            \n\t"

// Pointer setup for inplaceadd (s1,s2,s3 repack row pointers)
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_INPLACEADD_PTR_SETUP        \
    "add              " _B_SUB0 ", " _OUT_PTR ", " _OUT_STRIDE "  \n\t" \
    "add              " _B_SUB1 ", " _B_SUB0 ", " _OUT_STRIDE "   \n\t" \
    "add              " _B_SUB2 ", " _B_SUB1 ", " _OUT_STRIDE "   \n\t"

// FP16 clamp (vfmax/vfmin with %[min_f]/%[max_f])
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_CLAMP_FP16                  \
    "vsetvli          " _TMP_VL ", zero, e16, m8, tu, mu          \n\t" \
    "vfmax.vf         v16, v16, " _MIN_F "                        \n\t" \
    "vfmax.vf         v24, v24, " _MIN_F "                        \n\t" \
    "vfmin.vf         v16, v16, " _MAX_F "                        \n\t" \
    "vfmin.vf         v24, v24, " _MAX_F "                        \n\t"

// Load existing s8 data per repack row
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_LOAD_EXISTING_S8            \
    "vsetvli          " _TMP_VL ", " _TMP_MR ", e8, m2, tu, mu    \n\t" \
    "vle8.v           v8, (" _OUT_PTR ")                          \n\t" \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "beqz             " _TMP_KC ", LOAD_END%=                     \n\t" \
    "vle8.v           v10, (" _B_SUB0 ")                          \n\t" \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "beqz             " _TMP_KC ", LOAD_END%=                     \n\t" \
    "vle8.v           v12, (" _B_SUB1 ")                          \n\t" \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "beqz             " _TMP_KC ", LOAD_END%=                     \n\t" \
    "vle8.v           v14, (" _B_SUB2 ")                          \n\t" \
    "LOAD_END%=:                                                  \n\t"

// Convert loaded s8 to fp16, fuse, requantize
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_FUSE_INPLACEADD             \
    "vfwcvt.f.x.v     v0, v8                                      \n\t" \
    "vfwcvt.f.x.v     v4, v10                                     \n\t" \
    "vfwcvt.f.x.v     v8, v12                                     \n\t" \
    "vfwcvt.f.x.v     v12, v14                                    \n\t" \
    "vsetvli          " _TMP_VL ", zero, e16, m8, tu, mu          \n\t" \
    "vfsub.vf         v0, v0,  " _IN_ZP "                         \n\t" \
    "vfsub.vf         v8, v8,  " _IN_ZP "                         \n\t" \
    "vfmul.vf         v0,  v0, " _IN_SCALE "                      \n\t" \
    "vfmul.vf         v8,  v8, " _IN_SCALE "                      \n\t" \
    "vfadd.vv         v16, v16, v0                                \n\t" \
    "vfadd.vv         v24, v24, v8                                \n\t" \
    "vfmul.vf         v16, v16, " _OUT_SCALE "                    \n\t" \
    "vfmul.vf         v24, v24, " _OUT_SCALE "                    \n\t" \
    "vfadd.vf         v16, v16, " _OUT_ZP "                       \n\t" \
    "vfadd.vf         v24, v24, " _OUT_ZP "                       \n\t" \
    "vfcvt.x.f.v      v16, v16                                    \n\t" \
    "vfcvt.x.f.v      v24, v24                                    \n\t" \
    "vsetvli          " _TMP_VL ", " _TMP_MR ", e8, m2, tu, mu    \n\t" \
    "vnclip.wx        v0, v16, zero                               \n\t" \
    "vnclip.wx        v4, v20, zero                               \n\t" \
    "vnclip.wx        v8, v24, zero                               \n\t" \
    "vnclip.wx        v12, v28, zero                              \n\t"

// Repack s8 store using s1/s2/s3 pointers (for inplaceadd)
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_REPACK_STORE_S8_INPLACE     \
    "addi             " _TMP_KC ", " _DIM_MR ", 7                 \n\t" \
    "srli             " _TMP_KC ", " _TMP_KC ", 3                 \n\t" \
    "vse8.v           v0, (" _OUT_PTR ")                          \n\t" \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "beqz             " _TMP_KC ", STORE_END%=                    \n\t" \
    "vse8.v           v4, (" _B_SUB0 ")                           \n\t" \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "beqz             " _TMP_KC ", STORE_END%=                    \n\t" \
    "vse8.v           v8, (" _B_SUB1 ")                           \n\t" \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "beqz             " _TMP_KC ", STORE_END%=                    \n\t" \
    "vse8.v           v12, (" _B_SUB2 ")                          \n\t" \
    "STORE_END%=:                                                 \n\t"

// Add-bias (variant for bias_clip, different register allocation)
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS_V2                 \
    "blez           " _BIAS_PTR ", L_finish_bias%=                \n\t" \
    "vsetvli        " _TMP_VL ", zero, e16, mf2, tu, mu           \n\t" \
    "vle16.v        v8, (" _BIAS_PTR ")                           \n\t" \
    "vsetvli        " _TMP_VL ", zero, e16, m1, tu, mu            \n\t" \
    "smt.vpack.vv   v4, v8, v8, 1                                 \n\t" \
    "smt.vpack.vv   v6, v4, v4, 2                                 \n\t" \
    "smt.vpack.vv   v0, v6, v6, 3                                 \n\t" \
    "smt.vpack.vv   v2, v7, v7, 3                                 \n\t" \
    "vfadd.vv       v16, v16, v0                                  \n\t" \
    "vfadd.vv       v17, v17, v1                                  \n\t" \
    "vfadd.vv       v18, v18, v2                                  \n\t" \
    "vfadd.vv       v19, v19, v3                                  \n\t" \
    "vfadd.vv       v20, v20, v0                                  \n\t" \
    "vfadd.vv       v21, v21, v1                                  \n\t" \
    "vfadd.vv       v22, v22, v2                                  \n\t" \
    "vfadd.vv       v23, v23, v3                                  \n\t" \
    "vfadd.vv       v24, v24, v0                                  \n\t" \
    "vfadd.vv       v25, v25, v1                                  \n\t" \
    "vfadd.vv       v26, v26, v2                                  \n\t" \
    "vfadd.vv       v27, v27, v3                                  \n\t" \
    "vfadd.vv       v28, v28, v0                                  \n\t" \
    "vfadd.vv       v29, v29, v1                                  \n\t" \
    "vfadd.vv       v30, v30, v2                                  \n\t" \
    "vfadd.vv       v31, v31, v3                                  \n\t" \
    "L_finish_bias%=:                                             \n\t"

// Nearbyintf: round fp16 values to nearest integer in float domain
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_NEARBYINTF                  \
    "vsetvli        " _TMP_VL ", zero, e16, m1, tu, mu            \n\t" \
    "vfcvt.x.f.v    v16, v16                                      \n\t" \
    "vfcvt.x.f.v    v17, v17                                      \n\t" \
    "vfcvt.x.f.v    v18, v18                                      \n\t" \
    "vfcvt.x.f.v    v19, v19                                      \n\t" \
    "vfcvt.x.f.v    v20, v20                                      \n\t" \
    "vfcvt.x.f.v    v21, v21                                      \n\t" \
    "vfcvt.x.f.v    v22, v22                                      \n\t" \
    "vfcvt.x.f.v    v23, v23                                      \n\t" \
    "vfcvt.x.f.v    v24, v24                                      \n\t" \
    "vfcvt.x.f.v    v25, v25                                      \n\t" \
    "vfcvt.x.f.v    v26, v26                                      \n\t" \
    "vfcvt.x.f.v    v27, v27                                      \n\t" \
    "vfcvt.x.f.v    v28, v28                                      \n\t" \
    "vfcvt.x.f.v    v29, v29                                      \n\t" \
    "vfcvt.x.f.v    v30, v30                                      \n\t" \
    "vfcvt.x.f.v    v31, v31                                      \n\t" \
    "vfcvt.f.x.v    v0,  v16                                      \n\t" \
    "vfcvt.f.x.v    v1,  v17                                      \n\t" \
    "vfcvt.f.x.v    v2,  v18                                      \n\t" \
    "vfcvt.f.x.v    v3,  v19                                      \n\t" \
    "vfcvt.f.x.v    v4,  v20                                      \n\t" \
    "vfcvt.f.x.v    v5,  v21                                      \n\t" \
    "vfcvt.f.x.v    v6,  v22                                      \n\t" \
    "vfcvt.f.x.v    v7,  v23                                      \n\t" \
    "vfcvt.f.x.v    v8,  v24                                      \n\t" \
    "vfcvt.f.x.v    v9,  v25                                      \n\t" \
    "vfcvt.f.x.v    v10, v26                                      \n\t" \
    "vfcvt.f.x.v    v11, v27                                      \n\t" \
    "vfcvt.f.x.v    v12, v28                                      \n\t" \
    "vfcvt.f.x.v    v13, v29                                      \n\t" \
    "vfcvt.f.x.v    v14, v30                                      \n\t" \
    "vfcvt.f.x.v    v15, v31                                      \n\t"

// Per-element min/max clamp
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_CLAMP_MINMAX                \
    "vfmin.vf       v16, v0, " _MAX_F "                           \n\t" \
    "vfmin.vf       v17, v1, " _MAX_F "                           \n\t" \
    "vfmin.vf       v18, v2, " _MAX_F "                           \n\t" \
    "vfmin.vf       v19, v3, " _MAX_F "                           \n\t" \
    "vfmin.vf       v20, v4, " _MAX_F "                           \n\t" \
    "vfmin.vf       v21, v5, " _MAX_F "                           \n\t" \
    "vfmin.vf       v22, v6, " _MAX_F "                           \n\t" \
    "vfmin.vf       v23, v7, " _MAX_F "                           \n\t" \
    "vfmin.vf       v24, v8, " _MAX_F "                           \n\t" \
    "vfmin.vf       v25, v9, " _MAX_F "                           \n\t" \
    "vfmin.vf       v26, v10," _MAX_F "                           \n\t" \
    "vfmin.vf       v27, v11," _MAX_F "                           \n\t" \
    "vfmin.vf       v28, v12," _MAX_F "                           \n\t" \
    "vfmin.vf       v29, v13," _MAX_F "                           \n\t" \
    "vfmin.vf       v30, v14," _MAX_F "                           \n\t" \
    "vfmin.vf       v31, v15," _MAX_F "                           \n\t" \
    "vfmax.vf       v0, v16, " _MIN_F "                           \n\t" \
    "vfmax.vf       v1, v17, " _MIN_F "                           \n\t" \
    "vfmax.vf       v2, v18, " _MIN_F "                           \n\t" \
    "vfmax.vf       v3, v19, " _MIN_F "                           \n\t" \
    "vfmax.vf       v4, v20, " _MIN_F "                           \n\t" \
    "vfmax.vf       v5, v21, " _MIN_F "                           \n\t" \
    "vfmax.vf       v6, v22, " _MIN_F "                           \n\t" \
    "vfmax.vf       v7, v23, " _MIN_F "                           \n\t" \
    "vfmax.vf       v8, v24, " _MIN_F "                           \n\t" \
    "vfmax.vf       v9, v25, " _MIN_F "                           \n\t" \
    "vfmax.vf       v10,v26, " _MIN_F "                           \n\t" \
    "vfmax.vf       v11,v27, " _MIN_F "                           \n\t" \
    "vfmax.vf       v12,v28, " _MIN_F "                           \n\t" \
    "vfmax.vf       v13,v29, " _MIN_F "                           \n\t" \
    "vfmax.vf       v14,v30, " _MIN_F "                           \n\t" \
    "vfmax.vf       v15,v31, " _MIN_F "                           \n\t"

// Row-by-row f16 store with mc-block structure
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_F16_MC_ROWS           \
    "vsetvli        " _TMP_VL ", zero, e16, m1, tu, mu            \n\t" \
    "mv             " _TMP1 ", " _DIM_NR "                        \n\t" \
    "mv             " _B_SUB0 ", " _OUT_PTR "                     \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _OUT_STRIDE "   \n\t" \
    "vse16.v        v0, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC1%=                        \n\t" \
    "vse16.v        v1, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC1%=                        \n\t" \
    "vse16.v        v2, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC1%=                        \n\t" \
    "vse16.v        v3, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC1%=                        \n\t" \
    "STORE_MC1%=:                                                 \n\t" \
    "addi           " _TMP1 ",  " _DIM_MR ", -8                   \n\t" \
    "blez           " _TMP1 ", STORE_END%=                        \n\t" \
    "mv             " _TMP1 ", " _DIM_NR "                        \n\t" \
    "mv             " _B_SUB0 ", " _OUT_PTR "                     \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _OUT_STRIDE "   \n\t" \
    "vse16.v        v4, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC2%=                        \n\t" \
    "vse16.v        v5, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC2%=                        \n\t" \
    "vse16.v        v6, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC2%=                        \n\t" \
    "vse16.v        v7, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC2%=                        \n\t" \
    "STORE_MC2%=:                                                 \n\t" \
    "addi           " _TMP1 ",  " _DIM_MR ", -16                  \n\t" \
    "blez           " _TMP1 ", STORE_END%=                        \n\t" \
    "mv             " _TMP1 ", " _DIM_NR "                        \n\t" \
    "mv             " _B_SUB0 ", " _OUT_PTR "                     \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _OUT_STRIDE "   \n\t" \
    "vse16.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC3%=                        \n\t" \
    "vse16.v        v9, (" _B_SUB0 ")                             \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC3%=                        \n\t" \
    "vse16.v        v10, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC3%=                        \n\t" \
    "vse16.v        v11, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_MC3%=                        \n\t" \
    "STORE_MC3%=:                                                 \n\t" \
    "addi           " _TMP1 ",  " _DIM_MR ", -24                  \n\t" \
    "blez           " _TMP1 ", STORE_END%=                        \n\t" \
    "mv             " _TMP1 ", " _DIM_NR "                        \n\t" \
    "mv             " _B_SUB0 ", " _OUT_PTR "                     \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _OUT_STRIDE "   \n\t" \
    "vse16.v        v12, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_END%=                        \n\t" \
    "vse16.v        v13, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_END%=                        \n\t" \
    "vse16.v        v14, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_END%=                        \n\t" \
    "vse16.v        v15, (" _B_SUB0 ")                            \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", -8                      \n\t" \
    "add            " _B_SUB0 ", " _B_SUB0 ", " _LDC "            \n\t" \
    "blez           " _TMP1 ", STORE_END%=                        \n\t" \
    "STORE_END%=:                                                 \n\t"

// Composite POSTPROCESS + STORE for repack HP variants

// --- rq_bias_clip ---
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_RQ              \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS                        \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_RQ_INT_NARROW                   \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_SETUP_S8

#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_RQ                    \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_REPACK_STORE_S8

// --- rq_bias_clip_inplaceadd ---
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_INPLACEADD      \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS                        \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_INPLACEADD_PTR_SETUP            \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_SETUP_S8                  \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_CLAMP_FP16                      \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_LOAD_EXISTING_S8                \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_FUSE_INPLACEADD

#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_INPLACEADD            \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_REPACK_STORE_S8_INPLACE

// --- f16 (plain) ---
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_F16             \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PACK_F16

#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_F16                   \
    "vsetvli          " _TMP_VL ", zero, e32, m8, tu, mu          \n\t" \
    "vse32.v          v0, (" _OUT_PTR ")                          \n\t" \
    "sh2add           " _OUT_PTR ", " _TMP_VL ", " _OUT_PTR "     \n\t" \
    "vse32.v          v8, (" _OUT_PTR ")                          \n\t"

// --- f16_inplaceadd ---
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_F16_INPLACEADD  \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PACK_F16                        \
    "vsetvli          " _TMP_VL ", zero, e16, m8, tu, mu          \n\t" \
    "sh1add           " _A_ROW0 ", " _TMP_VL ", " _OUT_PTR "      \n\t" \
    "vle16.v          v16, (" _OUT_PTR ")                         \n\t" \
    "vle16.v          v24, (" _A_ROW0 ")                          \n\t" \
    "vfadd.vv         v0, v0, v16                                 \n\t" \
    "vfadd.vv         v8, v8, v24                                 \n\t"

#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_F16_INPLACEADD        \
    "vse16.v          v0, (" _OUT_PTR ")                          \n\t" \
    "vse16.v          v8, (" _A_ROW0 ")                           \n\t"

// --- f16_bias_clip ---
#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_BIAS_CLIP       \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS_V2                     \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_NEARBYINTF                      \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_CLAMP_MINMAX

#define MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_BIAS_CLIP             \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_STORE_F16_MC_ROWS

// ==================================================================
// MMT4D_QUANTIZE_X8X8_HP  stage macros (non-repack)
// ==================================================================

#define MMT4D_QUANTIZE_X8X8_HP_ENABLE_PAST 1

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_PREPROCESS                         \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_PREPROCESS

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE                            \
    MMT4D_REPACK_QUANTIZE_X8X8_HP_STAGE_COMPUTE

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS                           \
    "blez             " _BIAS_PTR ", L_finish_bias%=              \n\t" \
    "vsetvli          " _TMP_VL ", zero, e16, mf2, tu, mu         \n\t" \
    "vle16.v          v4, (" _BIAS_PTR ")                         \n\t" \
    "vsetvli          " _TMP_VL ", x0, e8, m1, tu, mu             \n\t" \
    "smt.vpack.vv     v6, v4, v4, 1                               \n\t" \
    "smt.vpack.vv     v8, v6, v6, 2                               \n\t" \
    "smt.vpack.vv     v0, v8, v8, 3                               \n\t" \
    "smt.vpack.vv     v2, v9, v9, 3                               \n\t" \
    "vsetvli          " _TMP_VL ", x0, e16, m1, tu, mu            \n\t" \
    "vfadd.vv         v16, v16, v0                                \n\t" \
    "vfadd.vv         v17, v17, v1                                \n\t" \
    "vfadd.vv         v18, v18, v2                                \n\t" \
    "vfadd.vv         v19, v19, v3                                \n\t" \
    "vfadd.vv         v20, v20, v0                                \n\t" \
    "vfadd.vv         v21, v21, v1                                \n\t" \
    "vfadd.vv         v22, v22, v2                                \n\t" \
    "vfadd.vv         v23, v23, v3                                \n\t" \
    "vfadd.vv         v24, v24, v0                                \n\t" \
    "vfadd.vv         v25, v25, v1                                \n\t" \
    "vfadd.vv         v26, v26, v2                                \n\t" \
    "vfadd.vv         v27, v27, v3                                \n\t" \
    "vfadd.vv         v28, v28, v0                                \n\t" \
    "vfadd.vv         v29, v29, v1                                \n\t" \
    "vfadd.vv         v30, v30, v2                                \n\t" \
    "vfadd.vv         v31, v31, v3                                \n\t" \
    "L_finish_bias%=:                                             \n\t"

#if MMT4D_QUANTIZE_X8X8_HP_ENABLE_PAST
#define MMT4D_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS_OPTIONAL MMT4D_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS
#else
#define MMT4D_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS_OPTIONAL
#endif

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_PACK_RESHAPE                       \
    "vsetvli          " _TMP_VL ", x0, e64, m1, tu, mu            \n\t" \
    "smt.vpack.vv     v0, v16, v18, 3                             \n\t" \
    "smt.vpack.vv     v2, v17, v19, 3                             \n\t" \
    "smt.vpack.vv     v4, v20, v22, 3                             \n\t" \
    "smt.vpack.vv     v6, v21, v23, 3                             \n\t" \
    "vsetvli          " _TMP_VL ", x0, e64, m1, tu, mu            \n\t" \
    "smt.vpack.vv     v8, v0, v1, 0                               \n\t" \
    "smt.vpack.vv     v10, v2, v3, 0                              \n\t" \
    "smt.vpack.vv     v12, v4, v5, 0                              \n\t" \
    "smt.vpack.vv     v14, v6, v7, 0                              \n\t" \
    "smt.vpack.vv     v16, v8, v10, 1                             \n\t" \
    "smt.vpack.vv     v18, v9, v11, 1                             \n\t" \
    "smt.vpack.vv     v20, v12, v14, 1                            \n\t" \
    "smt.vpack.vv     v22, v13, v15, 1                            \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE                              \
    "beq              " _DIM_MR ", " _B_SUB1 ", M16%=             \n\t" \
    "blt              " _DIM_MR ", " _B_SUB0 ", M_lt32%=          \n\t" \
    "M32%=:                                                       \n\t" \
    MMT4D_QUANTIZE_M32N32_VSLIDEDOWN_P0 MMT4D_QUANTIZE_M32N32_VSTORE_M16_P0 \
        MMT4D_QUANTIZE_M32N32_VSLIDEDOWN_P1 MMT4D_QUANTIZE_M32N32_VSTORE_M16_P1 \
    "j                QUIT%=                                      \n\t" \
    "M16%=:                                                       \n\t" \
    MMT4D_QUANTIZE_M32N32_VSLIDEDOWN_P0 MMT4D_QUANTIZE_M32N32_VSTORE_M16_P0 \
    "j                QUIT%=                                      \n\t" \
    "M_lt32%=:                                                    \n\t" \
    MMT4D_QUANTIZE_M32N32_STORE_M_LT32                                  \
    "QUIT%=:                                                      \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_SETUP                        \
    "li               " _B_SUB0 ", 32                             \n\t" \
    "li               " _B_SUB1 ", 16                             \n\t" \
    "slli             " _A_ROW0 ", " _C_ROW_STR ", 4              \n\t" \
    "add              " _A_ROW1 ", " _OUT_PTR ", " _A_ROW0 "      \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_CLAMP_NARROW_S8                    \
    "vsetvli          " _TMP_VL ", zero, e16, m8, tu, mu          \n\t" \
    "vfmin.vf         v16, v16, " _MAX_VAL "                      \n\t" \
    "vfmin.vf         v24, v24, " _MAX_VAL "                      \n\t" \
    "vfmax.vf         v16, v16, " _MIN_VAL "                      \n\t" \
    "vfmax.vf         v24, v24, " _MIN_VAL "                      \n\t" \
    "vsetvli          " _TMP_VL ", zero, e8, m4, tu, mu           \n\t" \
    "vfncvt.x.f.w     v16, v16                                    \n\t" \
    "vfncvt.x.f.w     v20, v24                                    \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_CLAMP_FP16                         \
    "vsetvli          " _TMP_VL ", zero, e16, m8, tu, mu          \n\t" \
    "vfmax.vf         v16, v16, " _MIN_VAL "                      \n\t" \
    "vfmax.vf         v24, v24, " _MIN_VAL "                      \n\t" \
    "vfmin.vf         v16, v16, " _MAX_VAL "                      \n\t" \
    "vfmin.vf         v24, v24, " _MAX_VAL "                      \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_RQ                     \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS_OPTIONAL                      \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_CLAMP_NARROW_S8                        \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_SETUP                            \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_PACK_RESHAPE

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_RQ                           \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_INPLACEADD             \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS_OPTIONAL                      \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_CLAMP_FP16                             \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_SETUP                            \
    MMT4D_QUANTIZE_FUSION_ADD_M32                                       \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_PACK_RESHAPE

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_INPLACEADD                   \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_ADD                    \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_ADD_BIAS_OPTIONAL                      \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_CLAMP_FP16                             \
    "ld               " _B_SUB0 ", %[out_rhs]                     \n\t" \
    "ld               " _B_SUB1 ", %[out_rhs_stride]              \n\t" \
    "slli             " _A_ROW0 ", " _B_SUB1 ", 4                 \n\t" \
    "add              " _A_ROW1 ", " _B_SUB0 ", " _A_ROW0 "       \n\t" \
    MMT4D_QUANTIZE_FUSION_ADD_M32_IMPL(_B_SUB0, _A_ROW1, _B_SUB1)       \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_SETUP                            \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_PACK_RESHAPE

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_ADD                          \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_FP16_16ROWS                  \
    "vsetvli        " _TMP_VL ", " _DIM_NR ", e16, m1, tu, mu     \n\t" \
    "vse16.v        v0, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v1, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v2, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v3, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v4, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v5, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v6, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v7, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v8, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v9, (" _OUT_PTR ")                            \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v10, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v11, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v12, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v13, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v14, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t" \
    "vse16.v        v15, (" _OUT_PTR ")                           \n\t" \
    "addi           " _DIM_MR ", " _DIM_MR ", -1                  \n\t" \
    "add            " _OUT_PTR ", " _OUT_PTR ", " _LDC "          \n\t" \
    "blez           " _DIM_MR ", QUIT%=                           \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_PACK_LOWER             \
    "smt.vpack.vv     v0, v16, v17, 1                             \n\t" \
    "smt.vpack.vv     v2, v18, v19, 1                             \n\t" \
    "smt.vpack.vv     v4, v20, v21, 1                             \n\t" \
    "smt.vpack.vv     v6, v22, v23, 1                             \n\t" \
    "smt.vpack.vv     v8, v24, v25, 1                             \n\t" \
    "smt.vpack.vv     v10, v26, v27, 1                            \n\t" \
    "smt.vpack.vv     v12, v28, v29, 1                            \n\t" \
    "smt.vpack.vv     v14, v30, v31, 1                            \n\t" \
    "smt.vpack.vv     v16, v0, v2, 2                              \n\t" \
    "smt.vpack.vv     v18, v1, v3, 2                              \n\t" \
    "smt.vpack.vv     v20, v4, v6, 2                              \n\t" \
    "smt.vpack.vv     v22, v5, v7, 2                              \n\t" \
    "smt.vpack.vv     v24, v8, v10, 2                             \n\t" \
    "smt.vpack.vv     v26, v9, v11, 2                             \n\t" \
    "smt.vpack.vv     v28, v12, v14, 2                            \n\t" \
    "smt.vpack.vv     v30, v13, v15, 2                            \n\t" \
    "smt.vpack.vv     v0, v16, v16, 3                             \n\t" \
    "smt.vpack.vv     v2, v17, v17, 3                             \n\t" \
    "smt.vpack.vv     v4, v18, v18, 3                             \n\t" \
    "smt.vpack.vv     v6, v19, v19, 3                             \n\t" \
    "smt.vpack.vv     v8, v20, v20, 3                             \n\t" \
    "smt.vpack.vv     v10, v21, v21, 3                            \n\t" \
    "smt.vpack.vv     v12, v22, v22, 3                            \n\t" \
    "smt.vpack.vv     v14, v23, v23, 3                            \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_PACK_UPPER             \
    "vsetvli        " _TMP_VL ", zero, e8, m1, tu, mu             \n\t" \
    "smt.vpack.vv     v0, v24, v24, 3                             \n\t" \
    "smt.vpack.vv     v2, v25, v25, 3                             \n\t" \
    "smt.vpack.vv     v4, v26, v26, 3                             \n\t" \
    "smt.vpack.vv     v6, v27, v27, 3                             \n\t" \
    "smt.vpack.vv     v8, v28, v28, 3                             \n\t" \
    "smt.vpack.vv     v10, v29, v29, 3                            \n\t" \
    "smt.vpack.vv     v12, v30, v30, 3                            \n\t" \
    "smt.vpack.vv     v14, v31, v31, 3                            \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_BRANCH_SELECT              \
    "jal              x0, M32N32K16_TAIL%=                        \n\t" \
    "li               " _TMP5 ", 16                               \n\t" \
    "li               " _TMP6 ", 24                               \n\t" \
    "ble              " _DIM_MR ", " _TMP5 ", _Branch_M16N32K16%= \n\t" \
    "ble              " _DIM_MR ", " _TMP6 ", _Branch_M24N32K16%= \n\t" \
    "j                _Branch_M32N32K16%=                         \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_M16                        \
    "_Branch_M16N32K16%=:                                         \n\t" \
    "blez             " _TMP_KC ", M16N32K16_TAIL%=               \n\t" \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_M16                                \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "blez             " _TMP_KC ", M16N32K16_MAIN_LPND%=          \n\t" \
    "M16N32K16_MAINLOOP%=:                                        \n\t" \
    MMT4D_QUANTIZE_M16N32K16_M1 MMT4D_QUANTIZE_M16N32K16_M2             \
    MMT4D_QUANTIZE_M16N32K16_M3 MMT4D_QUANTIZE_M16N32K16_M4             \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "bgtz             " _TMP_KC ", M16N32K16_MAINLOOP%=           \n\t" \
    "M16N32K16_MAIN_LPND%=:                                       \n\t" \
    MMT4D_QUANTIZE_M16N32K16_M1 MMT4D_QUANTIZE_M16N32K16_M2             \
    MMT4D_QUANTIZE_M16N32K16_E3 MMT4D_QUANTIZE_M16N32K16_E4             \
    "M16N32K16_TAIL%=:                                            \n\t" \
    "andi             " _TMP_KC ", " _DIM_KC ", 3                 \n\t" \
    "blez             " _TMP_KC ", POST_PROCESS%=                 \n\t" \
    "M16N32K16_TAIL_LPST%=:                                       \n\t" \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_T_M16 MMT4D_QUANTIZE_M16N32K16_E4  \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "bgtz             " _TMP_KC ", M16N32K16_TAIL_LPST%=          \n\t" \
    "j                POST_PROCESS%=                              \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_M24                        \
    "_Branch_M24N32K16%=:                                         \n\t" \
    "blez             " _TMP_KC ", M24N32K16_TAIL%=               \n\t" \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_M24                                \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "blez             " _TMP_KC ", M24N32K16_MAIN_LPND%=          \n\t" \
    "M24N32K16_MAINLOOP%=:                                        \n\t" \
    MMT4D_QUANTIZE_M24N32K16_M1 MMT4D_QUANTIZE_M24N32K16_M2             \
    MMT4D_QUANTIZE_M24N32K16_M3 MMT4D_QUANTIZE_M24N32K16_M4             \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "bgtz             " _TMP_KC ", M24N32K16_MAINLOOP%=           \n\t" \
    "M24N32K16_MAIN_LPND%=:                                       \n\t" \
    MMT4D_QUANTIZE_M24N32K16_M1 MMT4D_QUANTIZE_M24N32K16_M2             \
    MMT4D_QUANTIZE_M24N32K16_E3 MMT4D_QUANTIZE_M24N32K16_E4             \
    "M24N32K16_TAIL%=:                                            \n\t" \
    "andi             " _TMP_KC ", " _DIM_KC ", 3                 \n\t" \
    "blez             " _TMP_KC ", POST_PROCESS%=                 \n\t" \
    "M24N32K16_TAIL_LPST%=:                                       \n\t" \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_T_M24 MMT4D_QUANTIZE_M24N32K16_E4  \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "bgtz             " _TMP_KC ", M24N32K16_TAIL_LPST%=          \n\t" \
    "j                POST_PROCESS%=                              \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_M32                        \
    "_Branch_M32N32K16%=:                                         \n\t" \
    "blez             " _TMP_KC ", M32N32K16_TAIL%=               \n\t" \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD                                    \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "blez             " _TMP_KC ", M32N32K16_MAINLOOP_TAIL%=      \n\t" \
    "M32N32K16_MAINLOOP%=:                                        \n\t" \
    MMT4D_QUANTIZE_M32N32K16_M1 MMT4D_QUANTIZE_M32N32K16_M2             \
    MMT4D_QUANTIZE_M32N32K16_M3 MMT4D_QUANTIZE_M32N32K16_M4             \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "bgtz             " _TMP_KC ", M32N32K16_MAINLOOP%=           \n\t" \
    "M32N32K16_MAINLOOP_TAIL%=:                                   \n\t" \
    MMT4D_QUANTIZE_M32N32K16_M1 MMT4D_QUANTIZE_M32N32K16_M2             \
    MMT4D_QUANTIZE_M32N32K16_E3 MMT4D_QUANTIZE_M32N32K16_E4             \
    "M32N32K16_TAIL%=:                                            \n\t" \
    "addi             " _TMP_KC ", " _DIM_KC ", 0                 \n\t" \
    "blez             " _TMP_KC ", POST_PROCESS%=                 \n\t" \
    "M32N32K16_TAILLOOP%=:                                        \n\t" \
    MMT4D_QUANTIZE_M32N32K16_PRELOAD_T MMT4D_QUANTIZE_M32N32K16_E4      \
    "addi             " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
    "bgtz             " _TMP_KC ", M32N32K16_TAILLOOP%=           \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_HP                         \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_BRANCH_SELECT                  \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_M16                            \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_M24                            \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_M32                            \
    "POST_PROCESS%=:                                              \n\t"

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_HP                     \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_PACK_LOWER

#define MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_HP                           \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_FP16_16ROWS                      \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_PACK_UPPER                 \
    MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_FP16_16ROWS                      \
      "QUIT%=:                                                    \n\t"

#ifndef MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_PRELOAD_RHS
#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_PRELOAD_RHS             \
    "vsetvli        t0, zero, e8, m1, tu, mu                  \n\t" \
    "ld              s1, 8(t6)                                \n\t" \
    "ld              s2, 16(t6)                               \n\t" \
    "vle8.v          v8, (s1)                                 \n\t" \
    "addi            s1, s1, 128                              \n\t" \
    "vle8.v          v9, (s1)                                 \n\t" \
    "vle8.v          v10, (s2)                                \n\t" \
    "addi            s2, s2, 128                              \n\t" \
    "vle8.v          v11, (s2)                                \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_COMPUTE_ROWSUM     \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vmv.v.i         v16, 0                                  \n\t" \
    "vmv.v.i         v18, 0                                  \n\t" \
    "vmv.v.i         v20, 0                                  \n\t" \
    "vmv.v.i         v22, 0                                  \n\t" \
    "vsetvli        t0, zero, e8, m1, tu, mu                 \n\t" \
    "vle8.v          v0, (t1)                                \n\t" \
    "smt.vmadot      v16, v0, v8, i8                         \n\t" \
    "smt.vmadot      v18, v0, v9, i8                         \n\t" \
    "addi            s1, t1, 256                             \n\t" \
    "vle8.v          v0, (s1)                                \n\t" \
    "smt.vmadot      v16, v0, v10, i8                        \n\t" \
    "smt.vmadot      v18, v0, v11, i8                        \n\t" \
    "addi            s1, t1, 128                             \n\t" \
    "vle8.v          v0, (s1)                                \n\t" \
    "smt.vmadot      v20, v0, v8, i8                         \n\t" \
    "smt.vmadot      v22, v0, v9, i8                         \n\t" \
    "addi            s1, t1, 384                             \n\t" \
    "vle8.v          v0, (s1)                                \n\t" \
    "smt.vmadot      v20, v0, v10, i8                        \n\t" \
    "smt.vmadot      v22, v0, v11, i8                        \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_PRELOAD_EPILOGUE   \
    "li              s5, 8                                   \n\t" \
    "vsetvli        t0, s5, e32, m1, tu, mu                  \n\t" \
    "ld              s7, 24(t6)                              \n\t" \
    "vle32.v         v12, (s7)                               \n\t" \
    "addi            s7, s7, 32                              \n\t" \
    "vle32.v         v13, (s7)                               \n\t" \
    "ld              s7, 48(t6)                              \n\t" \
    "vle32.v         v14, (s7)                               \n\t" \
    "addi            s7, s7, 32                              \n\t" \
    "vle32.v         v15, (s7)                               \n\t" \
    "ld              s7, 32(t6)                              \n\t" \
    "beqz            s7, K32_N16_BIAS_PRELOAD_DONE%=         \n\t" \
    "vle32.v         v28, (s7)                               \n\t" \
    "addi            s7, s7, 32                              \n\t" \
    "vle32.v         v30, (s7)                               \n\t" \
    "K32_N16_BIAS_PRELOAD_DONE%=:                            \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8(ACC, COLV, SCALEV, BIASV, OUT_OFF) \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vslidedown.vx   v24, " ACC ", s4                        \n\t" \
    "li              s5, 8                                   \n\t" \
    "vsetvli        t0, s5, e32, m1, tu, mu                  \n\t" \
    "vadd.vx         v24, v24, s3                            \n\t" \
    "vadd.vv         v24, v24, " COLV "                      \n\t" \
    "vfcvt.f.x.v     v24, v24                                \n\t" \
    "vfmul.vv        v24, v24, " SCALEV "                    \n\t" \
    "ld              s7, 32(t6)                              \n\t" \
    "beqz            s7, 1f                                  \n\t" \
    "vfadd.vv        v24, v24, " BIASV "                     \n\t" \
    "1:                                                      \n\t" \
    "vfcvt.x.f.v     v24, v24                                \n\t" \
    "lw              s7, 104(t6)                             \n\t" \
    "vsadd.vx        v24, v24, s7                            \n\t" \
    "lw              s7, 108(t6)                             \n\t" \
    "vmax.vx         v24, v24, s7                            \n\t" \
    "lw              s7, 112(t6)                             \n\t" \
    "vmin.vx         v24, v24, s7                            \n\t" \
    "vsetvli        t0, s5, e16, mf2, tu, mu                 \n\t" \
    "vnclip.wi       v26, v24, 0                             \n\t" \
    "vsetvli        t0, s5, e8, mf4, tu, mu                  \n\t" \
    "vnclip.wi       v24, v26, 0                             \n\t" \
    "addi            s7, a3, " OUT_OFF "                     \n\t" \
    "vse8.v          v24, (s7)                               \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_POSTPROCESS_RQ_STORE_FULL_M16 \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_PRELOAD_EPILOGUE       \
    "li              a2, 8                                   \n\t" \
    "mv              a3, t2                                  \n\t" \
    "mv              a4, t3                                  \n\t" \
    "li              s4, 0                                   \n\t" \
    "10:                                                     \n\t" \
    "li              s3, 0                                   \n\t" \
    "beqz            a4, 11f                                 \n\t" \
    "lw              s3, 0(a4)                               \n\t" \
    "11:                                                     \n\t" \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v16", "v12", "v14", "v28", "0") \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v18", "v13", "v15", "v30", "8") \
    "ld              s7, 80(t6)                              \n\t" \
    "add             a3, a3, s7                              \n\t" \
    "beqz            a4, 12f                                 \n\t" \
    "addi            a4, a4, 4                               \n\t" \
    "12:                                                     \n\t" \
    "addi            s4, s4, 8                               \n\t" \
    "addi            a2, a2, -1                              \n\t" \
    "bnez            a2, 10b                                 \n\t" \
    "li              a2, 8                                   \n\t" \
    "li              s4, 0                                   \n\t" \
    "mv              a3, t2                                  \n\t" \
    "li              s7, 8                                   \n\t" \
    "21:                                                     \n\t" \
    "ld              s6, 80(t6)                              \n\t" \
    "add             a3, a3, s6                              \n\t" \
    "addi            s7, s7, -1                              \n\t" \
    "bnez            s7, 21b                                 \n\t" \
    "mv              a4, t3                                  \n\t" \
    "beqz            a4, 22f                                 \n\t" \
    "addi            a4, a4, 32                              \n\t" \
    "22:                                                     \n\t" \
    "30:                                                     \n\t" \
    "li              s3, 0                                   \n\t" \
    "beqz            a4, 31f                                 \n\t" \
    "lw              s3, 0(a4)                               \n\t" \
    "31:                                                     \n\t" \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v20", "v12", "v14", "v28", "0") \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v22", "v13", "v15", "v30", "8") \
    "ld              s7, 80(t6)                              \n\t" \
    "add             a3, a3, s7                              \n\t" \
    "beqz            a4, 32f                                 \n\t" \
    "addi            a4, a4, 4                               \n\t" \
    "32:                                                     \n\t" \
    "addi            s4, s4, 8                               \n\t" \
    "addi            a2, a2, -1                              \n\t" \
    "bnez            a2, 30b                                 \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_POSTPROCESS_RQ_STORE    \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_PRELOAD_EPILOGUE            \
    "li              a2, 8                                   \n\t" \
    "bge             t5, a2, 3f                              \n\t" \
    "mv              a2, t5                                  \n\t" \
    "3:                                                      \n\t" \
    "mv              a3, t2                                  \n\t" \
    "mv              a4, t3                                  \n\t" \
    "li              s4, 0                                   \n\t" \
    "beqz            a2, 20f                                 \n\t" \
    "10:                                                     \n\t" \
    "li              s3, 0                                   \n\t" \
    "beqz            a4, 11f                                 \n\t" \
    "lw              s3, 0(a4)                               \n\t" \
    "11:                                                     \n\t" \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v16", "v12", "v14", "v28", "0") \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v18", "v13", "v15", "v30", "8") \
    "ld              s7, 80(t6)                              \n\t" \
    "add             a3, a3, s7                              \n\t" \
    "beqz            a4, 12f                                 \n\t" \
    "addi            a4, a4, 4                               \n\t" \
    "12:                                                     \n\t" \
    "addi            s4, s4, 8                               \n\t" \
    "addi            a2, a2, -1                              \n\t" \
    "bnez            a2, 10b                                 \n\t" \
    "20:                                                     \n\t" \
    "li              a2, 8                                   \n\t" \
    "ble             t5, a2, 40f                             \n\t" \
    "addi            a2, t5, -8                              \n\t" \
    "li              s4, 0                                   \n\t" \
    "mv              a3, t2                                  \n\t" \
    "li              s7, 8                                   \n\t" \
    "21:                                                     \n\t" \
    "ld              s6, 80(t6)                              \n\t" \
    "add             a3, a3, s6                              \n\t" \
    "addi            s7, s7, -1                              \n\t" \
    "bnez            s7, 21b                                 \n\t" \
    "mv              a4, t3                                  \n\t" \
    "beqz            a4, 22f                                 \n\t" \
    "addi            a4, a4, 32                              \n\t" \
    "22:                                                     \n\t" \
    "30:                                                     \n\t" \
    "li              s3, 0                                   \n\t" \
    "beqz            a4, 31f                                 \n\t" \
    "lw              s3, 0(a4)                               \n\t" \
    "31:                                                     \n\t" \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v20", "v12", "v14", "v28", "0") \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_POSTPROCESS_RQ_N8("v22", "v13", "v15", "v30", "8") \
    "ld              s7, 80(t6)                              \n\t" \
    "add             a3, a3, s7                              \n\t" \
    "beqz            a4, 32f                                 \n\t" \
    "addi            a4, a4, 4                               \n\t" \
    "32:                                                     \n\t" \
    "addi            s4, s4, 8                               \n\t" \
    "addi            a2, a2, -1                              \n\t" \
    "bnez            a2, 30b                                 \n\t" \
    "40:                                                     \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_COMPUTE_ROWSUM_V2  \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vid.v          v24                                      \n\t" \
    "vsrl.vi        v24, v24, 3                              \n\t" \
    "vrgather.vv    v0, v12, v24                             \n\t" \
    "vrgather.vv    v2, v13, v24                             \n\t" \
    "vmv.v.v        v16, v0                                  \n\t" \
    "vmv.v.v        v17, v1                                  \n\t" \
    "vmv.v.v        v18, v2                                  \n\t" \
    "vmv.v.v        v19, v3                                  \n\t" \
    "vmv.v.v        v20, v0                                  \n\t" \
    "vmv.v.v        v21, v1                                  \n\t" \
    "vmv.v.v        v22, v2                                  \n\t" \
    "vmv.v.v        v23, v3                                  \n\t" \
    "beqz            t3, K32_N16_ROWSUM_DONE%=               \n\t" \
    "li              s5, 8                                   \n\t" \
    "vsetvli        t0, s5, e32, m1, tu, mu                  \n\t" \
    "vle32.v        v25, (t3)                                \n\t" \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vrgather.vv    v0, v25, v24                             \n\t" \
    "vadd.vv        v16, v16, v0                             \n\t" \
    "vadd.vv        v18, v18, v0                             \n\t" \
    "addi           s1, t3, 32                               \n\t" \
    "li              s5, 8                                   \n\t" \
    "vsetvli        t0, s5, e32, m1, tu, mu                  \n\t" \
    "vle32.v        v25, (s1)                                \n\t" \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vrgather.vv    v2, v25, v24                             \n\t" \
    "vadd.vv        v20, v20, v2                             \n\t" \
    "vadd.vv        v22, v22, v2                             \n\t" \
    "K32_N16_ROWSUM_DONE%=:                                  \n\t" \
    "vsetvli        t0, zero, e8, m1, tu, mu                 \n\t" \
    "vle8.v         v0, (t1)                                 \n\t" \
    "smt.vmadot     v16, v0, v8, i8                          \n\t" \
    "smt.vmadot     v18, v0, v9, i8                          \n\t" \
    "addi           s1, t1, 256                              \n\t" \
    "vle8.v         v0, (s1)                                 \n\t" \
    "smt.vmadot     v16, v0, v10, i8                         \n\t" \
    "smt.vmadot     v18, v0, v11, i8                         \n\t" \
    "addi           s1, t1, 128                              \n\t" \
    "vle8.v         v0, (s1)                                 \n\t" \
    "smt.vmadot     v20, v0, v8, i8                          \n\t" \
    "smt.vmadot     v22, v0, v9, i8                          \n\t" \
    "addi           s1, t1, 384                              \n\t" \
    "vle8.v         v0, (s1)                                 \n\t" \
    "smt.vmadot     v20, v0, v10, i8                         \n\t" \
    "smt.vmadot     v22, v0, v11, i8                         \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_POSTPROCESS_RQ_STORE_FULL_M16_V2 \
    "vrgather.vv    v0, v14, v24                             \n\t" \
    "vrgather.vv    v2, v15, v24                             \n\t" \
    "vfcvt.f.x.v    v16, v16                                 \n\t" \
    "vfcvt.f.x.v    v18, v18                                 \n\t" \
    "vfcvt.f.x.v    v20, v20                                 \n\t" \
    "vfcvt.f.x.v    v22, v22                                 \n\t" \
    "vfmul.vv       v16, v0, v16                             \n\t" \
    "vfmul.vv       v18, v2, v18                             \n\t" \
    "vfmul.vv       v20, v0, v20                             \n\t" \
    "vfmul.vv       v22, v2, v22                             \n\t" \
    "ld             s7, 32(t6)                               \n\t" \
    "beqz           s7, K32_N16_BIAS_DONE%=                  \n\t" \
    "vrgather.vv    v0, v28, v24                             \n\t" \
    "vrgather.vv    v2, v30, v24                             \n\t" \
    "vfadd.vv       v16, v0, v16                             \n\t" \
    "vfadd.vv       v18, v2, v18                             \n\t" \
    "vfadd.vv       v20, v0, v20                             \n\t" \
    "vfadd.vv       v22, v2, v22                             \n\t" \
    "K32_N16_BIAS_DONE%=:                                    \n\t" \
    "vfcvt.x.f.v    v16, v16                                 \n\t" \
    "vfcvt.x.f.v    v18, v18                                 \n\t" \
    "vfcvt.x.f.v    v20, v20                                 \n\t" \
    "vfcvt.x.f.v    v22, v22                                 \n\t" \
    "lw             s7, 104(t6)                              \n\t" \
    "vsadd.vx       v16, v16, s7                             \n\t" \
    "vsadd.vx       v18, v18, s7                             \n\t" \
    "vsadd.vx       v20, v20, s7                             \n\t" \
    "vsadd.vx       v22, v22, s7                             \n\t" \
    "lw             s7, 108(t6)                              \n\t" \
    "vmax.vx        v16, v16, s7                             \n\t" \
    "vmax.vx        v18, v18, s7                             \n\t" \
    "vmax.vx        v20, v20, s7                             \n\t" \
    "vmax.vx        v22, v22, s7                             \n\t" \
    "lw             s7, 112(t6)                              \n\t" \
    "vmin.vx        v16, v16, s7                             \n\t" \
    "vmin.vx        v18, v18, s7                             \n\t" \
    "vmin.vx        v20, v20, s7                             \n\t" \
    "vmin.vx        v22, v22, s7                             \n\t" \
    "vsetvli        t0, zero, e16, m1, tu, mu                \n\t" \
    "vnclip.wi      v0, v16, 0                               \n\t" \
    "vnclip.wi      v1, v18, 0                               \n\t" \
    "vnclip.wi      v2, v20, 0                               \n\t" \
    "vnclip.wi      v3, v22, 0                               \n\t" \
    "vsetvli        t0, zero, e8, mf2, tu, mu                \n\t" \
    "vnclip.wi      v16, v0, 0                               \n\t" \
    "vnclip.wi      v18, v1, 0                               \n\t" \
    "vnclip.wi      v20, v2, 0                               \n\t" \
    "vnclip.wi      v22, v3, 0                               \n\t" \
    "mv             a3, t2                                   \n\t" \
    "ld             s7, 80(t6)                               \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "K32_N16_STORE_UPPER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v16, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v18, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_UPPER%=                \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "K32_N16_STORE_LOWER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v20, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v22, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_LOWER%=                \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_COMPUTE_ROWSUM_V3  \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vmv.v.i         v16, 0                                  \n\t" \
    "vmv.v.i         v18, 0                                  \n\t" \
    "vmv.v.i         v20, 0                                  \n\t" \
    "vmv.v.i         v22, 0                                  \n\t" \
    "vle32.v         v0, (t3)                                \n\t" \
    "vadd.vv         v16, v16, v0                            \n\t" \
    "vadd.vv         v18, v18, v0                            \n\t" \
    "addi            t3, t3, 256                             \n\t" \
    "vle32.v         v2, (t3)                                \n\t" \
    "vadd.vv         v20, v20, v2                            \n\t" \
    "vadd.vv         v22, v22, v2                            \n\t" \
    "addi            t3, t3, 256                             \n\t" \
    "vsetvli        t0, zero, e8, m1, tu, mu                 \n\t" \
    "vle8.v          v0, (t1)                                \n\t" \
    "smt.vmadot      v16, v0, v8, i8                         \n\t" \
    "smt.vmadot      v18, v0, v9, i8                         \n\t" \
    "addi            s1, t1, 256                             \n\t" \
    "vle8.v          v0, (s1)                                \n\t" \
    "smt.vmadot      v16, v0, v10, i8                        \n\t" \
    "smt.vmadot      v18, v0, v11, i8                        \n\t" \
    "addi            s1, t1, 128                             \n\t" \
    "vle8.v          v0, (s1)                                \n\t" \
    "smt.vmadot      v20, v0, v8, i8                         \n\t" \
    "smt.vmadot      v22, v0, v9, i8                         \n\t" \
    "addi            s1, t1, 384                             \n\t" \
    "vle8.v          v0, (s1)                                \n\t" \
    "smt.vmadot      v20, v0, v10, i8                        \n\t" \
    "smt.vmadot      v22, v0, v11, i8                        \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_POSTPROCESS_RQ_STORE_FULL_M16_V3 \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vfcvt.f.x.v    v16, v16                                 \n\t" \
    "vfcvt.f.x.v    v18, v18                                 \n\t" \
    "vfcvt.f.x.v    v20, v20                                 \n\t" \
    "vfcvt.f.x.v    v22, v22                                 \n\t" \
    "vfmul.vv       v16, v14, v16                            \n\t" \
    "vfmul.vv       v18, v12, v18                            \n\t" \
    "vfmul.vv       v20, v14, v20                            \n\t" \
    "vfmul.vv       v22, v12, v22                            \n\t" \
    "vfadd.vv       v16, v28, v16                            \n\t" \
    "vfadd.vv       v18, v30, v18                            \n\t" \
    "vfadd.vv       v20, v28, v20                            \n\t" \
    "vfadd.vv       v22, v30, v22                            \n\t" \
    "vfcvt.x.f.v    v16, v16                                 \n\t" \
    "vfcvt.x.f.v    v18, v18                                 \n\t" \
    "vfcvt.x.f.v    v20, v20                                 \n\t" \
    "vfcvt.x.f.v    v22, v22                                 \n\t" \
    "lw             s7, 104(t6)                              \n\t" \
    "vsadd.vx       v16, v16, s7                             \n\t" \
    "vsadd.vx       v18, v18, s7                             \n\t" \
    "vsadd.vx       v20, v20, s7                             \n\t" \
    "vsadd.vx       v22, v22, s7                             \n\t" \
    "lw             s7, 108(t6)                              \n\t" \
    "vmax.vx        v16, v16, s7                             \n\t" \
    "vmax.vx        v18, v18, s7                             \n\t" \
    "vmax.vx        v20, v20, s7                             \n\t" \
    "vmax.vx        v22, v22, s7                             \n\t" \
    "lw             s7, 112(t6)                              \n\t" \
    "vmin.vx        v16, v16, s7                             \n\t" \
    "vmin.vx        v18, v18, s7                             \n\t" \
    "vmin.vx        v20, v20, s7                             \n\t" \
    "vmin.vx        v22, v22, s7                             \n\t" \
    "vsetvli        t0, zero, e16, m1, tu, mu                \n\t" \
    "vnclip.wi      v0, v16, 0                               \n\t" \
    "vnclip.wi      v1, v18, 0                               \n\t" \
    "vnclip.wi      v2, v20, 0                               \n\t" \
    "vnclip.wi      v3, v22, 0                               \n\t" \
    "vsetvli        t0, zero, e8, mf2, tu, mu                \n\t" \
    "vnclip.wi      v16, v0, 0                               \n\t" \
    "vnclip.wi      v18, v1, 0                               \n\t" \
    "vnclip.wi      v20, v2, 0                               \n\t" \
    "vnclip.wi      v22, v3, 0                               \n\t" \
    "mv             a3, t2                                   \n\t" \
    "ld             s7, 80(t6)                               \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "li             s5, 8                                    \n\t" \
    "K32_N16_STORE_UPPER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v16, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v18, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_UPPER%=                \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "K32_N16_STORE_LOWER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v20, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v22, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_LOWER%=                \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_POSTPROCESS_RQ_STORE_FULL_M16_V3_5 \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vle32.v        v0, (t3)                                 \n\t" \
    "vadd.vv        v16, v16, v0                             \n\t" \
    "vadd.vv        v18, v18, v0                             \n\t" \
    "addi           t3, t3, 256                              \n\t" \
    "vle32.v        v2, (t3)                                 \n\t" \
    "vadd.vv        v20, v20, v2                             \n\t" \
    "vadd.vv        v22, v22, v2                             \n\t" \
    "addi           t3, t3, 256                              \n\t" \
    "vfcvt.f.x.v    v16, v16                                 \n\t" \
    "vfcvt.f.x.v    v18, v18                                 \n\t" \
    "vfcvt.f.x.v    v20, v20                                 \n\t" \
    "vfcvt.f.x.v    v22, v22                                 \n\t" \
    "vfmul.vv       v16, v14, v16                            \n\t" \
    "vfmul.vv       v18, v12, v18                            \n\t" \
    "vfmul.vv       v20, v14, v20                            \n\t" \
    "vfmul.vv       v22, v12, v22                            \n\t" \
    "vfadd.vv       v16, v28, v16                            \n\t" \
    "vfadd.vv       v18, v30, v18                            \n\t" \
    "vfadd.vv       v20, v28, v20                            \n\t" \
    "vfadd.vv       v22, v30, v22                            \n\t" \
    "vfcvt.x.f.v    v16, v16                                 \n\t" \
    "vfcvt.x.f.v    v18, v18                                 \n\t" \
    "vfcvt.x.f.v    v20, v20                                 \n\t" \
    "vfcvt.x.f.v    v22, v22                                 \n\t" \
    "lw             s7, 104(t6)                              \n\t" \
    "vsadd.vx       v16, v16, s7                             \n\t" \
    "vsadd.vx       v18, v18, s7                             \n\t" \
    "vsadd.vx       v20, v20, s7                             \n\t" \
    "vsadd.vx       v22, v22, s7                             \n\t" \
    "lw             s7, 108(t6)                              \n\t" \
    "vmax.vx        v16, v16, s7                             \n\t" \
    "vmax.vx        v18, v18, s7                             \n\t" \
    "vmax.vx        v20, v20, s7                             \n\t" \
    "vmax.vx        v22, v22, s7                             \n\t" \
    "lw             s7, 112(t6)                              \n\t" \
    "vmin.vx        v16, v16, s7                             \n\t" \
    "vmin.vx        v18, v18, s7                             \n\t" \
    "vmin.vx        v20, v20, s7                             \n\t" \
    "vmin.vx        v22, v22, s7                             \n\t" \
    "vsetvli        t0, zero, e16, m1, tu, mu                \n\t" \
    "vnclip.wi      v0, v16, 0                               \n\t" \
    "vnclip.wi      v1, v18, 0                               \n\t" \
    "vnclip.wi      v2, v20, 0                               \n\t" \
    "vnclip.wi      v3, v22, 0                               \n\t" \
    "vsetvli        t0, zero, e8, mf2, tu, mu                \n\t" \
    "vnclip.wi      v16, v0, 0                               \n\t" \
    "vnclip.wi      v18, v1, 0                               \n\t" \
    "vnclip.wi      v20, v2, 0                               \n\t" \
    "vnclip.wi      v22, v3, 0                               \n\t" \
    "mv             a3, t2                                   \n\t" \
    "ld             s7, 80(t6)                               \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "li             s5, 8                                    \n\t" \
    "K32_N16_STORE_UPPER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v16, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v18, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_UPPER%=                \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "K32_N16_STORE_LOWER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v20, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v22, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_LOWER%=                \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_POSTPROCESS_RQ_STORE_FULL_M16_V3_6 \
    "vsetvli        t0, zero, e32, m2, tu, mu                \n\t" \
    "vle32.v        v0, (t3)                                 \n\t" \
    "vadd.vv        v16, v16, v0                             \n\t" \
    "vadd.vv        v18, v18, v0                             \n\t" \
    "addi           t3, t3, 256                              \n\t" \
    "vle32.v        v2, (t3)                                 \n\t" \
    "vadd.vv        v20, v20, v2                             \n\t" \
    "vadd.vv        v22, v22, v2                             \n\t" \
    "addi           t3, t3, 256                              \n\t" \
    "vadd.vv        v16, v16, v4                             \n\t" \
    "vadd.vv        v18, v18, v6                             \n\t" \
    "vadd.vv        v20, v20, v4                             \n\t" \
    "vadd.vv        v22, v22, v6                             \n\t" \
    "vfcvt.f.x.v    v16, v16                                 \n\t" \
    "vfcvt.f.x.v    v18, v18                                 \n\t" \
    "vfcvt.f.x.v    v20, v20                                 \n\t" \
    "vfcvt.f.x.v    v22, v22                                 \n\t" \
    "vfmul.vv       v16, v14, v16                            \n\t" \
    "vfmul.vv       v18, v12, v18                            \n\t" \
    "vfmul.vv       v20, v14, v20                            \n\t" \
    "vfmul.vv       v22, v12, v22                            \n\t" \
    "vfadd.vv       v16, v28, v16                            \n\t" \
    "vfadd.vv       v18, v30, v18                            \n\t" \
    "vfadd.vv       v20, v28, v20                            \n\t" \
    "vfadd.vv       v22, v30, v22                            \n\t" \
    "vfcvt.x.f.v    v16, v16                                 \n\t" \
    "vfcvt.x.f.v    v18, v18                                 \n\t" \
    "vfcvt.x.f.v    v20, v20                                 \n\t" \
    "vfcvt.x.f.v    v22, v22                                 \n\t" \
    "lw             s7, 104(t6)                              \n\t" \
    "vsadd.vx       v16, v16, s7                             \n\t" \
    "vsadd.vx       v18, v18, s7                             \n\t" \
    "vsadd.vx       v20, v20, s7                             \n\t" \
    "vsadd.vx       v22, v22, s7                             \n\t" \
    "lw             s7, 108(t6)                              \n\t" \
    "vmax.vx        v16, v16, s7                             \n\t" \
    "vmax.vx        v18, v18, s7                             \n\t" \
    "vmax.vx        v20, v20, s7                             \n\t" \
    "vmax.vx        v22, v22, s7                             \n\t" \
    "lw             s7, 112(t6)                              \n\t" \
    "vmin.vx        v16, v16, s7                             \n\t" \
    "vmin.vx        v18, v18, s7                             \n\t" \
    "vmin.vx        v20, v20, s7                             \n\t" \
    "vmin.vx        v22, v22, s7                             \n\t" \
    "vsetvli        t0, zero, e16, m1, tu, mu                \n\t" \
    "vnclip.wi      v0, v16, 0                               \n\t" \
    "vnclip.wi      v1, v18, 0                               \n\t" \
    "vnclip.wi      v2, v20, 0                               \n\t" \
    "vnclip.wi      v3, v22, 0                               \n\t" \
    "vsetvli        t0, zero, e8, mf2, tu, mu                \n\t" \
    "vnclip.wi      v16, v0, 0                               \n\t" \
    "vnclip.wi      v18, v1, 0                               \n\t" \
    "vnclip.wi      v20, v2, 0                               \n\t" \
    "vnclip.wi      v22, v3, 0                               \n\t" \
    "mv             a3, t2                                   \n\t" \
    "ld             s7, 80(t6)                               \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "li             s5, 8                                    \n\t" \
    "K32_N16_STORE_UPPER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v16, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v18, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_UPPER%=                \n\t" \
    "li             a2, 8                                    \n\t" \
    "li             s4, 0                                    \n\t" \
    "K32_N16_STORE_LOWER%=:                                  \n\t" \
    "vsetvli        t0, s5, e8, mf2, tu, mu                  \n\t" \
    "vslidedown.vx  v0, v20, s4                              \n\t" \
    "vse8.v         v0, (a3)                                 \n\t" \
    "vslidedown.vx  v0, v22, s4                              \n\t" \
    "add            a4, a3, s5                               \n\t" \
    "vse8.v         v0, (a4)                                 \n\t" \
    "add            a3, a3, s7                               \n\t" \
    "addi           s4, s4, 8                                \n\t" \
    "addi           a2, a2, -1                               \n\t" \
    "bnez           a2, K32_N16_STORE_LOWER%=                \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_K32_STAGE_COMPUTE_N16X2          \
    "vsetvli        " _TMP_VL ", zero, e8, m1, tu, mu            \n\t" \
    "vle8.v         v2, (" _IN_A ")                              \n\t" \
    "addi           " _TMP1 ", " _IN_A ", 128                    \n\t" \
    "vle8.v         v3, (" _TMP1 ")                              \n\t" \
    "addi           " _TMP_KC ", " _IN_A ", 256                  \n\t" \
    "vle8.v         v4, (" _TMP_KC ")                            \n\t" \
    "addi           " _TMP3 ", " _IN_A ", 384                    \n\t" \
    "vle8.v         v5, (" _TMP3 ")                              \n\t" \
    "vle8.v         v8, (" _IN_B ")                              \n\t" \
    "addi           " _B_SUB0 ", " _IN_B ", 128                  \n\t" \
    "vle8.v         v9, (" _B_SUB0 ")                            \n\t" \
    "addi           " _B_SUB1 ", " _IN_B ", 256                  \n\t" \
    "vle8.v         v10, (" _B_SUB1 ")                           \n\t" \
    "addi           " _B_SUB2 ", " _IN_B ", 384                  \n\t" \
    "vle8.v         v11, (" _B_SUB2 ")                           \n\t" \
    "addi           " _B_SUB3 ", " _IN_B ", 512                  \n\t" \
    "vle8.v         v12, (" _B_SUB3 ")                           \n\t" \
    "addi           " _B_SUB4 ", " _IN_B ", 640                  \n\t" \
    "vle8.v         v13, (" _B_SUB4 ")                           \n\t" \
    "addi           " _B_SUB5 ", " _IN_B ", 768                  \n\t" \
    "vle8.v         v14, (" _B_SUB5 ")                           \n\t" \
    "addi           " _B_SUB6 ", " _IN_B ", 896                  \n\t" \
    "vle8.v         v15, (" _B_SUB6 ")                           \n\t" \
    SPE_ASM_MM(i8, i8, i32,                                            \
        SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),                        \
                    (SPE_ASM_PRODUCT(SPE_ASM_VPR(v2, v3),              \
                                     SPE_ASM_VPR(v8, v11, 1)))))       \
    SPE_ASM_MM(i8, i8, i32,                                            \
        SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),                        \
                    (SPE_ASM_PRODUCT(SPE_ASM_VPR(v4, v5),              \
                                     SPE_ASM_VPR(v12, v15, 1)))))      \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu           \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x32x16_K32_STAGE_COMPUTE_M16N32_UNROLL   \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 2*128                   \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 2*128               \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 4*128               \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 4*128               \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 4*128               \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 4*128               \n\t" \
    SPE_ASM_MM(i8, i8, i32,                                             \
        SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),                         \
                    (SPE_ASM_PRODUCT(SPE_ASM_VPR(v2, v3),               \
                                     SPE_ASM_VPR(v8, v11, 1)))))        \
    "vle32.v        v2, (" _TMP1 ")                               \n\t" \
    "addi           " _TMP1 ", " _TMP1 ", 2*128                   \n\t" \
    "vle32.v        v3, (" _TMP_KC ")                             \n\t" \
    "addi           " _TMP_KC ", " _TMP_KC ", 2*128               \n\t" \
    "vle32.v        v8, (" _B_SUB0 ")                             \n\t" \
    "addi           " _B_SUB0 ", " _B_SUB0 ", 4*128               \n\t" \
    "vle32.v        v9, (" _B_SUB1 ")                             \n\t" \
    "addi           " _B_SUB1 ", " _B_SUB1 ", 4*128               \n\t" \
    "vle32.v        v10, (" _B_SUB2 ")                            \n\t" \
    "addi           " _B_SUB2 ", " _B_SUB2 ", 4*128               \n\t" \
    "vle32.v        v11, (" _B_SUB3 ")                            \n\t" \
    "addi           " _B_SUB3 ", " _B_SUB3 ", 4*128               \n\t" \
    SPE_ASM_MM(i8, i8, i32,                                             \
        SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),                         \
                    (SPE_ASM_PRODUCT(SPE_ASM_VPR(v2, v3),               \
                                     SPE_ASM_VPR(v8, v11, 1)))))

#define MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_ADD_ROWSUM \
    "blez           " _ROWSUM_PTR ", ROWSUM_END%=                 \n\t" \
    "lw             " _B_SUB0 ", 0(" _ROWSUM_PTR ")               \n\t" \
    "lw             " _B_SUB1 ", 4(" _ROWSUM_PTR ")               \n\t" \
    "lw             " _B_SUB2 ", 8(" _ROWSUM_PTR ")               \n\t" \
    "lw             " _B_SUB3 ", 12(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB4 ", 16(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB5 ", 20(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB6 ", 24(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB7 ", 28(" _ROWSUM_PTR ")              \n\t" \
    "vmv.v.x        v0, " _B_SUB0 "                               \n\t" \
    "vmv.v.x        v1, " _B_SUB1 "                               \n\t" \
    "vmv.v.x        v2, " _B_SUB2 "                               \n\t" \
    "vmv.v.x        v3, " _B_SUB3 "                               \n\t" \
    "vmv.v.x        v4, " _B_SUB4 "                               \n\t" \
    "vmv.v.x        v5, " _B_SUB5 "                               \n\t" \
    "vmv.v.x        v6, " _B_SUB6 "                               \n\t" \
    "vmv.v.x        v7, " _B_SUB7 "                               \n\t" \
    "smt.vpack.vv   v8, v0, v1, 2                                 \n\t" \
    "smt.vpack.vv   v10, v2, v3, 2                                \n\t" \
    "smt.vpack.vv   v12, v8, v10, 3                               \n\t" \
    "smt.vpack.vv   v8, v4, v5, 2                                 \n\t" \
    "smt.vpack.vv   v10, v6, v7, 2                                \n\t" \
    "smt.vpack.vv   v14, v8, v10, 3                               \n\t" \
    "lw             " _B_SUB0 ", 32(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB1 ", 36(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB2 ", 40(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB3 ", 44(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB4 ", 48(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB5 ", 52(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB6 ", 56(" _ROWSUM_PTR ")              \n\t" \
    "lw             " _B_SUB7 ", 60(" _ROWSUM_PTR ")              \n\t" \
    "vmv.v.x        v0, " _B_SUB0 "                               \n\t" \
    "vmv.v.x        v1, " _B_SUB1 "                               \n\t" \
    "vmv.v.x        v2, " _B_SUB2 "                               \n\t" \
    "vmv.v.x        v3, " _B_SUB3 "                               \n\t" \
    "vmv.v.x        v4, " _B_SUB4 "                               \n\t" \
    "vmv.v.x        v5, " _B_SUB5 "                               \n\t" \
    "vmv.v.x        v6, " _B_SUB6 "                               \n\t" \
    "vmv.v.x        v7, " _B_SUB7 "                               \n\t" \
    "smt.vpack.vv   v8, v0, v1, 2                                 \n\t" \
    "smt.vpack.vv   v10, v2, v3, 2                                \n\t" \
    "smt.vpack.vv   v0, v8, v10, 3                                \n\t" \
    "smt.vpack.vv   v8, v4, v5, 2                                 \n\t" \
    "smt.vpack.vv   v10, v6, v7, 2                                \n\t" \
    "smt.vpack.vv   v2, v8, v10, 3                                \n\t" \
    "vadd.vv        v16, v16, v12                                 \n\t" \
    "vadd.vv        v18, v18, v12                                 \n\t" \
    "vadd.vv        v20, v20, v12                                 \n\t" \
    "vadd.vv        v22, v22, v12                                 \n\t" \
    "vadd.vv        v17, v17, v14                                 \n\t" \
    "vadd.vv        v19, v19, v14                                 \n\t" \
    "vadd.vv        v21, v21, v14                                 \n\t" \
    "vadd.vv        v23, v23, v14                                 \n\t" \
    "vadd.vv        v24, v24, v0                                  \n\t" \
    "vadd.vv        v26, v26, v0                                  \n\t" \
    "vadd.vv        v28, v28, v0                                  \n\t" \
    "vadd.vv        v30, v30, v0                                  \n\t" \
    "vadd.vv        v25, v25, v2                                  \n\t" \
    "vadd.vv        v27, v27, v2                                  \n\t" \
    "vadd.vv        v29, v29, v2                                  \n\t" \
    "vadd.vv        v31, v31, v2                                  \n\t" \
    "ROWSUM_END%=:                                                \n\t"

#define MMT4D_QUANTIZE_X8X8_S16x16x16_K32_BLOCK_RQ_STORE_FULL_M16 \
    MMT4D_QUANTIZE_X8X8_S16x16x16_K32_STAGE_POSTPROCESS_RQ_STORE_FULL_M16_V3_6

#endif
#endif
