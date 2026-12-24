// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef SPE_MMT4D_TRANSB_ASM_RVV
#define SPE_MMT4D_TRANSB_ASM_RVV

#include "spe_kernel_asm_common.h"

// clang-format off

/* ============================================================================
 * Extracted ASM macros for spe_mmt4d_transb inner kernels (Gen2: F3-F15)
 *
 * Each Gen2 function's __asm__ body = PREPROCESS + COMPUTE + POSTSTORE
 * These macros are designed to be composed inside __asm__ volatile() blocks.
 * ============================================================================ */

/* ============================================================================
 * Scalar Register Aliases
 * ============================================================================
 * These macros define aliases for scalar registers used in assembly code.
 * Using aliases makes the code more readable and reduces register conflicts.
 */

/* Temporary registers */
#define _TMP_VL     "t0"    // Temporary for vsetvli result
#define _TMP_VL2    "t1"    // Secondary vsetvli temporary
#define _TMP_KC     "t2"    // Loop counter for K dimension
#define _TMP_MBLK   "t3"    // M block counter/temporary
#define _TMP_CALC   "t4"    // General calculation temporary
#define _TMP_NC     "t5"    // N column counter

/* Saved registers for matrix pointers */
#define _SAVE_BASE  "s0"    // Base save register
#define _A_PTR0     "s1"    // Matrix A pointer row 0
#define _A_PTR1     "s2"    // Matrix A pointer row 1
#define _A_PTR2     "s3"    // Matrix A pointer row 2
#define _A_PTR3     "s4"    // Matrix A pointer row 3
#define _A_PTR4     "s5"    // Matrix A pointer row 4
#define _A_PTR5     "s6"    // Matrix A pointer row 5
#define _A_PTR6     "s7"    // Matrix A pointer row 6
#define _A_PTR7     "s8"    // Matrix A pointer row 7
#define _B_PTR      "s9"    // Matrix B pointer
#define _B_PTR2     "s10"   // Secondary matrix B pointer

/* Argument registers */
#define _ARG0       "a0"    // Function argument 0
#define _ARG1       "a1"    // Function argument 1
#define _ARG2       "a2"    // Function argument 2
#define _ARG3       "a3"    // Function argument 3
#define _ARG4       "a4"    // Function argument 4
#define _ARG5       "a5"    // Function argument 5
#define _ARG6       "a6"    // Function argument 6
#define _ARG7       "a7"    // Function argument 7

/* Floating-point temporary registers */
#define _FT_A0      "ft0"   // FP temp for A matrix element 0
#define _FT_A1      "ft1"   // FP temp for A matrix element 1
#define _FT_A2      "ft2"   // FP temp for A matrix element 2
#define _FT_A3      "ft3"   // FP temp for A matrix element 3
#define _FT_A4      "ft4"   // FP temp for A matrix element 4
#define _FT_A5      "ft5"   // FP temp for A matrix element 5
#define _FT_A6      "ft6"   // FP temp for A matrix element 6
#define _FT_A7      "ft7"   // FP temp for A matrix element 7

/* Floating-point saved registers */
#define _FS_ACC0    "fs0"   // FP saved accumulator 0
#define _FS_ACC1    "fs1"   // FP saved accumulator 1
#define _FS_ACC2    "fs2"   // FP saved accumulator 2
#define _FS_ACC3    "fs3"   // FP saved accumulator 3
#define _FS_ACC4    "fs4"   // FP saved accumulator 4
#define _FS_ACC5    "fs5"   // FP saved accumulator 5
#define _FS_ACC6    "fs6"   // FP saved accumulator 6
#define _FS_ACC7    "fs7"   // FP saved accumulator 7
#define _FS_MIN     "fs8"   // Min value for clipping
#define _FS_MAX     "fs9"   // Max value for clipping

/* Input/Output parameter aliases (lowercase for inline asm operands) */
#define _IN_A       "%[inA0]"     // Input matrix A base pointer
#define _IN_B       "%[inB]"      // Input matrix B base pointer
#define _OUT_C      "%[out]"      // Output matrix C pointer
#define _OUT_ALT    "%[C]"        // Alternative output pointer
#define _MATRIX_A   "%[A]"        // Matrix A parameter
#define _MATRIX_B   "%[B]"        // Matrix B parameter
#define _DIM_M      "%[M]"        // M dimension
#define _DIM_N      "%[N]"        // N dimension
#define _DIM_KC     "%[Kc]"       // K dimension count
#define _DIM_NC     "%[nc]"       // N column count
#define _DIM_NB     "%[Nb]"       // N block size
#define _M_BLOCK    "%[mblock]"   // M block parameter
#define _K_COUNT    "%[kc]"       // K count parameter
#define _A_OFFSET   "%[aoffset]"  // A matrix offset
#define _OUT_STRIDE "%[ostride1]" // Output stride
#define _C_STRIDE   "%[CS]"       // C matrix stride
#define _DST_OFFSET "%[dst_offset]" // Destination offset
#define _MIN_VAL    "%[min_f]"    // Min clipping value
#define _MAX_VAL    "%[max_f]"    // Max clipping value
#define _MIN_ALT    "%[MIN]"      // Alternative min value
#define _MAX_ALT    "%[MAX]"      // Alternative max value
#define _BIAS_PTR   "%[bias]"     // Bias pointer
#define _BIAS_ALT   "%[BIAS]"     // Alternative bias pointer
#define _BIAS_OFF   "%[bias_off]" // Bias offset
#define _FSCALAR    "%[FSCALAR]"  // Floating-point scalar multiplier

/* Floating-point argument registers (used by Gen1 COMPUTE_EXACT) */
#define _FA_A0      "fa0"   // FP arg register 0
#define _FA_A1      "fa1"   // FP arg register 1
#define _FA_A2      "fa2"   // FP arg register 2
#define _FA_A3      "fa3"   // FP arg register 3
#define _FA_A4      "fa4"   // FP arg register 4
#define _FA_A5      "fa5"   // FP arg register 5
#define _FA_A6      "fa6"   // FP arg register 6
#define _FA_A7      "fa7"   // FP arg register 7

/* ====================== PREPROCESS macros ====================== */

// Used by: fp16_m4n16k8_aligned_bias_clip
#define TRANSB_PREPROCESS_FP16_M4N16K8_ALIGNED_BIAS_CLIP                  \
        ".align 4                                                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e16,m1, tu, mu            \n\t" \
        "vle16.v        v16, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v18, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v20, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v22, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_CALC ",zero,e32,m2, tu, mu           \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v6, 2), SPE_ASM_GPR(x0)))                     \
        "vsetvli        " _TMP_KC ",zero,e16,m1, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flh            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flh            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flh            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flh            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

// Used by: fp16_m4n16k8_exact_bias_clip
#define TRANSB_PREPROCESS_FP16_M4N16K8_EXACT_BIAS_CLIP                    \
        ".align 4                                                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e16,m1, tu, mu            \n\t" \
        "vle16.v        v16, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v18, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v20, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v22, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m2, tu, mu            \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v6, 2), SPE_ASM_GPR(x0)))                     \
        "vsetvli        " _TMP_KC ",zero,e16,m1, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flh            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flh            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flh            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flh            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

// Used by: fp16_m8n16k8_aligned_bias_clip, fp16_m8n16k8_aligned_none
#define TRANSB_PREPROCESS_FP16_M8N16K8_ALIGNED_BIAS_CLIP                  \
        ".align 4                                                   \n\t" \
        "fmv.s          " _FS_MIN ", " _MIN_VAL "                   \n\t" \
        "fmv.s          " _FS_MAX ", " _MAX_VAL "                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e16,m1, tu, mu            \n\t" \
        "vle16.v        v16, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v18, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v20, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v22, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_CALC ",zero,e32,m2, tu, mu           \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v14, 2), SPE_ASM_GPR(x0)))                    \
        "vsetvli        " _TMP_KC ",zero,e16,m1, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flh            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flh            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flh            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flh            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "flh            " _FT_A4 ", (" _A_PTR4 ")                   \n\t" \
        "flh            " _FT_A5 ", (" _A_PTR5 ")                   \n\t" \
        "flh            " _FT_A6 ", (" _A_PTR6 ")                   \n\t" \
        "flh            " _FT_A7 ", (" _A_PTR7 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

// Used by: fp32_m4n16k8_aligned_bias_clip
#define TRANSB_PREPROCESS_FP32_M4N16K8_ALIGNED_BIAS_CLIP                  \
        ".align 4                                                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m2, tu, mu            \n\t" \
        "vle32.v        v16, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v18, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v20, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v22, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_CALC ",zero,e32,m2, tu, mu           \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v6, 2), SPE_ASM_GPR(x0)))                     \
        "vsetvli        " _TMP_KC ",zero,e32,m2, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flw            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flw            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flw            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flw            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

// Used by: fp32_m4n16k8_exact_bias_clip
#define TRANSB_PREPROCESS_FP32_M4N16K8_EXACT_BIAS_CLIP                    \
        ".align 4                                                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m2, tu, mu            \n\t" \
        "vle32.v        v16, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v18, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v20, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v22, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m2, tu, mu            \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v6, 2), SPE_ASM_GPR(x0)))                     \
        "vsetvli        " _TMP_KC ",zero,e32,m2, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flw            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flw            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flw            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flw            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

// Used by: fp32_m8n16k8_aligned_bias_clip, fp32_m8n16k8_aligned_none
#define TRANSB_PREPROCESS_FP32_M8N16K8_ALIGNED_BIAS_CLIP                  \
        ".align 4                                                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m2, tu, mu            \n\t" \
        "vle32.v        v16, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v18, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v20, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v22, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_CALC ",zero,e32,m2, tu, mu           \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v14, 2), SPE_ASM_GPR(x0)))                    \
        "vsetvli        " _TMP_KC ",zero,e32,m2, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flw            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flw            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flw            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flw            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "flw            " _FT_A4 ", (" _A_PTR4 ")                   \n\t" \
        "flw            " _FT_A5 ", (" _A_PTR5 ")                   \n\t" \
        "flw            " _FT_A6 ", (" _A_PTR6 ")                   \n\t" \
        "flw            " _FT_A7 ", (" _A_PTR7 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

// Used by: fp32_m8n16k8_exact_bias_clip, fp32_m8n16k8_exact_none
#define TRANSB_PREPROCESS_FP32_M8N16K8_EXACT_BIAS_CLIP                    \
        ".align 4                                                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m2, tu, mu            \n\t" \
        "vle32.v        v16, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v18, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v20, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v22, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m2, tu, mu            \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v14, 2), SPE_ASM_GPR(x0)))                    \
        "vsetvli        " _TMP_KC ",zero,e32,m2, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flw            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flw            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flw            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flw            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "flw            " _FT_A4 ", (" _A_PTR4 ")                   \n\t" \
        "flw            " _FT_A5 ", (" _A_PTR5 ")                   \n\t" \
        "flw            " _FT_A6 ", (" _A_PTR6 ")                   \n\t" \
        "flw            " _FT_A7 ", (" _A_PTR7 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

// Used by: fp32_m8n32k8_exact_bias_clip, fp32_m8n32k8_exact_none, fp32_m8n32k8_exact_mulscalar
#define TRANSB_PREPROCESS_FP32_M8N32K8_EXACT_BIAS_CLIP                    \
        ".align 4                                                   \n\t" \
        "mv             " _B_PTR ", " _IN_B "                       \n\t" \
        "mv             " _TMP_NC ", " _DIM_NC "                    \n\t" \
        "mv             " _TMP_VL ", " _DIM_NB "                    \n\t" \
        "loop_nc%=:                                                 \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m1, tu, mu            \n\t" \
        "vle32.v        v16, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v18, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v20, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v22, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "mv             " _TMP_MBLK ", " _M_BLOCK "                 \n\t" \
        "mv             " _A_PTR0 ", " _IN_A "                      \n\t" \
        "add            " _A_PTR1 ", " _A_PTR0 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR2 ", " _A_PTR1 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR3 ", " _A_PTR2 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR4 ", " _A_PTR3 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR5 ", " _A_PTR4 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR6 ", " _A_PTR5 ", " _A_OFFSET "     \n\t" \
        "add            " _A_PTR7 ", " _A_PTR6 ", " _A_OFFSET "     \n\t" \
        "vsetvli        " _TMP_VL2 ",zero,e32,m1, tu, mu            \n\t" \
        SPE_ASM_MV(SPE_ASM_PRODUCT(                                       \
            SPE_ASM_VPR(v0, v14, 2), SPE_ASM_GPR(x0)))                    \
        "vsetvli        " _TMP_KC ",zero,e32,m1, tu, mu             \n\t" \
        "mv             " _TMP_KC ", " _DIM_KC "                    \n\t" \
        "flw            " _FT_A0 ", (" _A_PTR0 ")                   \n\t" \
        "flw            " _FT_A1 ", (" _A_PTR1 ")                   \n\t" \
        "flw            " _FT_A2 ", (" _A_PTR2 ")                   \n\t" \
        "flw            " _FT_A3 ", (" _A_PTR3 ")                   \n\t" \
        "flw            " _FT_A4 ", (" _A_PTR4 ")                   \n\t" \
        "flw            " _FT_A5 ", (" _A_PTR5 ")                   \n\t" \
        "flw            " _FT_A6 ", (" _A_PTR6 ")                   \n\t" \
        "flw            " _FT_A7 ", (" _A_PTR7 ")                   \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "beqz           " _TMP_KC ",  loop_K8_tail%=                \n\t"

/* ====================== COMPUTE macros ====================== */

// Used by: fp16_m4n16k8_aligned_bias_clip, fp16_m4n16k8_exact_bias_clip
#define TRANSB_COMPUTE_FP16_M4N16K8                                       \
        "loop_K8%=:                                                 \n\t" \
        "flh            " _FS_ACC0 ", 2(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v16                         \n\t" \
        "flh            " _FS_ACC1 ", 2(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v16                         \n\t" \
        "flh            " _FS_ACC2 ", 2(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v16                         \n\t" \
        "flh            " _FS_ACC3 ", 2(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v16                         \n\t" \
        "flh            " _FT_A0 ", 4(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v18                       \n\t" \
        "flh            " _FT_A1 ", 4(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v18                       \n\t" \
        "flh            " _FT_A2 ", 4(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v18                       \n\t" \
        "flh            " _FT_A3 ", 4(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v18                       \n\t" \
        "vle16.v        v24, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v26, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v28, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v30, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flh            " _FS_ACC0 ", 6(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v20                         \n\t" \
        "flh            " _FS_ACC1 ", 6(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v20                         \n\t" \
        "flh            " _FS_ACC2 ", 6(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v20                         \n\t" \
        "flh            " _FS_ACC3 ", 6(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v20                         \n\t" \
        "flh            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v22                       \n\t" \
        "flh            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v22                       \n\t" \
        "flh            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v22                       \n\t" \
        "flh            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v22                       \n\t" \
        "flh            " _FS_ACC0 ", 10(" _A_PTR0 ")               \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v24                         \n\t" \
        "flh            " _FS_ACC1 ", 10(" _A_PTR1 ")               \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v24                         \n\t" \
        "flh            " _FS_ACC2 ", 10(" _A_PTR2 ")               \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v24                         \n\t" \
        "flh            " _FS_ACC3 ", 10(" _A_PTR3 ")               \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v24                         \n\t" \
        "flh            " _FT_A0 ", 12(" _A_PTR0 ")                 \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v26                       \n\t" \
        "flh            " _FT_A1 ", 12(" _A_PTR1 ")                 \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v26                       \n\t" \
        "flh            " _FT_A2 ", 12(" _A_PTR2 ")                 \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v26                       \n\t" \
        "flh            " _FT_A3 ", 12(" _A_PTR3 ")                 \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v26                       \n\t" \
        "vle16.v        v16, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v18, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v20, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v22, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flh            " _FS_ACC0 ", 14(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 64                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v28                         \n\t" \
        "flh            " _FS_ACC1 ", 14(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 64                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v28                         \n\t" \
        "flh            " _FS_ACC2 ", 14(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 64                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v28                         \n\t" \
        "flh            " _FS_ACC3 ", 14(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 64                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v28                         \n\t" \
        "flh            " _FT_A0 ", 0(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v30                       \n\t" \
        "flh            " _FT_A1 ", 0(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v30                       \n\t" \
        "flh            " _FT_A2 ", 0(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v30                       \n\t" \
        "flh            " _FT_A3 ", 0(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v30                       \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "bgtz           " _TMP_KC ",  loop_K8%=                     \n\t" \
        "loop_K8_tail%=:                                            \n\t" \
        "flh            " _FS_ACC0 ", 2(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v16                         \n\t" \
        "flh            " _FS_ACC1 ", 2(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v16                         \n\t" \
        "flh            " _FS_ACC2 ", 2(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v16                         \n\t" \
        "flh            " _FS_ACC3 ", 2(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v16                         \n\t" \
        "flh            " _FT_A0 ", 4(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v18                       \n\t" \
        "flh            " _FT_A1 ", 4(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v18                       \n\t" \
        "flh            " _FT_A2 ", 4(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v18                       \n\t" \
        "flh            " _FT_A3 ", 4(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v18                       \n\t" \
        "vle16.v        v24, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v26, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v28, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v30, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flh            " _FS_ACC0 ", 6(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v20                         \n\t" \
        "flh            " _FS_ACC1 ", 6(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v20                         \n\t" \
        "flh            " _FS_ACC2 ", 6(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v20                         \n\t" \
        "flh            " _FS_ACC3 ", 6(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v20                         \n\t" \
        "flh            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v22                       \n\t" \
        "flh            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v22                       \n\t" \
        "flh            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v22                       \n\t" \
        "flh            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v22                       \n\t" \
        "flh            " _FS_ACC0 ", 10(" _A_PTR0 ")               \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v24                         \n\t" \
        "flh            " _FS_ACC1 ", 10(" _A_PTR1 ")               \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v24                         \n\t" \
        "flh            " _FS_ACC2 ", 10(" _A_PTR2 ")               \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v24                         \n\t" \
        "flh            " _FS_ACC3 ", 10(" _A_PTR3 ")               \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v24                         \n\t" \
        "flh            " _FT_A0 ", 12(" _A_PTR0 ")                 \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v26                       \n\t" \
        "flh            " _FT_A1 ", 12(" _A_PTR1 ")                 \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v26                       \n\t" \
        "flh            " _FT_A2 ", 12(" _A_PTR2 ")                 \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v26                       \n\t" \
        "flh            " _FT_A3 ", 12(" _A_PTR3 ")                 \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v26                       \n\t" \
        "flh            " _FS_ACC0 ", 14(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 64                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v28                         \n\t" \
        "flh            " _FS_ACC1 ", 14(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 64                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v28                         \n\t" \
        "flh            " _FS_ACC2 ", 14(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 64                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v28                         \n\t" \
        "flh            " _FS_ACC3 ", 14(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 64                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v28                         \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v30                       \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v30                       \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v30                       \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v30                       \n\t"

// Used by: fp16_m8n16k8_aligned_bias_clip, fp16_m8n16k8_aligned_none
#define TRANSB_COMPUTE_FP16_M8N16K8                                       \
        "loop_K8%=:                                                 \n\t" \
        "flh            " _FS_ACC0 ", 2(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v16                         \n\t" \
        "flh            " _FS_ACC1 ", 2(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v16                         \n\t" \
        "flh            " _FS_ACC2 ", 2(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v16                         \n\t" \
        "flh            " _FS_ACC3 ", 2(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v16                         \n\t" \
        "flh            " _FS_ACC4 ", 2(" _A_PTR4 ")                \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v16                         \n\t" \
        "flh            " _FS_ACC5 ", 2(" _A_PTR5 ")                \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v16                        \n\t" \
        "flh            " _FS_ACC6 ", 2(" _A_PTR6 ")                \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v16                        \n\t" \
        "flh            " _FS_ACC7 ", 2(" _A_PTR7 ")                \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v16                        \n\t" \
        "flh            " _FT_A0 ", 4(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v18                       \n\t" \
        "flh            " _FT_A1 ", 4(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v18                       \n\t" \
        "flh            " _FT_A2 ", 4(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v18                       \n\t" \
        "flh            " _FT_A3 ", 4(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v18                       \n\t" \
        "flh            " _FT_A4 ", 4(" _A_PTR4 ")                  \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v18                       \n\t" \
        "flh            " _FT_A5 ", 4(" _A_PTR5 ")                  \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v18                      \n\t" \
        "flh            " _FT_A6 ", 4(" _A_PTR6 ")                  \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v18                      \n\t" \
        "flh            " _FT_A7 ", 4(" _A_PTR7 ")                  \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v18                      \n\t" \
        "vle16.v        v24, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v26, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v28, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v30, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flh            " _FS_ACC0 ", 6(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v20                         \n\t" \
        "flh            " _FS_ACC1 ", 6(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v20                         \n\t" \
        "flh            " _FS_ACC2 ", 6(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v20                         \n\t" \
        "flh            " _FS_ACC3 ", 6(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v20                         \n\t" \
        "flh            " _FS_ACC4 ", 6(" _A_PTR4 ")                \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v20                         \n\t" \
        "flh            " _FS_ACC5 ", 6(" _A_PTR5 ")                \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v20                        \n\t" \
        "flh            " _FS_ACC6 ", 6(" _A_PTR6 ")                \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v20                        \n\t" \
        "flh            " _FS_ACC7 ", 6(" _A_PTR7 ")                \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v20                        \n\t" \
        "flh            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v22                       \n\t" \
        "flh            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v22                       \n\t" \
        "flh            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v22                       \n\t" \
        "flh            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v22                       \n\t" \
        "flh            " _FT_A4 ", 8(" _A_PTR4 ")                  \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v22                       \n\t" \
        "flh            " _FT_A5 ", 8(" _A_PTR5 ")                  \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v22                      \n\t" \
        "flh            " _FT_A6 ", 8(" _A_PTR6 ")                  \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v22                      \n\t" \
        "flh            " _FT_A7 ", 8(" _A_PTR7 ")                  \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v22                      \n\t" \
        "flh            " _FS_ACC0 ", 10(" _A_PTR0 ")               \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v24                         \n\t" \
        "flh            " _FS_ACC1 ", 10(" _A_PTR1 ")               \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v24                         \n\t" \
        "flh            " _FS_ACC2 ", 10(" _A_PTR2 ")               \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v24                         \n\t" \
        "flh            " _FS_ACC3 ", 10(" _A_PTR3 ")               \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v24                         \n\t" \
        "flh            " _FS_ACC4 ", 10(" _A_PTR4 ")               \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v24                         \n\t" \
        "flh            " _FS_ACC5 ", 10(" _A_PTR5 ")               \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v24                        \n\t" \
        "flh            " _FS_ACC6 ", 10(" _A_PTR6 ")               \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v24                        \n\t" \
        "flh            " _FS_ACC7 ", 10(" _A_PTR7 ")               \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v24                        \n\t" \
        "flh            " _FT_A0 ", 12(" _A_PTR0 ")                 \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v26                       \n\t" \
        "flh            " _FT_A1 ", 12(" _A_PTR1 ")                 \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v26                       \n\t" \
        "flh            " _FT_A2 ", 12(" _A_PTR2 ")                 \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v26                       \n\t" \
        "flh            " _FT_A3 ", 12(" _A_PTR3 ")                 \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v26                       \n\t" \
        "flh            " _FT_A4 ", 12(" _A_PTR4 ")                 \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v26                       \n\t" \
        "flh            " _FT_A5 ", 12(" _A_PTR5 ")                 \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v26                      \n\t" \
        "flh            " _FT_A6 ", 12(" _A_PTR6 ")                 \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v26                      \n\t" \
        "flh            " _FT_A7 ", 12(" _A_PTR7 ")                 \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v26                      \n\t" \
        "vle16.v        v16, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v18, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v20, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v22, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flh            " _FS_ACC0 ", 14(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 128               \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v28                         \n\t" \
        "flh            " _FS_ACC1 ", 14(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 128               \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v28                         \n\t" \
        "flh            " _FS_ACC2 ", 14(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 128               \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v28                         \n\t" \
        "flh            " _FS_ACC3 ", 14(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 128               \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v28                         \n\t" \
        "flh            " _FS_ACC4 ", 14(" _A_PTR4 ")               \n\t" \
        "addi           " _A_PTR4 ", " _A_PTR4 ", 128               \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v28                         \n\t" \
        "flh            " _FS_ACC5 ", 14(" _A_PTR5 ")               \n\t" \
        "addi           " _A_PTR5 ", " _A_PTR5 ", 128               \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v28                        \n\t" \
        "flh            " _FS_ACC6 ", 14(" _A_PTR6 ")               \n\t" \
        "addi           " _A_PTR6 ", " _A_PTR6 ", 128               \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v28                        \n\t" \
        "flh            " _FS_ACC7 ", 14(" _A_PTR7 ")               \n\t" \
        "addi           " _A_PTR7 ", " _A_PTR7 ", 128               \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v28                        \n\t" \
        "flh            " _FT_A0 ", 0(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v30                       \n\t" \
        "flh            " _FT_A1 ", 0(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v30                       \n\t" \
        "flh            " _FT_A2 ", 0(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v30                       \n\t" \
        "flh            " _FT_A3 ", 0(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v30                       \n\t" \
        "flh            " _FT_A4 ", 0(" _A_PTR4 ")                  \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v30                       \n\t" \
        "flh            " _FT_A5 ", 0(" _A_PTR5 ")                  \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v30                      \n\t" \
        "flh            " _FT_A6 ", 0(" _A_PTR6 ")                  \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v30                      \n\t" \
        "flh            " _FT_A7 ", 0(" _A_PTR7 ")                  \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v30                      \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "bgtz           " _TMP_KC ",  loop_K8%=                     \n\t" \
        "loop_K8_tail%=:                                            \n\t" \
        "flh            " _FS_ACC0 ", 2(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v16                         \n\t" \
        "flh            " _FS_ACC1 ", 2(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v16                         \n\t" \
        "flh            " _FS_ACC2 ", 2(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v16                         \n\t" \
        "flh            " _FS_ACC3 ", 2(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v16                         \n\t" \
        "flh            " _FS_ACC4 ", 2(" _A_PTR4 ")                \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v16                         \n\t" \
        "flh            " _FS_ACC5 ", 2(" _A_PTR5 ")                \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v16                        \n\t" \
        "flh            " _FS_ACC6 ", 2(" _A_PTR6 ")                \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v16                        \n\t" \
        "flh            " _FS_ACC7 ", 2(" _A_PTR7 ")                \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v16                        \n\t" \
        "flh            " _FT_A0 ", 4(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v18                       \n\t" \
        "flh            " _FT_A1 ", 4(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v18                       \n\t" \
        "flh            " _FT_A2 ", 4(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v18                       \n\t" \
        "flh            " _FT_A3 ", 4(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v18                       \n\t" \
        "flh            " _FT_A4 ", 4(" _A_PTR4 ")                  \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v18                       \n\t" \
        "flh            " _FT_A5 ", 4(" _A_PTR5 ")                  \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v18                      \n\t" \
        "flh            " _FT_A6 ", 4(" _A_PTR6 ")                  \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v18                      \n\t" \
        "flh            " _FT_A7 ", 4(" _A_PTR7 ")                  \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v18                      \n\t" \
        "vle16.v        v24, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v26, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v28, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle16.v        v30, (" _B_PTR ")                           \n\t" \
        "sh1add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flh            " _FS_ACC0 ", 6(" _A_PTR0 ")                \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v20                         \n\t" \
        "flh            " _FS_ACC1 ", 6(" _A_PTR1 ")                \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v20                         \n\t" \
        "flh            " _FS_ACC2 ", 6(" _A_PTR2 ")                \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v20                         \n\t" \
        "flh            " _FS_ACC3 ", 6(" _A_PTR3 ")                \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v20                         \n\t" \
        "flh            " _FS_ACC4 ", 6(" _A_PTR4 ")                \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v20                         \n\t" \
        "flh            " _FS_ACC5 ", 6(" _A_PTR5 ")                \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v20                        \n\t" \
        "flh            " _FS_ACC6 ", 6(" _A_PTR6 ")                \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v20                        \n\t" \
        "flh            " _FS_ACC7 ", 6(" _A_PTR7 ")                \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v20                        \n\t" \
        "flh            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v22                       \n\t" \
        "flh            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v22                       \n\t" \
        "flh            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v22                       \n\t" \
        "flh            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v22                       \n\t" \
        "flh            " _FT_A4 ", 8(" _A_PTR4 ")                  \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v22                       \n\t" \
        "flh            " _FT_A5 ", 8(" _A_PTR5 ")                  \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v22                      \n\t" \
        "flh            " _FT_A6 ", 8(" _A_PTR6 ")                  \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v22                      \n\t" \
        "flh            " _FT_A7 ", 8(" _A_PTR7 ")                  \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v22                      \n\t" \
        "flh            " _FS_ACC0 ", 10(" _A_PTR0 ")               \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v24                         \n\t" \
        "flh            " _FS_ACC1 ", 10(" _A_PTR1 ")               \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v24                         \n\t" \
        "flh            " _FS_ACC2 ", 10(" _A_PTR2 ")               \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v24                         \n\t" \
        "flh            " _FS_ACC3 ", 10(" _A_PTR3 ")               \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v24                         \n\t" \
        "flh            " _FS_ACC4 ", 10(" _A_PTR4 ")               \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v24                         \n\t" \
        "flh            " _FS_ACC5 ", 10(" _A_PTR5 ")               \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v24                        \n\t" \
        "flh            " _FS_ACC6 ", 10(" _A_PTR6 ")               \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v24                        \n\t" \
        "flh            " _FS_ACC7 ", 10(" _A_PTR7 ")               \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v24                        \n\t" \
        "flh            " _FT_A0 ", 12(" _A_PTR0 ")                 \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v26                       \n\t" \
        "flh            " _FT_A1 ", 12(" _A_PTR1 ")                 \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v26                       \n\t" \
        "flh            " _FT_A2 ", 12(" _A_PTR2 ")                 \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v26                       \n\t" \
        "flh            " _FT_A3 ", 12(" _A_PTR3 ")                 \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v26                       \n\t" \
        "flh            " _FT_A4 ", 12(" _A_PTR4 ")                 \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v26                       \n\t" \
        "flh            " _FT_A5 ", 12(" _A_PTR5 ")                 \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v26                      \n\t" \
        "flh            " _FT_A6 ", 12(" _A_PTR6 ")                 \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v26                      \n\t" \
        "flh            " _FT_A7 ", 12(" _A_PTR7 ")                 \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v26                      \n\t" \
        "flh            " _FS_ACC0 ", 14(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 128               \n\t" \
        "vfwmacc.vf     v0, " _FT_A0 ", v28                         \n\t" \
        "flh            " _FS_ACC1 ", 14(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 128               \n\t" \
        "vfwmacc.vf     v2, " _FT_A1 ", v28                         \n\t" \
        "flh            " _FS_ACC2 ", 14(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 128               \n\t" \
        "vfwmacc.vf     v4, " _FT_A2 ", v28                         \n\t" \
        "flh            " _FS_ACC3 ", 14(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 128               \n\t" \
        "vfwmacc.vf     v6, " _FT_A3 ", v28                         \n\t" \
        "flh            " _FS_ACC4 ", 14(" _A_PTR4 ")               \n\t" \
        "addi           " _A_PTR4 ", " _A_PTR4 ", 128               \n\t" \
        "vfwmacc.vf     v8, " _FT_A4 ", v28                         \n\t" \
        "flh            " _FS_ACC5 ", 14(" _A_PTR5 ")               \n\t" \
        "addi           " _A_PTR5 ", " _A_PTR5 ", 128               \n\t" \
        "vfwmacc.vf     v10, " _FT_A5 ", v28                        \n\t" \
        "flh            " _FS_ACC6 ", 14(" _A_PTR6 ")               \n\t" \
        "addi           " _A_PTR6 ", " _A_PTR6 ", 128               \n\t" \
        "vfwmacc.vf     v12, " _FT_A6 ", v28                        \n\t" \
        "flh            " _FS_ACC7 ", 14(" _A_PTR7 ")               \n\t" \
        "addi           " _A_PTR7 ", " _A_PTR7 ", 128               \n\t" \
        "vfwmacc.vf     v14, " _FT_A7 ", v28                        \n\t" \
        "vfwmacc.vf     v0, " _FS_ACC0 ", v30                       \n\t" \
        "vfwmacc.vf     v2, " _FS_ACC1 ", v30                       \n\t" \
        "vfwmacc.vf     v4, " _FS_ACC2 ", v30                       \n\t" \
        "vfwmacc.vf     v6, " _FS_ACC3 ", v30                       \n\t" \
        "vfwmacc.vf     v8, " _FS_ACC4 ", v30                       \n\t" \
        "vfwmacc.vf     v10, " _FS_ACC5 ", v30                      \n\t" \
        "vfwmacc.vf     v12, " _FS_ACC6 ", v30                      \n\t" \
        "vfwmacc.vf     v14, " _FS_ACC7 ", v30                      \n\t"

// Used by: fp32_m4n16k8_exact_bias_clip, fp32_m4n16k8_aligned_bias_clip
#define TRANSB_COMPUTE_FP32_M4N16K8                                       \
        "loop_K8%=:                                                 \n\t" \
        "flw            " _FS_ACC0 ", 4(" _A_PTR0 ")                \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v16                         \n\t" \
        "flw            " _FS_ACC1 ", 4(" _A_PTR1 ")                \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v16                         \n\t" \
        "flw            " _FS_ACC2 ", 4(" _A_PTR2 ")                \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v16                         \n\t" \
        "flw            " _FS_ACC3 ", 4(" _A_PTR3 ")                \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v16                         \n\t" \
        "flw            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v18                       \n\t" \
        "flw            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v18                       \n\t" \
        "flw            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v18                       \n\t" \
        "flw            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v18                       \n\t" \
        "vle32.v        v24, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v26, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v28, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v30, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flw            " _FS_ACC0 ", 12(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v20                         \n\t" \
        "flw            " _FS_ACC1 ", 12(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v20                         \n\t" \
        "flw            " _FS_ACC2 ", 12(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v20                         \n\t" \
        "flw            " _FS_ACC3 ", 12(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v20                         \n\t" \
        "flw            " _FT_A0 ", 16(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v22                       \n\t" \
        "flw            " _FT_A1 ", 16(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v22                       \n\t" \
        "flw            " _FT_A2 ", 16(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v22                       \n\t" \
        "flw            " _FT_A3 ", 16(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v22                       \n\t" \
        "flw            " _FS_ACC0 ", 20(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v24                         \n\t" \
        "flw            " _FS_ACC1 ", 20(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v24                         \n\t" \
        "flw            " _FS_ACC2 ", 20(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v24                         \n\t" \
        "flw            " _FS_ACC3 ", 20(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v24                         \n\t" \
        "flw            " _FT_A0 ", 24(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v26                       \n\t" \
        "flw            " _FT_A1 ", 24(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v26                       \n\t" \
        "flw            " _FT_A2 ", 24(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v26                       \n\t" \
        "flw            " _FT_A3 ", 24(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v26                       \n\t" \
        "vle32.v        v16, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v18, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v20, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v22, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flw            " _FS_ACC0 ", 28(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 128               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v28                         \n\t" \
        "flw            " _FS_ACC1 ", 28(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 128               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v28                         \n\t" \
        "flw            " _FS_ACC2 ", 28(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 128               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v28                         \n\t" \
        "flw            " _FS_ACC3 ", 28(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 128               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v28                         \n\t" \
        "flw            " _FT_A0 ", 0(" _A_PTR0 ")                  \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v30                       \n\t" \
        "flw            " _FT_A1 ", 0(" _A_PTR1 ")                  \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v30                       \n\t" \
        "flw            " _FT_A2 ", 0(" _A_PTR2 ")                  \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v30                       \n\t" \
        "flw            " _FT_A3 ", 0(" _A_PTR3 ")                  \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v30                       \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "bgtz           " _TMP_KC ",  loop_K8%=                     \n\t" \
        "loop_K8_tail%=:                                            \n\t" \
        "flw            " _FS_ACC0 ", 4(" _A_PTR0 ")                \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v16                         \n\t" \
        "flw            " _FS_ACC1 ", 4(" _A_PTR1 ")                \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v16                         \n\t" \
        "flw            " _FS_ACC2 ", 4(" _A_PTR2 ")                \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v16                         \n\t" \
        "flw            " _FS_ACC3 ", 4(" _A_PTR3 ")                \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v16                         \n\t" \
        "flw            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v18                       \n\t" \
        "flw            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v18                       \n\t" \
        "flw            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v18                       \n\t" \
        "flw            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v18                       \n\t" \
        "vle32.v        v24, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v26, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v28, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v30, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flw            " _FS_ACC0 ", 12(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v20                         \n\t" \
        "flw            " _FS_ACC1 ", 12(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v20                         \n\t" \
        "flw            " _FS_ACC2 ", 12(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v20                         \n\t" \
        "flw            " _FS_ACC3 ", 12(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v20                         \n\t" \
        "flw            " _FT_A0 ", 16(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v22                       \n\t" \
        "flw            " _FT_A1 ", 16(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v22                       \n\t" \
        "flw            " _FT_A2 ", 16(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v22                       \n\t" \
        "flw            " _FT_A3 ", 16(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v22                       \n\t" \
        "flw            " _FS_ACC0 ", 20(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v24                         \n\t" \
        "flw            " _FS_ACC1 ", 20(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v24                         \n\t" \
        "flw            " _FS_ACC2 ", 20(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v24                         \n\t" \
        "flw            " _FS_ACC3 ", 20(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v24                         \n\t" \
        "flw            " _FT_A0 ", 24(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v26                       \n\t" \
        "flw            " _FT_A1 ", 24(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v26                       \n\t" \
        "flw            " _FT_A2 ", 24(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v26                       \n\t" \
        "flw            " _FT_A3 ", 24(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v26                       \n\t" \
        "flw            " _FS_ACC0 ", 28(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 128               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v28                         \n\t" \
        "flw            " _FS_ACC1 ", 28(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 128               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v28                         \n\t" \
        "flw            " _FS_ACC2 ", 28(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 128               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v28                         \n\t" \
        "flw            " _FS_ACC3 ", 28(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 128               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v28                         \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v30                       \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v30                       \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v30                       \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v30                       \n\t"

// Used by: fp32_m8n16k8_exact_bias_clip, fp32_m8n16k8_aligned_bias_clip, fp32_m8n16k8_aligned_none, fp32_m8n16k8_exact_none, fp32_m8n32k8_exact_bias_clip, fp32_m8n32k8_exact_none, fp32_m8n32k8_exact_mulscalar
#define TRANSB_COMPUTE_FP32_M8N16K8                                       \
        "loop_K8%=:                                                 \n\t" \
        "flw            " _FS_ACC0 ", 4(" _A_PTR0 ")                \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v16                         \n\t" \
        "flw            " _FS_ACC1 ", 4(" _A_PTR1 ")                \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v16                         \n\t" \
        "flw            " _FS_ACC2 ", 4(" _A_PTR2 ")                \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v16                         \n\t" \
        "flw            " _FS_ACC3 ", 4(" _A_PTR3 ")                \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v16                         \n\t" \
        "flw            " _FS_ACC4 ", 4(" _A_PTR4 ")                \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v16                         \n\t" \
        "flw            " _FS_ACC5 ", 4(" _A_PTR5 ")                \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v16                        \n\t" \
        "flw            " _FS_ACC6 ", 4(" _A_PTR6 ")                \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v16                        \n\t" \
        "flw            " _FS_ACC7 ", 4(" _A_PTR7 ")                \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v16                        \n\t" \
        "flw            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v18                       \n\t" \
        "flw            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v18                       \n\t" \
        "flw            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v18                       \n\t" \
        "flw            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v18                       \n\t" \
        "flw            " _FT_A4 ", 8(" _A_PTR4 ")                  \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v18                       \n\t" \
        "flw            " _FT_A5 ", 8(" _A_PTR5 ")                  \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v18                      \n\t" \
        "flw            " _FT_A6 ", 8(" _A_PTR6 ")                  \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v18                      \n\t" \
        "flw            " _FT_A7 ", 8(" _A_PTR7 ")                  \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v18                      \n\t" \
        "vle32.v        v24, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v26, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v28, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v30, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flw            " _FS_ACC0 ", 12(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v20                         \n\t" \
        "flw            " _FS_ACC1 ", 12(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v20                         \n\t" \
        "flw            " _FS_ACC2 ", 12(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v20                         \n\t" \
        "flw            " _FS_ACC3 ", 12(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v20                         \n\t" \
        "flw            " _FS_ACC4 ", 12(" _A_PTR4 ")               \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v20                         \n\t" \
        "flw            " _FS_ACC5 ", 12(" _A_PTR5 ")               \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v20                        \n\t" \
        "flw            " _FS_ACC6 ", 12(" _A_PTR6 ")               \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v20                        \n\t" \
        "flw            " _FS_ACC7 ", 12(" _A_PTR7 ")               \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v20                        \n\t" \
        "flw            " _FT_A0 ", 16(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v22                       \n\t" \
        "flw            " _FT_A1 ", 16(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v22                       \n\t" \
        "flw            " _FT_A2 ", 16(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v22                       \n\t" \
        "flw            " _FT_A3 ", 16(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v22                       \n\t" \
        "flw            " _FT_A4 ", 16(" _A_PTR4 ")                 \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v22                       \n\t" \
        "flw            " _FT_A5 ", 16(" _A_PTR5 ")                 \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v22                      \n\t" \
        "flw            " _FT_A6 ", 16(" _A_PTR6 ")                 \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v22                      \n\t" \
        "flw            " _FT_A7 ", 16(" _A_PTR7 ")                 \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v22                      \n\t" \
        "flw            " _FS_ACC0 ", 20(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v24                         \n\t" \
        "flw            " _FS_ACC1 ", 20(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v24                         \n\t" \
        "flw            " _FS_ACC2 ", 20(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v24                         \n\t" \
        "flw            " _FS_ACC3 ", 20(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v24                         \n\t" \
        "flw            " _FS_ACC4 ", 20(" _A_PTR4 ")               \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v24                         \n\t" \
        "flw            " _FS_ACC5 ", 20(" _A_PTR5 ")               \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v24                        \n\t" \
        "flw            " _FS_ACC6 ", 20(" _A_PTR6 ")               \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v24                        \n\t" \
        "flw            " _FS_ACC7 ", 20(" _A_PTR7 ")               \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v24                        \n\t" \
        "flw            " _FT_A0 ", 24(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v26                       \n\t" \
        "flw            " _FT_A1 ", 24(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v26                       \n\t" \
        "flw            " _FT_A2 ", 24(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v26                       \n\t" \
        "flw            " _FT_A3 ", 24(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v26                       \n\t" \
        "flw            " _FT_A4 ", 24(" _A_PTR4 ")                 \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v26                       \n\t" \
        "flw            " _FT_A5 ", 24(" _A_PTR5 ")                 \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v26                      \n\t" \
        "flw            " _FT_A6 ", 24(" _A_PTR6 ")                 \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v26                      \n\t" \
        "flw            " _FT_A7 ", 24(" _A_PTR7 ")                 \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v26                      \n\t" \
        "vle32.v        v16, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v18, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v20, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v22, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flw            " _FS_ACC0 ", 28(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 256               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v28                         \n\t" \
        "flw            " _FS_ACC1 ", 28(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 256               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v28                         \n\t" \
        "flw            " _FS_ACC2 ", 28(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 256               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v28                         \n\t" \
        "flw            " _FS_ACC3 ", 28(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 256               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v28                         \n\t" \
        "flw            " _FS_ACC4 ", 28(" _A_PTR4 ")               \n\t" \
        "addi           " _A_PTR4 ", " _A_PTR4 ", 256               \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v28                         \n\t" \
        "flw            " _FS_ACC5 ", 28(" _A_PTR5 ")               \n\t" \
        "addi           " _A_PTR5 ", " _A_PTR5 ", 256               \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v28                        \n\t" \
        "flw            " _FS_ACC6 ", 28(" _A_PTR6 ")               \n\t" \
        "addi           " _A_PTR6 ", " _A_PTR6 ", 256               \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v28                        \n\t" \
        "flw            " _FS_ACC7 ", 28(" _A_PTR7 ")               \n\t" \
        "addi           " _A_PTR7 ", " _A_PTR7 ", 256               \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v28                        \n\t" \
        "flw            " _FT_A0 ", 0(" _A_PTR0 ")                  \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v30                       \n\t" \
        "flw            " _FT_A1 ", 0(" _A_PTR1 ")                  \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v30                       \n\t" \
        "flw            " _FT_A2 ", 0(" _A_PTR2 ")                  \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v30                       \n\t" \
        "flw            " _FT_A3 ", 0(" _A_PTR3 ")                  \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v30                       \n\t" \
        "flw            " _FT_A4 ", 0(" _A_PTR4 ")                  \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v30                       \n\t" \
        "flw            " _FT_A5 ", 0(" _A_PTR5 ")                  \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v30                      \n\t" \
        "flw            " _FT_A6 ", 0(" _A_PTR6 ")                  \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v30                      \n\t" \
        "flw            " _FT_A7 ", 0(" _A_PTR7 ")                  \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v30                      \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "bgtz           " _TMP_KC ",  loop_K8%=                     \n\t" \
        "loop_K8_tail%=:                                            \n\t" \
        "flw            " _FS_ACC0 ", 4(" _A_PTR0 ")                \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v16                         \n\t" \
        "flw            " _FS_ACC1 ", 4(" _A_PTR1 ")                \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v16                         \n\t" \
        "flw            " _FS_ACC2 ", 4(" _A_PTR2 ")                \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v16                         \n\t" \
        "flw            " _FS_ACC3 ", 4(" _A_PTR3 ")                \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v16                         \n\t" \
        "flw            " _FS_ACC4 ", 4(" _A_PTR4 ")                \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v16                         \n\t" \
        "flw            " _FS_ACC5 ", 4(" _A_PTR5 ")                \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v16                        \n\t" \
        "flw            " _FS_ACC6 ", 4(" _A_PTR6 ")                \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v16                        \n\t" \
        "flw            " _FS_ACC7 ", 4(" _A_PTR7 ")                \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v16                        \n\t" \
        "flw            " _FT_A0 ", 8(" _A_PTR0 ")                  \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v18                       \n\t" \
        "flw            " _FT_A1 ", 8(" _A_PTR1 ")                  \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v18                       \n\t" \
        "flw            " _FT_A2 ", 8(" _A_PTR2 ")                  \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v18                       \n\t" \
        "flw            " _FT_A3 ", 8(" _A_PTR3 ")                  \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v18                       \n\t" \
        "flw            " _FT_A4 ", 8(" _A_PTR4 ")                  \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v18                       \n\t" \
        "flw            " _FT_A5 ", 8(" _A_PTR5 ")                  \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v18                      \n\t" \
        "flw            " _FT_A6 ", 8(" _A_PTR6 ")                  \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v18                      \n\t" \
        "flw            " _FT_A7 ", 8(" _A_PTR7 ")                  \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v18                      \n\t" \
        "vle32.v        v24, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v26, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v28, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "vle32.v        v30, (" _B_PTR ")                           \n\t" \
        "sh2add         " _B_PTR ", " _TMP_VL2 ", " _B_PTR "        \n\t" \
        "flw            " _FS_ACC0 ", 12(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v20                         \n\t" \
        "flw            " _FS_ACC1 ", 12(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v20                         \n\t" \
        "flw            " _FS_ACC2 ", 12(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v20                         \n\t" \
        "flw            " _FS_ACC3 ", 12(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v20                         \n\t" \
        "flw            " _FS_ACC4 ", 12(" _A_PTR4 ")               \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v20                         \n\t" \
        "flw            " _FS_ACC5 ", 12(" _A_PTR5 ")               \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v20                        \n\t" \
        "flw            " _FS_ACC6 ", 12(" _A_PTR6 ")               \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v20                        \n\t" \
        "flw            " _FS_ACC7 ", 12(" _A_PTR7 ")               \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v20                        \n\t" \
        "flw            " _FT_A0 ", 16(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v22                       \n\t" \
        "flw            " _FT_A1 ", 16(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v22                       \n\t" \
        "flw            " _FT_A2 ", 16(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v22                       \n\t" \
        "flw            " _FT_A3 ", 16(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v22                       \n\t" \
        "flw            " _FT_A4 ", 16(" _A_PTR4 ")                 \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v22                       \n\t" \
        "flw            " _FT_A5 ", 16(" _A_PTR5 ")                 \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v22                      \n\t" \
        "flw            " _FT_A6 ", 16(" _A_PTR6 ")                 \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v22                      \n\t" \
        "flw            " _FT_A7 ", 16(" _A_PTR7 ")                 \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v22                      \n\t" \
        "flw            " _FS_ACC0 ", 20(" _A_PTR0 ")               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v24                         \n\t" \
        "flw            " _FS_ACC1 ", 20(" _A_PTR1 ")               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v24                         \n\t" \
        "flw            " _FS_ACC2 ", 20(" _A_PTR2 ")               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v24                         \n\t" \
        "flw            " _FS_ACC3 ", 20(" _A_PTR3 ")               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v24                         \n\t" \
        "flw            " _FS_ACC4 ", 20(" _A_PTR4 ")               \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v24                         \n\t" \
        "flw            " _FS_ACC5 ", 20(" _A_PTR5 ")               \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v24                        \n\t" \
        "flw            " _FS_ACC6 ", 20(" _A_PTR6 ")               \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v24                        \n\t" \
        "flw            " _FS_ACC7 ", 20(" _A_PTR7 ")               \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v24                        \n\t" \
        "flw            " _FT_A0 ", 24(" _A_PTR0 ")                 \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v26                       \n\t" \
        "flw            " _FT_A1 ", 24(" _A_PTR1 ")                 \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v26                       \n\t" \
        "flw            " _FT_A2 ", 24(" _A_PTR2 ")                 \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v26                       \n\t" \
        "flw            " _FT_A3 ", 24(" _A_PTR3 ")                 \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v26                       \n\t" \
        "flw            " _FT_A4 ", 24(" _A_PTR4 ")                 \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v26                       \n\t" \
        "flw            " _FT_A5 ", 24(" _A_PTR5 ")                 \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v26                      \n\t" \
        "flw            " _FT_A6 ", 24(" _A_PTR6 ")                 \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v26                      \n\t" \
        "flw            " _FT_A7 ", 24(" _A_PTR7 ")                 \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v26                      \n\t" \
        "flw            " _FS_ACC0 ", 28(" _A_PTR0 ")               \n\t" \
        "addi           " _A_PTR0 ", " _A_PTR0 ", 256               \n\t" \
        "vfmacc.vf      v0, " _FT_A0 ", v28                         \n\t" \
        "flw            " _FS_ACC1 ", 28(" _A_PTR1 ")               \n\t" \
        "addi           " _A_PTR1 ", " _A_PTR1 ", 256               \n\t" \
        "vfmacc.vf      v2, " _FT_A1 ", v28                         \n\t" \
        "flw            " _FS_ACC2 ", 28(" _A_PTR2 ")               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", 256               \n\t" \
        "vfmacc.vf      v4, " _FT_A2 ", v28                         \n\t" \
        "flw            " _FS_ACC3 ", 28(" _A_PTR3 ")               \n\t" \
        "addi           " _A_PTR3 ", " _A_PTR3 ", 256               \n\t" \
        "vfmacc.vf      v6, " _FT_A3 ", v28                         \n\t" \
        "flw            " _FS_ACC4 ", 28(" _A_PTR4 ")               \n\t" \
        "addi           " _A_PTR4 ", " _A_PTR4 ", 256               \n\t" \
        "vfmacc.vf      v8, " _FT_A4 ", v28                         \n\t" \
        "flw            " _FS_ACC5 ", 28(" _A_PTR5 ")               \n\t" \
        "addi           " _A_PTR5 ", " _A_PTR5 ", 256               \n\t" \
        "vfmacc.vf      v10, " _FT_A5 ", v28                        \n\t" \
        "flw            " _FS_ACC6 ", 28(" _A_PTR6 ")               \n\t" \
        "addi           " _A_PTR6 ", " _A_PTR6 ", 256               \n\t" \
        "vfmacc.vf      v12, " _FT_A6 ", v28                        \n\t" \
        "flw            " _FS_ACC7 ", 28(" _A_PTR7 ")               \n\t" \
        "addi           " _A_PTR7 ", " _A_PTR7 ", 256               \n\t" \
        "vfmacc.vf      v14, " _FT_A7 ", v28                        \n\t" \
        "vfmacc.vf      v0, " _FS_ACC0 ", v30                       \n\t" \
        "vfmacc.vf      v2, " _FS_ACC1 ", v30                       \n\t" \
        "vfmacc.vf      v4, " _FS_ACC2 ", v30                       \n\t" \
        "vfmacc.vf      v6, " _FS_ACC3 ", v30                       \n\t" \
        "vfmacc.vf      v8, " _FS_ACC4 ", v30                       \n\t" \
        "vfmacc.vf      v10, " _FS_ACC5 ", v30                      \n\t" \
        "vfmacc.vf      v12, " _FS_ACC6 ", v30                      \n\t" \
        "vfmacc.vf      v14, " _FS_ACC7 ", v30                      \n\t"

/* ====================== POSTPROCESS + STORE macros ====================== */

// Used by: fp16_m4n16k8_aligned_bias_clip
#define TRANSB_POSTSTORE_FP16_M4N16K8_ALIGNED_BIAS_CLIP                   \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e16,m1, tu, mu     \n\t" \
        "vfncvt.f.f.w   v0 ,v0                                      \n\t" \
        "vfncvt.f.f.w   v2 ,v2                                      \n\t" \
        "vfncvt.f.f.w   v4 ,v4                                      \n\t" \
        "vfncvt.f.f.w   v6 ,v6                                      \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse16.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v2, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v6, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP16_M4N16K8_ALIGNED_BIAS_CLIP                 \
        TRANSB_POSTSTORE_FP16_M4N16K8_ALIGNED_BIAS_CLIP

#define TRANSB_STORE_FP16_M4N16K8_ALIGNED_BIAS_CLIP

// Used by: fp16_m4n16k8_exact_bias_clip
#define TRANSB_POSTSTORE_FP16_M4N16K8_EXACT_BIAS_CLIP                     \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e16,m1, tu, mu     \n\t" \
        "vfncvt.f.f.w   v0 ,v0                                      \n\t" \
        "vfncvt.f.f.w   v2 ,v2                                      \n\t" \
        "vfncvt.f.f.w   v4 ,v4                                      \n\t" \
        "vfncvt.f.f.w   v6 ,v6                                      \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse16.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP16_M4N16K8_EXACT_BIAS_CLIP                   \
        TRANSB_POSTSTORE_FP16_M4N16K8_EXACT_BIAS_CLIP

#define TRANSB_STORE_FP16_M4N16K8_EXACT_BIAS_CLIP

// Used by: fp16_m8n16k8_aligned_bias_clip
#define TRANSB_POSTSTORE_FP16_M8N16K8_ALIGNED_BIAS_CLIP                   \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "vfadd.vv       v10,v10, v24                                \n\t" \
        "vfadd.vv       v12,v12, v24                                \n\t" \
        "vfadd.vv       v14,v14, v24                                \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _FS_MAX "                           \n\t" \
        "vfmax.vf       v0,v0," _FS_MIN "                           \n\t" \
        "vfmin.vf       v2,v2," _FS_MAX "                           \n\t" \
        "vfmax.vf       v2,v2," _FS_MIN "                           \n\t" \
        "vfmin.vf       v4,v4," _FS_MAX "                           \n\t" \
        "vfmax.vf       v4,v4," _FS_MIN "                           \n\t" \
        "vfmin.vf       v6,v6," _FS_MAX "                           \n\t" \
        "vfmax.vf       v6,v6," _FS_MIN "                           \n\t" \
        "vfmin.vf       v8,v8," _FS_MAX "                           \n\t" \
        "vfmax.vf       v8,v8," _FS_MIN "                           \n\t" \
        "vfmin.vf       v10,v10," _FS_MAX "                         \n\t" \
        "vfmax.vf       v10,v10," _FS_MIN "                         \n\t" \
        "vfmin.vf       v12,v12," _FS_MAX "                         \n\t" \
        "vfmax.vf       v12,v12," _FS_MIN "                         \n\t" \
        "vfmin.vf       v14,v14," _FS_MAX "                         \n\t" \
        "vfmax.vf       v14,v14," _FS_MIN "                         \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e16,m1, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vfncvt.f.f.w   v0 ,v0                                      \n\t" \
        "vfncvt.f.f.w   v2 ,v2                                      \n\t" \
        "vfncvt.f.f.w   v4 ,v4                                      \n\t" \
        "vfncvt.f.f.w   v6 ,v6                                      \n\t" \
        "vfncvt.f.f.w   v8 ,v8                                      \n\t" \
        "vfncvt.f.f.w   v10,v10                                     \n\t" \
        "vfncvt.f.f.w   v12,v12                                     \n\t" \
        "vfncvt.f.f.w   v14,v14                                     \n\t" \
        "vse16.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v2, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v6, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v10, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v14, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP16_M8N16K8_ALIGNED_BIAS_CLIP                 \
        TRANSB_POSTSTORE_FP16_M8N16K8_ALIGNED_BIAS_CLIP

#define TRANSB_STORE_FP16_M8N16K8_ALIGNED_BIAS_CLIP

// Used by: fp16_m8n16k8_aligned_none
#define TRANSB_POSTSTORE_FP16_M8N16K8_ALIGNED_NONE                        \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e16,m1, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vfncvt.f.f.w   v0 ,v0                                      \n\t" \
        "vfncvt.f.f.w   v2 ,v2                                      \n\t" \
        "vfncvt.f.f.w   v4 ,v4                                      \n\t" \
        "vfncvt.f.f.w   v6 ,v6                                      \n\t" \
        "vfncvt.f.f.w   v8 ,v8                                      \n\t" \
        "vfncvt.f.f.w   v10,v10                                     \n\t" \
        "vfncvt.f.f.w   v12,v12                                     \n\t" \
        "vfncvt.f.f.w   v14,v14                                     \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e16,m1, tu, mu     \n\t" \
        "vse16.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v2, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v6, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v10, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse16.v        v14, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh1add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP16_M8N16K8_ALIGNED_NONE                      \
        TRANSB_POSTSTORE_FP16_M8N16K8_ALIGNED_NONE

#define TRANSB_STORE_FP16_M8N16K8_ALIGNED_NONE

// Used by: fp32_m4n16k8_aligned_bias_clip
#define TRANSB_POSTSTORE_FP32_M4N16K8_ALIGNED_BIAS_CLIP                   \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M4N16K8_ALIGNED_BIAS_CLIP                 \
        TRANSB_POSTSTORE_FP32_M4N16K8_ALIGNED_BIAS_CLIP

#define TRANSB_STORE_FP32_M4N16K8_ALIGNED_BIAS_CLIP

// Used by: fp32_m4n16k8_exact_bias_clip
#define TRANSB_POSTSTORE_FP32_M4N16K8_EXACT_BIAS_CLIP                     \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _B_PTR2 ", " _OUT_STRIDE "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _B_PTR2 ", " _OUT_STRIDE "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _B_PTR2 ", " _OUT_STRIDE "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M4N16K8_EXACT_BIAS_CLIP                   \
        TRANSB_POSTSTORE_FP32_M4N16K8_EXACT_BIAS_CLIP

#define TRANSB_STORE_FP32_M4N16K8_EXACT_BIAS_CLIP

// Used by: fp32_m8n16k8_aligned_bias_clip
#define TRANSB_POSTSTORE_FP32_M8N16K8_ALIGNED_BIAS_CLIP                   \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_KC "," _TMP_VL ",e32,m2, tu, mu      \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "vfadd.vv       v10,v10, v24                                \n\t" \
        "vfadd.vv       v12,v12, v24                                \n\t" \
        "vfadd.vv       v14,v14, v24                                \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v8,v8," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v8,v8," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v10,v10," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v10,v10," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v12,v12," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v12,v12," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v14,v14," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v14,v14," _MIN_VAL "                        \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M8N16K8_ALIGNED_BIAS_CLIP                 \
        TRANSB_POSTSTORE_FP32_M8N16K8_ALIGNED_BIAS_CLIP

#define TRANSB_STORE_FP32_M8N16K8_ALIGNED_BIAS_CLIP

// Used by: fp32_m8n16k8_aligned_none
#define TRANSB_POSTSTORE_FP32_M8N16K8_ALIGNED_NONE                        \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _A_PTR1 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _A_PTR1 ", " _TMP_CALC ", " _B_PTR2 "     \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _A_PTR1 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "sh2add         " _B_PTR2 ", " _TMP_CALC ", " _A_PTR1 "     \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M8N16K8_ALIGNED_NONE                      \
        TRANSB_POSTSTORE_FP32_M8N16K8_ALIGNED_NONE

#define TRANSB_STORE_FP32_M8N16K8_ALIGNED_NONE

// Used by: fp32_m8n16k8_exact_bias_clip
#define TRANSB_POSTSTORE_FP32_M8N16K8_EXACT_BIAS_CLIP                     \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "vfadd.vv       v10,v10, v24                                \n\t" \
        "vfadd.vv       v12,v12, v24                                \n\t" \
        "vfadd.vv       v14,v14, v24                                \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v8,v8," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v8,v8," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v10,v10," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v10,v10," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v12,v12," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v12,v12," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v14,v14," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v14,v14," _MIN_VAL "                        \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10,(" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M8N16K8_EXACT_BIAS_CLIP                   \
        TRANSB_POSTSTORE_FP32_M8N16K8_EXACT_BIAS_CLIP

#define TRANSB_STORE_FP32_M8N16K8_EXACT_BIAS_CLIP

// Used by: fp32_m8n16k8_exact_bias_clip_add (clip BEFORE adding residual)
#define TRANSB_POSTSTORE_FP32_M8N16K8_EXACT_BIAS_CLIP_ADD                 \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "vfadd.vv       v10,v10, v24                                \n\t" \
        "vfadd.vv       v12,v12, v24                                \n\t" \
        "vfadd.vv       v14,v14, v24                                \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v8,v8," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v8,v8," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v10,v10," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v10,v10," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v12,v12," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v12,v12," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v14,v14," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v14,v14," _MIN_VAL "                        \n\t" \
        "ld             " _A_PTR0 ", %[out_rhs]                     \n\t" \
        "ld             " _A_PTR1 ", %[out_rhs_s]                   \n\t" \
        "mv             " _A_PTR2 ", " _TMP_MBLK "                  \n\t" \
        "vle32.v        v16, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v0, v0, v16                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v18, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v2, v2, v18                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v20, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v4, v4, v20                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v22, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v6, v6, v22                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v24, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v26, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v10, v10, v26                               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v28, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v12, v12, v28                               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v30, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v14, v14, v30                               \n\t" \
        "RES_END%=:                                                 \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10,(" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

// Used by: fp32_m8n16k8_exact_none
#define TRANSB_POSTSTORE_FP32_M8N16K8_EXACT_NONE                          \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10,(" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M8N16K8_EXACT_NONE                        \
        TRANSB_POSTSTORE_FP32_M8N16K8_EXACT_NONE

#define TRANSB_STORE_FP32_M8N16K8_EXACT_NONE

// Used by: fp32_m8n16k8_exact_mulscalar
#define TRANSB_POSTPROCESS_FP32_M8N16K8_EXACT_MULSCALAR                   \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfmul.vf       v0, v0, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v2, v2, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v4, v4, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v6, v6, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v8, v8, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v10,v10, " _FSCALAR "                       \n\t" \
        "vfmul.vf       v12,v12, " _FSCALAR "                       \n\t" \
        "vfmul.vf       v14,v14, " _FSCALAR "                       \n\t"

#define TRANSB_STORE_FP32_M8N16K8_EXACT_MULSCALAR                         \
        TRANSB_POSTSTORE_FP32_M8N16K8_EXACT_NONE

// Used by: fp32_m8n32k8_exact_bias_clip
#define TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_BIAS_CLIP                     \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "vfadd.vv       v10,v10, v24                                \n\t" \
        "vfadd.vv       v12,v12, v24                                \n\t" \
        "vfadd.vv       v14,v14, v24                                \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v8,v8," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v8,v8," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v10,v10," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v10,v10," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v12,v12," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v12,v12," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v14,v14," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v14,v14," _MIN_VAL "                        \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10,(" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M8N32K8_EXACT_BIAS_CLIP                   \
        TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_BIAS_CLIP

#define TRANSB_STORE_FP32_M8N32K8_EXACT_BIAS_CLIP

// Used by: fp32_m8n32k8_exact_bias_clip_add (clip BEFORE adding residual)
#define TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_BIAS_CLIP_ADD                 \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "beqz           " _BIAS_PTR ",  BIAS_END%=                  \n\t" \
        "vle32.v        v24, (" _BIAS_PTR ")                        \n\t" \
        "add            " _BIAS_PTR ", " _BIAS_OFF ", " _BIAS_PTR " \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "vfadd.vv       v0, v0, v24                                 \n\t" \
        "vfadd.vv       v2, v2, v24                                 \n\t" \
        "vfadd.vv       v4, v4, v24                                 \n\t" \
        "vfadd.vv       v6, v6, v24                                 \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "vfadd.vv       v10,v10, v24                                \n\t" \
        "vfadd.vv       v12,v12, v24                                \n\t" \
        "vfadd.vv       v14,v14, v24                                \n\t" \
        "BIAS_END%=:                                                \n\t" \
        "vfmin.vf       v0,v0," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v0,v0," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v2,v2," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v2,v2," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v4,v4," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v4,v4," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v6,v6," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v6,v6," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v8,v8," _MAX_VAL "                          \n\t" \
        "vfmax.vf       v8,v8," _MIN_VAL "                          \n\t" \
        "vfmin.vf       v10,v10," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v10,v10," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v12,v12," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v12,v12," _MIN_VAL "                        \n\t" \
        "vfmin.vf       v14,v14," _MAX_VAL "                        \n\t" \
        "vfmax.vf       v14,v14," _MIN_VAL "                        \n\t" \
        "ld             " _A_PTR0 ", %[out_rhs]                     \n\t" \
        "ld             " _A_PTR1 ", %[out_rhs_s]                   \n\t" \
        "mv             " _A_PTR2 ", " _TMP_MBLK "                  \n\t" \
        "vle32.v        v16, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v0, v0, v16                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v18, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v2, v2, v18                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v20, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v4, v4, v20                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v22, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v6, v6, v22                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v24, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v8, v8, v24                                 \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v26, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v10, v10, v26                               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v28, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v12, v12, v28                               \n\t" \
        "addi           " _A_PTR2 ", " _A_PTR2 ", -1                \n\t" \
        "add            " _A_PTR0 ", " _A_PTR0 ", " _A_PTR1 "       \n\t" \
        "blez           " _A_PTR2 ", RES_END%=                      \n\t" \
        "vle32.v        v30, (" _A_PTR0 ")                          \n\t" \
        "vfadd.vv       v14, v14, v30                               \n\t" \
        "RES_END%=:                                                 \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10,(" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

// Used by: fp32_m8n32k8_exact_mulscalar
#define TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_MULSCALAR                     \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m2, tu, mu     \n\t" \
        "vfmul.vf       v0, v0, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v2, v2, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v4, v4, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v6, v6, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v8, v8, " _FSCALAR "                        \n\t" \
        "vfmul.vf       v10,v10, " _FSCALAR "                       \n\t" \
        "vfmul.vf       v12,v12, " _FSCALAR "                       \n\t" \
        "vfmul.vf       v14,v14, " _FSCALAR "                       \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10,(" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M8N32K8_EXACT_MULSCALAR                   \
        TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_MULSCALAR

#define TRANSB_STORE_FP32_M8N32K8_EXACT_MULSCALAR

// Used by: fp32_m8n32k8_exact_none
#define TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_NONE                          \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "vsetvli        " _TMP_VL2 "," _TMP_VL ",e32,m1, tu, mu     \n\t" \
        "mv             " _B_PTR2 "," _OUT_C "                      \n\t" \
        "vse32.v        v0, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v2, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v4, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v6, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v8, (" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v10,(" _B_PTR2 ")                           \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v12, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "blez           " _TMP_MBLK ", QUIT%=                       \n\t" \
        "vse32.v        v14, (" _B_PTR2 ")                          \n\t" \
        "addi           " _TMP_MBLK ", " _TMP_MBLK ", -1            \n\t" \
        "add            " _B_PTR2 ", " _OUT_STRIDE ", " _B_PTR2 "   \n\t" \
        "QUIT%=:                                                    \n\t" \
        "sub            " _TMP_VL ", " _TMP_VL ", " _TMP_VL2 "      \n\t" \
        "addi           " _TMP_NC ", " _TMP_NC ", -1                \n\t" \
        "add            " _OUT_C ", " _OUT_C ", " _DST_OFFSET "     \n\t" \
        "bgtz           " _TMP_NC ",  loop_nc%=                     \n\t"

#define TRANSB_POSTPROCESS_FP32_M8N32K8_EXACT_NONE                        \
        TRANSB_POSTSTORE_FP32_M8N32K8_EXACT_NONE

#define TRANSB_STORE_FP32_M8N32K8_EXACT_NONE


/* ============================================================================
 * Extracted ASM macros for spe_mmt4d_transb inner kernels (Gen1: F1-F2)
 *
 * Gen1 "exact" style: uses ld/srli/fmv.h.x for loading A-matrix elements.
 * Each function's __asm__ body = PREPROCESS + COMPUTE + POSTSTORE
 * ============================================================================ */

/* ====================== Gen1 PREPROCESS macros ====================== */

// Used by: fp16_m8n16k8_exact_bias_clip, fp16_m8n16k8_exact_none
#define TRANSB_PREPROCESS_FP16_M8N16K8_EXACT                              \
        "vsetvli        " _TMP_VL ", zero, e16, m8                  \n\t" \
        "vxor.vv        v16, v16, v16                               \n\t" \
        "vxor.vv        v24, v24, v24                               \n\t" \
        "addi           " _K_COUNT ", " _K_COUNT ", -1              \n\t" \
        "vle16.v        v0, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", 16*16         \n\t" \
        "vsetvli        " _TMP_VL ", zero, e16, m1                  \n\t" \
        "ld             " _ARG0 ", 0(" _MATRIX_A ")                 \n\t" \
        "ld             " _ARG1 ", 16(" _MATRIX_A ")                \n\t" \
        "ld             " _ARG2 ", 32(" _MATRIX_A ")                \n\t" \
        "ld             " _ARG3 ", 48(" _MATRIX_A ")                \n\t" \
        "ld             " _ARG4 ", 64(" _MATRIX_A ")                \n\t" \
        "ld             " _ARG5 ", 80(" _MATRIX_A ")                \n\t" \
        "ld             " _ARG6 ", 96(" _MATRIX_A ")                \n\t" \
        "ld             " _ARG7 ", 112(" _MATRIX_A ")               \n\t" \
        "ld             " _SAVE_BASE ", 8(" _MATRIX_A ")            \n\t" \
        "ld             " _A_PTR0 ", 24(" _MATRIX_A ")              \n\t" \
        "ld             " _A_PTR1 ", 40(" _MATRIX_A ")              \n\t" \
        "ld             " _A_PTR2 ", 56(" _MATRIX_A ")              \n\t" \
        "ld             " _A_PTR3 ", 72(" _MATRIX_A ")              \n\t" \
        "ld             " _A_PTR4 ", 88(" _MATRIX_A ")              \n\t" \
        "ld             " _A_PTR5 ", 104(" _MATRIX_A ")             \n\t" \
        "ld             " _A_PTR6 ", 120(" _MATRIX_A ")             \n\t" \
        "fmv.h.x        fa0, " _ARG0 "                              \n\t" \
        "fmv.h.x        fa1, " _ARG1 "                              \n\t" \
        "fmv.h.x        fa2, " _ARG2 "                              \n\t" \
        "fmv.h.x        fa3, " _ARG3 "                              \n\t" \
        "fmv.h.x        fa4, " _ARG4 "                              \n\t" \
        "fmv.h.x        fa5, " _ARG5 "                              \n\t" \
        "fmv.h.x        fa6, " _ARG6 "                              \n\t" \
        "fmv.h.x        fa7, " _ARG7 "                              \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "srli           " _ARG0 ", " _ARG0 ", 16                    \n\t" \
        "srli           " _ARG1 ", " _ARG1 ", 16                    \n\t" \
        "srli           " _ARG2 ", " _ARG2 ", 16                    \n\t" \
        "srli           " _ARG3 ", " _ARG3 ", 16                    \n\t" \
        "srli           " _ARG4 ", " _ARG4 ", 16                    \n\t" \
        "srli           " _ARG5 ", " _ARG5 ", 16                    \n\t" \
        "srli           " _ARG6 ", " _ARG6 ", 16                    \n\t" \
        "srli           " _ARG7 ", " _ARG7 ", 16                    \n\t" \
        "blez           " _K_COUNT ", TAIL%=                        \n\t"

/* ====================== Gen1 COMPUTE macros ====================== */

// Used by: fp16_m8n16k8_exact_bias_clip, fp16_m8n16k8_exact_none
#define TRANSB_COMPUTE_FP16_M8N16K8_EXACT                                 \
        "LOOP_KC%=:                                                 \n\t" \
        "addi           " _K_COUNT ", " _K_COUNT ", -1              \n\t" \
        "addi           " _MATRIX_A ", " _MATRIX_A ", 128           \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v0                         \n\t" \
        "srli           " _SAVE_BASE ", " _SAVE_BASE ", 16          \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v0                         \n\t" \
        "srli           " _A_PTR0 ", " _A_PTR0 ", 16                \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v0                         \n\t" \
        "srli           " _A_PTR1 ", " _A_PTR1 ", 16                \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v0                         \n\t" \
        "srli           " _A_PTR2 ", " _A_PTR2 ", 16                \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v0                         \n\t" \
        "srli           " _A_PTR3 ", " _A_PTR3 ", 16                \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v0                         \n\t" \
        "srli           " _A_PTR4 ", " _A_PTR4 ", 16                \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v0                         \n\t" \
        "srli           " _A_PTR5 ", " _A_PTR5 ", 16                \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v0                         \n\t" \
        "srli           " _A_PTR6 ", " _A_PTR6 ", 16                \n\t" \
        "vle16.v        v0, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", 16*2*4        \n\t" \
        "fmv.h.x        " _FA_A0 ", " _ARG0 "                       \n\t" \
        "fmv.h.x        " _FA_A1 ", " _ARG1 "                       \n\t" \
        "fmv.h.x        " _FA_A2 ", " _ARG2 "                       \n\t" \
        "fmv.h.x        " _FA_A3 ", " _ARG3 "                       \n\t" \
        "fmv.h.x        " _FA_A4 ", " _ARG4 "                       \n\t" \
        "fmv.h.x        " _FA_A5 ", " _ARG5 "                       \n\t" \
        "fmv.h.x        " _FA_A6 ", " _ARG6 "                       \n\t" \
        "fmv.h.x        " _FA_A7 ", " _ARG7 "                       \n\t" \
        "srli           " _ARG0 ", " _ARG0 ", 16                    \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v4                         \n\t" \
        "srli           " _ARG1 ", " _ARG1 ", 16                    \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v4                         \n\t" \
        "srli           " _ARG2 ", " _ARG2 ", 16                    \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v4                         \n\t" \
        "srli           " _ARG3 ", " _ARG3 ", 16                    \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v4                         \n\t" \
        "srli           " _ARG4 ", " _ARG4 ", 16                    \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v4                         \n\t" \
        "srli           " _ARG5 ", " _ARG5 ", 16                    \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v4                         \n\t" \
        "srli           " _ARG6 ", " _ARG6 ", 16                    \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v4                         \n\t" \
        "srli           " _ARG7 ", " _ARG7 ", 16                    \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v4                         \n\t" \
        "vle16.v        v4, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", -16*2*3       \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v1                         \n\t" \
        "srli           " _SAVE_BASE ", " _SAVE_BASE ", 16          \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v1                         \n\t" \
        "srli           " _A_PTR0 ", " _A_PTR0 ", 16                \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v1                         \n\t" \
        "srli           " _A_PTR1 ", " _A_PTR1 ", 16                \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v1                         \n\t" \
        "srli           " _A_PTR2 ", " _A_PTR2 ", 16                \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v1                         \n\t" \
        "srli           " _A_PTR3 ", " _A_PTR3 ", 16                \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v1                         \n\t" \
        "srli           " _A_PTR4 ", " _A_PTR4 ", 16                \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v1                         \n\t" \
        "srli           " _A_PTR5 ", " _A_PTR5 ", 16                \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v1                         \n\t" \
        "srli           " _A_PTR6 ", " _A_PTR6 ", 16                \n\t" \
        "vle16.v        v1, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", 16*2*4        \n\t" \
        "fmv.h.x        " _FA_A0 ", " _ARG0 "                       \n\t" \
        "fmv.h.x        " _FA_A1 ", " _ARG1 "                       \n\t" \
        "fmv.h.x        " _FA_A2 ", " _ARG2 "                       \n\t" \
        "fmv.h.x        " _FA_A3 ", " _ARG3 "                       \n\t" \
        "fmv.h.x        " _FA_A4 ", " _ARG4 "                       \n\t" \
        "fmv.h.x        " _FA_A5 ", " _ARG5 "                       \n\t" \
        "fmv.h.x        " _FA_A6 ", " _ARG6 "                       \n\t" \
        "fmv.h.x        " _FA_A7 ", " _ARG7 "                       \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v5                         \n\t" \
        "srli           " _ARG0 ", " _ARG0 ", 16                    \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v5                         \n\t" \
        "srli           " _ARG1 ", " _ARG1 ", 16                    \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v5                         \n\t" \
        "srli           " _ARG2 ", " _ARG2 ", 16                    \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v5                         \n\t" \
        "srli           " _ARG3 ", " _ARG3 ", 16                    \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v5                         \n\t" \
        "srli           " _ARG4 ", " _ARG4 ", 16                    \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v5                         \n\t" \
        "srli           " _ARG5 ", " _ARG5 ", 16                    \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v5                         \n\t" \
        "srli           " _ARG6 ", " _ARG6 ", 16                    \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v5                         \n\t" \
        "srli           " _ARG7 ", " _ARG7 ", 16                    \n\t" \
        "vle16.v        v5, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", -16*2*3       \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v2                         \n\t" \
        "srli           " _SAVE_BASE ", " _SAVE_BASE ", 16          \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v2                         \n\t" \
        "srli           " _A_PTR0 ", " _A_PTR0 ", 16                \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v2                         \n\t" \
        "srli           " _A_PTR1 ", " _A_PTR1 ", 16                \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v2                         \n\t" \
        "srli           " _A_PTR2 ", " _A_PTR2 ", 16                \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v2                         \n\t" \
        "srli           " _A_PTR3 ", " _A_PTR3 ", 16                \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v2                         \n\t" \
        "srli           " _A_PTR4 ", " _A_PTR4 ", 16                \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v2                         \n\t" \
        "srli           " _A_PTR5 ", " _A_PTR5 ", 16                \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v2                         \n\t" \
        "srli           " _A_PTR6 ", " _A_PTR6 ", 16                \n\t" \
        "vle16.v        v2, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", 16*2*4        \n\t" \
        "fmv.h.x        " _FA_A0 ", " _ARG0 "                       \n\t" \
        "fmv.h.x        " _FA_A1 ", " _ARG1 "                       \n\t" \
        "fmv.h.x        " _FA_A2 ", " _ARG2 "                       \n\t" \
        "fmv.h.x        " _FA_A3 ", " _ARG3 "                       \n\t" \
        "fmv.h.x        " _FA_A4 ", " _ARG4 "                       \n\t" \
        "fmv.h.x        " _FA_A5 ", " _ARG5 "                       \n\t" \
        "fmv.h.x        " _FA_A6 ", " _ARG6 "                       \n\t" \
        "fmv.h.x        " _FA_A7 ", " _ARG7 "                       \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v6                         \n\t" \
        "ld             " _ARG0 ", 0(" _MATRIX_A ")                 \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v6                         \n\t" \
        "ld             " _ARG1 ", 16(" _MATRIX_A ")                \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v6                         \n\t" \
        "ld             " _ARG2 ", 32(" _MATRIX_A ")                \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v6                         \n\t" \
        "ld             " _ARG3 ", 48(" _MATRIX_A ")                \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v6                         \n\t" \
        "ld             " _ARG4 ", 64(" _MATRIX_A ")                \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v6                         \n\t" \
        "ld             " _ARG5 ", 80(" _MATRIX_A ")                \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v6                         \n\t" \
        "ld             " _ARG6 ", 96(" _MATRIX_A ")                \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v6                         \n\t" \
        "ld             " _ARG7 ", 112(" _MATRIX_A ")               \n\t" \
        "vle16.v        v6, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", -16*2*3       \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v3                         \n\t" \
        "ld             " _SAVE_BASE ", 8(" _MATRIX_A ")            \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v3                         \n\t" \
        "ld             " _A_PTR0 ", 24(" _MATRIX_A ")              \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v3                         \n\t" \
        "ld             " _A_PTR1 ", 40(" _MATRIX_A ")              \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v3                         \n\t" \
        "ld             " _A_PTR2 ", 56(" _MATRIX_A ")              \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v3                         \n\t" \
        "ld             " _A_PTR3 ", 72(" _MATRIX_A ")              \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v3                         \n\t" \
        "ld             " _A_PTR4 ", 88(" _MATRIX_A ")              \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v3                         \n\t" \
        "ld             " _A_PTR5 ", 104(" _MATRIX_A ")             \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v3                         \n\t" \
        "ld             " _A_PTR6 ", 120(" _MATRIX_A ")             \n\t" \
        "vle16.v        v3, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", 16*2*4        \n\t" \
        "fmv.h.x        " _FA_A0 ", " _ARG0 "                       \n\t" \
        "fmv.h.x        " _FA_A1 ", " _ARG1 "                       \n\t" \
        "fmv.h.x        " _FA_A2 ", " _ARG2 "                       \n\t" \
        "fmv.h.x        " _FA_A3 ", " _ARG3 "                       \n\t" \
        "fmv.h.x        " _FA_A4 ", " _ARG4 "                       \n\t" \
        "fmv.h.x        " _FA_A5 ", " _ARG5 "                       \n\t" \
        "fmv.h.x        " _FA_A6 ", " _ARG6 "                       \n\t" \
        "fmv.h.x        " _FA_A7 ", " _ARG7 "                       \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v7                         \n\t" \
        "srli           " _ARG0 ", " _ARG0 ", 16                    \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v7                         \n\t" \
        "srli           " _ARG1 ", " _ARG1 ", 16                    \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v7                         \n\t" \
        "srli           " _ARG2 ", " _ARG2 ", 16                    \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v7                         \n\t" \
        "srli           " _ARG3 ", " _ARG3 ", 16                    \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v7                         \n\t" \
        "srli           " _ARG4 ", " _ARG4 ", 16                    \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v7                         \n\t" \
        "srli           " _ARG5 ", " _ARG5 ", 16                    \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v7                         \n\t" \
        "srli           " _ARG6 ", " _ARG6 ", 16                    \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v7                         \n\t" \
        "srli           " _ARG7 ", " _ARG7 ", 16                    \n\t" \
        "vle16.v        v7, (" _MATRIX_B ")                         \n\t" \
        "addi           " _MATRIX_B ", " _MATRIX_B ", 16*2          \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "bnez           " _K_COUNT ", LOOP_KC%=                     \n\t" \
                                                                          \
        "TAIL%=:                                                    \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v0                         \n\t" \
        "srli           " _SAVE_BASE ", " _SAVE_BASE ", 16          \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v0                         \n\t" \
        "srli           " _A_PTR0 ", " _A_PTR0 ", 16                \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v0                         \n\t" \
        "srli           " _A_PTR1 ", " _A_PTR1 ", 16                \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v0                         \n\t" \
        "srli           " _A_PTR2 ", " _A_PTR2 ", 16                \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v0                         \n\t" \
        "srli           " _A_PTR3 ", " _A_PTR3 ", 16                \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v0                         \n\t" \
        "srli           " _A_PTR4 ", " _A_PTR4 ", 16                \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v0                         \n\t" \
        "srli           " _A_PTR5 ", " _A_PTR5 ", 16                \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v0                         \n\t" \
        "srli           " _A_PTR6 ", " _A_PTR6 ", 16                \n\t" \
        "fmv.h.x        " _FA_A0 ", " _ARG0 "                       \n\t" \
        "fmv.h.x        " _FA_A1 ", " _ARG1 "                       \n\t" \
        "fmv.h.x        " _FA_A2 ", " _ARG2 "                       \n\t" \
        "fmv.h.x        " _FA_A3 ", " _ARG3 "                       \n\t" \
        "fmv.h.x        " _FA_A4 ", " _ARG4 "                       \n\t" \
        "fmv.h.x        " _FA_A5 ", " _ARG5 "                       \n\t" \
        "fmv.h.x        " _FA_A6 ", " _ARG6 "                       \n\t" \
        "fmv.h.x        " _FA_A7 ", " _ARG7 "                       \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v4                         \n\t" \
        "srli           " _ARG0 ", " _ARG0 ", 16                    \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v4                         \n\t" \
        "srli           " _ARG1 ", " _ARG1 ", 16                    \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v4                         \n\t" \
        "srli           " _ARG2 ", " _ARG2 ", 16                    \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v4                         \n\t" \
        "srli           " _ARG3 ", " _ARG3 ", 16                    \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v4                         \n\t" \
        "srli           " _ARG4 ", " _ARG4 ", 16                    \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v4                         \n\t" \
        "srli           " _ARG5 ", " _ARG5 ", 16                    \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v4                         \n\t" \
        "srli           " _ARG6 ", " _ARG6 ", 16                    \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v4                         \n\t" \
        "srli           " _ARG7 ", " _ARG7 ", 16                    \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v1                         \n\t" \
        "srli           " _SAVE_BASE ", " _SAVE_BASE ", 16          \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v1                         \n\t" \
        "srli           " _A_PTR0 ", " _A_PTR0 ", 16                \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v1                         \n\t" \
        "srli           " _A_PTR1 ", " _A_PTR1 ", 16                \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v1                         \n\t" \
        "srli           " _A_PTR2 ", " _A_PTR2 ", 16                \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v1                         \n\t" \
        "srli           " _A_PTR3 ", " _A_PTR3 ", 16                \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v1                         \n\t" \
        "srli           " _A_PTR4 ", " _A_PTR4 ", 16                \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v1                         \n\t" \
        "srli           " _A_PTR5 ", " _A_PTR5 ", 16                \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v1                         \n\t" \
        "srli           " _A_PTR6 ", " _A_PTR6 ", 16                \n\t" \
        "fmv.h.x        " _FA_A0 ", " _ARG0 "                       \n\t" \
        "fmv.h.x        " _FA_A1 ", " _ARG1 "                       \n\t" \
        "fmv.h.x        " _FA_A2 ", " _ARG2 "                       \n\t" \
        "fmv.h.x        " _FA_A3 ", " _ARG3 "                       \n\t" \
        "fmv.h.x        " _FA_A4 ", " _ARG4 "                       \n\t" \
        "fmv.h.x        " _FA_A5 ", " _ARG5 "                       \n\t" \
        "fmv.h.x        " _FA_A6 ", " _ARG6 "                       \n\t" \
        "fmv.h.x        " _FA_A7 ", " _ARG7 "                       \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v5                         \n\t" \
        "srli           " _ARG0 ", " _ARG0 ", 16                    \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v5                         \n\t" \
        "srli           " _ARG1 ", " _ARG1 ", 16                    \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v5                         \n\t" \
        "srli           " _ARG2 ", " _ARG2 ", 16                    \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v5                         \n\t" \
        "srli           " _ARG3 ", " _ARG3 ", 16                    \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v5                         \n\t" \
        "srli           " _ARG4 ", " _ARG4 ", 16                    \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v5                         \n\t" \
        "srli           " _ARG5 ", " _ARG5 ", 16                    \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v5                         \n\t" \
        "srli           " _ARG6 ", " _ARG6 ", 16                    \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v5                         \n\t" \
        "srli           " _ARG7 ", " _ARG7 ", 16                    \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v2                         \n\t" \
        "srli           " _SAVE_BASE ", " _SAVE_BASE ", 16          \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v2                         \n\t" \
        "srli           " _A_PTR0 ", " _A_PTR0 ", 16                \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v2                         \n\t" \
        "srli           " _A_PTR1 ", " _A_PTR1 ", 16                \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v2                         \n\t" \
        "srli           " _A_PTR2 ", " _A_PTR2 ", 16                \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v2                         \n\t" \
        "srli           " _A_PTR3 ", " _A_PTR3 ", 16                \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v2                         \n\t" \
        "srli           " _A_PTR4 ", " _A_PTR4 ", 16                \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v2                         \n\t" \
        "srli           " _A_PTR5 ", " _A_PTR5 ", 16                \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v2                         \n\t" \
        "srli           " _A_PTR6 ", " _A_PTR6 ", 16                \n\t" \
        "fmv.h.x        " _FA_A0 ", " _ARG0 "                       \n\t" \
        "fmv.h.x        " _FA_A1 ", " _ARG1 "                       \n\t" \
        "fmv.h.x        " _FA_A2 ", " _ARG2 "                       \n\t" \
        "fmv.h.x        " _FA_A3 ", " _ARG3 "                       \n\t" \
        "fmv.h.x        " _FA_A4 ", " _ARG4 "                       \n\t" \
        "fmv.h.x        " _FA_A5 ", " _ARG5 "                       \n\t" \
        "fmv.h.x        " _FA_A6 ", " _ARG6 "                       \n\t" \
        "fmv.h.x        " _FA_A7 ", " _ARG7 "                       \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v6                         \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v6                         \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v6                         \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v6                         \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v6                         \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v6                         \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v6                         \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v6                         \n\t" \
        "vfwmacc.vf     v16, " _FA_A0 ", v3                         \n\t" \
        "vfwmacc.vf     v18, " _FA_A1 ", v3                         \n\t" \
        "vfwmacc.vf     v20, " _FA_A2 ", v3                         \n\t" \
        "vfwmacc.vf     v22, " _FA_A3 ", v3                         \n\t" \
        "vfwmacc.vf     v24, " _FA_A4 ", v3                         \n\t" \
        "vfwmacc.vf     v26, " _FA_A5 ", v3                         \n\t" \
        "vfwmacc.vf     v28, " _FA_A6 ", v3                         \n\t" \
        "vfwmacc.vf     v30, " _FA_A7 ", v3                         \n\t" \
        "fmv.h.x        " _FT_A0 ", " _SAVE_BASE "                  \n\t" \
        "fmv.h.x        " _FT_A1 ", " _A_PTR0 "                     \n\t" \
        "fmv.h.x        " _FT_A2 ", " _A_PTR1 "                     \n\t" \
        "fmv.h.x        " _FT_A3 ", " _A_PTR2 "                     \n\t" \
        "fmv.h.x        " _FT_A4 ", " _A_PTR3 "                     \n\t" \
        "fmv.h.x        " _FT_A5 ", " _A_PTR4 "                     \n\t" \
        "fmv.h.x        " _FT_A6 ", " _A_PTR5 "                     \n\t" \
        "fmv.h.x        " _FT_A7 ", " _A_PTR6 "                     \n\t" \
        "vfwmacc.vf     v16, " _FT_A0 ", v7                         \n\t" \
        "vfwmacc.vf     v18, " _FT_A1 ", v7                         \n\t" \
        "vfwmacc.vf     v20, " _FT_A2 ", v7                         \n\t" \
        "vfwmacc.vf     v22, " _FT_A3 ", v7                         \n\t" \
        "vfwmacc.vf     v24, " _FT_A4 ", v7                         \n\t" \
        "vfwmacc.vf     v26, " _FT_A5 ", v7                         \n\t" \
        "vfwmacc.vf     v28, " _FT_A6 ", v7                         \n\t" \
        "vfwmacc.vf     v30, " _FT_A7 ", v7                         \n\t"

/* ====================== Gen1 POSTPROCESS macros ====================== */

// Used by: fp16_m8n16k8_exact_bias_clip
#define TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_BIAS_CLIP                   \
        "POST_PROCESS%=:                                            \n\t" \
        "beqz           " _BIAS_ALT ", CLIP%=                       \n\t" \
        "vsetvli        " _TMP_VL ", " _DIM_N ", e32, m2            \n\t" \
        "vle32.v        v0, (" _BIAS_ALT ")                         \n\t" \
        "vfadd.vv       v16, v16, v0                                \n\t" \
        "vfadd.vv       v18, v18, v0                                \n\t" \
        "vfadd.vv       v20, v20, v0                                \n\t" \
        "vfadd.vv       v22, v22, v0                                \n\t" \
        "vfadd.vv       v24, v24, v0                                \n\t" \
        "vfadd.vv       v26, v26, v0                                \n\t" \
        "vfadd.vv       v28, v28, v0                                \n\t" \
        "vfadd.vv       v30, v30, v0                                \n\t" \
                                                                          \
        "CLIP%=:                                                    \n\t" \
        "vsetvli        " _TMP_VL ", " _DIM_N ", e16, m1            \n\t" \
        "vfncvt.f.f.w   v16, v16                                    \n\t" \
        "vfncvt.f.f.w   v18, v18                                    \n\t" \
        "vfncvt.f.f.w   v20, v20                                    \n\t" \
        "vfncvt.f.f.w   v22, v22                                    \n\t" \
        "vfncvt.f.f.w   v24, v24                                    \n\t" \
        "vfncvt.f.f.w   v26, v26                                    \n\t" \
        "vfncvt.f.f.w   v28, v28                                    \n\t" \
        "vfncvt.f.f.w   v30, v30                                    \n\t" \
        "vfmin.vf       v16, v16, " _MAX_ALT "                      \n\t" \
        "vfmin.vf       v18, v18, " _MAX_ALT "                      \n\t" \
        "vfmin.vf       v20, v20, " _MAX_ALT "                      \n\t" \
        "vfmin.vf       v22, v22, " _MAX_ALT "                      \n\t" \
        "vfmin.vf       v24, v24, " _MAX_ALT "                      \n\t" \
        "vfmin.vf       v26, v26, " _MAX_ALT "                      \n\t" \
        "vfmin.vf       v28, v28, " _MAX_ALT "                      \n\t" \
        "vfmin.vf       v30, v30, " _MAX_ALT "                      \n\t" \
                                                                          \
        "vfmax.vf       v16, v16, " _MIN_ALT "                      \n\t" \
        "vfmax.vf       v18, v18, " _MIN_ALT "                      \n\t" \
        "vfmax.vf       v20, v20, " _MIN_ALT "                      \n\t" \
        "vfmax.vf       v22, v22, " _MIN_ALT "                      \n\t" \
        "vfmax.vf       v24, v24, " _MIN_ALT "                      \n\t" \
        "vfmax.vf       v26, v26, " _MIN_ALT "                      \n\t" \
        "vfmax.vf       v28, v28, " _MIN_ALT "                      \n\t" \
        "vfmax.vf       v30, v30, " _MIN_ALT "                      \n\t"

// Used by: fp16_m8n16k8_exact_none
#define TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_NONE                        \
        "CLIP%=:                                                    \n\t" \
        "vsetvli        " _TMP_VL ", " _DIM_N ", e16, m1            \n\t" \
        "vfncvt.f.f.w   v16, v16                                    \n\t" \
        "vfncvt.f.f.w   v18, v18                                    \n\t" \
        "vfncvt.f.f.w   v20, v20                                    \n\t" \
        "vfncvt.f.f.w   v22, v22                                    \n\t" \
        "vfncvt.f.f.w   v24, v24                                    \n\t" \
        "vfncvt.f.f.w   v26, v26                                    \n\t" \
        "vfncvt.f.f.w   v28, v28                                    \n\t" \
        "vfncvt.f.f.w   v30, v30                                    \n\t"

// Used by: fp16_m8n16k8_exact_mulscalar
#define TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_MULSCALAR                  \
        "vsetvli        " _TMP_VL ", " _DIM_N ", e32, m2            \n\t" \
        "vfmul.vf       v16, v16, " _FSCALAR "                      \n\t" \
        "vfmul.vf       v18, v18, " _FSCALAR "                      \n\t" \
        "vfmul.vf       v20, v20, " _FSCALAR "                      \n\t" \
        "vfmul.vf       v22, v22, " _FSCALAR "                      \n\t" \
        "vfmul.vf       v24, v24, " _FSCALAR "                      \n\t" \
        "vfmul.vf       v26, v26, " _FSCALAR "                      \n\t" \
        "vfmul.vf       v28, v28, " _FSCALAR "                      \n\t" \
        "vfmul.vf       v30, v30, " _FSCALAR "                      \n\t" \
        TRANSB_POSTPROCESS_FP16_M8N16K8_EXACT_NONE

/* ====================== Gen1 STORE macros ====================== */

// Post-clip FP16 residual add (e16, m1): expects clipped FP16 outputs in v16..v30
#define TRANSB_RESIDUAL_ADD_FP16_M8N16K8_EXACT                            \
        "ld             " _ARG0 ", %[RES]                           \n\t" \
        "ld             " _ARG1 ", %[RS]                            \n\t" \
        "mv             " _TMP_KC ", " _DIM_M "                     \n\t" \
        "vle16.v        v0, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v16, v16, v0                                \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "add            " _ARG0 ", " _ARG0 ", " _ARG1 "             \n\t" \
        "blez           " _TMP_KC ", RES_END%=                      \n\t" \
        "vle16.v        v1, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v18, v18, v1                                \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "add            " _ARG0 ", " _ARG0 ", " _ARG1 "             \n\t" \
        "blez           " _TMP_KC ", RES_END%=                      \n\t" \
        "vle16.v        v2, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v20, v20, v2                                \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "add            " _ARG0 ", " _ARG0 ", " _ARG1 "             \n\t" \
        "blez           " _TMP_KC ", RES_END%=                      \n\t" \
        "vle16.v        v3, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v22, v22, v3                                \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "add            " _ARG0 ", " _ARG0 ", " _ARG1 "             \n\t" \
        "blez           " _TMP_KC ", RES_END%=                      \n\t" \
        "vle16.v        v4, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v24, v24, v4                                \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "add            " _ARG0 ", " _ARG0 ", " _ARG1 "             \n\t" \
        "blez           " _TMP_KC ", RES_END%=                      \n\t" \
        "vle16.v        v5, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v26, v26, v5                                \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "add            " _ARG0 ", " _ARG0 ", " _ARG1 "             \n\t" \
        "blez           " _TMP_KC ", RES_END%=                      \n\t" \
        "vle16.v        v6, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v28, v28, v6                                \n\t" \
        "addi           " _TMP_KC ", " _TMP_KC ", -1                \n\t" \
        "add            " _ARG0 ", " _ARG0 ", " _ARG1 "             \n\t" \
        "blez           " _TMP_KC ", RES_END%=                      \n\t" \
        "vle16.v        v7, (" _ARG0 ")                             \n\t" \
        "vfadd.vv       v30, v30, v7                                \n\t" \
        "RES_END%=:                                                 \n\t"

// Used by: fp16_m8n16k8_exact_bias_clip, fp16_m8n16k8_exact_none
#define TRANSB_STORE_FP16_M8N16K8_EXACT                                   \
        "vse16.v        v16, (" _OUT_ALT ")                         \n\t" \
        "addi           " _DIM_M ", " _DIM_M ", -1                  \n\t" \
        "add            " _OUT_ALT ", " _C_STRIDE ", " _OUT_ALT "   \n\t" \
        "blez           " _DIM_M ", QUIT%=                          \n\t" \
        "vse16.v        v18, (" _OUT_ALT ")                         \n\t" \
        "addi           " _DIM_M ", " _DIM_M ", -1                  \n\t" \
        "add            " _OUT_ALT ", " _C_STRIDE ", " _OUT_ALT "   \n\t" \
        "blez           " _DIM_M ", QUIT%=                          \n\t" \
        "vse16.v        v20, (" _OUT_ALT ")                         \n\t" \
        "addi           " _DIM_M ", " _DIM_M ", -1                  \n\t" \
        "add            " _OUT_ALT ", " _C_STRIDE ", " _OUT_ALT "   \n\t" \
        "blez           " _DIM_M ", QUIT%=                          \n\t" \
        "vse16.v        v22, (" _OUT_ALT ")                         \n\t" \
        "addi           " _DIM_M ", " _DIM_M ", -1                  \n\t" \
        "add            " _OUT_ALT ", " _C_STRIDE ", " _OUT_ALT "   \n\t" \
        "blez           " _DIM_M ", QUIT%=                          \n\t" \
        "vse16.v        v24, (" _OUT_ALT ")                         \n\t" \
        "addi           " _DIM_M ", " _DIM_M ", -1                  \n\t" \
        "add            " _OUT_ALT ", " _C_STRIDE ", " _OUT_ALT "   \n\t" \
        "blez           " _DIM_M ", QUIT%=                          \n\t" \
        "vse16.v        v26, (" _OUT_ALT ")                         \n\t" \
        "addi           " _DIM_M ", " _DIM_M ", -1                  \n\t" \
        "add            " _OUT_ALT ", " _C_STRIDE ", " _OUT_ALT "   \n\t" \
        "blez           " _DIM_M ", QUIT%=                          \n\t" \
        "vse16.v        v28, (" _OUT_ALT ")                         \n\t" \
        "addi           " _DIM_M ", " _DIM_M ", -1                  \n\t" \
        "add            " _OUT_ALT ", " _C_STRIDE ", " _OUT_ALT "   \n\t" \
        "blez           " _DIM_M ", QUIT%=                          \n\t" \
        "vse16.v        v30, (" _OUT_ALT ")                         \n\t" \
                                                                          \
        "QUIT%=:                                                    \n\t"

// clang-format on
#endif  // SPE_MMT4D_TRANSB_ASM_RVV
