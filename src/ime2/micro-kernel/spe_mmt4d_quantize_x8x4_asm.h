// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_mmt4d_quantize_asm.h"

// A is one M16xK16 s8 tile (256 bytes). B is one N32xK16 packed-s4
// tile (256 bytes). Each packed byte stores two adjacent N values at
// one K position: low=B[2*n][k], high=B[2*n+1][k]. Therefore the
// nibble stream is [b0, b16, b1, b17, ...] for each N16xK16 half.

// clang-format off

// Initialize the M8xN8 accumulator groups from one N32 col-sum vector.
// A null col_sum is equivalent to a zero vector.
#define MMT4D_QUANTIZE_X8X4_S16x32x16_STAGE_PREPROCESS                  \
    "vsetvli        t0, zero, e32, m1, tu, mu                     \n\t" \
    "beqz            " _COL_SUM ", X8X4_ZERO_COLSUM%=             \n\t" \
    "vle32.v         v0, (" _COL_SUM ")                           \n\t" \
    "j               X8X4_COLSUM_READY%=                          \n\t" \
    "X8X4_ZERO_COLSUM%=:                                          \n\t" \
    "vmv.v.i         v0, 0                                        \n\t" \
    "X8X4_COLSUM_READY%=:                                         \n\t" \
    SPE_ASM_PACK((v2, v0, v0, 2),                                       \
                 (v16, v2, v2, 3),                                      \
                 (v20, v3, v3, 3))                                      \
    "vor.vv          v18, v17, v17                                \n\t" \
    "vor.vv          v22, v21, v21                                \n\t" \
    "vmv.v.v         v17, v16                                     \n\t" \
    "vmv.v.v         v24, v16                                     \n\t" \
    "vmv.v.v         v25, v16                                     \n\t" \
    "vmv.v.v         v19, v18                                     \n\t" \
    "vmv.v.v         v26, v18                                     \n\t" \
    "vmv.v.v         v27, v18                                     \n\t" \
    "vmv.v.v         v21, v20                                     \n\t" \
    "vmv.v.v         v28, v20                                     \n\t" \
    "vmv.v.v         v29, v20                                     \n\t" \
    "vmv.v.v         v23, v22                                     \n\t" \
    "vmv.v.v         v30, v22                                     \n\t" \
    "vmv.v.v         v31, v22                                     \n\t"

// Load two packed N16xK16 halves. Their low/high nibbles directly form
// four smt.vmadot RHS operands after signed extension. Independent loads and
// shifts are scheduled between each vsll->vsra dependency.
#define MMT4D_QUANTIZE_X8X4_S16x32x16_STAGE_COMPUTE                     \
    "addi            a1, " _IN_A ", 0                             \n\t" \
    "addi            a2, " _IN_B ", 0                             \n\t" \
    "addi            t1, " _DIM_KC ", 0                           \n\t" \
    "beqz            t1, X8X4_K_DONE%=                            \n\t" \
    "vsetvli        t0, zero, e8, m1, tu, mu                      \n\t" \
    "X8X4_K_LOOP%=:                                               \n\t" \
    "vle8.v          v0, (a2)                                     \n\t" \
    "addi            t2, a2, 128                                  \n\t" \
    "vle8.v          v1, (t2)                                     \n\t" \
    "vsll.vi         v8, v0, 4                                    \n\t" \
    "vsll.vi         v10, v1, 4                                   \n\t" \
    "vsra.vi         v9, v0, 4                                    \n\t" \
    "vsra.vi         v11, v1, 4                                   \n\t" \
    "vle8.v          v2, (a1)                                     \n\t" \
    "addi            t2, a1, 128                                  \n\t" \
    "vle8.v          v3, (t2)                                     \n\t" \
    "vsra.vi         v8, v8, 4                                    \n\t" \
    "vsra.vi         v10, v10, 4                                  \n\t" \
    SPE_ASM_MM(i8, i8, i32,                                             \
        SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),                         \
                    (SPE_ASM_PRODUCT(SPE_ASM_VPR(v2, v3),               \
                                     SPE_ASM_VPR(v8, v11, 1)))))        \
    "addi            a1, a1, 256                                  \n\t" \
    "addi            a2, a2, 256                                  \n\t" \
    "addi            t1, t1, -1                                   \n\t" \
    "bnez            t1, X8X4_K_LOOP%=                            \n\t" \
    "X8X4_K_DONE%=:                                               \n\t" \
    "vsetvli        t0, zero, e32, m1, tu, mu                     \n\t"

// Interleave the even/odd N8 accumulator pairs at e32 element granularity,
// then combine the natural N16 halves into one N32 output row.
#define MMT4D_QUANTIZE_X8X4_POSTPACK_I32_LAYOUT_M16N32                  \
    "vsetvli        " _TMP_VL ", zero, e32, m1, tu, mu            \n\t" \
    SPE_ASM_PACK(                                                       \
        SPE_ASM_PRODUCT(                                                \
            (SPE_ASM_ZIP((SPE_ASM_VPR(v0, v14, 2)),                     \
                         (v16, v20, v17, v21, v24, v28, v25, v29),      \
                         (v18, v22, v19, v23, v26, v30, v27, v31))),    \
            (0)))                                                       \
    SPE_ASM_PACK(                                                       \
        SPE_ASM_PRODUCT(                                                \
            (SPE_ASM_ZIP((SPE_ASM_VPR(v16, v30, 2)),                    \
                         (v0, v1, v4, v5, v8,  v9,  v12, v13),          \
                         (v2, v3, v6, v7, v10, v11, v14, v15))),        \
            (3)))

// Reuse the x8 epilogue arithmetic, but use the paired-N postpack above:
// i32 -> fp32 -> per-N dequant scale -> fp32 bias -> fp32 clip
// -> per-tensor requant multiplier -> RNE -> output zp -> s8 clip/narrow.
// Save and restore frm so the conversion is RNE regardless of caller state.
#define MMT4D_QUANTIZE_X8X4_S16x32x16_STAGE_POSTPROCESS_RQ              \
    MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_F32_SCALE_BIAS      \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_MINMAX_M16N32                   \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_F32_REQUANT_SCALE_M16N32            \
    "fsrmi           t2, 0                                        \n\t" \
    MMT4D_QUANTIZE_X8X8_POSTPROCESS_RQ_CLIP_PACK_NCLIP_IMPL(            \
        MMT4D_QUANTIZE_X8X4_POSTPACK_I32_LAYOUT_M16N32)                 \
    "fsrm            zero, t2                                     \n\t"

// clang-format on
