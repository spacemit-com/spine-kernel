// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// M16N16 has four M8N8 micro tiles. The K loop keeps four fp32 accumulators
// in v16-v23 and uses v24-v31 for one K32 group's int32 dot result. Two input
// banks (v0-v3 and v4-v7) form a ping-pong software pipeline.

#define MMT4D_X4_I32_STR_IMPL(x) #x
#define MMT4D_X4_I32_STR(x) MMT4D_X4_I32_STR_IMPL(x)

// Load runtime parameters, clear the fp32 tile accumulators, initialize gather
// indices, and seed input bank 0.
#define MMT4D_QUANTIZE_X4X4_I32_PREPROCESS_M16N16K32                                            \
    "ld            a1, 0(%[params])                                                     \n\t"   \
    "ld            a2, 8(%[params])                                                     \n\t"   \
    "ld            a3, 16(%[params])                                                    \n\t"   \
    "ld            a4, 24(%[params])                                                    \n\t"   \
    "ld            a5, 32(%[params])                                                    \n\t"   \
    "ld            a6, 40(%[params])                                                    \n\t"   \
    "ld            a7, 48(%[params])                                                    \n\t"   \
    "ld            t1, 56(%[params])                                                    \n\t"   \
    "ld            s1, 64(%[params])                                                    \n\t"   \
    "ld            s2, 72(%[params])                                                    \n\t"   \
    "ld            s3, 80(%[params])                                                    \n\t"   \
    "ld            s4, 88(%[params])                                                    \n\t"   \
    "ld            s5, 96(%[params])                                                    \n\t"   \
    "ld            s6, 104(%[params])                                                   \n\t"   \
    "vsetvli       t0, zero, e32, m8, tu, mu                                            \n\t"   \
    "vmv.v.i       v16, 0                                                               \n\t"   \
    "beqz          t1, X4_I32_K_DONE%=                                                  \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vid.v         v12                                                                  \n\t"   \
    "vand.vi       v12, v12, 7                                                          \n\t"   \
    "vid.v         v14                                                                  \n\t"   \
    "vsrl.vi       v14, v14, 3                                                          \n\t"   \
    "vsetvli       t0, zero, e8, m1, tu, mu                                             \n\t"   \
    "vle8.v        v0, (a1)                                                             \n\t"   \
    "addi          t2, a1, 128                                                          \n\t"   \
    "vle8.v        v1, (t2)                                                             \n\t"   \
    "vle8.v        v2, (a2)                                                             \n\t"   \
    "addi          t2, a2, 128                                                          \n\t"   \
    "vle8.v        v3, (t2)                                                             \n\t"

// Reset v24-v31 before computing four int32 micro tiles for a K32 group.
#define MMT4D_QUANTIZE_X4X4_I32_CLEAR_GROUP                                                     \
    "vsetvli       t0, zero, e32, m8, tu, mu                                            \n\t"   \
    "vmv.v.i       v24, 0                                                               \n\t"   \
    "vsetvli       t0, zero, e8, m1, tu, mu                                             \n\t"

#define MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK0(DOT_INST)                                         \
    MMT4D_QUANTIZE_X4X4_I32_CLEAR_GROUP                                                         \
    DOT_INST "    v24, v0, v2, i4                                                       \n\t"   \
    DOT_INST "    v26, v0, v3, i4                                                       \n\t"   \
    DOT_INST "    v28, v1, v2, i4                                                       \n\t"   \
    DOT_INST "    v30, v1, v3, i4                                                       \n\t"

#define MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK1(DOT_INST)                                         \
    MMT4D_QUANTIZE_X4X4_I32_CLEAR_GROUP                                                         \
    DOT_INST "    v24, v4, v6, i4                                                       \n\t"   \
    DOT_INST "    v26, v4, v7, i4                                                       \n\t"   \
    DOT_INST "    v28, v5, v6, i4                                                       \n\t"   \
    DOT_INST "    v30, v5, v7, i4                                                       \n\t"

// Overlap the current K32 dot products with loads into the alternate bank.
#define MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK0_PRELOAD_BANK1(DOT_INST)                           \
    MMT4D_QUANTIZE_X4X4_I32_CLEAR_GROUP                                                         \
    DOT_INST "    v24, v0, v2, i4                                                       \n\t"   \
    "add           t2, a1, s1                                                           \n\t"   \
    "vle8.v        v4, (t2)                                                             \n\t"   \
    DOT_INST "    v26, v0, v3, i4                                                       \n\t"   \
    "addi          t2, t2, 128                                                          \n\t"   \
    "vle8.v        v5, (t2)                                                             \n\t"   \
    DOT_INST "    v28, v1, v2, i4                                                       \n\t"   \
    "add           t2, a2, s2                                                           \n\t"   \
    "vle8.v        v6, (t2)                                                             \n\t"   \
    DOT_INST "    v30, v1, v3, i4                                                       \n\t"   \
    "addi          t2, t2, 128                                                          \n\t"   \
    "vle8.v        v7, (t2)                                                             \n\t"

#define MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK1_PRELOAD_BANK0(DOT_INST)                           \
    MMT4D_QUANTIZE_X4X4_I32_CLEAR_GROUP                                                         \
    DOT_INST "    v24, v4, v6, i4                                                       \n\t"   \
    "add           t2, a1, s1                                                           \n\t"   \
    "vle8.v        v0, (t2)                                                             \n\t"   \
    DOT_INST "    v26, v4, v7, i4                                                       \n\t"   \
    "addi          t2, t2, 128                                                          \n\t"   \
    "vle8.v        v1, (t2)                                                             \n\t"   \
    DOT_INST "    v28, v5, v6, i4                                                       \n\t"   \
    "add           t2, a2, s2                                                           \n\t"   \
    "vle8.v        v2, (t2)                                                             \n\t"   \
    DOT_INST "    v30, v5, v7, i4                                                       \n\t"   \
    "addi          t2, t2, 128                                                          \n\t"   \
    "vle8.v        v3, (t2)                                                             \n\t"

// Broadcast group scales and optional correction sums, convert one K32 result
// to fp32, and accumulate it into v16-v23. SRC/TMP reuse dead input registers.
#define MMT4D_QUANTIZE_X4X4_I32_POSTPROCESS(SRC, TMP, TAG)                                      \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       " MMT4D_X4_I32_STR(SRC) ", (a3)                                      \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   v8, " MMT4D_X4_I32_STR(SRC) ", v12                                   \n\t"   \
    "addi          t2, a3, 32                                                           \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       " MMT4D_X4_I32_STR(SRC) ", (t2)                                      \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   v10, " MMT4D_X4_I32_STR(SRC) ", v12                                  \n\t"   \
    "beqz          a4, X4_I32_COLS_DONE_" MMT4D_X4_I32_STR(TAG) "%=                     \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       " MMT4D_X4_I32_STR(SRC) ", (a4)                                      \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   " MMT4D_X4_I32_STR(TMP) ", " MMT4D_X4_I32_STR(SRC) ", v12            \n\t"   \
    "vadd.vv       v24, v24, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "vadd.vv       v28, v28, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "addi          t2, a4, 32                                                           \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       " MMT4D_X4_I32_STR(SRC) ", (t2)                                      \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   " MMT4D_X4_I32_STR(TMP) ", " MMT4D_X4_I32_STR(SRC) ", v12            \n\t"   \
    "vadd.vv       v26, v26, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "vadd.vv       v30, v30, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "X4_I32_COLS_DONE_" MMT4D_X4_I32_STR(TAG) "%=:                                      \n\t"   \
    "beqz          a5, X4_I32_ROWS_DONE_" MMT4D_X4_I32_STR(TAG) "%=                     \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       " MMT4D_X4_I32_STR(SRC) ", (a5)                                      \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   " MMT4D_X4_I32_STR(TMP) ", " MMT4D_X4_I32_STR(SRC) ", v14            \n\t"   \
    "vadd.vv       v24, v24, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "vadd.vv       v26, v26, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "addi          t2, a5, 32                                                           \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       " MMT4D_X4_I32_STR(SRC) ", (t2)                                      \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   " MMT4D_X4_I32_STR(TMP) ", " MMT4D_X4_I32_STR(SRC) ", v14            \n\t"   \
    "vadd.vv       v28, v28, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "vadd.vv       v30, v30, " MMT4D_X4_I32_STR(TMP) "                                  \n\t"   \
    "X4_I32_ROWS_DONE_" MMT4D_X4_I32_STR(TAG) "%=:                                      \n\t"   \
    "vfcvt.f.x.v   v24, v24                                                             \n\t"   \
    "vfcvt.f.x.v   v26, v26                                                             \n\t"   \
    "vfcvt.f.x.v   v28, v28                                                             \n\t"   \
    "vfcvt.f.x.v   v30, v30                                                             \n\t"   \
    "vfmacc.vv     v16, v24, v8                                                         \n\t"   \
    "vfmacc.vv     v18, v26, v10                                                        \n\t"   \
    "vfmacc.vv     v20, v28, v8                                                         \n\t"   \
    "vfmacc.vv     v22, v30, v10                                                        \n\t"

// Advance all non-null per-group pointers after consuming one K32 group.
#define MMT4D_QUANTIZE_X4X4_I32_ADVANCE(TAG)                                                    \
    "add           a1, a1, s1                                                           \n\t"   \
    "add           a2, a2, s2                                                           \n\t"   \
    "add           a3, a3, s3                                                           \n\t"   \
    "beqz          a4, X4_I32_COLS_ADV_DONE_" MMT4D_X4_I32_STR(TAG) "%=                 \n\t"   \
    "add           a4, a4, s4                                                           \n\t"   \
    "X4_I32_COLS_ADV_DONE_" MMT4D_X4_I32_STR(TAG) "%=:                                  \n\t"   \
    "beqz          a5, X4_I32_ROWS_ADV_DONE_" MMT4D_X4_I32_STR(TAG) "%=                 \n\t"   \
    "add           a5, a5, s5                                                           \n\t"   \
    "X4_I32_ROWS_ADV_DONE_" MMT4D_X4_I32_STR(TAG) "%=:                                  \n\t"   \
    "addi          t1, t1, -1                                                           \n\t"

// Alternate bank 0 and bank 1 so each non-final group preloads the next group.
#define MMT4D_QUANTIZE_X4X4_I32_KLOOP(DOT_INST)                                                 \
    "X4_I32_BANK0%=:                                                                    \n\t"   \
    "li            t6, 1                                                                \n\t"   \
    "beq           t1, t6, X4_I32_BANK0_LAST%=                                          \n\t"   \
    MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK0_PRELOAD_BANK1(DOT_INST)                               \
    MMT4D_QUANTIZE_X4X4_I32_POSTPROCESS(v0, v2, B0)                                             \
    MMT4D_QUANTIZE_X4X4_I32_ADVANCE(B0)                                                         \
    "j             X4_I32_BANK1%=                                                       \n\t"   \
    "X4_I32_BANK0_LAST%=:                                                               \n\t"   \
    MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK0(DOT_INST)                                             \
    MMT4D_QUANTIZE_X4X4_I32_POSTPROCESS(v0, v2, B0L)                                            \
    "j             X4_I32_K_DONE%=                                                      \n\t"   \
    "X4_I32_BANK1%=:                                                                    \n\t"   \
    "li            t6, 1                                                                \n\t"   \
    "beq           t1, t6, X4_I32_BANK1_LAST%=                                          \n\t"   \
    MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK1_PRELOAD_BANK0(DOT_INST)                               \
    MMT4D_QUANTIZE_X4X4_I32_POSTPROCESS(v4, v6, B1)                                             \
    MMT4D_QUANTIZE_X4X4_I32_ADVANCE(B1)                                                         \
    "j             X4_I32_BANK0%=                                                       \n\t"   \
    "X4_I32_BANK1_LAST%=:                                                               \n\t"   \
    MMT4D_QUANTIZE_X4X4_I32_COMPUTE_BANK1(DOT_INST)                                             \
    MMT4D_QUANTIZE_X4X4_I32_POSTPROCESS(v4, v6, B1L)                                            \
    "X4_I32_K_DONE%=:                                                                   \n\t"

// Broadcast the optional fp32 bias across both M8 rows of each N8 tile.
#define MMT4D_QUANTIZE_X4X4_I32_ADD_BIAS                                                        \
    "beqz          a6, X4_I32_BIAS_DONE%=                                               \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       v24, (a6)                                                            \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   v26, v24, v12                                                        \n\t"   \
    "vfadd.vv      v16, v16, v26                                                        \n\t"   \
    "vfadd.vv      v20, v20, v26                                                        \n\t"   \
    "addi          t2, a6, 32                                                           \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m2, tu, mu                                              \n\t"   \
    "vle32.v       v24, (t2)                                                            \n\t"   \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vrgather.vv   v26, v24, v12                                                        \n\t"   \
    "vfadd.vv      v18, v18, v26                                                        \n\t"   \
    "vfadd.vv      v22, v22, v26                                                        \n\t"   \
    "X4_I32_BIAS_DONE%=:                                                                \n\t"

// Build even/odd lane indices for packing two logical x4 values per byte.
#define MMT4D_QUANTIZE_X4X4_I32_PREPARE_PACK_INDEX                                              \
    "li            t6, 32                                                               \n\t"   \
    "vsetvli       t0, t6, e8, m1, tu, mu                                               \n\t"   \
    "vid.v         v12                                                                  \n\t"   \
    "vsll.vi       v12, v12, 1                                                          \n\t"   \
    "vadd.vi       v14, v12, 1                                                          \n\t"

// Clip and requantize one M8N8 tile, then narrow and pack it as x4.
#define MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE(ACC, BASE, OFFSET)                               \
    "vsetvli       t0, zero, e32, m2, tu, mu                                            \n\t"   \
    "vfmax.vf      " MMT4D_X4_I32_STR(ACC) ", " MMT4D_X4_I32_STR(ACC) ", %[clip_min]    \n\t"   \
    "vfmin.vf      " MMT4D_X4_I32_STR(ACC) ", " MMT4D_X4_I32_STR(ACC) ", %[clip_max]    \n\t"   \
    "vfmul.vf      " MMT4D_X4_I32_STR(ACC) ", " MMT4D_X4_I32_STR(ACC) ", %[rq]          \n\t"   \
    "vfcvt.x.f.v   " MMT4D_X4_I32_STR(ACC) ", " MMT4D_X4_I32_STR(ACC) "                 \n\t"   \
    "vadd.vx       " MMT4D_X4_I32_STR(ACC) ", " MMT4D_X4_I32_STR(ACC) ", s1             \n\t"   \
    "vmax.vx       " MMT4D_X4_I32_STR(ACC) ", " MMT4D_X4_I32_STR(ACC) ", s2             \n\t"   \
    "vmin.vx       " MMT4D_X4_I32_STR(ACC) ", " MMT4D_X4_I32_STR(ACC) ", s3             \n\t"   \
    "vsetvli       t0, zero, e16, m1, tu, mu                                            \n\t"   \
    "vnclip.wi     v24, " MMT4D_X4_I32_STR(ACC) ", 0                                    \n\t"   \
    "vsetvli       t0, zero, e8, mf2, tu, mu                                            \n\t"   \
    "vnclip.wi     v26, v24, 0                                                          \n\t"   \
    "li            t6, 32                                                               \n\t"   \
    "vsetvli       t0, t6, e8, m1, tu, mu                                               \n\t"   \
    "vrgather.vv   v24, v26, v12                                                        \n\t"   \
    "vrgather.vv   v25, v26, v14                                                        \n\t"   \
    "vand.vi       v24, v24, 15                                                         \n\t"   \
    "vand.vi       v25, v25, 15                                                         \n\t"   \
    "vsll.vi       v25, v25, 4                                                          \n\t"   \
    "vor.vv        v24, v24, v25                                                        \n\t"   \
    "addi          t3, " MMT4D_X4_I32_STR(BASE) ", " MMT4D_X4_I32_STR(OFFSET) "         \n\t"   \
    "li            t6, 8                                                                \n\t"   \
    "vsetvli       t0, t6, e32, m1, tu, mu                                              \n\t"   \
    "vsse32.v      v24, (t3), s6                                                        \n\t"

// Cache output quantization parameters and store one M16N16 output tile.
#define MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE_M16N16                                           \
    "lw            s1, 112(%[params])                                                   \n\t"   \
    "lw            s2, 116(%[params])                                                   \n\t"   \
    "lw            s3, 120(%[params])                                                   \n\t"   \
    MMT4D_QUANTIZE_X4X4_I32_ADD_BIAS                                                            \
    "slli          t2, s6, 3                                                            \n\t"   \
    "add           t2, a7, t2                                                           \n\t"   \
    MMT4D_QUANTIZE_X4X4_I32_PREPARE_PACK_INDEX                                                  \
    MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE(v16, a7, 0)                                          \
    MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE(v18, a7, 4)                                          \
    MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE(v20, t2, 0)                                          \
    MMT4D_QUANTIZE_X4X4_I32_EPILOGUE_STORE(v22, t2, 4)
