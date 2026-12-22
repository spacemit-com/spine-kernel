// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef MMT4D_QUANTIZE_X4X4_HP_ASM_IME2
#define MMT4D_QUANTIZE_X4X4_HP_ASM_IME2

// clang-format off

// Physical layout for one K32 group:
//   lhs: 4 x (m8 x k32), 128 bytes per panel
//   rhs: 4 x (n8 x k32), 128 bytes per panel
//   scale: 32 fp16 multipliers, selected by smt.vmadot.hp index 0..3
// Accumulators v16-v31 map to [m_group][n_group] in row-major order.
#define MMT4D_QUANTIZE_X4X4_HP_PREPROCESS_M32N32K32                \
    "vsetvli       t0, zero, e16, m8, tu, mu                 \n\t" \
    "vmv.v.i       v16, 0                                    \n\t" \
    "vmv.v.i       v24, 0                                    \n\t" \
    "mv            a1, %[a]                                  \n\t" \
    "mv            a2, %[b]                                  \n\t" \
    "mv            a3, %[scale]                              \n\t" \
    "mv            t2, %[kc]                                 \n\t" \
    "beqz          t2, K32_DONE%=                            \n\t"

#define MMT4D_QUANTIZE_X4X4_HP_COMPUTE_K32_LOOP(DOT_INST)          \
    "li            t0, 2                                     \n\t" \
    "blt           t2, t0, K32_TAIL%=                        \n\t" \
    "K32_PAIR_LOOP%=:                                        \n\t" \
    "vsetvli       t0, zero, e16, mf2, tu, mu                \n\t" \
    "vle16.v       v0, (a3)                                  \n\t" \
    "add           a4, a3, %[scale_ks]                       \n\t" \
    "vle16.v       v1, (a4)                                  \n\t" \
    "vsetvli       t0, zero, e8, m1, tu, mu                  \n\t" \
    "vle8.v        v2, (a1)                                  \n\t" \
    "addi          a4, a1, 128                               \n\t" \
    "vle8.v        v3, (a4)                                  \n\t" \
    "addi          a4, a1, 256                               \n\t" \
    "vle8.v        v4, (a4)                                  \n\t" \
    "addi          a4, a1, 384                               \n\t" \
    "vle8.v        v5, (a4)                                  \n\t" \
    "vle8.v        v8, (a2)                                  \n\t" \
    "addi          a4, a2, 128                               \n\t" \
    "vle8.v        v9, (a4)                                  \n\t" \
    "addi          a4, a2, 256                               \n\t" \
    "vle8.v        v10, (a4)                                 \n\t" \
    "addi          a4, a2, 384                               \n\t" \
    "vle8.v        v11, (a4)                                 \n\t" \
    DOT_INST "     v16, v2, v8, v0, 0, i4                    \n\t" \
    "addi          a4, a2, 512                               \n\t" \
    "vle8.v        v12, (a4)                                 \n\t" \
    DOT_INST "     v17, v2, v9, v0, 1, i4                    \n\t" \
    "addi          a4, a4, 128                               \n\t" \
    "vle8.v        v13, (a4)                                 \n\t" \
    DOT_INST "     v18, v2, v10, v0, 2, i4                   \n\t" \
    "addi          a4, a4, 128                               \n\t" \
    "vle8.v        v14, (a4)                                 \n\t" \
    DOT_INST "     v19, v2, v11, v0, 3, i4                   \n\t" \
    "addi          a4, a4, 128                               \n\t" \
    "vle8.v        v15, (a4)                                 \n\t" \
    "addi          a4, a1, 512                               \n\t" \
    "vle8.v        v2, (a4)                                  \n\t" \
    DOT_INST "     v20, v3, v8, v0, 0, i4                    \n\t" \
    DOT_INST "     v21, v3, v9, v0, 1, i4                    \n\t" \
    DOT_INST "     v22, v3, v10, v0, 2, i4                   \n\t" \
    DOT_INST "     v23, v3, v11, v0, 3, i4                   \n\t" \
    "addi          a4, a1, 640                               \n\t" \
    "vle8.v        v3, (a4)                                  \n\t" \
    DOT_INST "     v24, v4, v8, v0, 0, i4                    \n\t" \
    DOT_INST "     v25, v4, v9, v0, 1, i4                    \n\t" \
    DOT_INST "     v26, v4, v10, v0, 2, i4                   \n\t" \
    DOT_INST "     v27, v4, v11, v0, 3, i4                   \n\t" \
    "addi          a4, a1, 768                               \n\t" \
    "vle8.v        v4, (a4)                                  \n\t" \
    DOT_INST "     v28, v5, v8, v0, 0, i4                    \n\t" \
    DOT_INST "     v29, v5, v9, v0, 1, i4                    \n\t" \
    DOT_INST "     v30, v5, v10, v0, 2, i4                   \n\t" \
    DOT_INST "     v31, v5, v11, v0, 3, i4                   \n\t" \
    "addi          a4, a1, 896                               \n\t" \
    "vle8.v        v5, (a4)                                  \n\t" \
    DOT_INST "     v16, v2, v12, v1, 0, i4                   \n\t" \
    DOT_INST "     v17, v2, v13, v1, 1, i4                   \n\t" \
    DOT_INST "     v18, v2, v14, v1, 2, i4                   \n\t" \
    DOT_INST "     v19, v2, v15, v1, 3, i4                   \n\t" \
    DOT_INST "     v20, v3, v12, v1, 0, i4                   \n\t" \
    DOT_INST "     v21, v3, v13, v1, 1, i4                   \n\t" \
    DOT_INST "     v22, v3, v14, v1, 2, i4                   \n\t" \
    DOT_INST "     v23, v3, v15, v1, 3, i4                   \n\t" \
    DOT_INST "     v24, v4, v12, v1, 0, i4                   \n\t" \
    DOT_INST "     v25, v4, v13, v1, 1, i4                   \n\t" \
    DOT_INST "     v26, v4, v14, v1, 2, i4                   \n\t" \
    DOT_INST "     v27, v4, v15, v1, 3, i4                   \n\t" \
    DOT_INST "     v28, v5, v12, v1, 0, i4                   \n\t" \
    DOT_INST "     v29, v5, v13, v1, 1, i4                   \n\t" \
    DOT_INST "     v30, v5, v14, v1, 2, i4                   \n\t" \
    DOT_INST "     v31, v5, v15, v1, 3, i4                   \n\t" \
    "addi          a1, a1, 1024                              \n\t" \
    "addi          a2, a2, 1024                              \n\t" \
    "add           a3, a3, %[scale_ks]                       \n\t" \
    "add           a3, a3, %[scale_ks]                       \n\t" \
    "addi          t2, t2, -2                                \n\t" \
    "li            t0, 2                                     \n\t" \
    "bge           t2, t0, K32_PAIR_LOOP%=                   \n\t" \
    "K32_TAIL%=:                                             \n\t" \
    "beqz          t2, K32_DONE%=                            \n\t" \
    "vsetvli       t0, zero, e16, mf2, tu, mu                \n\t" \
    "vle16.v       v0, (a3)                                  \n\t" \
    "vsetvli       t0, zero, e8, m1, tu, mu                  \n\t" \
    "vle8.v        v2, (a1)                                  \n\t" \
    "addi          a4, a1, 128                               \n\t" \
    "vle8.v        v3, (a4)                                  \n\t" \
    "addi          a4, a1, 256                               \n\t" \
    "vle8.v        v4, (a4)                                  \n\t" \
    "addi          a4, a1, 384                               \n\t" \
    "vle8.v        v5, (a4)                                  \n\t" \
    "vle8.v        v8, (a2)                                  \n\t" \
    "addi          a4, a2, 128                               \n\t" \
    "vle8.v        v9, (a4)                                  \n\t" \
    "addi          a4, a2, 256                               \n\t" \
    "vle8.v        v10, (a4)                                 \n\t" \
    "addi          a4, a2, 384                               \n\t" \
    "vle8.v        v11, (a4)                                 \n\t" \
    DOT_INST "     v16, v2, v8, v0, 0, i4                    \n\t" \
    DOT_INST "     v17, v2, v9, v0, 1, i4                    \n\t" \
    DOT_INST "     v18, v2, v10, v0, 2, i4                   \n\t" \
    DOT_INST "     v19, v2, v11, v0, 3, i4                   \n\t" \
    DOT_INST "     v20, v3, v8, v0, 0, i4                    \n\t" \
    DOT_INST "     v21, v3, v9, v0, 1, i4                    \n\t" \
    DOT_INST "     v22, v3, v10, v0, 2, i4                   \n\t" \
    DOT_INST "     v23, v3, v11, v0, 3, i4                   \n\t" \
    DOT_INST "     v24, v4, v8, v0, 0, i4                    \n\t" \
    DOT_INST "     v25, v4, v9, v0, 1, i4                    \n\t" \
    DOT_INST "     v26, v4, v10, v0, 2, i4                   \n\t" \
    DOT_INST "     v27, v4, v11, v0, 3, i4                   \n\t" \
    DOT_INST "     v28, v5, v8, v0, 0, i4                    \n\t" \
    DOT_INST "     v29, v5, v9, v0, 1, i4                    \n\t" \
    DOT_INST "     v30, v5, v10, v0, 2, i4                   \n\t" \
    DOT_INST "     v31, v5, v11, v0, 3, i4                   \n\t" \
    "K32_DONE%=:                                             \n\t"
#define MMT4D_QUANTIZE_X4X4_HP_STORE_ACC_M32N32                    \
    "vsetvli       t0, zero, e16, m1, tu, mu                 \n\t" \
    "mv            s1, %[acc]                                \n\t" \
    "vse16.v       v16, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v17, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v18, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v19, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v20, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v21, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v22, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v23, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v24, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v25, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v26, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v27, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v28, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v29, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v30, (s1)                                 \n\t" \
    "addi          s1, s1, 128                               \n\t" \
    "vse16.v       v31, (s1)                                 \n\t"
#define MMT4D_X4_STR_IMPL(x) #x
#define MMT4D_X4_STR(x) MMT4D_X4_STR_IMPL(x)
#define MMT4D_QUANTIZE_X4X4_HP_PREPARE_PACK_INDEX                               \
    "li            s1, 32                                                       \n\t" \
    "vsetvli       t0, s1, e8, m1, tu, mu                                       \n\t" \
    "vid.v         v14                                                          \n\t" \
    "vsll.vi       v14, v14, 1                                                  \n\t" \
    "vadd.vi       v15, v14, 1                                                  \n\t"

#define MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(BIAS_OFFSET, GROUP)                 \
    "li            s1, 64                                                       \n\t" \
    "vsetvli       t0, s1, e32, m2, tu, mu                                      \n\t" \
    "vmv.v.i       v12, 0                                                       \n\t" \
    "beqz          %[bias], X4_BIAS_DONE_" MMT4D_X4_STR(GROUP) "%=              \n\t" \
    "addi          s2, %[bias], " MMT4D_X4_STR(BIAS_OFFSET) "                   \n\t" \
    "li            s1, 8                                                        \n\t" \
    "vsetvli       t0, s1, e16, mf2, tu, mu                                     \n\t" \
    "vle16.v       v8, (s2)                                                     \n\t" \
    "vfwcvt.f.f.v  v10, v8                                                      \n\t" \
    "li            s1, 64                                                       \n\t" \
    "vsetvli       t0, s1, e32, m2, tu, mu                                      \n\t" \
    "vid.v         v4                                                           \n\t" \
    "vand.vi       v4, v4, 7                                                    \n\t" \
    "vrgather.vv   v12, v10, v4                                                 \n\t" \
    "X4_BIAS_DONE_" MMT4D_X4_STR(GROUP) "%=:                                    \n\t"

#define MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(ACC, OUT_ROW, COL_OFFSET)     \
    "vsetvli       t0, zero, e16, m1, tu, mu                                    \n\t" \
    "vfwcvt.f.f.v  v0, " MMT4D_X4_STR(ACC) "                                    \n\t" \
    "vsetvli       t0, zero, e32, m2, tu, mu                                    \n\t" \
    "vfadd.vv      v0, v0, v12                                                  \n\t" \
    "vfmax.vf      v0, v0, %[clip_min]                                          \n\t" \
    "vfmin.vf      v0, v0, %[clip_max]                                          \n\t" \
    "vfmul.vf      v0, v0, %[rq]                                                \n\t" \
    "vfcvt.x.f.v   v0, v0                                                       \n\t" \
    "vadd.vx       v0, v0, %[out_zp]                                            \n\t" \
    "vmax.vx       v0, v0, %[x4_min]                                            \n\t" \
    "vmin.vx       v0, v0, %[x4_max]                                            \n\t" \
    "vsetvli       t0, zero, e16, m1, tu, mu                                    \n\t" \
    "vnclip.wi     v8, v0, 0                                                    \n\t" \
    "vsetvli       t0, zero, e8, mf2, tu, mu                                    \n\t" \
    "vnclip.wi     v10, v8, 0                                                   \n\t" \
    "li            s1, 32                                                       \n\t" \
    "vsetvli       t0, s1, e8, m1, tu, mu                                       \n\t" \
    "vrgather.vv   v2, v10, v14                                                 \n\t" \
    "vrgather.vv   v3, v10, v15                                                 \n\t" \
    "vand.vi       v2, v2, 15                                                   \n\t" \
    "vand.vi       v3, v3, 15                                                   \n\t" \
    "vsll.vi       v3, v3, 4                                                    \n\t" \
    "vor.vv        v2, v2, v3                                                   \n\t" \
    "addi          s2, " MMT4D_X4_STR(OUT_ROW) ", " MMT4D_X4_STR(COL_OFFSET) "  \n\t" \
    "li            s1, 8                                                        \n\t" \
    "vsetvli       t0, s1, e32, m1, tu, mu                                      \n\t" \
    "vsse32.v      v2, (s2), %[out_rs]                                          \n\t"

#define MMT4D_QUANTIZE_X4X4_HP_FULL_TILE_EPILOGUE_STORE                         \
    "mv a1, %[out]\n\t" "slli s1, %[out_rs], 3\n\t" "add a2, a1, s1\n\t" "add a3, a2, s1\n\t" "add a4, a3, s1\n\t" \
    MMT4D_QUANTIZE_X4X4_HP_PREPARE_PACK_INDEX                                   \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(0, N0)                                  \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v16, a1, 0) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v20, a2, 0) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v24, a3, 0) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v28, a4, 0) \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(16, N1)                                 \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v17, a1, 4) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v21, a2, 4) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v25, a3, 4) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v29, a4, 4) \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(32, N2)                                 \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v18, a1, 8) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v22, a2, 8) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v26, a3, 8) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v30, a4, 8) \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(48, N3)                                 \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v19, a1, 12) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v23, a2, 12) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v27, a3, 12) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v31, a4, 12)

#define MMT4D_QUANTIZE_X4X4_HP_MLOOP_PREPROCESS                                 \
    "mv            t3, %[a]                                                     \n\t" \
    "mv            t4, %[out]                                                   \n\t" \
    "mv            t5, %[mc]                                                    \n\t" \
    "beqz          t5, X4_MLOOP_DONE%=                                          \n\t" \
    "X4_MLOOP%=:                                                                \n\t" \
    "vsetvli       t0, zero, e16, m8, tu, mu                                    \n\t" \
    "vmv.v.i       v16, 0                                                       \n\t" \
    "vmv.v.i       v24, 0                                                       \n\t" \
    "mv            a1, t3                                                       \n\t" \
    "mv            a2, %[b]                                                     \n\t" \
    "mv            a3, %[scale]                                                 \n\t" \
    "mv            t2, %[kc]                                                    \n\t" \
    "beqz          t2, K32_DONE%=                                               \n\t"

#define MMT4D_QUANTIZE_X4X4_HP_MLOOP_EPILOGUE_STORE                             \
    "mv a1, t4\n\t" "slli s1, %[out_rs], 3\n\t" "add a2, a1, s1\n\t" "add a3, a2, s1\n\t" "add a4, a3, s1\n\t" \
    MMT4D_QUANTIZE_X4X4_HP_PREPARE_PACK_INDEX                                   \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(0, MN0)                                 \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v16, a1, 0) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v20, a2, 0) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v24, a3, 0) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v28, a4, 0) \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(16, MN1)                                \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v17, a1, 4) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v21, a2, 4) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v25, a3, 4) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v29, a4, 4) \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(32, MN2)                                \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v18, a1, 8) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v22, a2, 8) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v26, a3, 8) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v30, a4, 8) \
    MMT4D_QUANTIZE_X4X4_HP_LOAD_BIAS_N8(48, MN3)                                \
    MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v19, a1, 12) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v23, a2, 12) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v27, a3, 12) MMT4D_QUANTIZE_X4X4_HP_EPILOGUE_STORE_ACC(v31, a4, 12) \
    "add           t3, t3, %[lhs_bs]                                            \n\t" \
    "add           t4, t4, %[out_bs]                                            \n\t" \
    "addi          t5, t5, -1                                                   \n\t" \
    "bnez          t5, X4_MLOOP%=                                               \n\t" \
    "X4_MLOOP_DONE%=:                                                           \n\t"


// clang-format on

#endif
