// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef DIRECT_CONV2D_QUANTIZE_CHANNEL_X8X8_IME2
#define DIRECT_CONV2D_QUANTIZE_CHANNEL_X8X8_IME2

// direct_conv2d_quantize_channel 3x3h1
#define CONV2D3X3H1_PACK_COLSUM                       \
    "vsetvli          t0, zero, e32, m1, tu, mu \n\t" \
    "vle32.v          v30, (%[COLS_SUM])    \n\t"     \
    "smt.vpack.vv     v4, v30, v30, 2       \n\t"     \
    "smt.vpack.vv     v6, v4, v4, 3         \n\t"     \
    "smt.vpack.vv     v14, v5, v5, 3        \n\t"     \
    "smt.vpack.vv     v16, v6, v6, 3        \n\t"     \
    "smt.vpack.vv     v24, v6, v6, 3        \n\t"     \
    "smt.vpack.vv     v18, v7, v7, 3        \n\t"     \
    "smt.vpack.vv     v26, v7, v7, 3        \n\t"     \
    "smt.vpack.vv     v20, v14, v14, 3      \n\t"     \
    "smt.vpack.vv     v28, v14, v14, 3      \n\t"     \
    "smt.vpack.vv     v22, v15, v15, 3      \n\t"     \
    "smt.vpack.vv     v30, v15, v15, 3      \n\t"

#define CONV2D3X3H1_PRELOAD                           \
    "vle8.v           v0, (a1)              \n\t"     \
    "addi             a1, a1, 8*16*2        \n\t"     \
    "vle8.v           v2, (a2)              \n\t"     \
    "addi             a2, a2, 8*16*2        \n\t"     \
    "vle8.v           v3, (a3)              \n\t"     \
    "addi             a3, a3, 8*16*2        \n\t"     \
                                                      \
    "vle8.v           v8, (s2)              \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "vle8.v           v9, (s3)              \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "vle8.v           v10, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "vle8.v           v11, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "vle8.v           v12, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "vsetvli          t0, zero, e8, mf2, tu, mu \n\t" \
    "vor.vv           v1, v2, v2            \n\t"     \
    "vsetvli          t0, zero, e8, m1, tu, mu  \n\t" \
    "vle8.v           v13, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"

#define CONV2D3X3H1_M2N4K2EXP_P1                      \
    "vle8.v           v14, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "smt.vmadot       v16, v0, v8, i8       \n\t"     \
    "smt.vmadot       v24, v2, v8, i8       \n\t"     \
    "vle8.v           v15, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot       v18, v0, v9, i8       \n\t"     \
                                                      \
    "vle8.v           v8, (s4)              \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot       v26, v2, v9, i8       \n\t"     \
                                                      \
    "smt.vmadot       v20, v0, v10, i8      \n\t"     \
    "vle8.v           v9, (s2)              \n\t"     \
    "add              s2, s2, s1            \n\t"     \
    "smt.vmadot       v28, v2, v10, i8      \n\t"     \
                                                      \
    "smt.vmadot       v22, v0, v11, i8      \n\t"     \
    "vle8.v           v10, (s3)             \n\t"     \
    "add              s3, s3, s1            \n\t"     \
    "smt.vmadot       v30, v2, v11, i8      \n\t"     \
    "vle8.v           v11, (s4)             \n\t"     \
    "add              s4, s4, s1            \n\t"     \
                                                      \
    "vle8.v           v4, (a1)              \n\t"     \
    "addi             a1, a1, 8*16*2        \n\t"     \
    "smt.vmadot1      v16, v0, v12, i8      \n\t"     \
    "smt.vmadot1      v24, v2, v12, i8      \n\t"     \
    "vle8.v           v6, (a2)              \n\t"     \
    "addi             a2, a2, 8*16*2        \n\t"     \
    "smt.vmadot1      v18, v0, v13, i8      \n\t"     \
    "smt.vmadot1      v26, v2, v13, i8      \n\t"     \
    "vle8.v           v7, (a3)              \n\t"     \
    "addi             a3, a3, 8*16*2        \n\t"     \
    "smt.vmadot1      v20, v0, v14, i8      \n\t"     \
    "smt.vmadot1      v28, v2, v14, i8      \n\t"     \
    "smt.vmadot1      v22, v0, v15, i8      \n\t"     \
    "smt.vmadot1      v30, v2, v15, i8      \n\t"     \
    "vsetvli          t0, zero, e8, mf2, tu, mu \n\t" \
    "vor.vv           v5, v6, v6            \n\t"     \
    "vsetvli          t0, zero, e8, m1, tu, mu  \n\t" \
                                                      \
    "vle8.v           v12, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "vle8.v           v13, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v16, v0, v8, i8       \n\t"     \
    "smt.vmadot2      v24, v2, v8, i8       \n\t"     \
    "vle8.v           v14, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot2      v18, v0, v9, i8       \n\t"     \
    "smt.vmadot2      v26, v2, v9, i8       \n\t"     \
    "vle8.v           v15, (s2)             \n\t"     \
    "add              s2, s2, 128*3         \n\t"     \
    "smt.vmadot2      v20, v0, v10, i8      \n\t"     \
    "smt.vmadot2      v28, v2, v10, i8      \n\t"     \
                                                      \
    "vle8.v           v8, (s3)              \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v22, v0, v11, i8      \n\t"     \
    "smt.vmadot2      v30, v2, v11, i8      \n\t"     \
    "vle8.v           v9, (s4)              \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "vle8.v           v10, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "smt.vmadot       v16, v4, v12, i8      \n\t"     \
    "smt.vmadot       v24, v6, v12, i8      \n\t"     \
    "vle8.v           v11, (s3)             \n\t"     \
    "add              s3, s3, 128*3         \n\t"     \
                                                      \
    "smt.vmadot       v18, v4, v13, i8      \n\t"     \
    "vle8.v           v12, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot       v26, v6, v13, i8      \n\t"     \
    "smt.vmadot       v20, v4, v14, i8      \n\t"     \
    "vle8.v           v13, (s2)             \n\t"     \
    "add              s2, s2, s1            \n\t"     \
    "smt.vmadot       v28, v6, v14, i8      \n\t"     \
    "smt.vmadot       v22, v4, v15, i8      \n\t"     \
    "vle8.v           v14, (s3)             \n\t"     \
    "add              s3, s3, s1            \n\t"     \
    "smt.vmadot       v30, v6, v15, i8      \n\t"     \
    "vle8.v           v15, (s4)             \n\t"     \
    "add              s4, s4, s1            \n\t"

#define CONV2D3X3H1_M2N4K2EXP_P2                      \
    "vle8.v           v0, (a1)              \n\t"     \
    "addi             a1, a1, 8*16*2        \n\t"     \
    "smt.vmadot1      v16, v4, v8, i8       \n\t"     \
    "smt.vmadot1      v24, v6, v8, i8       \n\t"     \
                                                      \
    "vle8.v           v2, (a2)              \n\t"     \
    "addi             a2, a2, 8*16*2        \n\t"     \
    "smt.vmadot1      v18, v4, v9, i8       \n\t"     \
    "smt.vmadot1      v26, v6, v9, i8       \n\t"     \
                                                      \
    "vle8.v           v3, (a3)              \n\t"     \
    "addi             a3, a3, 8*16*2        \n\t"     \
    "smt.vmadot1      v20, v4, v10, i8      \n\t"     \
    "smt.vmadot1      v28, v6, v10, i8      \n\t"     \
                                                      \
    "smt.vmadot1      v22, v4, v11, i8      \n\t"     \
    "smt.vmadot1      v30, v6, v11, i8      \n\t"     \
                                                      \
    "vle8.v           v8, (s2)              \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "vsetvli          t0, zero, e8, mf2, tu, mu \n\t" \
    "vor.vv           v1, v2, v2            \n\t"     \
    "vsetvli          t0, zero, e8, m1, tu, mu  \n\t" \
                                                      \
    "vle8.v           v9, (s3)              \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v16, v4, v12, i8      \n\t"     \
                                                      \
    "vle8.v           v10, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot2      v24, v6, v12, i8      \n\t"     \
    "smt.vmadot2      v18, v4, v13, i8      \n\t"     \
                                                      \
    "vle8.v           v11, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "smt.vmadot2      v26, v6, v13, i8      \n\t"     \
    "vle8.v           v12, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v20, v4, v14, i8      \n\t"     \
    "smt.vmadot2      v28, v6, v14, i8      \n\t"     \
                                                      \
    "vle8.v           v13, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot2      v22, v4, v15, i8      \n\t"     \
    "smt.vmadot2      v30, v6, v15, i8      \n\t"

#define CONV2D3X3H1_M2N4K2EXP_TAIL                \
    "smt.vmadot1      v16, v4, v8, i8       \n\t" \
    "smt.vmadot1      v24, v6, v8, i8       \n\t" \
    "smt.vmadot1      v18, v4, v9, i8       \n\t" \
    "smt.vmadot1      v26, v6, v9, i8       \n\t" \
    "smt.vmadot1      v20, v4, v10, i8      \n\t" \
    "smt.vmadot1      v28, v6, v10, i8      \n\t" \
    "smt.vmadot1      v22, v4, v11, i8      \n\t" \
    "smt.vmadot1      v30, v6, v11, i8      \n\t" \
                                                  \
    "smt.vmadot2      v16, v4, v12, i8      \n\t" \
    "smt.vmadot2      v24, v6, v12, i8      \n\t" \
    "smt.vmadot2      v18, v4, v13, i8      \n\t" \
    "smt.vmadot2      v26, v6, v13, i8      \n\t" \
    "smt.vmadot2      v20, v4, v14, i8      \n\t" \
    "smt.vmadot2      v28, v6, v14, i8      \n\t" \
    "smt.vmadot2      v22, v4, v15, i8      \n\t" \
    "smt.vmadot2      v30, v6, v15, i8      \n\t"

#define CONV2D3X3H1_M2N4K1EXP                     \
    "vle8.v           v14, (s2)             \n\t" \
    "addi             s2, s2, 128*3         \n\t" \
    "smt.vmadot       v16, v0, v8, i8       \n\t" \
    "smt.vmadot       v24, v2, v8, i8       \n\t" \
    "vle8.v           v15, (s3)             \n\t" \
    "addi             s3, s3, 128*3         \n\t" \
    "smt.vmadot       v18, v0, v9, i8       \n\t" \
                                                  \
    "vle8.v           v8, (s4)              \n\t" \
    "addi             s4, s4, 128*3         \n\t" \
    "smt.vmadot       v26, v2, v9, i8       \n\t" \
                                                  \
    "smt.vmadot       v20, v0, v10, i8      \n\t" \
    "vle8.v           v9, (s2)              \n\t" \
    "add              s2, s2, s1            \n\t" \
    "smt.vmadot       v28, v2, v10, i8      \n\t" \
                                                  \
    "smt.vmadot       v22, v0, v11, i8      \n\t" \
    "vle8.v           v10, (s3)             \n\t" \
    "add              s3, s3, s1            \n\t" \
    "smt.vmadot       v30, v2, v11, i8      \n\t" \
    "vle8.v           v11, (s4)             \n\t" \
    "add              s4, s4, s1            \n\t" \
                                                  \
    "smt.vmadot1      v16, v0, v12, i8      \n\t" \
    "smt.vmadot1      v24, v2, v12, i8      \n\t" \
    "smt.vmadot1      v18, v0, v13, i8      \n\t" \
    "smt.vmadot1      v26, v2, v13, i8      \n\t" \
    "smt.vmadot1      v20, v0, v14, i8      \n\t" \
    "smt.vmadot1      v28, v2, v14, i8      \n\t" \
    "smt.vmadot1      v22, v0, v15, i8      \n\t" \
    "smt.vmadot1      v30, v2, v15, i8      \n\t" \
                                                  \
    "smt.vmadot2      v16, v0, v8, i8       \n\t" \
    "smt.vmadot2      v24, v2, v8, i8       \n\t" \
    "smt.vmadot2      v18, v0, v9, i8       \n\t" \
    "smt.vmadot2      v26, v2, v9, i8       \n\t" \
    "smt.vmadot2      v20, v0, v10, i8      \n\t" \
    "smt.vmadot2      v28, v2, v10, i8      \n\t" \
    "smt.vmadot2      v22, v0, v11, i8      \n\t" \
    "smt.vmadot2      v30, v2, v11, i8      \n\t"

#define CONV2D3X3H1_PRELOAD_MT_LE14                   \
    "vle8.v           v0, (a1)              \n\t"     \
    "addi             a1, a1, 8*16*2        \n\t"     \
    "vle8.v           v2, (a2)              \n\t"     \
    "addi             a2, a2, 8*16*2        \n\t"     \
                                                      \
    "vle8.v           v8, (s2)              \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "vle8.v           v9, (s3)              \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "vle8.v           v10, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "vle8.v           v11, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "vsetvli          t0, zero, e8, mf2, tu, mu \n\t" \
    "vor.vv           v1, v2, v2            \n\t"     \
    "vsetvli          t0, zero, e8, m1, tu, mu  \n\t" \
    "vle8.v           v12, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "vle8.v           v13, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"

#define CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1              \
    "vle8.v           v14, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "smt.vmadot       v16, v0, v8, i8       \n\t"     \
    "smt.vmadot       v24, v2, v8, i8       \n\t"     \
    "vle8.v           v15, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot       v18, v0, v9, i8       \n\t"     \
                                                      \
    "vle8.v           v8, (s4)              \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot       v26, v2, v9, i8       \n\t"     \
                                                      \
    "smt.vmadot       v20, v0, v10, i8      \n\t"     \
    "vle8.v           v9, (s2)              \n\t"     \
    "add              s2, s2, s1            \n\t"     \
    "smt.vmadot       v28, v2, v10, i8      \n\t"     \
                                                      \
    "smt.vmadot       v22, v0, v11, i8      \n\t"     \
    "vle8.v           v10, (s3)             \n\t"     \
    "add              s3, s3, s1            \n\t"     \
    "smt.vmadot       v30, v2, v11, i8      \n\t"     \
    "vle8.v           v11, (s4)             \n\t"     \
    "add              s4, s4, s1            \n\t"     \
                                                      \
    "vle8.v           v4, (a1)              \n\t"     \
    "addi             a1, a1, 8*16*2        \n\t"     \
    "smt.vmadot1      v16, v0, v12, i8      \n\t"     \
    "smt.vmadot1      v24, v2, v12, i8      \n\t"     \
    "vle8.v           v6, (a2)              \n\t"     \
    "addi             a2, a2, 8*16*2        \n\t"     \
    "smt.vmadot1      v18, v0, v13, i8      \n\t"     \
    "smt.vmadot1      v26, v2, v13, i8      \n\t"     \
    "smt.vmadot1      v20, v0, v14, i8      \n\t"     \
    "smt.vmadot1      v28, v2, v14, i8      \n\t"     \
    "smt.vmadot1      v22, v0, v15, i8      \n\t"     \
    "smt.vmadot1      v30, v2, v15, i8      \n\t"     \
    "vsetvli          t0, zero, e8, mf2, tu, mu \n\t" \
    "vor.vv           v5, v6, v6            \n\t"     \
    "vsetvli          t0, zero, e8, m1, tu, mu  \n\t" \
                                                      \
    "vle8.v           v12, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "vle8.v           v13, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v16, v0, v8, i8       \n\t"     \
    "smt.vmadot2      v24, v2, v8, i8       \n\t"     \
    "vle8.v           v14, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot2      v18, v0, v9, i8       \n\t"     \
    "smt.vmadot2      v26, v2, v9, i8       \n\t"     \
    "vle8.v           v15, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "smt.vmadot2      v20, v0, v10, i8      \n\t"     \
    "smt.vmadot2      v28, v2, v10, i8      \n\t"     \
                                                      \
    "vle8.v           v8, (s3)              \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v22, v0, v11, i8      \n\t"     \
    "smt.vmadot2      v30, v2, v11, i8      \n\t"     \
    "vle8.v           v9, (s4)              \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "vle8.v           v10, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "smt.vmadot       v16, v4, v12, i8      \n\t"     \
    "smt.vmadot       v24, v6, v12, i8      \n\t"     \
    "vle8.v           v11, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
                                                      \
    "smt.vmadot       v18, v4, v13, i8      \n\t"     \
    "vle8.v           v12, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot       v26, v6, v13, i8      \n\t"     \
    "smt.vmadot       v20, v4, v14, i8      \n\t"     \
    "vle8.v           v13, (s2)             \n\t"     \
    "add              s2, s2, s1            \n\t"     \
    "smt.vmadot       v28, v6, v14, i8      \n\t"     \
    "smt.vmadot       v22, v4, v15, i8      \n\t"     \
    "vle8.v           v14, (s3)             \n\t"     \
    "add              s3, s3, s1            \n\t"     \
    "smt.vmadot       v30, v6, v15, i8      \n\t"     \
    "vle8.v           v15, (s4)             \n\t"     \
    "add              s4, s4, s1            \n\t"

#define CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2              \
    "vle8.v           v0, (a1)              \n\t"     \
    "addi             a1, a1, 8*16*2        \n\t"     \
    "smt.vmadot1      v16, v4, v8, i8       \n\t"     \
    "smt.vmadot1      v24, v6, v8, i8       \n\t"     \
                                                      \
    "vle8.v           v2, (a2)              \n\t"     \
    "addi             a2, a2, 8*16*2        \n\t"     \
    "smt.vmadot1      v18, v4, v9, i8       \n\t"     \
    "smt.vmadot1      v26, v6, v9, i8       \n\t"     \
                                                      \
    "smt.vmadot1      v20, v4, v10, i8      \n\t"     \
    "smt.vmadot1      v28, v6, v10, i8      \n\t"     \
                                                      \
    "smt.vmadot1      v22, v4, v11, i8      \n\t"     \
    "smt.vmadot1      v30, v6, v11, i8      \n\t"     \
    "vsetvli          t0, zero, e8, mf2, tu, mu \n\t" \
    "vor.vv           v1, v2, v2            \n\t"     \
    "vsetvli          t0, zero, e8, m1, tu, mu  \n\t" \
                                                      \
    "vle8.v           v8, (s2)              \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
                                                      \
    "vle8.v           v9, (s3)              \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v16, v4, v12, i8      \n\t"     \
                                                      \
    "vle8.v           v10, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot2      v24, v6, v12, i8      \n\t"     \
    "smt.vmadot2      v18, v4, v13, i8      \n\t"     \
                                                      \
    "vle8.v           v11, (s2)             \n\t"     \
    "addi             s2, s2, 128*3         \n\t"     \
    "smt.vmadot2      v26, v6, v13, i8      \n\t"     \
    "vle8.v           v12, (s3)             \n\t"     \
    "addi             s3, s3, 128*3         \n\t"     \
    "smt.vmadot2      v20, v4, v14, i8      \n\t"     \
    "smt.vmadot2      v28, v6, v14, i8      \n\t"     \
                                                      \
    "vle8.v           v13, (s4)             \n\t"     \
    "addi             s4, s4, 128*3         \n\t"     \
    "smt.vmadot2      v22, v4, v15, i8      \n\t"     \
    "smt.vmadot2      v30, v6, v15, i8      \n\t"

// direct_conv2d_quantize_channel 3x3h2

// for h2
#define CONV2D3X3H2_PRELOAD_H2M8N32K16          \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
    "vle8.v           v2, (a3)            \n\t" \
    "addi             a3, a3, 8*16        \n\t" \
    "vle8.v           v3, (a4)            \n\t" \
    "addi             a4, a4, 8*16        \n\t" \
                                                \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "vle8.v           v7, (s4)            \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
                                                \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t"

#define CONV2D3X3H2_H2M8N32K16_M1               \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "add              s1, s1, t5          \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "add              s2, s2, t5          \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot       v16, v0, v4         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot       v24, v2, v4         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v5         \n\t" \
    "vle8.v           v4, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "smt.vmadot       v26, v2, v5         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v6         \n\t" \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
    "smt.vmadot       v28, v2, v6         \n\t" \
                                                \
    "smt.vmadot       v22, v0, v7         \n\t" \
    "vle8.v           v6, (a3)            \n\t" \
    "addi             a3, a3, 8*16        \n\t" \
    "smt.vmadot       v30, v2, v7         \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v8         \n\t" \
    "vle8.v           v7, (a4)            \n\t" \
    "addi             a4, a4, 8*16        \n\t" \
    "smt.vmadot1      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot1      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot1      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot2      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot2      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v2, v15        \n\t"

#define CONV2D3X3H2_H2M8N32K16_M2               \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
                                                \
    "vle8.v           v0, (s1)            \n\t" \
    "add              s1, s1, t5          \n\t" \
    "vle8.v           v1, (s2)            \n\t" \
    "add              s2, s2, t5          \n\t" \
    "vle8.v           v2, (s3)            \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot       v16, v4, v8         \n\t" \
    "vle8.v           v3, (s4)            \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot       v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v4, v9         \n\t" \
    "vle8.v           v8, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "smt.vmadot       v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v4, v10        \n\t" \
    "vle8.v           v9, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
    "smt.vmadot       v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v11        \n\t" \
    "vle8.v           v10, (a3)           \n\t" \
    "addi             a3, a3, 8*16        \n\t" \
    "smt.vmadot       v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v12        \n\t" \
    "vle8.v           v11, (a4)           \n\t" \
    "addi             a4, a4, 8*16        \n\t" \
    "smt.vmadot1      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot1      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot1      v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v0         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot2      v24, v6, v0         \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v1         \n\t" \
    "vle8.v           v0, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot2      v26, v6, v1         \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v2         \n\t" \
    "vle8.v           v1, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v28, v6, v2         \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v3         \n\t" \
    "vle8.v           v2, (s3)            \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v6, v3         \n\t"

#define CONV2D3X3H2_H2M8N32K16_M3               \
    "vle8.v           v3, (s4)            \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "add              s1, s1, t5          \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "add              s2, s2, t5          \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot       v16, v8, v12        \n\t" \
    "vle8.v           v7, (s4)            \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot       v24, v10, v12       \n\t" \
                                                \
    "smt.vmadot       v18, v8, v13        \n\t" \
    "vle8.v           v12, (a1)           \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "smt.vmadot       v26, v10, v13       \n\t" \
                                                \
    "smt.vmadot       v20, v8, v14        \n\t" \
    "vle8.v           v13, (a2)           \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
    "smt.vmadot       v28, v10, v14       \n\t" \
                                                \
    "smt.vmadot       v22, v8, v15        \n\t" \
    "vle8.v           v14, (a3)           \n\t" \
    "addi             a3, a3, 8*16        \n\t" \
    "smt.vmadot       v30, v10, v15       \n\t" \
                                                \
    "smt.vmadot1      v16, v8, v0         \n\t" \
    "vle8.v           v15, (a4)           \n\t" \
    "addi             a4, a4, 8*16        \n\t" \
    "smt.vmadot1      v24, v10, v0        \n\t" \
                                                \
    "smt.vmadot1      v18, v8, v1         \n\t" \
    "vle8.v           v0, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v10, v1        \n\t" \
                                                \
    "smt.vmadot1      v20, v8, v2         \n\t" \
    "vle8.v           v1, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot1      v28, v10, v2        \n\t" \
                                                \
    "smt.vmadot1      v22, v8, v3         \n\t" \
    "vle8.v           v2, (s3)            \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot1      v30, v10, v3        \n\t" \
                                                \
    "smt.vmadot2      v16, v8, v4         \n\t" \
    "vle8.v           v3, (s4)            \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot2      v24, v10, v4        \n\t" \
                                                \
    "smt.vmadot2      v18, v8, v5         \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot2      v26, v10, v5        \n\t" \
                                                \
    "smt.vmadot2      v20, v8, v6         \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v28, v10, v6        \n\t" \
                                                \
    "smt.vmadot2      v22, v8, v7         \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v10, v7        \n\t"

#define CONV2D3X3H2_H2M8N32K16_M4               \
    "vle8.v           v7, (s4)            \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "add              s1, s1, t5          \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "add              s2, s2, t5          \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot       v16, v12, v0        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot       v24, v14, v0        \n\t" \
                                                \
    "smt.vmadot       v18, v12, v1        \n\t" \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "smt.vmadot       v26, v14, v1        \n\t" \
                                                \
    "smt.vmadot       v20, v12, v2        \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
    "smt.vmadot       v28, v14, v2        \n\t" \
                                                \
    "smt.vmadot       v22, v12, v3        \n\t" \
    "vle8.v           v2, (a3)            \n\t" \
    "addi             a3, a3, 8*16        \n\t" \
    "smt.vmadot       v30, v14, v3        \n\t" \
                                                \
    "smt.vmadot1      v16, v12, v4        \n\t" \
    "vle8.v           v3, (a4)            \n\t" \
    "addi             a4, a4, 8*16        \n\t" \
    "smt.vmadot1      v24, v14, v4        \n\t" \
                                                \
    "smt.vmadot1      v18, v12, v5        \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v14, v5        \n\t" \
                                                \
    "smt.vmadot1      v20, v12, v6        \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot1      v28, v14, v6        \n\t" \
                                                \
    "smt.vmadot1      v22, v12, v7        \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot1      v30, v14, v7        \n\t" \
                                                \
    "smt.vmadot2      v16, v12, v8        \n\t" \
    "vle8.v           v7, (s4)            \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot2      v24, v14, v8        \n\t" \
                                                \
    "smt.vmadot2      v18, v12, v9        \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "smt.vmadot2      v26, v14, v9        \n\t" \
                                                \
    "smt.vmadot2      v20, v12, v10       \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v28, v14, v10       \n\t" \
                                                \
    "smt.vmadot2      v22, v12, v11       \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v14, v11       \n\t"

#define CONV2D3X3H2_H2M8N32K16_E4               \
    "vle8.v           v7, (s4)            \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "add              s1, s1, t5          \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "add              s2, s2, t5          \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot       v16, v12, v0        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot       v24, v14, v0        \n\t" \
    "smt.vmadot       v18, v12, v1        \n\t" \
    "smt.vmadot       v26, v14, v1        \n\t" \
    "smt.vmadot       v20, v12, v2        \n\t" \
    "smt.vmadot       v28, v14, v2        \n\t" \
    "smt.vmadot       v22, v12, v3        \n\t" \
    "smt.vmadot       v30, v14, v3        \n\t" \
                                                \
    "smt.vmadot1      v16, v12, v4        \n\t" \
    "smt.vmadot1      v24, v14, v4        \n\t" \
    "smt.vmadot1      v18, v12, v5        \n\t" \
    "smt.vmadot1      v26, v14, v5        \n\t" \
    "smt.vmadot1      v20, v12, v6        \n\t" \
    "smt.vmadot1      v28, v14, v6        \n\t" \
    "smt.vmadot1      v22, v12, v7        \n\t" \
    "smt.vmadot1      v30, v14, v7        \n\t" \
                                                \
    "smt.vmadot2      v16, v12, v8        \n\t" \
    "smt.vmadot2      v24, v14, v8        \n\t" \
    "smt.vmadot2      v18, v12, v9        \n\t" \
    "smt.vmadot2      v26, v14, v9        \n\t" \
    "smt.vmadot2      v20, v12, v10       \n\t" \
    "smt.vmadot2      v28, v14, v10       \n\t" \
    "smt.vmadot2      v22, v12, v11       \n\t" \
    "smt.vmadot2      v30, v14, v11       \n\t"

#define CONV2D3X3H2_H2M8N32K16_T                \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "add              s1, s1, t5          \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "add              s2, s2, t5          \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot       v16, v0, v4         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot       v24, v2, v4         \n\t" \
    "smt.vmadot       v18, v0, v5         \n\t" \
    "smt.vmadot       v26, v2, v5         \n\t" \
    "smt.vmadot       v20, v0, v6         \n\t" \
    "smt.vmadot       v28, v2, v6         \n\t" \
    "smt.vmadot       v22, v0, v7         \n\t" \
    "smt.vmadot       v30, v2, v7         \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v8         \n\t" \
    "smt.vmadot1      v24, v2, v8         \n\t" \
    "smt.vmadot1      v18, v0, v9         \n\t" \
    "smt.vmadot1      v26, v2, v9         \n\t" \
    "smt.vmadot1      v20, v0, v10        \n\t" \
    "smt.vmadot1      v28, v2, v10        \n\t" \
    "smt.vmadot1      v22, v0, v11        \n\t" \
    "smt.vmadot1      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v12        \n\t" \
    "smt.vmadot2      v24, v2, v12        \n\t" \
    "smt.vmadot2      v18, v0, v13        \n\t" \
    "smt.vmadot2      v26, v2, v13        \n\t" \
    "smt.vmadot2      v20, v0, v14        \n\t" \
    "smt.vmadot2      v28, v2, v14        \n\t" \
    "smt.vmadot2      v22, v0, v15        \n\t" \
    "smt.vmadot2      v30, v2, v15        \n\t"

// for h1
#define PRELOAD_H1M8N32K16_P1                   \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
                                                \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
                                                \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
                                                \
    "vle8.v           v16, (s1)           \n\t" \
    "add              s1, s1, t5          \n\t" \
    "vle8.v           v17, (s2)           \n\t" \
    "add              s2, s2, t5          \n\t" \
    "vle8.v           v18, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
    "vle8.v           v19, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t"

#define PRELOAD_H1M8N32K16_P2                   \
    "vle8.v           v2, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "vle8.v           v3, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
                                                \
    "vle8.v           v20, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
    "vle8.v           v21, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "vle8.v           v22, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t"

#define CONV2D3X3H2_H1M8N32K16_M1               \
    "vle8.v           v4, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
                                                \
    "smt.vmadot       v24, v0, v8         \n\t" \
    "vle8.v           v23, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot       v26, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot       v28, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot       v30, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
                                                \
    "smt.vmadot1      v24, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "add              s1, s1, t5          \n\t" \
                                                \
    "smt.vmadot1      v28, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "add              s2, s2, t5          \n\t" \
    "smt.vmadot1      v30, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot2      v24, v0, v16        \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot2      v26, v0, v17        \n\t" \
    "vle8.v           v16, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot2      v28, v0, v18        \n\t" \
    "vle8.v           v17, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v0, v19        \n\t" \
    "vle8.v           v18, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t"

#define CONV2D3X3H2_H1M8N32K16_M2               \
    "vle8.v           v6, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "vle8.v           v7, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
                                                \
    "smt.vmadot       v24, v2, v20        \n\t" \
    "vle8.v           v19, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot       v26, v2, v21        \n\t" \
    "vle8.v           v20, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot       v28, v2, v22        \n\t" \
    "vle8.v           v21, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot       v30, v2, v23        \n\t" \
    "vle8.v           v22, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
                                                \
    "smt.vmadot1      v24, v2, v8         \n\t" \
    "vle8.v           v23, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "add              s1, s1, t5          \n\t" \
                                                \
    "smt.vmadot1      v28, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "add              s2, s2, t5          \n\t" \
    "smt.vmadot1      v30, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot2      v24, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot2      v26, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot2      v28, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t"

#define CONV2D3X3H2_H1M8N32K16_M3               \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
                                                \
    "smt.vmadot       v24, v4, v16        \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot       v26, v4, v17        \n\t" \
    "vle8.v           v16, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot       v28, v4, v18        \n\t" \
    "vle8.v           v17, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot       v30, v4, v19        \n\t" \
    "vle8.v           v18, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
                                                \
    "smt.vmadot1      v24, v4, v20        \n\t" \
    "vle8.v           v19, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v4, v21        \n\t" \
    "vle8.v           v20, (s1)           \n\t" \
    "add              s1, s1, t5          \n\t" \
                                                \
    "smt.vmadot1      v28, v4, v22        \n\t" \
    "vle8.v           v21, (s2)           \n\t" \
    "add              s2, s2, t5          \n\t" \
    "smt.vmadot1      v30, v4, v23        \n\t" \
    "vle8.v           v22, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot2      v24, v4, v8         \n\t" \
    "vle8.v           v23, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot2      v26, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot2      v28, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t"

#define CONV2D3X3H2_H1M8N32K16_M4               \
    "vle8.v           v2, (a1)            \n\t" \
    "addi             a1, a1, 8*16        \n\t" \
    "vle8.v           v3, (a2)            \n\t" \
    "addi             a2, a2, 8*16        \n\t" \
                                                \
    "smt.vmadot       v24, v6, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot       v28, v6, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
                                                \
    "smt.vmadot1      v24, v6, v16        \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v6, v17        \n\t" \
    "vle8.v           v16, (s1)           \n\t" \
    "add              s1, s1, t5          \n\t" \
                                                \
    "smt.vmadot1      v28, v6, v18        \n\t" \
    "vle8.v           v17, (s2)           \n\t" \
    "add              s2, s2, t5          \n\t" \
    "smt.vmadot1      v30, v6, v19        \n\t" \
    "vle8.v           v18, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot2      v24, v6, v20        \n\t" \
    "vle8.v           v19, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot2      v26, v6, v21        \n\t" \
    "vle8.v           v20, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot2      v28, v6, v22        \n\t" \
    "vle8.v           v21, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot2      v30, v6, v23        \n\t" \
    "vle8.v           v22, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t"

#define CONV2D3X3H2_H1M8N32K16_E3               \
    "smt.vmadot       v24, v4, v16        \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot       v26, v4, v17        \n\t" \
    "vle8.v           v16, (s1)           \n\t" \
    "addi             s1, s1, 8*16*4      \n\t" \
                                                \
    "smt.vmadot       v28, v4, v18        \n\t" \
    "vle8.v           v17, (s2)           \n\t" \
    "addi             s2, s2, 8*16*4      \n\t" \
    "smt.vmadot       v30, v4, v19        \n\t" \
    "vle8.v           v18, (s3)           \n\t" \
    "addi             s3, s3, 8*16*4      \n\t" \
                                                \
    "smt.vmadot1      v24, v4, v20        \n\t" \
    "vle8.v           v19, (s4)           \n\t" \
    "addi             s4, s4, 8*16*4      \n\t" \
    "smt.vmadot1      v26, v4, v21        \n\t" \
    "vle8.v           v20, (s1)           \n\t" \
    "add              s1, s1, t5          \n\t" \
                                                \
    "smt.vmadot1      v28, v4, v22        \n\t" \
    "vle8.v           v21, (s2)           \n\t" \
    "add              s2, s2, t5          \n\t" \
    "smt.vmadot1      v30, v4, v23        \n\t" \
    "vle8.v           v22, (s3)           \n\t" \
    "add              s3, s3, t5          \n\t" \
                                                \
    "smt.vmadot2      v24, v4, v8         \n\t" \
    "vle8.v           v23, (s4)           \n\t" \
    "add              s4, s4, t5          \n\t" \
    "smt.vmadot2      v26, v4, v9         \n\t" \
    "smt.vmadot2      v28, v4, v10        \n\t" \
    "smt.vmadot2      v30, v4, v11        \n\t"

#define CONV2D3X3H2_H1M8N32K16_E4               \
    "smt.vmadot       v24, v6, v12        \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
    "smt.vmadot       v28, v6, v14        \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot1      v24, v6, v16        \n\t" \
    "smt.vmadot1      v26, v6, v17        \n\t" \
    "smt.vmadot1      v28, v6, v18        \n\t" \
    "smt.vmadot1      v30, v6, v19        \n\t" \
                                                \
    "smt.vmadot2      v24, v6, v20        \n\t" \
    "smt.vmadot2      v26, v6, v21        \n\t" \
    "smt.vmadot2      v28, v6, v22        \n\t" \
    "smt.vmadot2      v30, v6, v23        \n\t"

#define CONV2D3X3H2_H1M8N32K16_T                \
    "smt.vmadot       v24, v0, v8         \n\t" \
    "smt.vmadot       v26, v0, v9         \n\t" \
    "smt.vmadot       v28, v0, v10        \n\t" \
    "smt.vmadot       v30, v0, v11        \n\t" \
                                                \
    "smt.vmadot1      v24, v0, v12        \n\t" \
    "smt.vmadot1      v26, v0, v13        \n\t" \
    "smt.vmadot1      v28, v0, v14        \n\t" \
    "smt.vmadot1      v30, v0, v15        \n\t" \
                                                \
    "smt.vmadot2      v24, v0, v16        \n\t" \
    "smt.vmadot2      v26, v0, v17        \n\t" \
    "smt.vmadot2      v28, v0, v18        \n\t" \
    "smt.vmadot2      v30, v0, v19        \n\t"

// direct_conv2d_quantize_channel 7x7h1

#define CONV2D7X7H1_16x32c16_PRELOAD                             \
    "vle8.v               v0, (a1)                         \n\t" \
    "addi                 a1, a1, 64                       \n\t" \
    "vle8.v               v1, (a2)                         \n\t" \
    "vle8.v               v3, (a3)                         \n\t" \
    "addi                 a3, a3, 64                       \n\t" \
                                                                 \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
                                                                 \
    "vle8.v               v2, (a2)                         \n\t" \
    "addi                 a2, a2, 64                       \n\t" \
                                                                 \
    "vle8.v               v8, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v9, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v10, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t"

#define CONV2D7X7H1_16x32c16_H1                                  \
                                                                 \
    "vle8.v               v11, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
                                                                 \
    "vle8.v               v4, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v5, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v6, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
                                                                 \
    "smt.vmadot           v16, v0, v12, i8                 \n\t" \
    "vle8.v               v7, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v1, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v18, v0, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot           v26, v1, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v20, v0, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot           v28, v1, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v22, v0, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot           v30, v1, v15, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v16, v0, v8, i8                  \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot1          v24, v2, v8, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v18, v0, v9, i8                  \n\t" \
    "vle8.v               v8, (a1)                         \n\t" \
    "add                  a1, a1, t3                       \n\t" \
    "smt.vmadot1          v26, v2, v9, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v20, v0, v10, i8                 \n\t" \
    "vle8.v               v9, (a2)                         \n\t" \
    "smt.vmadot1          v28, v2, v10, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v22, v0, v11, i8                 \n\t" \
    "vle8.v               v10, (a2)                        \n\t" \
    "add                  a2, a2, t3                       \n\t" \
    "smt.vmadot1          v30, v2, v11, i8                 \n\t" \
    "vslideup.vx          v9, v3, t5                       \n\t" \
    "vslideup.vx          v10, v3, t5                      \n\t" \
                                                                 \
    "smt.vmadot2          v16, v0, v4, i8                  \n\t" \
    "vle8.v               v11, (a3)                        \n\t" \
    "add                  a3, a3, t3                       \n\t" \
    "smt.vmadot2          v24, v2, v4, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v18, v0, v5, i8                  \n\t" \
    "vle8.v               v4, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot2          v26, v2, v5, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v20, v0, v6, i8                  \n\t" \
    "vle8.v               v5, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot2          v28, v2, v6, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v22, v0, v7, i8                  \n\t" \
    "vle8.v               v6, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot2          v30, v2, v7, i8                  \n\t" \
                                                                 \
    "smt.vmadot3          v16, v0, v12, i8                 \n\t" \
    "vle8.v               v7, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot3          v24, v2, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v18, v0, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot3          v26, v2, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v20, v0, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot3          v28, v2, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v22, v0, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot3          v30, v2, v15, i8                 \n\t" \
                                                                 \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "vle8.v               v0, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v1, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v2, (s3)                         \n\t" \
    "addi                 s3, s3,  8*16*4                  \n\t" \
                                                                 \
    "smt.vmadot           v16, v8, v4, i8                  \n\t" \
    "vle8.v               v3, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v9, v4, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v18, v8, v5, i8                  \n\t" \
    "vle8.v               v4, (a1)                         \n\t" \
    "add                  a1, a1, 64                       \n\t" \
    "smt.vmadot           v26, v9, v5, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v20, v8, v6, i8                  \n\t" \
    "vle8.v               v5, (a2)                         \n\t" \
    "smt.vmadot           v28, v9, v6, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v22, v8, v7, i8                  \n\t" \
    "vle8.v               v6, (a2)                         \n\t" \
    "add                  a2, a2, 64                       \n\t" \
    "smt.vmadot           v30, v9, v7, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v16, v8, v12, i8                 \n\t" \
    "vle8.v               v7, (a3)                         \n\t" \
    "add                  a3, a3, 64                       \n\t" \
    "smt.vmadot1          v24, v10, v12, i8                \n\t" \
                                                                 \
    "smt.vmadot1          v18, v8, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot1          v26, v10, v13, i8                \n\t" \
                                                                 \
    "smt.vmadot1          v20, v8, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot1          v28, v10, v14, i8                \n\t" \
                                                                 \
    "smt.vmadot1          v22, v8, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot1          v30, v10, v15, i8                \n\t" \
                                                                 \
    "smt.vmadot2          v16, v8, v0, i8                  \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot2          v24, v10, v0, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v18, v8, v1, i8                  \n\t" \
    "vle8.v               v0, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot2          v26, v10, v1, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v20, v8, v2, i8                  \n\t" \
    "vle8.v               v1, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot2          v28, v10, v2, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v22, v8, v3, i8                  \n\t" \
    "vle8.v               v2, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot2          v30, v10, v3, i8                 \n\t"

#define CONV2D7X7H1_16x32c16_H2                                  \
                                                                 \
    "vle8.v               v3, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
                                                                 \
    "vle8.v               v8, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v9, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v10, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
                                                                 \
    "smt.vmadot           v16, v4, v12, i8                 \n\t" \
    "vle8.v               v11, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v5, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v18, v4, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot           v26, v5, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v20, v4, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot           v28, v5, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v22, v4, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot           v30, v5, v15, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v16, v4, v0, i8                  \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot1          v24, v6, v0, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v18, v4, v1, i8                  \n\t" \
    "vle8.v               v0, (a1)                         \n\t" \
    "add                  a1, a1, t3                       \n\t" \
    "smt.vmadot1          v26, v6, v1, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v20, v4, v2, i8                  \n\t" \
    "vle8.v               v1, (a2)                         \n\t" \
    "smt.vmadot1          v28, v6, v2, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v22, v4, v3, i8                  \n\t" \
    "vle8.v               v2, (a2)                         \n\t" \
    "add                  a2, a2, t3                       \n\t" \
    "smt.vmadot1          v30, v6, v3, i8                  \n\t" \
    "vslideup.vx          v1, v7, t5                       \n\t" \
    "vslideup.vx          v2, v7, t5                       \n\t" \
                                                                 \
    "smt.vmadot2          v16, v4, v8, i8                  \n\t" \
    "vle8.v               v3, (a3)                         \n\t" \
    "add                  a3, a3, t3                       \n\t" \
    "smt.vmadot2          v24, v6, v8, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v18, v4, v9, i8                  \n\t" \
    "vle8.v               v8, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot2          v26, v6, v9, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v20, v4, v10, i8                 \n\t" \
    "vle8.v               v9, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot2          v28, v6, v10, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v22, v4, v11, i8                 \n\t" \
    "vle8.v               v10, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot2          v30, v6, v11, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v16, v4, v12, i8                 \n\t" \
    "vle8.v               v11, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot3          v24, v6, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v18, v4, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot3          v26, v6, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v20, v4, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot3          v28, v6, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v22, v4, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot3          v30, v6, v15, i8                 \n\t" \
                                                                 \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "vle8.v               v4, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v5, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v6, (s3)                         \n\t" \
    "addi                 s3, s3,  8*16*4                  \n\t" \
                                                                 \
    "smt.vmadot           v16, v0, v8, i8                  \n\t" \
    "vle8.v               v7, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v1, v8, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v18, v0, v9, i8                  \n\t" \
    "vle8.v               v8, (a1)                         \n\t" \
    "add                  a1, a1, 64                       \n\t" \
    "smt.vmadot           v26, v1, v9, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v20, v0, v10, i8                 \n\t" \
    "vle8.v               v9, (a2)                         \n\t" \
    "smt.vmadot           v28, v1, v10, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v22, v0, v11, i8                 \n\t" \
    "vle8.v               v10, (a2)                        \n\t" \
    "add                  a2, a2, 64                       \n\t" \
    "smt.vmadot           v30, v1, v11, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v16, v0, v12, i8                 \n\t" \
    "vle8.v               v11, (a3)                        \n\t" \
    "add                  a3, a3, 64                       \n\t" \
    "smt.vmadot1          v24, v2, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v18, v0, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot1          v26, v2, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v20, v0, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot1          v28, v2, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v22, v0, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot1          v30, v2, v15, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v16, v0, v4, i8                  \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot2          v24, v2, v4, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v18, v0, v5, i8                  \n\t" \
    "vle8.v               v4, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot2          v26, v2, v5, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v20, v0, v6, i8                  \n\t" \
    "vle8.v               v5, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot2          v28, v2, v6, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v22, v0, v7, i8                  \n\t" \
    "vle8.v               v6, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot2          v30, v2, v7, i8                  \n\t"

#define CONV2D7X7H1_16x32c16_H3                                  \
                                                                 \
    "vle8.v               v7, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
                                                                 \
    "vle8.v               v0, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v1, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v2, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
                                                                 \
    "smt.vmadot           v16, v8, v12, i8                 \n\t" \
    "vle8.v               v3, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v9, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v18, v8, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot           v26, v9, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v20, v8, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot           v28, v9, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v22, v8, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot           v30, v9, v15, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v16, v8, v4, i8                  \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot1          v24, v10, v4, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v18, v8, v5, i8                  \n\t" \
    "vle8.v               v4, (a1)                         \n\t" \
    "add                  a1, a1, t3                       \n\t" \
    "smt.vmadot1          v26, v10, v5, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v20, v8, v6, i8                  \n\t" \
    "vle8.v               v5, (a2)                         \n\t" \
    "smt.vmadot1          v28, v10, v6, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v22, v8, v7, i8                  \n\t" \
    "vle8.v               v6, (a2)                         \n\t" \
    "add                  a2, a2, t3                       \n\t" \
    "smt.vmadot1          v30, v10, v7, i8                 \n\t" \
    "vslideup.vx          v5, v11, t5                      \n\t" \
    "vslideup.vx          v6, v11, t5                      \n\t" \
                                                                 \
    "smt.vmadot2          v16, v8, v0, i8                  \n\t" \
    "vle8.v               v7, (a3)                         \n\t" \
    "add                  a3, a3, t3                       \n\t" \
    "smt.vmadot2          v24, v10, v0, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v18, v8, v1, i8                  \n\t" \
    "vle8.v               v0, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot2          v26, v10, v1, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v20, v8, v2, i8                  \n\t" \
    "vle8.v               v1, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot2          v28, v10, v2, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v22, v8, v3, i8                  \n\t" \
    "vle8.v               v2, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot2          v30, v10, v3, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v16, v8, v12, i8                 \n\t" \
    "vle8.v               v3, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot3          v24, v10, v12, i8                \n\t" \
                                                                 \
    "smt.vmadot3          v18, v8, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot3          v26, v10, v13, i8                \n\t" \
                                                                 \
    "smt.vmadot3          v20, v8, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot3          v28, v10, v14, i8                \n\t" \
                                                                 \
    "smt.vmadot3          v22, v8, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot3          v30, v10, v15, i8                \n\t" \
                                                                 \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "vle8.v               v8, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v9, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v10, (s3)                        \n\t" \
    "addi                 s3, s3,  8*16*4                  \n\t" \
                                                                 \
    "smt.vmadot           v16, v4, v0, i8                  \n\t" \
    "vle8.v               v11, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v5, v0, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v18, v4, v1, i8                  \n\t" \
    "vle8.v               v0, (a1)                         \n\t" \
    "add                  a1, a1, 64                       \n\t" \
    "smt.vmadot           v26, v5, v1, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v20, v4, v2, i8                  \n\t" \
    "vle8.v               v1, (a2)                         \n\t" \
    "smt.vmadot           v28, v5, v2, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v22, v4, v3, i8                  \n\t" \
    "vle8.v               v2, (a2)                         \n\t" \
    "add                  a2, a2, 64                       \n\t" \
    "smt.vmadot           v30, v5, v3, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v16, v4, v12, i8                 \n\t" \
    "vle8.v               v3, (a3)                         \n\t" \
    "add                  a3, a3, 64                       \n\t" \
    "smt.vmadot1          v24, v6, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v18, v4, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot1          v26, v6, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v20, v4, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot1          v28, v6, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v22, v4, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot1          v30, v6, v15, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v16, v4, v8, i8                  \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot2          v24, v6, v8, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v18, v4, v9, i8                  \n\t" \
    "vle8.v               v8, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot2          v26, v6, v9, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v20, v4, v10, i8                 \n\t" \
    "vle8.v               v9, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot2          v28, v6, v10, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v22, v4, v11, i8                 \n\t" \
    "vle8.v               v10, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot2          v30, v6, v11, i8                 \n\t"

#define CONV2D7X7H1_16x32c16_T1                                  \
                                                                 \
    "vle8.v               v11, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
                                                                 \
    "vle8.v               v4, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v5, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v6, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
                                                                 \
    "smt.vmadot           v16, v0, v12, i8                 \n\t" \
    "vle8.v               v7, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v1, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v18, v0, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot           v26, v1, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v20, v0, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot           v28, v1, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot           v22, v0, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot           v30, v1, v15, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v16, v0, v8, i8                  \n\t" \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot1          v24, v2, v8, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v18, v0, v9, i8                  \n\t" \
    "vle8.v               v8, (a1)                         \n\t" \
    "add                  a1, a1, t3                       \n\t" \
    "smt.vmadot1          v26, v2, v9, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v20, v0, v10, i8                 \n\t" \
    "vle8.v               v9, (a2)                         \n\t" \
    "smt.vmadot1          v28, v2, v10, i8                 \n\t" \
                                                                 \
    "smt.vmadot1          v22, v0, v11, i8                 \n\t" \
    "vle8.v               v10, (a2)                        \n\t" \
    "add                  a2, a2, t3                       \n\t" \
    "smt.vmadot1          v30, v2, v11, i8                 \n\t" \
    "vslideup.vx          v9, v3, t5                       \n\t" \
    "vslideup.vx          v10, v3, t5                      \n\t" \
                                                                 \
    "smt.vmadot2          v16, v0, v4, i8                  \n\t" \
    "vle8.v               v11, (a3)                        \n\t" \
    "add                  a3, a3, t3                       \n\t" \
    "smt.vmadot2          v24, v2, v4, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v18, v0, v5, i8                  \n\t" \
    "vle8.v               v4, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot2          v26, v2, v5, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v20, v0, v6, i8                  \n\t" \
    "vle8.v               v5, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot2          v28, v2, v6, i8                  \n\t" \
                                                                 \
    "smt.vmadot2          v22, v0, v7, i8                  \n\t" \
    "vle8.v               v6, (s3)                         \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot2          v30, v2, v7, i8                  \n\t" \
                                                                 \
    "smt.vmadot3          v16, v0, v12, i8                 \n\t" \
    "vle8.v               v7, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot3          v24, v2, v12, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v18, v0, v13, i8                 \n\t" \
    "vle8.v               v12, (s1)                        \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "smt.vmadot3          v26, v2, v13, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v20, v0, v14, i8                 \n\t" \
    "vle8.v               v13, (s2)                        \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "smt.vmadot3          v28, v2, v14, i8                 \n\t" \
                                                                 \
    "smt.vmadot3          v22, v0, v15, i8                 \n\t" \
    "vle8.v               v14, (s3)                        \n\t" \
    "addi                 s3, s3, 8*16*4                   \n\t" \
    "smt.vmadot3          v30, v2, v15, i8                 \n\t" \
                                                                 \
    "vle8.v               v15, (s4)                        \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "vle8.v               v0, (s1)                         \n\t" \
    "addi                 s1, s1, 8*16*4                   \n\t" \
    "vle8.v               v1, (s2)                         \n\t" \
    "addi                 s2, s2, 8*16*4                   \n\t" \
    "vle8.v               v2, (s3)                         \n\t" \
    "addi                 s3, s3,  8*16*4                  \n\t" \
                                                                 \
    "smt.vmadot           v16, v8, v4, i8                  \n\t" \
    "vle8.v               v3, (s4)                         \n\t" \
    "addi                 s4, s4, 8*16*4                   \n\t" \
    "smt.vmadot           v24, v9, v4, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v18, v8, v5, i8                  \n\t" \
    "smt.vmadot           v26, v9, v5, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v20, v8, v6, i8                  \n\t" \
    "smt.vmadot           v28, v9, v6, i8                  \n\t" \
                                                                 \
    "smt.vmadot           v22, v8, v7, i8                  \n\t" \
    "smt.vmadot           v30, v9, v7, i8                  \n\t" \
                                                                 \
    "smt.vmadot1          v16, v8, v12, i8                 \n\t" \
    "smt.vmadot1          v24, v10, v12, i8                \n\t" \
                                                                 \
    "smt.vmadot1          v18, v8, v13, i8                 \n\t" \
    "smt.vmadot1          v26, v10, v13, i8                \n\t" \
                                                                 \
    "smt.vmadot1          v20, v8, v14, i8                 \n\t" \
    "smt.vmadot1          v28, v10, v14, i8                \n\t" \
                                                                 \
    "smt.vmadot1          v22, v8, v15, i8                 \n\t" \
    "smt.vmadot1          v30, v10, v15, i8                \n\t" \
                                                                 \
    "smt.vmadot2          v16, v8, v0, i8                  \n\t" \
    "smt.vmadot2          v24, v10, v0, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v18, v8, v1, i8                  \n\t" \
    "smt.vmadot2          v26, v10, v1, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v20, v8, v2, i8                  \n\t" \
    "smt.vmadot2          v28, v10, v2, i8                 \n\t" \
                                                                 \
    "smt.vmadot2          v22, v8, v3, i8                  \n\t" \
    "smt.vmadot2          v30, v10, v3, i8                 \n\t"

#endif
