// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef DIRECT2D_QUANTIZE_CHANNEL_X8X8_S1_IME1
#define DIRECT2D_QUANTIZE_CHANNEL_X8X8_S1_IME1

#define CONV1x3_8x16c8_PRELOAD                  \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t"

#define CONV1x3_8x16c8s3_M1                     \
    "vle8.v           v4, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v7, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vmv.v.v          v6, v5              \n\t" \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v11        \n\t"

#define CONV1x3_8x16c8s3_M2                     \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t"

#define CONV1x3_8x16c8s3_E2                     \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t"

#define CONV1x3_8x16c8s3_T1                     \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "vle8.v           v7, (s4)            \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "smt.vmadot       v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "smt.vmadot       v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "smt.vmadot       v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "smt.vmadot       v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v4         \n\t" \
    "smt.vmadot2      v24, v2, v4         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v5         \n\t" \
    "smt.vmadot2      v26, v2, v5         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v6         \n\t" \
    "smt.vmadot2      v28, v2, v6         \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v7         \n\t" \
    "smt.vmadot2      v30, v2, v7         \n\t"

// conv1x5

#define CONV1x5_8x16c8_PRELOAD                  \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t"

#define CONV1x5_8x16c8s3_M1                     \
    "vle8.v           v4, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v7, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vmv.v.v          v6, v5              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot       v16, v1, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v3, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v1, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v3, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v1, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v3, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v1, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v3, v11        \n\t"

#define CONV1x5_8x16c8s3_M2                     \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot       v16, v5, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v7, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v5, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v7, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v5, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v7, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v5, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v7, v15        \n\t"

#define CONV1x5_8x16c8s3_E2                     \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v4, v9         \n\t" \
    "smt.vmadot3      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v4, v10        \n\t" \
    "smt.vmadot3      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v4, v11        \n\t" \
    "smt.vmadot3      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot       v16, v5, v12        \n\t" \
    "smt.vmadot       v24, v7, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v5, v13        \n\t" \
    "smt.vmadot       v26, v7, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v5, v14        \n\t" \
    "smt.vmadot       v28, v7, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v5, v15        \n\t" \
    "smt.vmadot       v30, v7, v15        \n\t"

#define CONV1x5_8x16c8s3_T1                     \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v7, (s4)            \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v4         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v4         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v5         \n\t" \
    "smt.vmadot2      v26, v2, v5         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v6         \n\t" \
    "smt.vmadot2      v28, v2, v6         \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v7         \n\t" \
    "smt.vmadot2      v30, v2, v7         \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v8         \n\t" \
    "smt.vmadot3      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v9         \n\t" \
    "smt.vmadot3      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v10        \n\t" \
    "smt.vmadot3      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v11        \n\t" \
    "smt.vmadot3      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot       v16, v1, v12        \n\t" \
    "smt.vmadot       v24, v3, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v1, v13        \n\t" \
    "smt.vmadot       v26, v3, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v1, v14        \n\t" \
    "smt.vmadot       v28, v3, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v1, v15        \n\t" \
    "smt.vmadot       v30, v3, v15        \n\t"

// conv2d1x7

#define CONV1x7_8x16c8_PRELOAD                  \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v1, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v3, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t"

#define CONV1x7_8x16c8s3_M1                     \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "vmv.v.v          v4, v3              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v2, v15        \n\t" \
                                                \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v1, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v7, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "smt.vmadot       v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v3, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v3, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v3, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v3, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v4, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v4, v11        \n\t"

#define CONV1x7_8x16c8s3_M2                     \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "vmv.v.v          v6, v1              \n\t" \
    "vmv.v.v          v4, v7              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v6, v11        \n\t" \
                                                \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v1, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v3, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "smt.vmadot       v16, v6, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v7, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v6, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v7, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v6, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v7, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v6, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v7, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v6, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v6, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v6, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v6, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v4, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v6, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v6, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v6, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v6, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v4, v15        \n\t"

#define CONV1x7_8x16c8s3_E2                     \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "vmv.v.v          v6, v1              \n\t" \
    "vmv.v.v          v4, v7              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot       v16, v6, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v7, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v6, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v7, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v6, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v7, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v6, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v7, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v6, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v6, v9         \n\t" \
    "smt.vmadot1      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v6, v10        \n\t" \
    "smt.vmadot1      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v6, v11        \n\t" \
    "smt.vmadot1      v30, v4, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v6, v12        \n\t" \
    "smt.vmadot2      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v6, v13        \n\t" \
    "smt.vmadot2      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v6, v14        \n\t" \
    "smt.vmadot2      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v6, v15        \n\t" \
    "smt.vmadot2      v30, v4, v15        \n\t"

#define CONV1x7_8x16c8s3_T1                     \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "vmv.v.v          v4, v3              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot       v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v3, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v3, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v3, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v3, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v2, v13        \n\t" \
    "smt.vmadot1      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v2, v14        \n\t" \
    "smt.vmadot1      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v2, v15        \n\t" \
    "smt.vmadot1      v30, v4, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v2, v8         \n\t" \
    "smt.vmadot2      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v2, v9         \n\t" \
    "smt.vmadot2      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v10        \n\t" \
    "smt.vmadot2      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v2, v11        \n\t" \
    "smt.vmadot2      v30, v4, v11        \n\t"

// conv2d1x11

#define CONV1x11_8x16c8_PRELOAD                 \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v1, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v3, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
    "vle8.v           v7, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t"

#define CONV1x11_8x16c8s3_M1                    \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "vmv.v.v          v4, v3              \n\t" \
    "vmv.v.v          v6, v5              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v2, v15        \n\t" \
                                                \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v1, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
                                                \
    "smt.vmadot       v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v3, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v3, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v3, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v3, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v4, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v4, v11        \n\t" \
                                                \
    "smt.vmadot3      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot3      v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot3      v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot3      v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v4, v15        \n\t" \
                                                \
    "vle8.v           v3, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "smt.vmadot       v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v5, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v5, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v5, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v5, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v11        \n\t" \
                                                \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
    "vle8.v           v7, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t"

#define CONV1x11_8x16c8s3_M2                    \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "vmv.v.v          v4, v3              \n\t" \
    "vmv.v.v          v6, v5              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v2, v11        \n\t" \
                                                \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
    "vle8.v           v1, (a1)            \n\t" \
    "addi             a1, a1, 4*8*1       \n\t" \
                                                \
    "smt.vmadot       v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v3, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v3, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v3, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v3, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v4, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v4, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v4, v11        \n\t" \
                                                \
    "vle8.v           v3, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
                                                \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v5, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v5, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v5, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v5, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t" \
                                                \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*1       \n\t" \
    "vle8.v           v7, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t"

#define CONV1x11_8x16c8s3_E2                    \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "vmv.v.v          v4, v3              \n\t" \
    "vmv.v.v          v6, v5              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot       v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v3, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v3, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v3, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v3, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v4, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v4, v15        \n\t" \
                                                \
    "smt.vmadot3      v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot3      v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot3      v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot3      v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v4, v11        \n\t" \
                                                \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v5, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v5, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v5, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v5, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t"

#define CONV1x11_8x16c8s3_T1                    \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "vmv.v.v          v4, v3              \n\t" \
    "vmv.v.v          v6, v5              \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v1, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v1, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v1, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v1, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot3      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot3      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot3      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot3      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot       v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v3, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v3, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v3, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v3, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v4, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v2, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v4, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v2, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v4, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v4, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v2, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v4, v11        \n\t" \
                                                \
    "smt.vmadot3      v16, v2, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot3      v24, v4, v12        \n\t" \
                                                \
    "smt.vmadot3      v18, v2, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot3      v26, v4, v13        \n\t" \
                                                \
    "smt.vmadot3      v20, v2, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot3      v28, v4, v14        \n\t" \
                                                \
    "smt.vmadot3      v22, v2, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot3      v30, v4, v15        \n\t" \
                                                \
    "smt.vmadot       v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v5, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot       v26, v5, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot       v28, v5, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot       v30, v5, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot1      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v13        \n\t" \
    "smt.vmadot1      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v14        \n\t" \
    "smt.vmadot1      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v15        \n\t" \
    "smt.vmadot1      v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v8         \n\t" \
    "smt.vmadot2      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v9         \n\t" \
    "smt.vmadot2      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v10        \n\t" \
    "smt.vmadot2      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v11        \n\t" \
    "smt.vmadot2      v30, v6, v11        \n\t"

// conv3x3m8n8

#define CONV3x3_8x8x2c8_PRELOAD                 \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vle8.v           v10, (s1)           \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
                                                \
    "vle8.v           v4, (a4)            \n\t" \
    "addi             a4, a4, 4*8*2       \n\t" \
    "vle8.v           v5, (a5)            \n\t" \
    "addi             a5, a5, 4*8*2       \n\t" \
                                                \
    "vle8.v           v11, (s2)           \n\t" \
    "addi             s2, s2, 4*8*2       \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*2       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t"

#define CONV3x3_8x8x2c8_M1                      \
    "smt.vmadot       v16, v0, v10        \n\t" \
    "vle8.v           v7, (a6)            \n\t" \
    "addi             a6, a6, 4*8*2       \n\t" \
    "vmv.v.v          v6, v5              \n\t" \
    "smt.vmadot       v20, v1, v10        \n\t" \
                                                \
    "smt.vmadot       v24, v4, v10        \n\t" \
    "vle8.v           v14, (s1)           \n\t" \
    "addi             s1, s1, 7*8*8       \n\t" \
    "smt.vmadot       v28, v5, v10        \n\t" \
                                                \
    "smt.vmadot       v18, v0, v11        \n\t" \
    "vle8.v           v15, (s2)           \n\t" \
    "addi             s2, s2, 7*8*8       \n\t" \
    "smt.vmadot       v22, v1, v11        \n\t" \
                                                \
    "smt.vmadot       v26, v4, v11        \n\t" \
    "vle8.v           v8, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "smt.vmadot       v30, v5, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v9, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "smt.vmadot1      v20, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v24, v4, v12        \n\t" \
    "vle8.v           v10, (a4)           \n\t" \
    "addi             a4, a4, 4*8*2       \n\t" \
    "smt.vmadot1      v28, v6, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v11, (a5)           \n\t" \
    "addi             a5, a5, 4*8*2       \n\t" \
    "smt.vmadot1      v22, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v26, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "smt.vmadot1      v30, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*2       \n\t" \
    "smt.vmadot2      v18, v0, v15        \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v14        \n\t" \
    "vle8.v           v1, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
    "vmv.v.v          v0, v9              \n\t" \
    "smt.vmadot2      v22, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v24, v4, v14        \n\t" \
    "vle8.v           v2, (s1)            \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "smt.vmadot2      v26, v4, v15        \n\t" \
                                                \
    "smt.vmadot2      v28, v6, v14        \n\t" \
    "vle8.v           v3, (s2)            \n\t" \
    "addi             s2, s2, 4*8*2       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t"

#define CONV3x3_8x8x2c8_M2                      \
    "smt.vmadot       v16, v8, v12        \n\t" \
    "vle8.v           v5, (a6)            \n\t" \
    "addi             a6, a6, 4*8*2       \n\t" \
    "vmv.v.v          v4, v11             \n\t" \
    "smt.vmadot       v20, v9, v12        \n\t" \
                                                \
    "smt.vmadot       v24, v10, v12       \n\t" \
    "vle8.v           v6, (s1)            \n\t" \
    "addi             s1, s1, 7*8*8       \n\t" \
    "smt.vmadot       v28, v11, v12       \n\t" \
                                                \
    "smt.vmadot       v18, v8, v13        \n\t" \
    "vle8.v           v7, (s2)            \n\t" \
    "addi             s2, s2, 7*8*8       \n\t" \
    "smt.vmadot       v22, v9, v13        \n\t" \
                                                \
    "smt.vmadot       v26, v10, v13       \n\t" \
    "vle8.v           v14, (a1)           \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "smt.vmadot       v30, v11, v13       \n\t" \
                                                \
    "smt.vmadot1      v16, v8, v2         \n\t" \
    "vle8.v           v15, (a2)           \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "smt.vmadot1      v20, v0, v2         \n\t" \
                                                \
    "smt.vmadot1      v24, v10, v2        \n\t" \
    "vle8.v           v12, (a4)           \n\t" \
    "addi             a4, a4, 4*8*2       \n\t" \
    "smt.vmadot1      v28, v4,v2          \n\t" \
                                                \
    "smt.vmadot1      v18, v8, v3         \n\t" \
    "vle8.v           v13, (a5)           \n\t" \
    "addi             a5, a5, 4*8*2       \n\t" \
    "smt.vmadot1      v22, v0, v3         \n\t" \
                                                \
    "smt.vmadot1      v26, v10, v3        \n\t" \
    "vle8.v           v2, (s1)            \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "smt.vmadot1      v30, v4, v3         \n\t" \
                                                \
    "smt.vmadot2      v16, v8, v6         \n\t" \
    "vle8.v           v3, (s2)            \n\t" \
    "addi             s2, s2, 4*8*2       \n\t" \
    "smt.vmadot2      v18, v8, v7         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v6         \n\t" \
    "vle8.v           v9, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
    "vmv.v.v          v8, v15             \n\t" \
    "smt.vmadot2      v22, v0, v7         \n\t" \
                                                \
    "smt.vmadot2      v24, v10, v6        \n\t" \
    "smt.vmadot2      v26, v10, v7        \n\t" \
                                                \
    "smt.vmadot2      v28, v4, v6         \n\t" \
    "smt.vmadot2      v30, v4, v7         \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 4*8*2       \n\t"

#define CONV3x3_8x8x2c8_M3                      \
    "smt.vmadot       v16, v14, v2        \n\t" \
    "vle8.v           v11, (a6)           \n\t" \
    "addi             a6, a6, 4*8*2       \n\t" \
    "vmv.v.v          v10, v13            \n\t" \
    "smt.vmadot       v20, v15, v2        \n\t" \
                                                \
    "smt.vmadot       v24, v12, v2        \n\t" \
    "vle8.v           v0, (s1)            \n\t" \
    "addi             s1, s1, 7*8*8       \n\t" \
    "smt.vmadot       v28, v13, v2        \n\t" \
                                                \
    "smt.vmadot       v18, v14, v3        \n\t" \
    "vle8.v           v1, (s2)            \n\t" \
    "addi             s2, s2, 7*8*8       \n\t" \
    "smt.vmadot       v22, v15, v3        \n\t" \
                                                \
    "smt.vmadot       v26, v12, v3        \n\t" \
    "vle8.v           v6, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "smt.vmadot       v30, v13, v3        \n\t" \
                                                \
    "smt.vmadot1      v16, v14, v4        \n\t" \
    "vle8.v           v7, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "smt.vmadot1      v20, v8, v4         \n\t" \
                                                \
    "smt.vmadot1      v24, v12, v4        \n\t" \
    "vle8.v           v2, (a4)            \n\t" \
    "addi             a4, a4, 4*8*2       \n\t" \
    "smt.vmadot1      v28, v10, v4        \n\t" \
                                                \
    "smt.vmadot1      v18, v14, v5        \n\t" \
    "vle8.v           v3, (a5)            \n\t" \
    "addi             a5, a5, 4*8*2       \n\t" \
    "smt.vmadot1      v22, v8, v5         \n\t" \
                                                \
    "smt.vmadot1      v26, v12, v5        \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "smt.vmadot1      v30, v10, v5        \n\t" \
                                                \
    "smt.vmadot2      v16, v14, v0        \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 4*8*2       \n\t" \
    "smt.vmadot2      v18, v14, v1        \n\t" \
                                                \
    "smt.vmadot2      v20, v8, v0         \n\t" \
    "vle8.v           v15, (a3)           \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
    "vmv.v.v          v14, v7             \n\t" \
    "smt.vmadot2      v22, v8, v1         \n\t" \
                                                \
    "smt.vmadot2      v24, v12, v0        \n\t" \
    "smt.vmadot2      v26, v12, v1        \n\t" \
                                                \
    "smt.vmadot2      v28, v10, v0        \n\t" \
    "smt.vmadot2      v30, v10, v1        \n\t" \
    "vle8.v           v10, (s1)           \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "vle8.v           v11, (s2)           \n\t" \
    "addi             s2, s2, 4*8*2       \n\t"

#define CONV3x3_8x8x2c8_M4                      \
    "smt.vmadot       v16, v6, v4         \n\t" \
    "vle8.v           v13, (a6)           \n\t" \
    "addi             a6, a6, 4*8*2       \n\t" \
    "vmv.v.v          v12, v3             \n\t" \
    "smt.vmadot       v20, v7, v4         \n\t" \
                                                \
    "smt.vmadot       v24, v2, v4         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 7*8*8       \n\t" \
    "smt.vmadot       v28, v3, v4         \n\t" \
                                                \
    "smt.vmadot       v18, v6, v5         \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 7*8*8       \n\t" \
    "smt.vmadot       v22, v7, v5         \n\t" \
                                                \
    "smt.vmadot       v26, v2, v5         \n\t" \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "smt.vmadot       v30, v3, v5         \n\t" \
                                                \
    "smt.vmadot1      v16, v6, v10        \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "smt.vmadot1      v20, v14, v10       \n\t" \
                                                \
    "smt.vmadot1      v24, v2, v10        \n\t" \
    "vle8.v           v4, (a4)            \n\t" \
    "addi             a4, a4, 4*8*2       \n\t" \
    "smt.vmadot1      v28, v12, v10       \n\t" \
                                                \
    "smt.vmadot1      v18, v6, v11        \n\t" \
    "vle8.v           v5, (a5)            \n\t" \
    "addi             a5, a5, 4*8*2       \n\t" \
    "smt.vmadot1      v22, v14, v11       \n\t" \
                                                \
    "smt.vmadot1      v26, v2, v11        \n\t" \
    "vle8.v           v10, (s1)           \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "smt.vmadot1      v30, v12, v11       \n\t" \
                                                \
    "smt.vmadot2      v16, v6, v8         \n\t" \
    "vle8.v           v11, (s2)           \n\t" \
    "addi             s2, s2, 4*8*2       \n\t" \
    "smt.vmadot2      v18, v6, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v14, v8        \n\t" \
    "smt.vmadot2      v22, v14, v9        \n\t" \
                                                \
    "smt.vmadot2      v24, v2, v8         \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v28, v12, v8        \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
    "vmv.v.v          v2, v1              \n\t" \
    "smt.vmadot2      v30, v12, v9        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*2       \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*2       \n\t"

#define CONV3x3_8x8x2c8_E4                      \
    "smt.vmadot       v16, v6, v4         \n\t" \
    "vle8.v           v13, (a6)           \n\t" \
    "addi             a6, a6, 4*8*2       \n\t" \
    "vmv.v.v          v12, v3             \n\t" \
    "smt.vmadot       v20, v7, v4         \n\t" \
                                                \
    "smt.vmadot       v24, v2, v4         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 7*8*8       \n\t" \
    "smt.vmadot       v28, v3, v4         \n\t" \
                                                \
    "smt.vmadot       v18, v6, v5         \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 7*8*8       \n\t" \
    "smt.vmadot       v22, v7, v5         \n\t" \
                                                \
    "smt.vmadot       v26, v2, v5         \n\t" \
    "smt.vmadot       v30, v3, v5         \n\t" \
                                                \
    "smt.vmadot1      v16, v6, v10        \n\t" \
    "smt.vmadot1      v20, v14, v10       \n\t" \
                                                \
    "smt.vmadot1      v24, v2, v10        \n\t" \
    "smt.vmadot1      v28, v12, v10       \n\t" \
                                                \
    "smt.vmadot1      v18, v6, v11        \n\t" \
    "smt.vmadot1      v22, v14, v11       \n\t" \
                                                \
    "smt.vmadot1      v26, v2, v11        \n\t" \
    "smt.vmadot1      v30, v12, v11       \n\t" \
                                                \
    "smt.vmadot2      v16, v6, v8         \n\t" \
    "smt.vmadot2      v18, v6, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v14, v8        \n\t" \
    "smt.vmadot2      v22, v14, v9        \n\t" \
                                                \
    "smt.vmadot2      v24, v2, v8         \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v28, v12, v8        \n\t" \
    "smt.vmadot2      v30, v12, v9        \n\t"

#define CONV3x3_8x8x2c8_T1                      \
    "smt.vmadot       v16, v0, v10        \n\t" \
    "vle8.v           v7, (a6)            \n\t" \
    "addi             a6, a6, 4*8*2       \n\t" \
    "vmv.v.v          v6, v5              \n\t" \
    "smt.vmadot       v20, v1, v10        \n\t" \
                                                \
    "smt.vmadot       v24, v4, v10        \n\t" \
    "vle8.v           v14, (s1)           \n\t" \
    "addi             s1, s1, 7*8*8       \n\t" \
    "smt.vmadot       v28, v5, v10        \n\t" \
                                                \
    "smt.vmadot       v18, v0, v11        \n\t" \
    "vle8.v           v15, (s2)           \n\t" \
    "addi             s2, s2, 7*8*8       \n\t" \
    "smt.vmadot       v22, v1, v11        \n\t" \
                                                \
    "smt.vmadot       v26, v4, v11        \n\t" \
    "smt.vmadot       v30, v5, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "smt.vmadot1      v20, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v24, v4, v12        \n\t" \
    "smt.vmadot1      v28, v6, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "smt.vmadot1      v22, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v26, v4, v13        \n\t" \
    "smt.vmadot1      v30, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v14        \n\t" \
    "smt.vmadot2      v18, v0, v15        \n\t" \
                                                \
    "smt.vmadot2      v20, v2, v14        \n\t" \
    "smt.vmadot2      v22, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v24, v4, v14        \n\t" \
    "smt.vmadot2      v26, v4, v15        \n\t" \
                                                \
    "smt.vmadot2      v28, v6, v14        \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t"

// conv2d3x3m16n4

#define CONV3x3_16x4c8s3_PRELOAD_T              \
    "vle8.v           v16, (a1)           \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v18, (a2)           \n\t" \
    "vle8.v           v20, (a3)           \n\t" \
    "vle8.v           v22, (a4)           \n\t" \
                                                \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 4*8*9       \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 4*8*9       \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 4*8*9       \n\t" \
                                                \
    "vle8.v           v17, (a2)           \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
    "vle8.v           v19, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "vle8.v           v21, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "vle8.v           v23, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t"

#define CONV3x3_16x4c8s3_PRELOAD                \
    "vle8.v           v8, (a1)            \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v10, (a2)           \n\t" \
    "vle8.v           v12, (a3)           \n\t" \
    "vle8.v           v14, (a4)           \n\t" \
                                                \
    "vle8.v           v1, (s1)            \n\t" \
    "addi             s1, s1, 4*8*9       \n\t" \
    "vle8.v           v2, (s2)            \n\t" \
    "addi             s2, s2, 4*8*9       \n\t" \
    "vle8.v           v3, (s3)            \n\t" \
    "addi             s3, s3, 4*8*9       \n\t" \
                                                \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 4*8*9       \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 4*8*9       \n\t" \
                                                \
    "vle8.v           v9, (a2)            \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
    "vle8.v           v11, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "vle8.v           v13, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "vle8.v           v15, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t"

#define CONV3x3_16x4c8s3_M1                     \
    "vle8.v           v16, (a1)           \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v18, (a2)           \n\t" \
    "vle8.v           v20, (a3)           \n\t" \
    "vle8.v           v22, (a4)           \n\t" \
                                                \
    "vle8.v           v17, (a2)           \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
                                                \
    "smt.vmadot       v24, v8, v1         \n\t" \
    "vle8.v           v19, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "smt.vmadot       v26, v10, v1        \n\t" \
                                                \
    "smt.vmadot       v28, v12, v1        \n\t" \
    "vle8.v           v21, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "smt.vmadot       v30, v14, v1        \n\t" \
                                                \
    "smt.vmadot1      v24, v8, v2         \n\t" \
    "vle8.v           v23, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v10, v2        \n\t" \
                                                \
    "smt.vmadot1      v28, v12, v2        \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 4*8*9       \n\t" \
    "smt.vmadot1      v30, v14, v2        \n\t" \
                                                \
    "smt.vmadot2      v24, v8, v3         \n\t" \
    "vle8.v           v1, (s1)            \n\t" \
    "addi             s1, s1, 4*8*9       \n\t" \
    "smt.vmadot2      v26, v10, v3        \n\t" \
                                                \
    "smt.vmadot2      v28, v12, v3        \n\t" \
    "vle8.v           v2, (s2)            \n\t" \
    "addi             s2, s2, 4*8*9       \n\t" \
    "smt.vmadot2      v30, v14, v3        \n\t"

#define CONV3x3_16x4c8s3_M2                     \
    "vle8.v           v8, (a1)            \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v10, (a2)           \n\t" \
    "vle8.v           v12, (a3)           \n\t" \
    "vle8.v           v14, (a4)           \n\t" \
                                                \
    "vle8.v           v9, (a2)            \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
                                                \
    "smt.vmadot       v24, v16, v4        \n\t" \
    "vle8.v           v11, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "smt.vmadot       v26, v18, v4        \n\t" \
                                                \
    "smt.vmadot       v28, v20, v4        \n\t" \
    "vle8.v           v13, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "smt.vmadot       v30, v22, v4        \n\t" \
                                                \
    "smt.vmadot1      v24, v16, v5        \n\t" \
    "vle8.v           v15, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v18, v5        \n\t" \
                                                \
    "smt.vmadot1      v28, v20, v5        \n\t" \
    "vle8.v           v3, (s3)            \n\t" \
    "addi             s3, s3, 4*8*9       \n\t" \
    "smt.vmadot1      v30, v22, v5        \n\t" \
                                                \
    "smt.vmadot2      v24, v16, v6        \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 4*8*9       \n\t" \
    "smt.vmadot2      v26, v18, v6        \n\t" \
                                                \
    "smt.vmadot2      v28, v20, v6        \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 4*8*9       \n\t" \
    "smt.vmadot2      v30, v22, v6        \n\t"

#define CONV3x3_16x4c8s3_E1                     \
    "vle8.v           v16, (a1)           \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v18, (a2)           \n\t" \
    "vle8.v           v20, (a3)           \n\t" \
    "vle8.v           v22, (a4)           \n\t" \
                                                \
    "vle8.v           v17, (a2)           \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
                                                \
    "smt.vmadot       v24, v8, v1         \n\t" \
    "vle8.v           v19, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "smt.vmadot       v26, v10, v1        \n\t" \
                                                \
    "smt.vmadot       v28, v12, v1        \n\t" \
    "vle8.v           v21, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "smt.vmadot       v30, v14, v1        \n\t" \
                                                \
    "smt.vmadot1      v24, v8, v2         \n\t" \
    "vle8.v           v23, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v10, v2        \n\t" \
                                                \
    "smt.vmadot1      v28, v12, v2        \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 4*8*9       \n\t" \
    "smt.vmadot1      v30, v14, v2        \n\t" \
                                                \
    "smt.vmadot2      v24, v8, v3         \n\t" \
    "smt.vmadot2      v26, v10, v3        \n\t" \
                                                \
    "smt.vmadot2      v28, v12, v3        \n\t" \
    "smt.vmadot2      v30, v14, v3        \n\t"

#define CONV3x3_16x4c8s3_E2                     \
    "smt.vmadot       v24, v16, v4        \n\t" \
    "smt.vmadot       v26, v18, v4        \n\t" \
                                                \
    "smt.vmadot       v28, v20, v4        \n\t" \
    "smt.vmadot       v30, v22, v4        \n\t" \
                                                \
    "smt.vmadot1      v24, v16, v5        \n\t" \
    "smt.vmadot1      v26, v18, v5        \n\t" \
                                                \
    "smt.vmadot1      v28, v20, v5        \n\t" \
    "smt.vmadot1      v30, v22, v5        \n\t" \
                                                \
    "smt.vmadot2      v24, v16, v6        \n\t" \
    "smt.vmadot2      v26, v18, v6        \n\t" \
                                                \
    "smt.vmadot2      v28, v20, v6        \n\t" \
    "smt.vmadot2      v30, v22, v6        \n\t"

// conv2d3x3m16n8
#define CONV3x3_16x8c8s3_PRELOAD_T              \
    "vle8.v           v8, (a1)            \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v10, (a2)           \n\t" \
    "vle8.v           v12, (a3)           \n\t" \
    "vle8.v           v14, (a4)           \n\t" \
                                                \
    "vle8.v           v0, (s1)            \n\t" \
    "addi             s1, s1, 4*8*2*9     \n\t" \
    "vle8.v           v1, (s2)            \n\t" \
    "addi             s2, s2, 4*8*2*9     \n\t" \
    "vle8.v           v2, (s3)            \n\t" \
    "addi             s3, s3, 4*8*2*9     \n\t" \
    "vle8.v           v3, (s4)            \n\t" \
    "addi             s4, s4, 4*8*2*9     \n\t" \
    "vle8.v           v4, (s5)            \n\t" \
    "addi             s5, s5, 4*8*2*9     \n\t" \
    "vle8.v           v5, (s6)            \n\t" \
    "addi             s6, s6, 4*8*2*9     \n\t" \
                                                \
    "vle8.v           v9, (a2)            \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
    "vle8.v           v11, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "vle8.v           v13, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "vle8.v           v15, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t"

#define CONV3x3_16x8c8s3_PRELOAD                \
    "vle8.v           v0, (s1)            \n\t" \
    "addi             s1, s1, 4*8*2*9     \n\t" \
    "vle8.v           v1, (s2)            \n\t" \
    "addi             s2, s2, 4*8*2*9     \n\t" \
    "vle8.v           v2, (s3)            \n\t" \
    "addi             s3, s3, 4*8*2*9     \n\t" \
    "vle8.v           v3, (s4)            \n\t" \
    "addi             s4, s4, 4*8*2*9     \n\t" \
    "vle8.v           v4, (s5)            \n\t" \
    "addi             s5, s5, 4*8*2*9     \n\t"

#define CONV3x3_16x8c8s3_M1                     \
    "vle8.v           v8, (a1)            \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v10, (a2)           \n\t" \
    "vle8.v           v12, (a3)           \n\t" \
    "vle8.v           v14, (a4)           \n\t" \
                                                \
    "vle8.v           v9, (a2)            \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
    "vle8.v           v11, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "vle8.v           v13, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "vle8.v           v15, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t" \
                                                \
    "smt.vmadot       v16, v8, v0         \n\t" \
    "vle8.v           v5, (s6)            \n\t" \
    "addi             s6, s6, 4*8*2*9     \n\t" \
    "smt.vmadot       v20, v10, v0        \n\t" \
    "smt.vmadot       v24, v12, v0        \n\t" \
    "smt.vmadot       v28, v14, v0        \n\t" \
                                                \
    "smt.vmadot       v18, v8, v1         \n\t" \
    "smt.vmadot       v22, v10, v1        \n\t" \
    "smt.vmadot       v26, v12, v1        \n\t" \
    "smt.vmadot       v30, v14, v1        \n\t" \
                                                \
    "smt.vmadot1      v16, v8, v2         \n\t" \
    "smt.vmadot1      v20, v10, v2        \n\t" \
    "smt.vmadot1      v24, v12, v2        \n\t" \
    "smt.vmadot1      v28, v14, v2        \n\t" \
                                                \
    "smt.vmadot1      v18, v8, v3         \n\t" \
    "smt.vmadot1      v22, v10, v3        \n\t" \
                                                \
    "smt.vmadot1      v26, v12, v3        \n\t" \
    "vle8.v           v0, (s1)            \n\t" \
    "addi             s1, s1, 4*8*2*9     \n\t" \
    "smt.vmadot1      v30, v14, v3        \n\t" \
                                                \
    "smt.vmadot2      v16, v8, v4         \n\t" \
    "vle8.v           v1, (s2)            \n\t" \
    "addi             s2, s2, 4*8*2*9     \n\t" \
    "smt.vmadot2      v20, v10, v4        \n\t" \
                                                \
    "smt.vmadot2      v24, v12, v4        \n\t" \
    "vle8.v           v2, (s3)            \n\t" \
    "addi             s3, s3, 4*8*2*9     \n\t" \
    "smt.vmadot2      v28, v14, v4        \n\t" \
                                                \
    "smt.vmadot2      v18, v8, v5         \n\t" \
    "vle8.v           v3, (s4)            \n\t" \
    "addi             s4, s4, 4*8*2*9     \n\t" \
    "smt.vmadot2      v22, v10, v5        \n\t" \
                                                \
    "smt.vmadot2      v26, v12, v5        \n\t" \
    "vle8.v           v4, (s5)            \n\t" \
    "addi             s5, s5, 4*8*2*9     \n\t" \
    "smt.vmadot2      v30, v14, v5        \n\t"

#define CONV3x3_16x8c8s3_E2                     \
    "vle8.v           v8, (a1)            \n\t" \
    "addi             a1, a1, 4*8*4       \n\t" \
    "vle8.v           v10, (a2)           \n\t" \
    "vle8.v           v12, (a3)           \n\t" \
    "vle8.v           v14, (a4)           \n\t" \
                                                \
    "vle8.v           v9, (a2)            \n\t" \
    "addi             a2, a2, 4*8*4       \n\t" \
    "vle8.v           v11, (a3)           \n\t" \
    "addi             a3, a3, 4*8*4       \n\t" \
    "vle8.v           v13, (a4)           \n\t" \
    "addi             a4, a4, 4*8*4       \n\t" \
    "vle8.v           v15, (a5)           \n\t" \
    "addi             a5, a5, 4*8*4       \n\t" \
                                                \
    "smt.vmadot       v16, v8, v0         \n\t" \
    "vle8.v           v5, (s6)            \n\t" \
    "addi             s6, s6, 4*8*2*9     \n\t" \
    "smt.vmadot       v20, v10, v0        \n\t" \
    "smt.vmadot       v24, v12, v0        \n\t" \
    "smt.vmadot       v28, v14, v0        \n\t" \
                                                \
    "smt.vmadot       v18, v8, v1         \n\t" \
    "smt.vmadot       v22, v10, v1        \n\t" \
    "smt.vmadot       v26, v12, v1        \n\t" \
    "smt.vmadot       v30, v14, v1        \n\t" \
                                                \
    "smt.vmadot1      v16, v8, v2         \n\t" \
    "smt.vmadot1      v20, v10, v2        \n\t" \
    "smt.vmadot1      v24, v12, v2        \n\t" \
    "smt.vmadot1      v28, v14, v2        \n\t" \
    "smt.vmadot1      v18, v8, v3         \n\t" \
    "smt.vmadot1      v22, v10, v3        \n\t" \
    "smt.vmadot1      v26, v12, v3        \n\t" \
    "smt.vmadot1      v30, v14, v3        \n\t" \
                                                \
    "smt.vmadot2      v16, v8, v4         \n\t" \
    "smt.vmadot2      v20, v10, v4        \n\t" \
    "smt.vmadot2      v24, v12, v4        \n\t" \
    "smt.vmadot2      v28, v14, v4        \n\t" \
    "smt.vmadot2      v18, v8, v5         \n\t" \
    "smt.vmadot2      v22, v10, v5        \n\t" \
    "smt.vmadot2      v26, v12, v5        \n\t" \
    "smt.vmadot2      v30, v14, v5        \n\t"

#define CONV3x3_16x8c8s3_T                      \
    "smt.vmadot       v16, v8, v0         \n\t" \
    "smt.vmadot       v20, v10, v0        \n\t" \
    "smt.vmadot       v24, v12, v0        \n\t" \
    "smt.vmadot       v28, v14, v0        \n\t" \
                                                \
    "smt.vmadot       v18, v8, v1         \n\t" \
    "smt.vmadot       v22, v10, v1        \n\t" \
    "smt.vmadot       v26, v12, v1        \n\t" \
    "smt.vmadot       v30, v14, v1        \n\t" \
                                                \
    "smt.vmadot1      v16, v8, v2         \n\t" \
    "smt.vmadot1      v20, v10, v2        \n\t" \
    "smt.vmadot1      v24, v12, v2        \n\t" \
    "smt.vmadot1      v28, v14, v2        \n\t" \
                                                \
    "smt.vmadot1      v18, v8, v3         \n\t" \
    "smt.vmadot1      v22, v10, v3        \n\t" \
    "smt.vmadot1      v26, v12, v3        \n\t" \
    "smt.vmadot1      v30, v14, v3        \n\t" \
                                                \
    "smt.vmadot2      v16, v8, v4         \n\t" \
    "smt.vmadot2      v20, v10, v4        \n\t" \
    "smt.vmadot2      v24, v12, v4        \n\t" \
    "smt.vmadot2      v28, v14, v4        \n\t" \
                                                \
    "smt.vmadot2      v18, v8, v5         \n\t" \
    "smt.vmadot2      v22, v10, v5        \n\t" \
    "smt.vmadot2      v26, v12, v5        \n\t" \
    "smt.vmadot2      v30, v14, v5        \n\t"

// conv2d3x3 block:8x16c8s3

#define CONV2D3x3_PRELOAD_8x16c8                \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t"

#define CONV2D3x3_8x16c8s3_M1                   \
    "vle8.v           v4, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v5, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v7, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vmv.v.v          v6, v5              \n\t" \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 7*8*16      \n\t" \
    "smt.vmadot       v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 7*8*16      \n\t" \
    "smt.vmadot       v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 7*8*16      \n\t" \
    "smt.vmadot       v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 7*8*16      \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v2, v11        \n\t"

#define CONV2D3x3_8x16c8s3_M2                   \
    "vle8.v           v0, (a1)            \n\t" \
    "addi             a1, a1, 4*8*2       \n\t" \
    "vle8.v           v1, (a2)            \n\t" \
    "addi             a2, a2, 4*8*2       \n\t" \
    "vle8.v           v3, (a3)            \n\t" \
    "addi             a3, a3, 4*8*2       \n\t" \
                                                \
    "vmv.v.v          v2, v1              \n\t" \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 7*8*16      \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 7*8*16      \n\t" \
    "smt.vmadot       v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 7*8*16      \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 7*8*16      \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "vle8.v           v8, (s1)            \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "vle8.v           v9, (s2)            \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "vle8.v           v10, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 4*8*4       \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 4*8*4       \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 4*8*4       \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t"

#define CONV2D3x3_8x16c8s3_E2                   \
    "smt.vmadot       v16, v4, v12        \n\t" \
    "vle8.v           v11, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "smt.vmadot       v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot       v18, v4, v13        \n\t" \
    "vle8.v           v12, (s1)           \n\t" \
    "addi             s1, s1, 7*8*16      \n\t" \
    "smt.vmadot       v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot       v20, v4, v14        \n\t" \
    "vle8.v           v13, (s2)           \n\t" \
    "addi             s2, s2, 7*8*16      \n\t" \
    "smt.vmadot       v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot       v22, v4, v15        \n\t" \
    "vle8.v           v14, (s3)           \n\t" \
    "addi             s3, s3, 7*8*16      \n\t" \
    "smt.vmadot       v30, v6, v15        \n\t" \
                                                \
    "smt.vmadot1      v16, v4, v8         \n\t" \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 7*8*16      \n\t" \
    "smt.vmadot1      v24, v6, v8         \n\t" \
                                                \
    "smt.vmadot1      v18, v4, v9         \n\t" \
    "smt.vmadot1      v26, v6, v9         \n\t" \
                                                \
    "smt.vmadot1      v20, v4, v10        \n\t" \
    "smt.vmadot1      v28, v6, v10        \n\t" \
                                                \
    "smt.vmadot1      v22, v4, v11        \n\t" \
    "smt.vmadot1      v30, v6, v11        \n\t" \
                                                \
    "smt.vmadot2      v16, v4, v12        \n\t" \
    "smt.vmadot2      v24, v6, v12        \n\t" \
                                                \
    "smt.vmadot2      v18, v4, v13        \n\t" \
    "smt.vmadot2      v26, v6, v13        \n\t" \
                                                \
    "smt.vmadot2      v20, v4, v14        \n\t" \
    "smt.vmadot2      v28, v6, v14        \n\t" \
                                                \
    "smt.vmadot2      v22, v4, v15        \n\t" \
    "smt.vmadot2      v30, v6, v15        \n\t"

#define CONV2D3x3_8x16c8s3_T1                   \
    "vle8.v           v15, (s4)           \n\t" \
    "addi             s4, s4, 4*8*4       \n\t" \
    "vle8.v           v4, (s1)            \n\t" \
    "addi             s1, s1, 7*8*16      \n\t" \
    "vle8.v           v5, (s2)            \n\t" \
    "addi             s2, s2, 7*8*16      \n\t" \
    "vle8.v           v6, (s3)            \n\t" \
    "addi             s3, s3, 7*8*16      \n\t" \
    "vle8.v           v7, (s4)            \n\t" \
    "addi             s4, s4, 7*8*16      \n\t" \
                                                \
    "smt.vmadot       v16, v0, v8         \n\t" \
    "smt.vmadot       v24, v2, v8         \n\t" \
                                                \
    "smt.vmadot       v18, v0, v9         \n\t" \
    "smt.vmadot       v26, v2, v9         \n\t" \
                                                \
    "smt.vmadot       v20, v0, v10        \n\t" \
    "smt.vmadot       v28, v2, v10        \n\t" \
                                                \
    "smt.vmadot       v22, v0, v11        \n\t" \
    "smt.vmadot       v30, v2, v11        \n\t" \
                                                \
    "smt.vmadot1      v16, v0, v12        \n\t" \
    "smt.vmadot1      v24, v2, v12        \n\t" \
                                                \
    "smt.vmadot1      v18, v0, v13        \n\t" \
    "smt.vmadot1      v26, v2, v13        \n\t" \
                                                \
    "smt.vmadot1      v20, v0, v14        \n\t" \
    "smt.vmadot1      v28, v2, v14        \n\t" \
                                                \
    "smt.vmadot1      v22, v0, v15        \n\t" \
    "smt.vmadot1      v30, v2, v15        \n\t" \
                                                \
    "smt.vmadot2      v16, v0, v4         \n\t" \
    "smt.vmadot2      v24, v2, v4         \n\t" \
                                                \
    "smt.vmadot2      v18, v0, v5         \n\t" \
    "smt.vmadot2      v26, v2, v5         \n\t" \
                                                \
    "smt.vmadot2      v20, v0, v6         \n\t" \
    "smt.vmadot2      v28, v2, v6         \n\t" \
                                                \
    "smt.vmadot2      v22, v0, v7         \n\t" \
    "smt.vmadot2      v30, v2, v7         \n\t"

#endif
