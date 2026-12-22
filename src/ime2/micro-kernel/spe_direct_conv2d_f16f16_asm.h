// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef DIRECT_CONV2D_F16F16_IME2
#define DIRECT_CONV2D_F16F16_IME2

#define DIRECT_CONV2D_F16_PRELOAD_8x16c8              \
    "vle16.v            v0, (a1)                \n\t" \
    "addi               a1, a1, 16*8*2          \n\t" \
    "vle16.v            v1, (a2)                \n\t" \
    "vle16.v            v3, (a3)                \n\t" \
    "addi               a3, a3, 16*8*2          \n\t" \
                                                      \
    "vle16.v            v8, (s1)                \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
                                                      \
    "vle16.v            v2, (a2)                \n\t" \
    "addi               a2, a2, 16*8*2          \n\t"

#define DIRECT_CONV2D_F16_8x16c8s3_M1                 \
    "vle16.v            v4, (a1)                \n\t" \
    "addi               a1, a1, 16*8*2          \n\t" \
    "vle16.v            v5, (a2)                \n\t" \
    "vle16.v            v7, (a3)                \n\t" \
    "addi               a3, a3, 16*8*2          \n\t" \
                                                      \
    "vle16.v            v6, (a2)                \n\t" \
    "addi               a2, a2, 16*8*2          \n\t" \
    "smt.vfwmadot       v16, v0, v8             \n\t" \
    "vle16.v            v15, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot       v24, v1, v8             \n\t" \
                                                      \
    "smt.vfwmadot       v18, v0, v9             \n\t" \
    "vle16.v            v8, (s1)                \n\t" \
    "add                s1, s1, t4              \n\t" \
    "smt.vfwmadot       v26, v1, v9             \n\t" \
                                                      \
    "smt.vfwmadot       v20, v0, v10            \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "add                s2, s2, t4              \n\t" \
    "smt.vfwmadot       v28, v1, v10            \n\t" \
                                                      \
    "smt.vfwmadot       v22, v0, v11            \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "add                s3, s3, t4              \n\t" \
    "smt.vfwmadot       v30, v1, v11            \n\t" \
                                                      \
    "smt.vfwmadot1      v16, v0, v12            \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "add                s4, s4, t4              \n\t" \
    "smt.vfwmadot1      v24, v2, v12            \n\t" \
                                                      \
    "smt.vfwmadot1      v18, v0, v13            \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot1      v26, v2, v13            \n\t" \
                                                      \
    "smt.vfwmadot1      v20, v0, v14            \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot1      v28, v2, v14            \n\t" \
                                                      \
    "smt.vfwmadot1      v22, v0, v15            \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot1      v30, v2, v15            \n\t" \
                                                      \
    "smt.vfwmadot2      v16, v0, v8             \n\t" \
    "vle16.v            v15, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot2      v24, v2, v8             \n\t" \
                                                      \
    "smt.vfwmadot2      v18, v0, v9             \n\t" \
    "vle16.v            v8, (s1)                \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot2      v26, v2, v9             \n\t" \
                                                      \
    "smt.vfwmadot2      v20, v0, v10            \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot2      v28, v2, v10            \n\t" \
                                                      \
    "smt.vfwmadot2      v22, v0, v11            \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot2      v30, v2, v11            \n\t"

#define DIRECT_CONV2D_F16_8x16c8s3_M2                 \
    "vle16.v            v0, (a1)                \n\t" \
    "addi               a1, a1, 16*8*2          \n\t" \
    "vle16.v            v1, (a2)                \n\t" \
    "vle16.v            v3, (a3)                \n\t" \
    "addi               a3, a3, 16*8*2          \n\t" \
                                                      \
    "vle16.v            v2, (a2)                \n\t" \
    "addi               a2, a2, 16*8*2          \n\t" \
    "smt.vfwmadot       v16, v4, v12            \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot       v24, v5, v12            \n\t" \
                                                      \
    "smt.vfwmadot       v18, v4, v13            \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "add                s1, s1, t4              \n\t" \
    "smt.vfwmadot       v26, v5, v13            \n\t" \
                                                      \
    "smt.vfwmadot       v20, v4, v14            \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "add                s2, s2, t4              \n\t" \
    "smt.vfwmadot       v28, v5, v14            \n\t" \
                                                      \
    "smt.vfwmadot       v22, v4, v15            \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "add                s3, s3, t4              \n\t" \
    "smt.vfwmadot       v30, v5, v15            \n\t" \
                                                      \
    "smt.vfwmadot1      v16, v4, v8             \n\t" \
    "vle16.v            v15, (s4)               \n\t" \
    "add                s4, s4, t4              \n\t" \
    "smt.vfwmadot1      v24, v6, v8             \n\t" \
                                                      \
    "smt.vfwmadot1      v18, v4, v9             \n\t" \
    "vle16.v            v8, (s1)                \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot1      v26, v6, v9             \n\t" \
                                                      \
    "smt.vfwmadot1      v20, v4, v10            \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot1      v28, v6, v10            \n\t" \
                                                      \
    "smt.vfwmadot1      v22, v4, v11            \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot1      v30, v6, v11            \n\t" \
                                                      \
    "smt.vfwmadot2      v16, v4, v12            \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot2      v24, v6, v12            \n\t" \
                                                      \
    "smt.vfwmadot2      v18, v4, v13            \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot2      v26, v6, v13            \n\t" \
                                                      \
    "smt.vfwmadot2      v20, v4, v14            \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot2      v28, v6, v14            \n\t" \
                                                      \
    "smt.vfwmadot2      v22, v4, v15            \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot2      v30, v6, v15            \n\t"

#define DIRECT_CONV2D_F16_8x16c8s3_E2                 \
    "smt.vfwmadot       v16, v4, v12            \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot       v24, v5, v12            \n\t" \
                                                      \
    "smt.vfwmadot       v18, v4, v13            \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "add                s1, s1, t4              \n\t" \
    "smt.vfwmadot       v26, v5, v13            \n\t" \
                                                      \
    "smt.vfwmadot       v20, v4, v14            \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "add                s2, s2, t4              \n\t" \
    "smt.vfwmadot       v28, v5, v14            \n\t" \
                                                      \
    "smt.vfwmadot       v22, v4, v15            \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "add                s3, s3, t4              \n\t" \
    "smt.vfwmadot       v30, v5, v15            \n\t" \
                                                      \
    "smt.vfwmadot1      v16, v4, v8             \n\t" \
    "vle16.v            v15, (s4)               \n\t" \
    "add                s4, s4, t4              \n\t" \
    "smt.vfwmadot1      v24, v6, v8             \n\t" \
                                                      \
    "smt.vfwmadot1      v18, v4, v9             \n\t" \
    "smt.vfwmadot1      v26, v6, v9             \n\t" \
                                                      \
    "smt.vfwmadot1      v20, v4, v10            \n\t" \
    "smt.vfwmadot1      v28, v6, v10            \n\t" \
                                                      \
    "smt.vfwmadot1      v22, v4, v11            \n\t" \
    "smt.vfwmadot1      v30, v6, v11            \n\t" \
                                                      \
    "smt.vfwmadot2      v16, v4, v12            \n\t" \
    "smt.vfwmadot2      v24, v6, v12            \n\t" \
                                                      \
    "smt.vfwmadot2      v18, v4, v13            \n\t" \
    "smt.vfwmadot2      v26, v6, v13            \n\t" \
                                                      \
    "smt.vfwmadot2      v20, v4, v14            \n\t" \
    "smt.vfwmadot2      v28, v6, v14            \n\t" \
                                                      \
    "smt.vfwmadot2      v22, v4, v15            \n\t" \
    "smt.vfwmadot2      v30, v6, v15            \n\t"

#define DIRECT_CONV2D_F16_8x16c8s3_T1                 \
    "vle16.v            v15, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "vle16.v            v4, (s1)                \n\t" \
    "add                s1, s1, t4              \n\t" \
    "vle16.v            v5, (s2)                \n\t" \
    "add                s2, s2, t4              \n\t" \
    "vle16.v            v6, (s3)                \n\t" \
    "add                s3, s3, t4              \n\t" \
    "vle16.v            v7, (s4)                \n\t" \
    "add                s4, s4, t4              \n\t" \
                                                      \
    "smt.vfwmadot       v16, v0, v8             \n\t" \
    "smt.vfwmadot       v24, v1, v8             \n\t" \
                                                      \
    "smt.vfwmadot       v18, v0, v9             \n\t" \
    "smt.vfwmadot       v26, v1, v9             \n\t" \
                                                      \
    "smt.vfwmadot       v20, v0, v10            \n\t" \
    "smt.vfwmadot       v28, v1, v10            \n\t" \
                                                      \
    "smt.vfwmadot       v22, v0, v11            \n\t" \
    "smt.vfwmadot       v30, v1, v11            \n\t" \
                                                      \
    "smt.vfwmadot1      v16, v0, v12            \n\t" \
    "smt.vfwmadot1      v24, v2, v12            \n\t" \
                                                      \
    "smt.vfwmadot1      v18, v0, v13            \n\t" \
    "smt.vfwmadot1      v26, v2, v13            \n\t" \
                                                      \
    "smt.vfwmadot1      v20, v0, v14            \n\t" \
    "smt.vfwmadot1      v28, v2, v14            \n\t" \
                                                      \
    "smt.vfwmadot1      v22, v0, v15            \n\t" \
    "smt.vfwmadot1      v30, v2, v15            \n\t" \
                                                      \
    "smt.vfwmadot2      v16, v0, v4             \n\t" \
    "smt.vfwmadot2      v24, v2, v4             \n\t" \
                                                      \
    "smt.vfwmadot2      v18, v0, v5             \n\t" \
    "smt.vfwmadot2      v26, v2, v5             \n\t" \
                                                      \
    "smt.vfwmadot2      v20, v0, v6             \n\t" \
    "smt.vfwmadot2      v28, v2, v6             \n\t" \
                                                      \
    "smt.vfwmadot2      v22, v0, v7             \n\t" \
    "smt.vfwmadot2      v30, v2, v7             \n\t"

#define DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL         \
    "vle16.v            v0, (a1)                \n\t" \
    "addi               a1, a1, 16*8*2          \n\t" \
    "vle16.v            v1, (a2)                \n\t" \
                                                      \
    "vle16.v            v8, (s1)                \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
                                                      \
    "vle16.v            v2, (a2)                \n\t" \
    "addi               a2, a2, 16*8*2          \n\t"

#define DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL            \
    "vle16.v            v4, (a1)                \n\t" \
    "addi               a1, a1, 16*8*2          \n\t" \
    "vle16.v            v5, (a2)                \n\t" \
                                                      \
    "vle16.v            v6, (a2)                \n\t" \
    "addi               a2, a2, 16*8*2          \n\t" \
    "smt.vfwmadot       v16, v0, v8             \n\t" \
    "vle16.v            v15, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot       v24, v1, v8             \n\t" \
                                                      \
    "smt.vfwmadot       v18, v0, v9             \n\t" \
    "vle16.v            v8, (s1)                \n\t" \
    "add                s1, s1, t4              \n\t" \
    "smt.vfwmadot       v26, v1, v9             \n\t" \
                                                      \
    "smt.vfwmadot       v20, v0, v10            \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "add                s2, s2, t4              \n\t" \
    "smt.vfwmadot       v28, v1, v10            \n\t" \
                                                      \
    "smt.vfwmadot       v22, v0, v11            \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "add                s3, s3, t4              \n\t" \
    "smt.vfwmadot       v30, v1, v11            \n\t" \
                                                      \
    "smt.vfwmadot1      v16, v0, v12            \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "add                s4, s4, t4              \n\t" \
    "smt.vfwmadot1      v24, v2, v12            \n\t" \
                                                      \
    "smt.vfwmadot1      v18, v0, v13            \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot1      v26, v2, v13            \n\t" \
                                                      \
    "smt.vfwmadot1      v20, v0, v14            \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot1      v28, v2, v14            \n\t" \
                                                      \
    "smt.vfwmadot1      v22, v0, v15            \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot1      v30, v2, v15            \n\t" \
                                                      \
    "smt.vfwmadot2      v16, v0, v8             \n\t" \
    "vle16.v            v15, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot2      v24, v2, v8             \n\t" \
                                                      \
    "smt.vfwmadot2      v18, v0, v9             \n\t" \
    "vle16.v            v8, (s1)                \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot2      v26, v2, v9             \n\t" \
                                                      \
    "smt.vfwmadot2      v20, v0, v10            \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot2      v28, v2, v10            \n\t" \
                                                      \
    "smt.vfwmadot2      v22, v0, v11            \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot2      v30, v2, v11            \n\t"

#define DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL            \
    "vle16.v            v0, (a1)                \n\t" \
    "addi               a1, a1, 16*8*2          \n\t" \
    "vle16.v            v1, (a2)                \n\t" \
                                                      \
    "vle16.v            v2, (a2)                \n\t" \
    "addi               a2, a2, 16*8*2          \n\t" \
    "smt.vfwmadot       v16, v4, v12            \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot       v24, v5, v12            \n\t" \
                                                      \
    "smt.vfwmadot       v18, v4, v13            \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "add                s1, s1, t4              \n\t" \
    "smt.vfwmadot       v26, v5, v13            \n\t" \
                                                      \
    "smt.vfwmadot       v20, v4, v14            \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "add                s2, s2, t4              \n\t" \
    "smt.vfwmadot       v28, v5, v14            \n\t" \
                                                      \
    "smt.vfwmadot       v22, v4, v15            \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "add                s3, s3, t4              \n\t" \
    "smt.vfwmadot       v30, v5, v15            \n\t" \
                                                      \
    "smt.vfwmadot1      v16, v4, v8             \n\t" \
    "vle16.v            v15, (s4)               \n\t" \
    "add                s4, s4, t4              \n\t" \
    "smt.vfwmadot1      v24, v6, v8             \n\t" \
                                                      \
    "smt.vfwmadot1      v18, v4, v9             \n\t" \
    "vle16.v            v8, (s1)                \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot1      v26, v6, v9             \n\t" \
                                                      \
    "smt.vfwmadot1      v20, v4, v10            \n\t" \
    "vle16.v            v9, (s2)                \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot1      v28, v6, v10            \n\t" \
                                                      \
    "smt.vfwmadot1      v22, v4, v11            \n\t" \
    "vle16.v            v10, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot1      v30, v6, v11            \n\t" \
                                                      \
    "smt.vfwmadot2      v16, v4, v12            \n\t" \
    "vle16.v            v11, (s4)               \n\t" \
    "addi               s4, s4, 32*8*2          \n\t" \
    "smt.vfwmadot2      v24, v6, v12            \n\t" \
                                                      \
    "smt.vfwmadot2      v18, v4, v13            \n\t" \
    "vle16.v            v12, (s1)               \n\t" \
    "addi               s1, s1, 32*8*2          \n\t" \
    "smt.vfwmadot2      v26, v6, v13            \n\t" \
                                                      \
    "smt.vfwmadot2      v20, v4, v14            \n\t" \
    "vle16.v            v13, (s2)               \n\t" \
    "addi               s2, s2, 32*8*2          \n\t" \
    "smt.vfwmadot2      v28, v6, v14            \n\t" \
                                                      \
    "smt.vfwmadot2      v22, v4, v15            \n\t" \
    "vle16.v            v14, (s3)               \n\t" \
    "addi               s3, s3, 32*8*2          \n\t" \
    "smt.vfwmadot2      v30, v6, v15            \n\t"

#define DIRECT_CONV2D_F16_UNPACK_M16N32               \
    "smt.vpack.vv       v0, v16, v18, 2         \n\t" \
    "smt.vpack.vv       v2, v20, v22, 2         \n\t" \
    "smt.vpack.vv       v4, v17, v19, 2         \n\t" \
    "smt.vpack.vv       v6, v21, v23, 2         \n\t" \
                                                      \
    "smt.vpack.vv       v8, v24, v26, 2         \n\t" \
    "smt.vpack.vv       v10, v28, v30, 2        \n\t" \
    "smt.vpack.vv       v12, v25, v27, 2        \n\t" \
    "smt.vpack.vv       v14, v29, v31, 2        \n\t" \
                                                      \
    "smt.vpack.vv       v16, v0, v2, 3          \n\t" \
    "smt.vpack.vv       v18, v1, v3, 3          \n\t" \
    "smt.vpack.vv       v20, v4, v6, 3          \n\t" \
    "smt.vpack.vv       v22, v5, v7, 3          \n\t" \
                                                      \
    "smt.vpack.vv       v24, v8, v10, 3         \n\t" \
    "smt.vpack.vv       v26, v9, v11, 3         \n\t" \
    "smt.vpack.vv       v28, v12, v14, 3        \n\t" \
    "smt.vpack.vv       v30, v13, v15, 3        \n\t"

#define DIRECT_CONV2D_F16_ADD_BIAS_M16N32             \
    "vfadd.vv           v16, v16, v0            \n\t" \
    "vfadd.vv           v17, v17, v0            \n\t" \
    "vfadd.vv           v18, v18, v0            \n\t" \
    "vfadd.vv           v19, v19, v0            \n\t" \
    "vfadd.vv           v20, v20, v0            \n\t" \
    "vfadd.vv           v21, v21, v0            \n\t" \
    "vfadd.vv           v22, v22, v0            \n\t" \
    "vfadd.vv           v23, v23, v0            \n\t" \
    "vfadd.vv           v24, v24, v0            \n\t" \
    "vfadd.vv           v25, v25, v0            \n\t" \
    "vfadd.vv           v26, v26, v0            \n\t" \
    "vfadd.vv           v27, v27, v0            \n\t" \
    "vfadd.vv           v28, v28, v0            \n\t" \
    "vfadd.vv           v29, v29, v0            \n\t" \
    "vfadd.vv           v30, v30, v0            \n\t" \
    "vfadd.vv           v31, v31, v0            \n\t"

#define DIRECT_CONV2D_F16_CONVERT_M16N32              \
    "vfncvt.f.f.w       v16, v16                \n\t" \
    "vfncvt.f.f.w       v17, v17                \n\t" \
    "vfncvt.f.f.w       v18, v18                \n\t" \
    "vfncvt.f.f.w       v19, v19                \n\t" \
    "vfncvt.f.f.w       v20, v20                \n\t" \
    "vfncvt.f.f.w       v21, v21                \n\t" \
    "vfncvt.f.f.w       v22, v22                \n\t" \
    "vfncvt.f.f.w       v23, v23                \n\t" \
    "vfncvt.f.f.w       v24, v24                \n\t" \
    "vfncvt.f.f.w       v25, v25                \n\t" \
    "vfncvt.f.f.w       v26, v26                \n\t" \
    "vfncvt.f.f.w       v27, v27                \n\t" \
    "vfncvt.f.f.w       v28, v28                \n\t" \
    "vfncvt.f.f.w       v29, v29                \n\t" \
    "vfncvt.f.f.w       v30, v30                \n\t" \
    "vfncvt.f.f.w       v31, v31                \n\t"

#define DIRECT_CONV2D_F16_MINMAX_M16N32               \
    "vfmin.vf           v16, v16, %[MAX]        \n\t" \
    "vfmin.vf           v17, v17, %[MAX]        \n\t" \
    "vfmin.vf           v18, v18, %[MAX]        \n\t" \
    "vfmin.vf           v19, v19, %[MAX]        \n\t" \
    "vfmin.vf           v20, v20, %[MAX]        \n\t" \
    "vfmin.vf           v21, v21, %[MAX]        \n\t" \
    "vfmin.vf           v22, v22, %[MAX]        \n\t" \
    "vfmin.vf           v23, v23, %[MAX]        \n\t" \
    "vfmin.vf           v24, v24, %[MAX]        \n\t" \
    "vfmin.vf           v25, v25, %[MAX]        \n\t" \
    "vfmin.vf           v26, v26, %[MAX]        \n\t" \
    "vfmin.vf           v27, v27, %[MAX]        \n\t" \
    "vfmin.vf           v28, v28, %[MAX]        \n\t" \
    "vfmin.vf           v29, v29, %[MAX]        \n\t" \
    "vfmin.vf           v30, v30, %[MAX]        \n\t" \
    "vfmin.vf           v31, v31, %[MAX]        \n\t" \
                                                      \
    "vfmax.vf           v16, v16, %[MIN]        \n\t" \
    "vfmax.vf           v17, v17, %[MIN]        \n\t" \
    "vfmax.vf           v18, v18, %[MIN]        \n\t" \
    "vfmax.vf           v19, v19, %[MIN]        \n\t" \
    "vfmax.vf           v20, v20, %[MIN]        \n\t" \
    "vfmax.vf           v21, v21, %[MIN]        \n\t" \
    "vfmax.vf           v22, v22, %[MIN]        \n\t" \
    "vfmax.vf           v23, v23, %[MIN]        \n\t" \
    "vfmax.vf           v24, v24, %[MIN]        \n\t" \
    "vfmax.vf           v25, v25, %[MIN]        \n\t" \
    "vfmax.vf           v26, v26, %[MIN]        \n\t" \
    "vfmax.vf           v27, v27, %[MIN]        \n\t" \
    "vfmax.vf           v28, v28, %[MIN]        \n\t" \
    "vfmax.vf           v29, v29, %[MIN]        \n\t" \
    "vfmax.vf           v30, v30, %[MIN]        \n\t" \
    "vfmax.vf           v31, v31, %[MIN]        \n\t"

#define DIRECT_CONV2D_F16_SAVING_M16                  \
    "vse16.v            v16, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v17, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v18, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v19, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v20, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v21, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v22, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v23, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v24, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v25, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v26, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v27, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v28, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v29, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v30, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "vse16.v            v31, (%[C])             \n\t"

#define DIRECT_CONV2D_F16_SAVING_LT16                 \
    "vse16.v            v16, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v17, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v18, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v19, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v20, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v21, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v22, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v23, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v24, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v25, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v26, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v27, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v28, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v29, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v30, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v31, (%[C])             \n\t" \
    "jal                x0, END%=               \n\t"

#define DIRECT_CONV2D_F16_SAVING_LT8                  \
    "vse16.v            v16, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v18, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v20, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v22, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v24, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v26, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v28, (%[C])             \n\t" \
    "add                %[C], %[C], %[CS]       \n\t" \
    "addi               %[M], %[M], -1          \n\t" \
    "blez               %[M], END%=             \n\t" \
                                                      \
    "vse16.v            v30, (%[C])             \n\t"
#endif
