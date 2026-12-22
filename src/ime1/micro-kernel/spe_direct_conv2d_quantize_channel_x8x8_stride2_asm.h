// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef DIRECT2D_QUANTIZE_CHANNEL_X8X8_S2_IME1
#define DIRECT2D_QUANTIZE_CHANNEL_X8X8_S2_IME1
#define new_version 0

#if new_version

#    define PRELOAD_8x16c8                          \
        "vle8.v           v0, (a1)            \n\t" \
        "addi             a1, a1, 4*8*1       \n\t" \
        "vle8.v           v1, (a2)            \n\t" \
        "addi             a2, a2, 4*8*1       \n\t" \
        "vle8.v           v3, (a3)            \n\t" \
        "addi             a3, a3, 4*8*2       \n\t" \
                                                    \
        "vle8.v           v8, (s1)            \n\t" \
        "addi             s1, s1, 4*8*8       \n\t" \
        "vle8.v           v9, (s2)            \n\t" \
        "addi             s2, s2, 4*8*8       \n\t" \
        "vle8.v           v10, (s3)           \n\t" \
        "addi             s3, s3, 4*8*8       \n\t" \
        "vle8.v           v11, (s4)           \n\t" \
        "addi             s4, s4, 4*8*8       \n\t" \
        "vle8.v           v12, (s1)           \n\t" \
        "addi             s1, s1, -4*8*4      \n\t" \
        "vle8.v           v13, (s2)           \n\t" \
        "addi             s2, s2, -4*8*4      \n\t" \
        "vle8.v           v14, (s3)           \n\t" \
        "addi             s3, s3, -4*8*4      \n\t" \
                                                    \
        "vmv.v.v          v2, v1              \n\t"

#    define KERNEL_8x16c8s3_M1                      \
        "vle8.v           v4, (a1)            \n\t" \
        "addi             a1, a1, 4*8*1       \n\t" \
        "vle8.v           v5, (a2)            \n\t" \
        "addi             a2, a2, 4*8*1       \n\t" \
                                                    \
        "vle8.v           v6, (a1)            \n\t" \
        "addi             a1, a1, 4*8*1       \n\t" \
        "vle8.v           v7, (a2)            \n\t" \
        "addi             a2, a2, 4*8*1       \n\t" \
                                                    \
        "smt.vmadot       v16, v0, v8         \n\t" \
        "vle8.v           v15, (s4)           \n\t" \
        "addi             s4, s4, -4*8*4      \n\t" \
        "smt.vmadot       v24, v1, v8         \n\t" \
                                                    \
        "smt.vmadot       v18, v0, v9         \n\t" \
        "vle8.v           v8, (s1)            \n\t" \
        "addi             s1, s1, 8*8*16      \n\t" \
        "smt.vmadot       v26, v1, v9         \n\t" \
                                                    \
        "smt.vmadot       v20, v0, v10        \n\t" \
        "vle8.v           v9, (s2)            \n\t" \
        "addi             s2, s2, 8*8*16      \n\t" \
        "smt.vmadot       v28, v1, v10        \n\t" \
                                                    \
        "smt.vmadot       v22, v0, v11        \n\t" \
        "vle8.v           v10, (s3)           \n\t" \
        "addi             s3, s3, 8*8*16      \n\t" \
        "smt.vmadot       v30, v1, v11        \n\t" \
                                                    \
        "smt.vmadot1      v16, v0, v12        \n\t" \
        "vle8.v           v11, (s4)           \n\t" \
        "addi             s4, s4, 8*8*16      \n\t" \
        "smt.vmadot1      v24, v2, v12        \n\t" \
                                                    \
        "smt.vmadot1      v18, v0, v13        \n\t" \
        "vle8.v           v12, (s1)           \n\t" \
        "addi             s1, s1, 4*8*8       \n\t" \
        "smt.vmadot1      v26, v2, v13        \n\t" \
                                                    \
        "smt.vmadot1      v20, v0, v14        \n\t" \
        "vle8.v           v13, (s2)           \n\t" \
        "addi             s2, s2, 4*8*8       \n\t" \
        "smt.vmadot1      v28, v2, v14        \n\t" \
                                                    \
        "smt.vmadot1      v22, v0, v15        \n\t" \
        "vle8.v           v14, (s3)           \n\t" \
        "addi             s3, s3, 4*8*8       \n\t" \
        "smt.vmadot1      v30, v2, v15        \n\t" \
                                                    \
        "vmv.v.v          v2, v7              \n\t" \
        "vle8.v           v3, (a3)            \n\t" \
        "addi             a3, a3, 4*8*2       \n\t" \
                                                    \
        "smt.vmadot       v16, v4, v8         \n\t" \
        "vle8.v           v15, (s4)           \n\t" \
        "addi             s4, s4, 4*8*8       \n\t" \
        "smt.vmadot       v24, v5, v8         \n\t" \
                                                    \
        "smt.vmadot       v18, v4, v9         \n\t" \
        "vle8.v           v8, (s1)            \n\t" \
        "addi             s1, s1, -4*8*4      \n\t" \
        "smt.vmadot       v26, v5, v9         \n\t" \
                                                    \
        "smt.vmadot       v20, v4, v10        \n\t" \
        "vle8.v           v9, (s2)            \n\t" \
        "addi             s2, s2, -4*8*4      \n\t" \
        "smt.vmadot       v28, v5, v10        \n\t" \
                                                    \
        "smt.vmadot       v22, v4, v11        \n\t" \
        "vle8.v           v10, (s3)           \n\t" \
        "addi             s3, s3, -4*8*4      \n\t" \
        "smt.vmadot       v30, v5, v11        \n\t"

#    define KERNEL_8x16c8s3_M2                      \
        "vle8.v           v4, (a1)            \n\t" \
        "addi             a1, a1, 4*8*1       \n\t" \
        "vle8.v           v5, (a2)            \n\t" \
        "addi             a2, a2, 4*8*1       \n\t" \
                                                    \
        "vle8.v           v0, (a1)            \n\t" \
        "addi             a1, a1, 4*8*1       \n\t" \
        "vle8.v           v1, (a2)            \n\t" \
        "addi             a2, a2, 4*8*1       \n\t" \
                                                    \
        "smt.vmadot       v16, v6, v12        \n\t" \
        "vle8.v           v11, (s4)           \n\t" \
        "addi             s4, s4, -4*8*4      \n\t" \
        "smt.vmadot       v24, v7, v12        \n\t" \
                                                    \
        "smt.vmadot       v18, v6, v13        \n\t" \
        "vle8.v           v12, (s1)           \n\t" \
        "addi             s1, s1, 8*8*16      \n\t" \
        "smt.vmadot       v26, v7, v13        \n\t" \
                                                    \
        "smt.vmadot       v20, v6, v14        \n\t" \
        "vle8.v           v13, (s2)           \n\t" \
        "addi             s2, s2, 8*8*16      \n\t" \
        "smt.vmadot       v28, v7, v14        \n\t" \
                                                    \
        "smt.vmadot       v22, v6, v15        \n\t" \
        "vle8.v           v14, (s3)           \n\t" \
        "addi             s3, s3, 8*8*16      \n\t" \
        "smt.vmadot       v30, v7, v15        \n\t" \
                                                    \
        "smt.vmadot1      v16, v6, v8         \n\t" \
        "vle8.v           v15, (s4)           \n\t" \
        "addi             s4, s4, 8*8*16      \n\t" \
        "smt.vmadot1      v24, v2, v8         \n\t" \
                                                    \
        "smt.vmadot1      v18, v6, v9         \n\t" \
        "vle8.v           v8, (s1)            \n\t" \
        "addi             s1, s1, 4*8*8       \n\t" \
        "smt.vmadot1      v26, v2, v9         \n\t" \
                                                    \
        "smt.vmadot1      v20, v6, v10        \n\t" \
        "vle8.v           v9, (s2)            \n\t" \
        "addi             s2, s2, 4*8*8       \n\t" \
        "smt.vmadot1      v28, v2, v10        \n\t" \
                                                    \
        "smt.vmadot1      v22, v6, v11        \n\t" \
        "vle8.v           v10, (s3)           \n\t" \
        "addi             s3, s3, 4*8*8       \n\t" \
        "smt.vmadot1      v30, v2, v11        \n\t" \
                                                    \
        "vmv.v.v          v2, v1              \n\t" \
        "vle8.v           v3, (a3)            \n\t" \
        "addi             a3, a3, 4*8*2       \n\t" \
                                                    \
        "smt.vmadot       v16, v4, v12        \n\t" \
        "vle8.v           v11, (s4)           \n\t" \
        "addi             s4, s4, 4*8*8       \n\t" \
        "smt.vmadot       v24, v5, v12        \n\t" \
                                                    \
        "smt.vmadot       v18, v4, v13        \n\t" \
        "vle8.v           v12, (s1)           \n\t" \
        "addi             s1, s1, -4*8*4      \n\t" \
        "smt.vmadot       v26, v5, v13        \n\t" \
                                                    \
        "smt.vmadot       v20, v4, v14        \n\t" \
        "vle8.v           v13, (s2)           \n\t" \
        "addi             s2, s2, -4*8*4      \n\t" \
        "smt.vmadot       v28, v5, v14        \n\t" \
                                                    \
        "smt.vmadot       v22, v4, v15        \n\t" \
        "vle8.v           v14, (s3)           \n\t" \
        "addi             s3, s3, -4*8*4      \n\t" \
        "smt.vmadot       v30, v5, v15        \n\t"

#    define KERNEL_8x16c8s3_E2                      \
        "vle8.v           v4, (a1)            \n\t" \
        "addi             a1, a1, 4*8*1       \n\t" \
        "vle8.v           v5, (a2)            \n\t" \
        "addi             a2, a2, 4*8*1       \n\t" \
                                                    \
        "smt.vmadot       v16, v6, v12        \n\t" \
        "vle8.v           v11, (s4)           \n\t" \
        "addi             s4, s4, -4*8*4      \n\t" \
        "smt.vmadot       v24, v7, v12        \n\t" \
                                                    \
        "smt.vmadot       v18, v6, v13        \n\t" \
        "vle8.v           v12, (s1)           \n\t" \
        "addi             s1, s1, 8*8*16      \n\t" \
        "smt.vmadot       v26, v7, v13        \n\t" \
                                                    \
        "smt.vmadot       v20, v6, v14        \n\t" \
        "vle8.v           v13, (s2)           \n\t" \
        "addi             s2, s2, 8*8*16      \n\t" \
        "smt.vmadot       v28, v7, v14        \n\t" \
                                                    \
        "smt.vmadot       v22, v6, v15        \n\t" \
        "vle8.v           v14, (s3)           \n\t" \
        "addi             s3, s3, 8*8*16      \n\t" \
        "smt.vmadot       v30, v7, v15        \n\t" \
                                                    \
        "smt.vmadot1      v16, v6, v8         \n\t" \
        "vle8.v           v15, (s4)           \n\t" \
        "addi             s4, s4, 8*8*16      \n\t" \
        "smt.vmadot1      v24, v2, v8         \n\t" \
                                                    \
        "smt.vmadot1      v18, v6, v9         \n\t" \
        "smt.vmadot1      v26, v2, v9         \n\t" \
                                                    \
        "smt.vmadot1      v20, v6, v10        \n\t" \
        "smt.vmadot1      v28, v2, v10        \n\t" \
                                                    \
        "smt.vmadot1      v22, v6, v11        \n\t" \
        "smt.vmadot1      v30, v2, v11        \n\t" \
                                                    \
        "smt.vmadot       v16, v4, v12        \n\t" \
        "smt.vmadot       v24, v5, v12        \n\t" \
                                                    \
        "smt.vmadot       v18, v4, v13        \n\t" \
        "smt.vmadot       v26, v5, v13        \n\t" \
                                                    \
        "smt.vmadot       v20, v4, v14        \n\t" \
        "smt.vmadot       v28, v5, v14        \n\t" \
                                                    \
        "smt.vmadot       v22, v4, v15        \n\t" \
        "smt.vmadot       v30, v5, v15        \n\t"

#    define KERNEL_8x16c8s3_T1                      \
        "vle8.v           v4, (a1)            \n\t" \
        "addi             a1, a1, 4*8*1       \n\t" \
        "vle8.v           v5, (a2)            \n\t" \
        "addi             a2, a2, 4*8*1       \n\t" \
                                                    \
        "smt.vmadot       v16, v0, v8         \n\t" \
        "vle8.v           v15, (s4)           \n\t" \
        "addi             s4, s4, -4*8*4      \n\t" \
        "smt.vmadot       v24, v1, v8         \n\t" \
                                                    \
        "smt.vmadot       v18, v0, v9         \n\t" \
        "vle8.v           v8, (s1)            \n\t" \
        "addi             s1, s1, 8*8*16      \n\t" \
        "smt.vmadot       v26, v1, v9         \n\t" \
                                                    \
        "smt.vmadot       v20, v0, v10        \n\t" \
        "vle8.v           v9, (s2)            \n\t" \
        "addi             s2, s2, 8*8*16      \n\t" \
        "smt.vmadot       v28, v1, v10        \n\t" \
                                                    \
        "smt.vmadot       v22, v0, v11        \n\t" \
        "vle8.v           v10, (s3)           \n\t" \
        "addi             s3, s3, 8*8*16      \n\t" \
        "smt.vmadot       v30, v1, v11        \n\t" \
                                                    \
        "smt.vmadot1      v16, v0, v12        \n\t" \
        "vle8.v           v11, (s4)           \n\t" \
        "addi             s4, s4, 8*8*16      \n\t" \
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
        "smt.vmadot       v16, v4, v8         \n\t" \
        "smt.vmadot       v24, v5, v8         \n\t" \
                                                    \
        "smt.vmadot       v18, v4, v9         \n\t" \
        "smt.vmadot       v26, v5, v9         \n\t" \
                                                    \
        "smt.vmadot       v20, v4, v10        \n\t" \
        "smt.vmadot       v28, v5, v10        \n\t" \
                                                    \
        "smt.vmadot       v22, v4, v11        \n\t" \
        "smt.vmadot       v30, v5, v11        \n\t"

#else

#    define PRELOAD_8x16c8                          \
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

#    define KERNEL_8x16c8s3_M1                      \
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

#    define KERNEL_8x16c8s3_M2                      \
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

#    define KERNEL_8x16c8s3_E2                      \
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

#    define KERNEL_8x16c8s3_T1                      \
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

#endif
