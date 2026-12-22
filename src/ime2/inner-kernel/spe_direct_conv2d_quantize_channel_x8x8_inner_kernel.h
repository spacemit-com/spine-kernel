// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_x8x8_asm.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

// direct_conv2d_quantize_channel 3x3h1
#define _USE_FP16_POSTPROC 0

SPINE_FORCE_INLINE void _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride1(size_t          m,
                                                                          size_t          n,
                                                                          size_t          kc,
                                                                          const int8_t *  a,
                                                                          const void *    w,
                                                                          const void *    bias,
                                                                          const int32_t * cols_sum,
                                                                          const float *   scale,
                                                                          int8_t *        c,
                                                                          size_t          feature_stride_1,
                                                                          size_t          feature_stride_2,
                                                                          size_t          c_stride,
                                                                          int32_t         min_value,
                                                                          int32_t         max_value,
                                                                          int32_t         zero_point) {
    SPE_ASSERT(m <= 16);
    SPE_ASSERT(n <= 32);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(
        // Special Branch select-------------------------------------------
        "li                   t4, 14                          \n\t"
        "bgt                  %[M], t4, _M_GT14_S%=           \n\t"

        "li                   t2, 4                           \n\t"
        "beq                  %[KC], t2, _K2_EQ64_BR_S1%=     \n\t"
        "li                   t2, 8                           \n\t"
        "beq                  %[KC], t2, _K2_EQ128_BR_S3%=    \n\t"
        "j                    _NORMAL_CASE_START%=            \n\t"

        "_M_GT14_S%=:                                         \n\t"
        "li                   t2, 4                           \n\t"
        "beq                  %[KC], t2, _K2_EQ64_BR_S0%=     \n\t"
        "li                   t2, 8                           \n\t"
        "beq                  %[KC], t2, _K2_EQ128_BR_S2%=    \n\t"
        "j                    _NORMAL_CASE_START%=            \n\t"

        // Branch S_0 special for K=64-----------------------------

        "_K2_EQ64_BR_S0%=:                                    \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        // set weight ptr
        "li                   s1, 4608-128*9                  \n\t"  // set WS1

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        // h=0
        CONV2D3X3H1_PRELOAD

            CONV2D3X3H1_PACK_COLSUM

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"

        CONV2D3X3H1_M2N4K2EXP_P1

            CONV2D3X3H1_M2N4K2EXP_P2

                CONV2D3X3H1_M2N4K2EXP_P1

        // h=1
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_P2

            CONV2D3X3H1_M2N4K2EXP_P1

                CONV2D3X3H1_M2N4K2EXP_P2

                    CONV2D3X3H1_M2N4K2EXP_P1

        // h=2
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_P2

            CONV2D3X3H1_M2N4K2EXP_P1

                CONV2D3X3H1_M2N4K2EXP_P2

                    CONV2D3X3H1_M2N4K2EXP_P1

                        CONV2D3X3H1_M2N4K2EXP_TAIL

        "_K2_EQ64_BR_S0_BRND%=:                               \n\t"
        "j                    _POST_PROC%=                    \n\t"

        // Branch S_1 special for M LE14 K=64----------------------

        "_K2_EQ64_BR_S1%=:                                    \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        // set weight ptr
        "li                   s1, 4608-128*9                  \n\t"  // set WS1

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        // h=0
        CONV2D3X3H1_PRELOAD_MT_LE14

            CONV2D3X3H1_PACK_COLSUM

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

        // h=1
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

        // h=2
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

                        CONV2D3X3H1_M2N4K2EXP_TAIL

        "_K2_EQ64_BR_S1_BRND%=:                               \n\t"
        "j                    _POST_PROC%=                    \n\t"

        // Branch S_2 special for K=128-----------------------------

        "_K2_EQ128_BR_S2%=:                                   \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        // set weight ptr
        "li                   s1, 4608-128*9                  \n\t"  // set WS1

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        // h=0
        CONV2D3X3H1_PRELOAD

            CONV2D3X3H1_PACK_COLSUM

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"

        CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

            CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                    CONV2D3X3H1_M2N4K2EXP_P1

        // h=1
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_P2

            CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                    CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                        CONV2D3X3H1_M2N4K2EXP_P1

        // h=2
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_P2

            CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                    CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2

                        CONV2D3X3H1_M2N4K2EXP_P1

                            CONV2D3X3H1_M2N4K2EXP_TAIL

        "_K2_EQ128_BR_S2_BRND%=:                              \n\t"
        "j                    _POST_PROC%=                    \n\t"

        // Branch S_3 special for M LE14 K=128---------------------

        "_K2_EQ128_BR_S3%=:                                   \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        // set weight ptr
        "li                   s1, 4608-128*9                  \n\t"  // set WS1

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        // h=0
        CONV2D3X3H1_PRELOAD_MT_LE14

            CONV2D3X3H1_PACK_COLSUM

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

        // h=1
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

        // h=2
        "addi                 %[W], %[W], 3*32*16             \n\t"
        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

                        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

                            CONV2D3X3H1_M2N4K2EXP_TAIL

        "_K2_EQ128_BR_S3_BRND%=:                              \n\t"
        "j                    _POST_PROC%=                    \n\t"

        //-----------------normal case----------------------------
        "_NORMAL_CASE_START%=:                                \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[COLS_SUM])               \n\t"
        "li                   t3, 3                           \n\t"  // set kh
        // 4*8N*32bit -> copy 2 time
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"

        // copy 2 time -> copy 4 time
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v8, v5, v5, 3                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v16, v6, v6, 3                  \n\t"
        "smt.vpack.vv         v24, v6, v6, 3                  \n\t"

        "smt.vpack.vv         v18, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v26, v7, v7, 3                  \n\t"

        "smt.vpack.vv         v20, v8, v8, 3                  \n\t"
        "smt.vpack.vv         v28, v8, v8, 3                  \n\t"

        "smt.vpack.vv         v22, v9, v9, 3                  \n\t"
        "smt.vpack.vv         v30, v9, v9, 3                  \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        // set weight ptr
        "li                   s1, 4608-128*9                  \n\t"  // set WS1
        "andi                 t5, %[KC], 1                    \n\t"

        // Branch select-------------------------------------------
        "li                   t4, 14                          \n\t"
        "bgt                  %[M], t4, _M_GT14%=             \n\t"

        "li                   t2, 2                           \n\t"
        "beq                  %[KC], t2, _K2_EQ32_BR4%=       \n\t"
        "li                   t2, 1                           \n\t"
        "beq                  %[KC], t2, _K1_EQ16_BR5%=       \n\t"
        "j                    _K2_GT32_BR3%=                  \n\t"

        "_M_GT14%=:                                           \n\t"
        "li                   t2, 2                           \n\t"
        "beq                  %[KC], t2, _K2_EQ32_BR1%=       \n\t"
        "li                   t2, 1                           \n\t"
        "beq                  %[KC], t2, _K1_EQ16_BR2%=       \n\t"

        // Branch 0------------------------------------------------
        "_K2_GT32_BR0%=:                                      \n\t"

        // Branch 0 normal
        "_KH3_BR0_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_PRELOAD

        "addi                 t2, t2, -1                      \n\t"
        "beqz                 t2, _KC2_BR0_LPND%=             \n\t"

        "_KC2_BR0_LPST%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_P1

            CONV2D3X3H1_M2N4K2EXP_P2

        "addi                 t2, t2, -1                      \n\t"  // IC LPND
        "bgtz                 t2, _KC2_BR0_LPST%=             \n\t"
        "_KC2_BR0_LPND%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_P1

            CONV2D3X3H1_M2N4K2EXP_TAIL

        "beqz                 t5, _KC2_BR0_EVEN_KC%=          \n\t"

        CONV2D3X3H1_PRELOAD

            CONV2D3X3H1_M2N4K1EXP

        "_KC2_BR0_EVEN_KC%=:                                  \n\t"

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR0_LPST%=             \n\t"  // kh LPND
        "_KH3_BR0_LPND%=:                                     \n\t"

        "j                    _POST_PROC%=                    \n\t"

        // Branch 1------------------------------------------------
        "_K2_EQ32_BR1%=:                                      \n\t"
        "_KH3_BR1_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD

            CONV2D3X3H1_M2N4K2EXP_P1

                CONV2D3X3H1_M2N4K2EXP_TAIL

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR1_LPST%=             \n\t"  // kh LPND
        "_KH3_BR1_LPND%=:                                     \n\t"

        "andi                 t2, %[KC], 1                    \n\t"
        "beqz                 t2, _POST_PROC%=                \n\t"

        // Branch 2------------------------------------------------
        "_K1_EQ16_BR2%=:                                      \n\t"
        "_KH3_BR2_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD

            CONV2D3X3H1_M2N4K1EXP

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR2_LPST%=             \n\t"  // kh LPND
        "_KH3_BR2_LPND%=:                                     \n\t"
        "j                    _POST_PROC%=                    \n\t"

        // Branch 3 For M less equal 14----------------------------
        "_K2_GT32_BR3%=:                                      \n\t"
        "_KH3_BR3_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_PRELOAD_MT_LE14

        "addi                 t2, t2, -1                      \n\t"
        "beqz                 t2, _KC2_BR3_LPND%=             \n\t"

        "_KC2_BR3_LPST%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

        "addi                 t2, t2, -1                      \n\t"  // IC LPND
        "bgtz                 t2, _KC2_BR3_LPST%=             \n\t"
        "_KC2_BR3_LPND%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

            CONV2D3X3H1_M2N4K2EXP_TAIL

        "beqz                 t5, _KC2_BR3_EVEN_KC%=          \n\t"

        CONV2D3X3H1_PRELOAD_MT_LE14

            CONV2D3X3H1_M2N4K1EXP

        "_KC2_BR3_EVEN_KC%=:                                  \n\t"

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR3_LPST%=             \n\t"  // kh LPND
        "_KH3_BR3_LPND%=:                                     \n\t"

        "j                    _POST_PROC%=                    \n\t"

        // Branch 4 For M less equal 14----------------------------
        "_K2_EQ32_BR4%=:                                      \n\t"
        "_KH3_BR4_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD_MT_LE14

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

                CONV2D3X3H1_M2N4K2EXP_TAIL

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR4_LPST%=             \n\t"  // kh LPND
        "_KH3_BR4_LPND%=:                                     \n\t"

        "andi                 t2, %[KC], 1                    \n\t"
        "beqz                 t2, _POST_PROC%=                \n\t"

        // Branch 5 For M less equal 14----------------------------
        "_K1_EQ16_BR5%=:                                      \n\t"
        "_KH3_BR5_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD_MT_LE14

            CONV2D3X3H1_M2N4K1EXP

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR5_LPST%=             \n\t"  // kh LPND
        "_KH3_BR5_LPND%=:                                     \n\t"

        // Branch END----------------------------------------------
        "_POST_PROC%=:                                        \n\t"

#if _USE_FP16_POSTPROC

        // Result =
        // (Accumulate(S32 -> F16 or F32) * scale(FP16) +BIAS(FP16)）
        "vsetvli              t0, zero, e16, mf2, tu, mu      \n\t"
        "vle16.v              v0, (%[SCALE])                  \n\t"  // N32*FP16=512bit
        // copy 1 time -> copy 2 time
        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t"
        "smt.vpack.vv         v4, v0, v0, 1                   \n\t"  // N8*FP16=128
                                                                   //
        "vsetvli              t0, zero, e16, m4, tu, mu       \n\t"  // forward
                                                                   // Int2Float
        "vfncvt.f.x.w         v8, v16                         \n\t"  // INT32 -> FP16
        "vfncvt.f.x.w         v12, v24                        \n\t"

        // copy 2 time -> copy 4 time
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "smt.vpack.vv         v6, v4, v4, 2                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v0, v6, v6, 2                   \n\t"
        "smt.vpack.vv         v2, v7, v7, 2                   \n\t"

        "vsetvli              t0, zero, e16, m4, tu, mu       \n\t"
        "vfmul.vv             v8, v8, v0                      \n\t"
        "vfmul.vv             v12, v12, v0                    \n\t"

        // bias
        "blez                 %[BIAS], CLIP%=                 \n\t"

        "vsetvli              t0, zero, e16, mf2, tu, mu      \n\t"
        "vle16.v              v0, (%[BIAS])                   \n\t"
        // copy 1 time -> copy 2 time
        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t"
        "smt.vpack.vv         v4, v0, v0, 1                   \n\t"

        // copy 2 time -> copy 4 time
        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t"
        "smt.vpack.vv         v6, v4, v4, 2                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v0, v6, v6, 2                   \n\t"
        "smt.vpack.vv         v2, v7, v7, 2                   \n\t"

        "vsetvli              t0, zero, e16, m4, tu, mu       \n\t"
        "vfadd.vv             v8, v8, v0                      \n\t"
        "vfadd.vv             v12, v12, v0                    \n\t"

        "CLIP%=:                                              \n\t"
        "vfcvt.x.f.v          v16, v8                         \n\t"  // M8N8
        "vfcvt.x.f.v          v24, v12                        \n\t"

        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t"
        "smt.vnspack.vv       v0, v16, v18, 1                 \n\t"  // M8N16
        "smt.vnspack.vv       v1, v24, v26, 1                 \n\t"
        "smt.vnspack.vv       v2, v17, v19, 1                 \n\t"
        "smt.vnspack.vv       v3, v25, v27, 1                 \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "smt.vpack.vv         v8, v0, v1, 1                   \n\t"  // M8N32
        "smt.vpack.vv         v10, v2, v3, 1                  \n\t"

        // MINMAX
        "vsetvli              t0, zero, e16, m4, tu, mu       \n\t"
        "vmax.vx              v8, v8, %[MIN]                  \n\t"
        "vmin.vx              v8, v8, %[MAX]                  \n\t"

        // 16 row in 4 VRF -> 16 VRF
        "vsetvli              t0, zero, e32, mf4, tu, mu      \n\t"
        "vmv.v.v              v16, v8                         \n\t"
        "vmv.v.v              v20, v9                         \n\t"
        "vmv.v.v              v24, v10                        \n\t"
        "vmv.v.v              v28, v11                        \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu      \n\t"
        "vslidedown.vi        v17, v8, 8                      \n\t"
        "vslidedown.vi        v21, v9, 8                      \n\t"
        "vslidedown.vi        v25, v10, 8                     \n\t"
        "vslidedown.vi        v29, v11, 8                     \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vslidedown.vi        v18, v8, 16                     \n\t"
        "vslidedown.vi        v19, v8, 24                     \n\t"
        "vslidedown.vi        v22, v9, 16                     \n\t"
        "vslidedown.vi        v23, v9, 24                     \n\t"
        "vslidedown.vi        v26, v10, 16                    \n\t"
        "vslidedown.vi        v27, v10, 24                    \n\t"
        "vslidedown.vi        v30, v11, 16                    \n\t"
        "vslidedown.vi        v31, v11, 24                    \n\t"
#else
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[SCALE])                  \n\t"
        // copy 1 time -> copy 2 time
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"  // forward
                                                                     // Int2Float
        "vfcvt.f.x.v          v16, v16                        \n\t"
        "vfcvt.f.x.v          v24, v24                        \n\t"

        // copy 2 time -> copy 4 time
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmul.vv             v16, v16, v8                    \n\t"
        "vfmul.vv             v24, v24, v8                    \n\t"

        // bias
        "blez                 %[BIAS], CLIP%=                 \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[BIAS])                   \n\t"
        // copy 1 time -> copy 2 time
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"

        // copy 2 time -> copy 4 time
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfadd.vv             v16, v16, v8                    \n\t"
        "vfadd.vv             v24, v24, v8                    \n\t"

        "CLIP%=:                                              \n\t"
        "vfcvt.x.f.v          v16, v16                        \n\t"
        "vfcvt.x.f.v          v24, v24                        \n\t"

        // ZP
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vadd.vx              v16, v16, %[ZP]                 \n\t"
        "vadd.vx              v24, v24, %[ZP]                 \n\t"

        // MINMAX
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vmax.vx              v16, v16, %[MIN]                \n\t"
        "vmax.vx              v24, v24, %[MIN]                \n\t"
        "vmin.vx              v16, v16, %[MAX]                \n\t"
        "vmin.vx              v24, v24, %[MAX]                \n\t"

        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t"
        "smt.vnspack.vv       v0, v16, v18, 2                 \n\t"
        "smt.vnspack.vv       v1, v20, v22, 2                 \n\t"
        "smt.vnspack.vv       v2, v17, v19, 2                 \n\t"
        "smt.vnspack.vv       v3, v21, v23, 2                 \n\t"
        "smt.vnspack.vv       v4, v24, v26, 2                 \n\t"
        "smt.vnspack.vv       v5, v28, v30, 2                 \n\t"
        "smt.vnspack.vv       v6, v25, v27, 2                 \n\t"
        "smt.vnspack.vv       v7, v29, v31, 2                 \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "smt.vnspack.vv       v8, v0, v1, 2                   \n\t"
        "smt.vnspack.vv       v9, v2, v3, 2                   \n\t"
        "smt.vnspack.vv       v10, v4, v5, 2                  \n\t"
        "smt.vnspack.vv       v11, v6, v7, 2                  \n\t"

        // 16 row in 4 VRF -> 16 VRF
        "vsetvli              t0, zero, e32, mf4, tu, mu      \n\t"
        "vmv.v.v              v16, v8                         \n\t"
        "vmv.v.v              v20, v9                         \n\t"
        "vmv.v.v              v24, v10                        \n\t"
        "vmv.v.v              v28, v11                        \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu      \n\t"
        "vslidedown.vi        v17, v8, 8                      \n\t"
        "vslidedown.vi        v21, v9, 8                      \n\t"
        "vslidedown.vi        v25, v10, 8                     \n\t"
        "vslidedown.vi        v29, v11, 8                     \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vslidedown.vi        v18, v8, 16                     \n\t"
        "vslidedown.vi        v19, v8, 24                     \n\t"
        "vslidedown.vi        v22, v9, 16                     \n\t"
        "vslidedown.vi        v23, v9, 24                     \n\t"
        "vslidedown.vi        v26, v10, 16                    \n\t"
        "vslidedown.vi        v27, v10, 24                    \n\t"
        "vslidedown.vi        v30, v11, 16                    \n\t"
        "vslidedown.vi        v31, v11, 24                    \n\t"
#endif
        "li                   t2, 16                          \n\t"
        "blt                  %[M], t2, _ST_M_LT16_BR1%=      \n\t"
        // STORE Equal 16M-----------------------------------------
        "_ST_M_EQ16_BR0%=:                                    \n\t"
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t"
        "vse8.v               v16, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v17, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v18, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v19, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v20, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v21, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v22, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v23, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"

        "vse8.v               v24, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v25, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v26, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v27, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v28, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v29, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v30, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v31, (%[C])                     \n\t"
        "j                    _FUNC_END%=                     \n\t"

        // STORE Less than 16M-------------------------------------
        "_ST_M_LT16_BR1%=:                                    \n\t"
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t"
        "vse8.v               v16, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v17, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v18, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v19, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v20, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v21, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v22, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v23, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v24, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v25, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v26, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v27, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v28, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v29, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v30, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"
        "vse8.v               v31, (%[C])                     \n\t"

        "_FUNC_END%=:                                         \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
          [SCALE] "+r"(scale), [BIAS] "+r"(bias)
        : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc), [FS2] "r"(feature_stride_2),
          [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
        : "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4");

    return;
}  // End of _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride1

SPINE_FORCE_INLINE void _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride2(size_t          m,
                                                                          size_t          n,
                                                                          size_t          kc,
                                                                          const int8_t *  a,
                                                                          const void *    w,
                                                                          const void *    bias,
                                                                          const int32_t * cols_sum,
                                                                          const float *   scale,
                                                                          int8_t *        c,
                                                                          size_t          feature_stride_1,
                                                                          size_t          feature_stride_2,
                                                                          size_t          c_stride,
                                                                          int32_t         min_value,
                                                                          int32_t         max_value,
                                                                          int32_t         zero_point) {
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 32);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[COLS_SUM])               \n\t"
        "li                   t3, 3                           \n\t"  // set kh

        // 4*8N*32bit -> copy 2 time
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"

        // copy 2 time -> copy 4 time
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v8, v5, v5, 3                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v16, v6, v6, 3                  \n\t"
        "smt.vpack.vv         v24, v6, v6, 3                  \n\t"

        "smt.vpack.vv         v18, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v26, v7, v7, 3                  \n\t"

        "smt.vpack.vv         v20, v8, v8, 3                  \n\t"
        "smt.vpack.vv         v28, v8, v8, 3                  \n\t"

        "smt.vpack.vv         v22, v9, v9, 3                  \n\t"
        "smt.vpack.vv         v30, v9, v9, 3                  \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        // set weight ptr
        "li                   s1, 4608-128*9                  \n\t"  // set WS1
        "andi                 t5, %[KC], 1                    \n\t"

        // Branch select-------------------------------------------
        "li                   t4, 6                           \n\t"
        "bgt                  %[M], t4, _M_GT6%=              \n\t"

        "li                   t2, 2                           \n\t"
        "beq                  %[KC], t2, _K2_EQ32_BR4%=       \n\t"
        "li                   t2, 1                           \n\t"
        "beq                  %[KC], t2, _K1_EQ16_BR5%=       \n\t"
        "j                    _K2_GT32_BR3%=                  \n\t"

        "_M_GT6%=:                                            \n\t"
        "li                   t2, 2                           \n\t"
        "beq                  %[KC], t2, _K2_EQ32_BR1%=       \n\t"
        "li                   t2, 1                           \n\t"
        "beq                  %[KC], t2, _K1_EQ16_BR2%=       \n\t"

        // Branch 0------------------------------------------------
        "_K2_GT32_BR0%=:                                      \n\t"
        "_KH3_BR0_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_PRELOAD

        "addi                 t2, t2, -1                      \n\t"
        "beqz                 t2, _KC2_BR0_LPND%=             \n\t"

        "_KC2_BR0_LPST%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_P1

            CONV2D3X3H1_M2N4K2EXP_P2

        "addi                 t2, t2, -1                      \n\t"  // IC LPND
        "bgtz                 t2, _KC2_BR0_LPST%=             \n\t"
        "_KC2_BR0_LPND%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_P1

            CONV2D3X3H1_M2N4K2EXP_TAIL

        "beqz                 t5, _KC2_BR0_EVEN_KC%=          \n\t"

        CONV2D3X3H1_PRELOAD CONV2D3X3H1_M2N4K1EXP

        "_KC2_BR0_EVEN_KC%=:                                  \n\t"

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR0_LPST%=             \n\t"  // kh LPND
        "_KH3_BR0_LPND%=:                                     \n\t"

        "j                    _POST_PROC%=                    \n\t"

        // Branch 1------------------------------------------------
        "_K2_EQ32_BR1%=:                                      \n\t"
        "_KH3_BR1_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD

            CONV2D3X3H1_M2N4K2EXP_P1

                CONV2D3X3H1_M2N4K2EXP_TAIL

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR1_LPST%=             \n\t"  // kh LPND
        "_KH3_BR1_LPND%=:                                     \n\t"

        "andi                 t2, %[KC], 1                    \n\t"
        "beqz                 t2, _POST_PROC%=                \n\t"

        // Branch 2------------------------------------------------
        "_K1_EQ16_BR2%=:                                      \n\t"
        "_KH3_BR2_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD CONV2D3X3H1_M2N4K1EXP

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR2_LPST%=             \n\t"  // kh LPND
        "_KH3_BR2_LPND%=:                                     \n\t"
        "j                    _POST_PROC%=                    \n\t"

        // Branch 3 For M less equal 6---------------------------
        "_K2_GT32_BR3%=:                                      \n\t"
        "_KH3_BR3_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"
        "srli                 t2, %[KC], 1                    \n\t"

        CONV2D3X3H1_PRELOAD_MT_LE14

        "addi                 t2, t2, -1                      \n\t"
        "beqz                 t2, _KC2_BR3_LPND%=             \n\t"

        "_KC2_BR3_LPST%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2

        "addi                 t2, t2, -1                      \n\t"  // IC LPND
        "bgtz                 t2, _KC2_BR3_LPST%=             \n\t"
        "_KC2_BR3_LPND%=:                                     \n\t"

        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

            CONV2D3X3H1_M2N4K2EXP_TAIL

        "beqz                 t5, _KC2_BR3_EVEN_KC%=          \n\t"

        CONV2D3X3H1_PRELOAD

            CONV2D3X3H1_M2N4K1EXP

        "_KC2_BR3_EVEN_KC%=:                                  \n\t"

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR3_LPST%=             \n\t"  // kh LPND
        "_KH3_BR3_LPND%=:                                     \n\t"

        "j                    _POST_PROC%=                    \n\t"

        // Branch 4 For M less equal 6-----------------------------
        "_K2_EQ32_BR4%=:                                      \n\t"
        "_KH3_BR4_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD_MT_LE14

            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1

                CONV2D3X3H1_M2N4K2EXP_TAIL

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR4_LPST%=             \n\t"  // kh LPND
        "_KH3_BR4_LPND%=:                                     \n\t"

        "andi                 t2, %[KC], 1                    \n\t"
        "beqz                 t2, _POST_PROC%=                \n\t"

        // Branch 5 For M less equal 6-----------------------------
        "_K1_EQ16_BR5%=:                                      \n\t"
        "_KH3_BR5_LPST%=:                                     \n\t"

        "mv                   s2, %[W]                        \n\t"
        "addi                 s3, %[W], 128*1                 \n\t"
        "addi                 s4, %[W], 128*2                 \n\t"

        "mv                   a1, %[A]                        \n\t"
        "addi                 a2, %[A], 8*16                  \n\t"
        "add                  a3, %[A], %[FS2]                \n\t"
        "add                  %[A], %[A], %[FS1]              \n\t"

        CONV2D3X3H1_PRELOAD_MT_LE14

            CONV2D3X3H1_M2N4K1EXP

        "addi                 %[W], %[W], 3*32*16             \n\t"
        "addi                 t3, t3, -1                      \n\t"
        "bgtz                 t3, _KH3_BR5_LPST%=             \n\t"  // kh LPND
        "_KH3_BR5_LPND%=:                                     \n\t"

        // Branch END----------------------------------------------
        "_POST_PROC%=:                                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[SCALE])                  \n\t"

        // copy 1 time -> copy 2 time
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"  // forward
                                                                     // Int2Float
        "vfcvt.f.x.v          v16, v16                        \n\t"
        "vfcvt.f.x.v          v24, v24                        \n\t"

        // copy 2 time -> copy 4 time
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmul.vv             v16, v16, v8                    \n\t"
        "vfmul.vv             v24, v24, v8                    \n\t"

        // bias
        "blez                 %[BIAS], CLIP%=                 \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[BIAS])                   \n\t"

        // copy 1 time -> copy 2 time
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"

        // copy 2 time -> copy 4 time
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t"

        // copy 4 time -> copy 8 time
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfadd.vv             v16, v16, v8                    \n\t"
        "vfadd.vv             v24, v24, v8                    \n\t"

        "CLIP%=:                                              \n\t"
        "vfcvt.x.f.v          v16, v16                        \n\t"
        "vfcvt.x.f.v          v24, v24                        \n\t"

        // ZP
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vadd.vx              v16, v16, %[ZP]                 \n\t"
        "vadd.vx              v24, v24, %[ZP]                 \n\t"

        // MINMAX
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vmax.vx              v16, v16, %[MIN]                \n\t"
        "vmax.vx              v24, v24, %[MIN]                \n\t"
        "vmin.vx              v16, v16, %[MAX]                \n\t"
        "vmin.vx              v24, v24, %[MAX]                \n\t"

        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t"
        "smt.vnspack.vv       v0, v16, v18, 2                 \n\t"
        "smt.vnspack.vv       v1, v20, v22, 2                 \n\t"
        "smt.vnspack.vv       v2, v17, v19, 2                 \n\t"
        "smt.vnspack.vv       v3, v21, v23, 2                 \n\t"
        "smt.vnspack.vv       v4, v24, v26, 2                 \n\t"
        "smt.vnspack.vv       v5, v28, v30, 2                 \n\t"
        "smt.vnspack.vv       v6, v25, v27, 2                 \n\t"
        "smt.vnspack.vv       v7, v29, v31, 2                 \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "smt.vnspack.vv       v8, v0, v1, 2                   \n\t"
        "smt.vnspack.vv       v9, v2, v3, 2                   \n\t"
        "smt.vnspack.vv       v10, v4, v5, 2                  \n\t"
        "smt.vnspack.vv       v11, v6, v7, 2                  \n\t"

        // 8 row in 4 VRF -> 8 VRF
        "vsetvli              t0, zero, e32, mf4, tu, mu      \n\t"
        "vmv.v.v              v16, v8                         \n\t"
        "vmv.v.v              v20, v9                         \n\t"
        "vmv.v.v              v24, v10                        \n\t"
        "vmv.v.v              v28, v11                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vslidedown.vi        v18, v8, 16                     \n\t"
        "vslidedown.vi        v22, v9, 16                     \n\t"
        "vslidedown.vi        v26, v10, 16                    \n\t"
        "vslidedown.vi        v30, v11, 16                    \n\t"

        "li                   t2, 8                           \n\t"
        "blt                  %[M], t2, _ST_M_LT8_BR1%=       \n\t"
        // STORE Equal 8M-----------------------------------------
        "_ST_M_EQ8_BR0%=:                                     \n\t"
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t"
        "vse8.v               v16, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v18, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v20, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v22, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"

        "vse8.v               v24, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v26, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v28, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v30, (%[C])                     \n\t"
        "j                    _FUNC_END%=                     \n\t"

        // STORE Less than 8M--------------------------------------
        "_ST_M_LT8_BR1%=:                                     \n\t"
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t"
        "vse8.v               v16, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v18, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v20, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v22, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v24, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v26, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v28, (%[C])                     \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "addi                 %[M], %[M], -1                  \n\t"
        "blez                 %[M], _FUNC_END%=               \n\t"

        "vse8.v               v30, (%[C])                     \n\t"

        "_FUNC_END%=:                                         \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
          [SCALE] "+r"(scale), [BIAS] "+r"(bias)
        : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc), [FS2] "r"(feature_stride_2),
          [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
        : "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4");

    return;
}  // End of _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride2

// direct_conv2d_quantize_channel 3x3h2

SPINE_FORCE_INLINE void _spe_sliding_gemm_requant_impl_h1m8n32k16_conv3x3_s1(size_t          m,
                                                                             size_t          n,
                                                                             size_t          kc,
                                                                             const int8_t *  a,
                                                                             const void *    w,
                                                                             const void *    bias,
                                                                             const int32_t * cols_sum,
                                                                             const float *   scale,
                                                                             int8_t *        c,
                                                                             size_t          a_row_stride,
                                                                             size_t          a_tile_stride,
                                                                             size_t          c_row_stride,
                                                                             size_t          c_channel_stride,
                                                                             int32_t         zero_point) {
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v0, (%[COLS_SUM])                \n\t"
        // set kernel_h
        "li                   t3, 3                            \n\t"
        "li                   t5, 8*16*4*7                     \n\t"
        //set weight row stride
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t"
        "smt.vpack.vv         v8, v5, v5, 3                    \n\t"
        "smt.vpack.vv         v24, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v26, v7, v7, 3                   \n\t"
        "smt.vpack.vv         v28, v8, v8, 3                   \n\t"
        "smt.vpack.vv         v30, v9, v9, 3                   \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t"
        ".align               4                                \n\t"
        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 8*16                   \n\t"
        "addi                 s3, %[W], 8*16*2                 \n\t"
        "addi                 s4, %[W], 8*16*3                 \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "add                  a2, a1, %[ATS]                   \n\t"
        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x8x2c8s3_KC1%=         \n\t"

        PRELOAD_H1M8N32K16_P1 PRELOAD_H1M8N32K16_P2

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x8x2c8s3_KC4%=         \n\t"
        "MAINLOOP_8x8x2c8s3_KC4%=:                             \n\t"

        CONV2D3X3H2_H1M8N32K16_M1 CONV2D3X3H2_H1M8N32K16_M2

            CONV2D3X3H2_H1M8N32K16_M3 CONV2D3X3H2_H1M8N32K16_M4

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x8x2c8s3_KC4%=     \n\t"
        "TAIL_8x8x2c8s3_KC4%=:                                 \n\t"

        CONV2D3X3H2_H1M8N32K16_M1 CONV2D3X3H2_H1M8N32K16_M2

            CONV2D3X3H2_H1M8N32K16_E3 CONV2D3X3H2_H1M8N32K16_E4

        "TAIL_8x8x2c8s3_KC1%=:                                 \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"
        "TAILLOOP_8x8x2c8s3_KC1%=:                             \n\t"

        PRELOAD_H1M8N32K16_P1

            CONV2D3X3H2_H1M8N32K16_T

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x8x2c8s3_KC1%=     \n\t"
        "SLIDEDOWN%=:                                          \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "addi                 %[W], %[W], 3*16*32              \n\t"
        "add                  %[A], %[A], %[ARS]               \n\t"
        "bgtz                 t3, START%=                      \n\t"
        "POST_PROCESS%=:                                       \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v0, (%[SCALE])                   \n\t"
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t"
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"

        "vfcvt.f.x.v          v24, v24                         \n\t"
        "vfmul.vv             v24, v24, v8                     \n\t"
        "blez                 %[BIAS], CLIP%=                  \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v0, (%[BIAS])                    \n\t"
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t"
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfadd.vv             v24, v24, v8                     \n\t"

        "CLIP%=:                                               \n\t"
        "vfcvt.x.f.v          v24, v24                         \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "srai                 s1, %[ZP], 16                    \n\t"
        "srai                 s2, %[ZP], 8                     \n\t"
        "andi                 s3, %[ZP], 0xff                  \n\t"
        "andi                 s2, s2, 0xff                     \n\t"
        "smt.vpack.vv         v8, v24, v26, 2                  \n\t"
        "smt.vpack.vv         v10, v28, v30, 2                 \n\t"
        "smt.vpack.vv         v12, v25, v27, 2                 \n\t"
        "smt.vpack.vv         v14, v29, v31, 2                 \n\t"
        "smt.vpack.vv         v24, v8, v10, 3                  \n\t"
        "smt.vpack.vv         v26, v9, v11, 3                  \n\t"
        "smt.vpack.vv         v28, v12, v14, 3                 \n\t"
        "smt.vpack.vv         v30, v13, v15, 3                 \n\t"

        "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v25, v25, zero                   \n\t"
        "vnclip.wx            v26, v26, zero                   \n\t"
        "vnclip.wx            v27, v27, zero                   \n\t"
        "vnclip.wx            v28, v28, zero                   \n\t"
        "vnclip.wx            v29, v29, zero                   \n\t"
        "vnclip.wx            v30, v30, zero                   \n\t"
        "vnclip.wx            v31, v31, zero                   \n\t"

        "vsadd.vx             v24, v24, s1                     \n\t"
        "vsadd.vx             v25, v25, s1                     \n\t"
        "vsadd.vx             v26, v26, s1                     \n\t"
        "vsadd.vx             v27, v27, s1                     \n\t"
        "vsadd.vx             v28, v28, s1                     \n\t"
        "vsadd.vx             v29, v29, s1                     \n\t"
        "vsadd.vx             v30, v30, s1                     \n\t"
        "vsadd.vx             v31, v31, s1                     \n\t"

        "vsetvli              t0, zero, e8, mf4, tu, mu        \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v25, v25, zero                   \n\t"
        "vnclip.wx            v26, v26, zero                   \n\t"
        "vnclip.wx            v27, v27, zero                   \n\t"
        "vnclip.wx            v28, v28, zero                   \n\t"
        "vnclip.wx            v29, v29, zero                   \n\t"
        "vnclip.wx            v30, v30, zero                   \n\t"
        "vnclip.wx            v31, v31, zero                   \n\t"

        "vmax.vx              v24, v24, s3                     \n\t"
        "vmax.vx              v25, v25, s3                     \n\t"
        "vmax.vx              v26, v26, s3                     \n\t"
        "vmax.vx              v27, v27, s3                     \n\t"
        "vmax.vx              v28, v28, s3                     \n\t"
        "vmax.vx              v29, v29, s3                     \n\t"
        "vmax.vx              v30, v30, s3                     \n\t"
        "vmax.vx              v31, v31, s3                     \n\t"

        "vmin.vx              v24, v24, s2                     \n\t"
        "vmin.vx              v25, v25, s2                     \n\t"
        "vmin.vx              v26, v26, s2                     \n\t"
        "vmin.vx              v27, v27, s2                     \n\t"
        "vmin.vx              v28, v28, s2                     \n\t"
        "vmin.vx              v29, v29, s2                     \n\t"
        "vmin.vx              v30, v30, s2                     \n\t"
        "vmin.vx              v31, v31, s2                     \n\t"

        "li                   t2, 7                            \n\t"
        "vsetvli              t0, %[N], e8, mf4, tu, mu        \n\t"
        "bge                  %[M], t2, SAVE_M7%=              \n\t"
        "addi                 a2, %[C], 0                      \n\t"
        "vse8.v               v24, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v25, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v26, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v27, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v28, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v29, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v30, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v31, (a2)                        \n\t"
        "jal                  x0, QUIT%=                       \n\t"

        "SAVE_M7%=:                                            \n\t"
        "addi                 a1, %[C], 0                      \n\t"
        "add                  a2, %[C], %[CS]                  \n\t"
        "add                  t3, a2, %[CS]                    \n\t"
        "add                  t5, t3, %[CS]                    \n\t"
        "add                  s1, t5, %[CS]                    \n\t"
        "add                  s2, s1, %[CS]                    \n\t"
        "add                  s3, s2, %[CS]                    \n\t"
        "add                  s4, s3, %[CS]                    \n\t"
        "vse8.v               v24, (a1)                        \n\t"
        "vse8.v               v25, (a2)                        \n\t"
        "vse8.v               v26, (t3)                        \n\t"
        "vse8.v               v27, (t5)                        \n\t"
        "vse8.v               v28, (s1)                        \n\t"
        "vse8.v               v29, (s2)                        \n\t"
        "vse8.v               v30, (s3)                        \n\t"

        "ble                  %[M], t2, QUIT%=                 \n\t"
        "SAVE_M8%=:                                            \n\t"
        "vse8.v               v31, (s4)                        \n\t"
        "jal                  x0, QUIT%=                       \n\t"
        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
        : [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
          [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale), [N] "r"(n),
          [C] "r"(c)
        : "cc", "t0", "t2", "t3", "t5", "a1", "a2", "s1", "s2", "s3", "s4");

    return;
}

SPINE_FORCE_INLINE void _spe_sliding_gemm_requant_impl_h2m8n32k16_conv3x3_s1(size_t          m,
                                                                             size_t          n,
                                                                             size_t          kc,
                                                                             const int8_t *  a,
                                                                             const void *    w,
                                                                             const void *    bias,
                                                                             const int32_t * cols_sum,
                                                                             const float *   scale,
                                                                             int8_t *        c,
                                                                             size_t          a_row_stride,
                                                                             size_t          a_tile_stride,
                                                                             size_t          c_row_stride,
                                                                             size_t          c_channel_stride,
                                                                             int32_t         zero_point) {
    __asm__ volatile(
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v0, (%[COLS_SUM])                \n\t"
        // set kernel_h
        "li                   t3, 3                            \n\t"
        "li                   t5, 8*16*4*7                     \n\t"
        //set weight row stride
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t"
        "smt.vpack.vv         v8, v5, v5, 3                    \n\t"
        "smt.vpack.vv         v16, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v18, v7, v7, 3                   \n\t"
        "smt.vpack.vv         v20, v8, v8, 3                   \n\t"
        "smt.vpack.vv         v22, v9, v9, 3                   \n\t"
        "smt.vpack.vv         v24, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v26, v7, v7, 3                   \n\t"
        "smt.vpack.vv         v28, v8, v8, 3                   \n\t"
        "smt.vpack.vv         v30, v9, v9, 3                   \n\t"

        "vsetvli              t2, zero, e8, m1, tu, mu         \n\t"
        ".align               4                                \n\t"
        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 8*16                   \n\t"
        "addi                 s3, %[W], 8*16*2                 \n\t"
        "addi                 s4, %[W], 8*16*3                 \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "add                  a3, %[A], %[ARS]                 \n\t"
        "add                  a2, a1, %[ATS]                   \n\t"
        "add                  a4, a3, %[ATS]                   \n\t"
        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x8x2c8s3_KC1%=         \n\t"

        CONV2D3X3H2_PRELOAD_H2M8N32K16

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x8x2c8s3_KC4%=         \n\t"
        "MAINLOOP_8x8x2c8s3_KC4%=:                             \n\t"

        CONV2D3X3H2_H2M8N32K16_M1 CONV2D3X3H2_H2M8N32K16_M2

            CONV2D3X3H2_H2M8N32K16_M3 CONV2D3X3H2_H2M8N32K16_M4

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x8x2c8s3_KC4%=     \n\t"
        "TAIL_8x8x2c8s3_KC4%=:                                 \n\t"

        CONV2D3X3H2_H2M8N32K16_M1 CONV2D3X3H2_H2M8N32K16_M2

            CONV2D3X3H2_H2M8N32K16_M3 CONV2D3X3H2_H2M8N32K16_E4

        "TAIL_8x8x2c8s3_KC1%=:                                 \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"
        "TAILLOOP_8x8x2c8s3_KC1%=:                             \n\t"

        CONV2D3X3H2_PRELOAD_H2M8N32K16

            CONV2D3X3H2_H2M8N32K16_T

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x8x2c8s3_KC1%=     \n\t"
        "SLIDEDOWN%=:                                          \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "addi                 %[W], %[W], 3*16*32              \n\t"
        "add                  %[A], %[A], %[ARS]               \n\t"
        "bgtz                 t3, START%=                      \n\t"
        "POST_PROCESS%=:                                       \n\t"
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v0, (%[SCALE])                   \n\t"
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t"
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t"

        "vsetvli              t2, zero, e32, m8, tu, mu        \n\t"
        "vfcvt.f.x.v          v16, v16                         \n\t"
        "vfcvt.f.x.v          v24, v24                         \n\t"
        "vfmul.vv             v16, v16, v8                     \n\t"
        "vfmul.vv             v24, v24, v8                     \n\t"
        "blez                 %[BIAS], CLIP%=                  \n\t"
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v0, (%[BIAS])                    \n\t"
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t"
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t"
        "vsetvli              t2, zero, e32, m8, tu, mu        \n\t"
        "vfadd.vv             v16, v16, v8                     \n\t"
        "vfadd.vv             v24, v24, v8                     \n\t"
        "CLIP%=:                                               \n\t"
        "vfcvt.x.f.v          v16, v16                         \n\t"
        "vfcvt.x.f.v          v24, v24                         \n\t"
        "srai                 a1, %[ZP], 16                    \n\t"
        "srai                 a2, %[ZP], 8                     \n\t"
        "andi                 a3, %[ZP], 0xff                  \n\t"
        "andi                 a2, a2, 0xff                     \n\t"
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t"
        "smt.vpack.vv         v0, v16, v18, 2                  \n\t"
        "smt.vpack.vv         v2, v20, v22, 2                  \n\t"
        "smt.vpack.vv         v4, v17, v19, 2                  \n\t"
        "smt.vpack.vv         v6, v21, v23, 2                  \n\t"
        "smt.vpack.vv         v8, v24, v26, 2                  \n\t"
        "smt.vpack.vv         v10, v28, v30, 2                 \n\t"
        "smt.vpack.vv         v12, v25, v27, 2                 \n\t"
        "smt.vpack.vv         v14, v29, v31, 2                 \n\t"
        "smt.vpack.vv         v16, v0, v2, 3                   \n\t"
        "smt.vpack.vv         v18, v1, v3, 3                   \n\t"
        "smt.vpack.vv         v20, v4, v6, 3                   \n\t"
        "smt.vpack.vv         v22, v5, v7, 3                   \n\t"
        "smt.vpack.vv         v24, v8, v10, 3                  \n\t"
        "smt.vpack.vv         v26, v9, v11, 3                  \n\t"
        "smt.vpack.vv         v28, v12, v14, 3                 \n\t"
        "smt.vpack.vv         v30, v13, v15, 3                 \n\t"

        "vsetvli              t2, zero, e16, mf2, tu, mu       \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v17, v17, zero                   \n\t"
        "vnclip.wx            v18, v18, zero                   \n\t"
        "vnclip.wx            v19, v19, zero                   \n\t"
        "vnclip.wx            v20, v20, zero                   \n\t"
        "vnclip.wx            v21, v21, zero                   \n\t"
        "vnclip.wx            v22, v22, zero                   \n\t"
        "vnclip.wx            v23, v23, zero                   \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v25, v25, zero                   \n\t"
        "vnclip.wx            v26, v26, zero                   \n\t"
        "vnclip.wx            v27, v27, zero                   \n\t"
        "vnclip.wx            v28, v28, zero                   \n\t"
        "vnclip.wx            v29, v29, zero                   \n\t"
        "vnclip.wx            v30, v30, zero                   \n\t"
        "vnclip.wx            v31, v31, zero                   \n\t"

        "vsadd.vx             v16, v16, a1                     \n\t"
        "vsadd.vx             v17, v17, a1                     \n\t"
        "vsadd.vx             v18, v18, a1                     \n\t"
        "vsadd.vx             v19, v19, a1                     \n\t"
        "vsadd.vx             v20, v20, a1                     \n\t"
        "vsadd.vx             v21, v21, a1                     \n\t"
        "vsadd.vx             v22, v22, a1                     \n\t"
        "vsadd.vx             v23, v23, a1                     \n\t"
        "vsadd.vx             v24, v24, a1                     \n\t"
        "vsadd.vx             v25, v25, a1                     \n\t"
        "vsadd.vx             v26, v26, a1                     \n\t"
        "vsadd.vx             v27, v27, a1                     \n\t"
        "vsadd.vx             v28, v28, a1                     \n\t"
        "vsadd.vx             v29, v29, a1                     \n\t"
        "vsadd.vx             v30, v30, a1                     \n\t"
        "vsadd.vx             v31, v31, a1                     \n\t"

        "vsetvli              t2, zero, e8, mf4, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v17, v17, zero                   \n\t"
        "vnclip.wx            v18, v18, zero                   \n\t"
        "vnclip.wx            v19, v19, zero                   \n\t"
        "vnclip.wx            v20, v20, zero                   \n\t"
        "vnclip.wx            v21, v21, zero                   \n\t"
        "vnclip.wx            v22, v22, zero                   \n\t"
        "vnclip.wx            v23, v23, zero                   \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v25, v25, zero                   \n\t"
        "vnclip.wx            v26, v26, zero                   \n\t"
        "vnclip.wx            v27, v27, zero                   \n\t"
        "vnclip.wx            v28, v28, zero                   \n\t"
        "vnclip.wx            v29, v29, zero                   \n\t"
        "vnclip.wx            v30, v30, zero                   \n\t"
        "vnclip.wx            v31, v31, zero                   \n\t"

        "vmax.vx              v16, v16, a3                     \n\t"
        "vmax.vx              v17, v17, a3                     \n\t"
        "vmax.vx              v18, v18, a3                     \n\t"
        "vmax.vx              v19, v19, a3                     \n\t"
        "vmax.vx              v20, v20, a3                     \n\t"
        "vmax.vx              v21, v21, a3                     \n\t"
        "vmax.vx              v22, v22, a3                     \n\t"
        "vmax.vx              v23, v23, a3                     \n\t"
        "vmax.vx              v24, v24, a3                     \n\t"
        "vmax.vx              v25, v25, a3                     \n\t"
        "vmax.vx              v26, v26, a3                     \n\t"
        "vmax.vx              v27, v27, a3                     \n\t"
        "vmax.vx              v28, v28, a3                     \n\t"
        "vmax.vx              v29, v29, a3                     \n\t"
        "vmax.vx              v30, v30, a3                     \n\t"
        "vmax.vx              v31, v31, a3                     \n\t"

        "vmin.vx              v16, v16, a2                     \n\t"
        "vmin.vx              v17, v17, a2                     \n\t"
        "vmin.vx              v18, v18, a2                     \n\t"
        "vmin.vx              v19, v19, a2                     \n\t"
        "vmin.vx              v20, v20, a2                     \n\t"
        "vmin.vx              v21, v21, a2                     \n\t"
        "vmin.vx              v22, v22, a2                     \n\t"
        "vmin.vx              v23, v23, a2                     \n\t"
        "vmin.vx              v24, v24, a2                     \n\t"
        "vmin.vx              v25, v25, a2                     \n\t"
        "vmin.vx              v26, v26, a2                     \n\t"
        "vmin.vx              v27, v27, a2                     \n\t"
        "vmin.vx              v28, v28, a2                     \n\t"
        "vmin.vx              v29, v29, a2                     \n\t"
        "vmin.vx              v30, v30, a2                     \n\t"
        "vmin.vx              v31, v31, a2                     \n\t"

        "li                   t2, 7                            \n\t"
        "vsetvli              t3, %[N], e8, mf4, tu, mu        \n\t"
        "bge                  %[M], t2, SAVE_M7%=              \n\t"
        "addi                 a1, %[C], 0                      \n\t"
        "add                  a2, %[C], %[CRS]                 \n\t"
        "vse8.v               v16, (a1)                        \n\t"
        "add                  a1, a1, %[CS]                    \n\t"
        "vse8.v               v24, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v17, (a1)                        \n\t"
        "add                  a1, a1, %[CS]                    \n\t"
        "vse8.v               v25, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v18, (a1)                        \n\t"
        "add                  a1, a1, %[CS]                    \n\t"
        "vse8.v               v26, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v19, (a1)                        \n\t"
        "add                  a1, a1, %[CS]                    \n\t"
        "vse8.v               v27, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v20, (a1)                        \n\t"
        "add                  a1, a1, %[CS]                    \n\t"
        "vse8.v               v28, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v21, (a1)                        \n\t"
        "add                  a1, a1, %[CS]                    \n\t"
        "vse8.v               v29, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v22, (a1)                        \n\t"
        "add                  a1, a1, %[CS]                    \n\t"
        "vse8.v               v30, (a2)                        \n\t"
        "add                  a2, a2, %[CS]                    \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v23, (a1)                        \n\t"
        "vse8.v               v31, (a2)                        \n\t"
        "jal                  x0, QUIT%=                       \n\t"

        "SAVE_M7%=:                                            \n\t"
        "addi                 a1, %[C], 0                      \n\t"
        "add                  a2, %[C], %[CS]                  \n\t"
        "add                  a3, a2, %[CS]                    \n\t"
        "add                  a4, a3, %[CS]                    \n\t"
        "add                  s1, a4, %[CS]                    \n\t"
        "add                  s2, s1, %[CS]                    \n\t"
        "add                  s3, s2, %[CS]                    \n\t"
        "add                  s4, s3, %[CS]                    \n\t"

        "vse8.v               v16, (a1)                        \n\t"
        "vse8.v               v17, (a2)                        \n\t"
        "vse8.v               v18, (a3)                        \n\t"
        "vse8.v               v19, (a4)                        \n\t"
        "vse8.v               v20, (s1)                        \n\t"
        "vse8.v               v21, (s2)                        \n\t"
        "vse8.v               v22, (s3)                        \n\t"

        "add                  a1, a1, %[CRS]                   \n\t"
        "add                  a2, a2, %[CRS]                   \n\t"
        "add                  a3, a3, %[CRS]                   \n\t"
        "add                  a4, a4, %[CRS]                   \n\t"
        "add                  s1, s1, %[CRS]                   \n\t"
        "add                  s2, s2, %[CRS]                   \n\t"
        "add                  s3, s3, %[CRS]                   \n\t"
        "add                  t5, s4, %[CRS]                   \n\t"

        "vse8.v               v24, (a1)                        \n\t"
        "vse8.v               v25, (a2)                        \n\t"
        "vse8.v               v26, (a3)                        \n\t"
        "vse8.v               v27, (a4)                        \n\t"
        "vse8.v               v28, (s1)                        \n\t"
        "vse8.v               v29, (s2)                        \n\t"
        "vse8.v               v30, (s3)                        \n\t"

        "ble                  %[M], t2, QUIT%=                 \n\t"
        "SAVE_M8%=:                                            \n\t"
        "vse8.v               v23, (s4)                        \n\t"
        "vse8.v               v31, (t5)                        \n\t"
        "jal                  x0, QUIT%=                       \n\t"
        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
        : [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
          [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale),
          [CRS] "r"(c_row_stride), [N] "r"(n), [C] "r"(c)
        : "cc", "t2", "t3", "t5", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");

    return;
}

SPINE_FORCE_INLINE void _spe_sliding_gemm_requant_impl_16x32c16_conv7x7_stride2(size_t          m,
                                                                                size_t          n,
                                                                                size_t          kc,
                                                                                const int8_t *  a,
                                                                                const void *    w,
                                                                                const void *    bias,
                                                                                const int32_t * cols_sum,
                                                                                const float *   scale,
                                                                                int8_t *        c,
                                                                                size_t          a_row_stride,
                                                                                size_t          a_tile_stride,
                                                                                size_t          c_stride,
                                                                                int32_t         min_value,
                                                                                int32_t         max_value,
                                                                                int32_t         zero_point) {
    SPE_ASSERT(m == 16);
    SPE_ASSERT(n <= 32);
    SPE_ASSERT(kc == 1);

    __asm__ volatile(
        "li                   t5, 4*16                        \n\t"
        "mv                   t4, %[KC]                       \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[COLS_SUM])               \n\t"

        "addi                 t3, %[ARS], -64                 \n\t"
        //set weight row stride
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v8, v5, v5, 3                   \n\t"
        "smt.vpack.vv         v16, v6, v6, 3                  \n\t"
        "smt.vpack.vv         v18, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v20, v8, v8, 3                  \n\t"
        "smt.vpack.vv         v22, v9, v9, 3                  \n\t"

        "smt.vpack.vv         v24, v6, v6, 3                  \n\t"
        "smt.vpack.vv         v26, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v28, v8, v8, 3                  \n\t"
        "smt.vpack.vv         v30, v9, v9, 3                  \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"

        // set weight ptr
        "addi                 s1, %[W], 0                     \n\t"
        "addi                 s2, %[W], 8*16                  \n\t"
        "addi                 s3, %[W], 8*16*2                \n\t"
        "addi                 s4, %[W], 8*16*3                \n\t"
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "LOOP_KC%=:                                           \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                     \n\t"
        "addi                 a2, %[A], 16*8                  \n\t"
        "add                  a3, %[A], %[ATS]                \n\t"

        CONV2D7X7H1_16x32c16_PRELOAD

            CONV2D7X7H1_16x32c16_H1

                CONV2D7X7H1_16x32c16_H2

                    CONV2D7X7H1_16x32c16_H3

                        CONV2D7X7H1_16x32c16_H1

                            CONV2D7X7H1_16x32c16_H2

                                CONV2D7X7H1_16x32c16_H3

                                    CONV2D7X7H1_16x32c16_T1
        "addi                 %[A], %[A], 256                 \n\t"
        "addi                 t4, t4, -1                      \n\t"
        "bgtz                 t4, LOOP_KC%=                   \n\t"

        "POST_PROCESS%=:                                      \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[SCALE])                  \n\t"
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t"
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfcvt.f.x.v          v16, v16                        \n\t"
        "vfcvt.f.x.v          v24, v24                        \n\t"

        "vfmul.vv             v16, v16, v8                    \n\t"
        "vfmul.vv             v24, v24, v8                    \n\t"
        "blez                 %[BIAS], CLIP%=                 \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vle32.v              v0, (%[BIAS])                   \n\t"
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t"
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t"
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t"
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t"
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t"
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t"
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfadd.vv             v16, v16, v8                    \n\t"
        "vfadd.vv             v24, v24, v8                    \n\t"

        "CLIP%=:                                              \n\t"
        "vfcvt.x.f.v          v16, v16                        \n\t"
        "vfcvt.x.f.v          v24, v24                        \n\t"

        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t"
        "smt.vnspack.vv       v0, v16, v18, 2                 \n\t"
        "smt.vnspack.vv       v1, v20, v22, 2                 \n\t"
        "smt.vnspack.vv       v2, v17, v19, 2                 \n\t"
        "smt.vnspack.vv       v3, v21, v23, 2                 \n\t"
        "smt.vnspack.vv       v4, v24, v26, 2                 \n\t"
        "smt.vnspack.vv       v5, v28, v30, 2                 \n\t"
        "smt.vnspack.vv       v6, v25, v27, 2                 \n\t"
        "smt.vnspack.vv       v7, v29, v31, 2                 \n\t"

        "vsadd.vx             v0, v0, %[ZP]                   \n\t"
        "vsadd.vx             v1, v1, %[ZP]                   \n\t"
        "vsadd.vx             v2, v2, %[ZP]                   \n\t"
        "vsadd.vx             v3, v3, %[ZP]                   \n\t"
        "vsadd.vx             v4, v4, %[ZP]                   \n\t"
        "vsadd.vx             v5, v5, %[ZP]                   \n\t"
        "vsadd.vx             v6, v6, %[ZP]                   \n\t"
        "vsadd.vx             v7, v7, %[ZP]                   \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "smt.vnspack.vv       v8, v0, v1, 2                   \n\t"
        "smt.vnspack.vv       v9, v2, v3, 2                   \n\t"
        "smt.vnspack.vv       v10, v4, v5, 2                  \n\t"
        "smt.vnspack.vv       v11, v6, v7, 2                  \n\t"

        "vmax.vx              v8, v8, %[MIN]                  \n\t"
        "vmax.vx              v9, v9, %[MIN]                  \n\t"
        "vmax.vx              v10, v10, %[MIN]                \n\t"
        "vmax.vx              v11, v11, %[MIN]                \n\t"

        "vmin.vx              v8, v8, %[MAX]                  \n\t"
        "vmin.vx              v9, v9, %[MAX]                  \n\t"
        "vmin.vx              v10, v10, %[MAX]                \n\t"
        "vmin.vx              v11, v11, %[MAX]                \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t"
        "vslidedown.vi        v12, v8, 16                     \n\t"
        "vslidedown.vi        v13, v9, 16                     \n\t"
        "vslidedown.vi        v14, v10, 16                    \n\t"
        "vslidedown.vi        v15, v11, 16                    \n\t"

        "mv                   t6, %[mblock]                   \n\t"
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t"
        "vse8.v               v8, (%[C])                      \n\t"
        "addi                 t6, t6, -1                      \n\t"
        "blez                 t6, QUIT%=                      \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v12, (%[C])                     \n\t"
        "addi                 t6, t6, -1                      \n\t"
        "blez                 t6, QUIT%=                      \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v9, (%[C])                      \n\t"
        "addi                 t6, t6, -1                      \n\t"
        "blez                 t6, QUIT%=                      \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v13, (%[C])                     \n\t"
        "addi                 t6, t6, -1                      \n\t"
        "blez                 t6, QUIT%=                      \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"

        "vse8.v               v10, (%[C])                     \n\t"
        "addi                 t6, t6, -1                      \n\t"
        "blez                 t6, QUIT%=                      \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v14, (%[C])                     \n\t"
        "addi                 t6, t6, -1                      \n\t"
        "blez                 t6, QUIT%=                      \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v11, (%[C])                     \n\t"
        "addi                 t6, t6, -1                      \n\t"
        "blez                 t6, QUIT%=                      \n\t"
        "add                  %[C], %[C], %[CS]               \n\t"
        "vse8.v               v15, (%[C])                     \n\t"

        "QUIT%=:                                              \n\t"

        : [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
          [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale),
          [mblock] "r"(m)
        : "cc", "t0", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "s1", "s2", "s3", "s4");
    return;
}

SPINE_FORCE_INLINE void _spe_sliding_gemm_requant_impl_16x32c16_conv5x5_stride1_ic1(size_t          m,
                                                                                    size_t          n,
                                                                                    const int8_t *  a,
                                                                                    const void *    w,
                                                                                    const void *    bias,
                                                                                    const int32_t * cols_sum,
                                                                                    const float *   scale,
                                                                                    int8_t *        c,
                                                                                    size_t          a_row_stride,
                                                                                    size_t          a_tile_stride,
                                                                                    size_t          c_stride,
                                                                                    int32_t         min_value,
                                                                                    int32_t         max_value,
                                                                                    int32_t         zero_point) {
    SPE_ASSERT(m == 16);
    SPE_ASSERT(n <= 32);

    const int8_t * a_base = a;
    const int8_t * b_ptr  = static_cast<const int8_t *>(w);

    __asm__ volatile(
        "vsetvli    t0, zero, e32, m1, ta, ma       \n\t"
        "vle32.v    v0, (%[COLS_SUM])               \n\t"
        "smt.vpack.vv v2, v0, v0, 2                 \n\t"
        "smt.vpack.vv v4, v2, v2, 3                 \n\t"
        "smt.vpack.vv v6, v3, v3, 3                 \n\t"
        "vmv.v.v    v16, v4                         \n\t"
        "vmv.v.v    v17, v4                         \n\t"
        "vmv.v.v    v24, v4                         \n\t"
        "vmv.v.v    v25, v4                         \n\t"
        "vmv.v.v    v18, v5                         \n\t"
        "vmv.v.v    v19, v5                         \n\t"
        "vmv.v.v    v26, v5                         \n\t"
        "vmv.v.v    v27, v5                         \n\t"
        "vmv.v.v    v20, v6                         \n\t"
        "vmv.v.v    v21, v6                         \n\t"
        "vmv.v.v    v28, v6                         \n\t"
        "vmv.v.v    v29, v6                         \n\t"
        "vmv.v.v    v22, v7                         \n\t"
        "vmv.v.v    v23, v7                         \n\t"
        "vmv.v.v    v30, v7                         \n\t"
        "vmv.v.v    v31, v7                         \n\t"

        "li         t4, 5                           \n\t"
        "KH_LOOP%=:                                 \n\t"
        "mv         t5, %[A_BASE]                   \n\t"
        "addi       t6, %[A_BASE], 8*16             \n\t"
        "add        t3, %[A_BASE], %[ATS]           \n\t"

        "vsetvli    t0, zero, e8, m2, ta, ma        \n\t"
        "vle8.v     v0, (t5)                        \n\t"
        "vsetvli    t0, zero, e8, m1, ta, ma        \n\t"
        "vle8.v     v2, (t6)                        \n\t"
        "vle8.v     v3, (t3)                        \n\t"

        /* kw0 */
        "vle8.v     v8, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "vle8.v     v9, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot v16, v0, v8, i8                 \n\t"
        "smt.vmadot v24, v2, v8, i8                 \n\t"
        "vle8.v     v10, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot v18, v0, v9, i8                 \n\t"
        "smt.vmadot v26, v2, v9, i8                 \n\t"
        "vle8.v     v11, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot v20, v0, v10, i8                \n\t"
        "smt.vmadot v28, v2, v10, i8                \n\t"
        "smt.vmadot v22, v0, v11, i8                \n\t"
        "smt.vmadot v30, v2, v11, i8                \n\t"

        /* kw1 */
        "vle8.v     v8, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "vle8.v     v9, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot1 v16, v0, v8, i8                \n\t"
        "smt.vmadot1 v24, v2, v8, i8                \n\t"
        "vle8.v     v10, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot1 v18, v0, v9, i8                \n\t"
        "smt.vmadot1 v26, v2, v9, i8                \n\t"
        "vle8.v     v11, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot1 v20, v0, v10, i8               \n\t"
        "smt.vmadot1 v28, v2, v10, i8               \n\t"
        "smt.vmadot1 v22, v0, v11, i8               \n\t"
        "smt.vmadot1 v30, v2, v11, i8               \n\t"

        /* kw2 */
        "vle8.v     v8, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "vle8.v     v9, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot2 v16, v0, v8, i8                \n\t"
        "smt.vmadot2 v24, v2, v8, i8                \n\t"
        "vle8.v     v10, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot2 v18, v0, v9, i8                \n\t"
        "smt.vmadot2 v26, v2, v9, i8                \n\t"
        "vle8.v     v11, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot2 v20, v0, v10, i8               \n\t"
        "smt.vmadot2 v28, v2, v10, i8               \n\t"
        "smt.vmadot2 v22, v0, v11, i8               \n\t"
        "smt.vmadot2 v30, v2, v11, i8               \n\t"

        /* kw3 */
        "vle8.v     v8, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "vle8.v     v9, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot3 v16, v0, v8, i8                \n\t"
        "smt.vmadot3 v24, v2, v8, i8                \n\t"
        "vle8.v     v10, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot3 v18, v0, v9, i8                \n\t"
        "smt.vmadot3 v26, v2, v9, i8                \n\t"
        "vle8.v     v11, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot3 v20, v0, v10, i8               \n\t"
        "smt.vmadot3 v28, v2, v10, i8               \n\t"
        "smt.vmadot3 v22, v0, v11, i8               \n\t"
        "smt.vmadot3 v30, v2, v11, i8               \n\t"

        /* kw4: shifted-by-4 window, only the unshifted smt.vmadot group is needed for k5. */
        "li         t1, 64                          \n\t"
        "addi       t2, t5, 64                      \n\t"
        "vle8.v     v4, (t2)                        \n\t"
        "addi       t2, t5, 192                     \n\t"
        "vle8.v     v5, (t2)                        \n\t"
        "vle8.v     v12, (t3)                       \n\t"
        "vslideup.vx v5, v12, t1                    \n\t"
        "vle8.v     v6, (t2)                        \n\t"
        "vslideup.vx v6, v12, t1                    \n\t"

        "vle8.v     v8, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "vle8.v     v9, (%[B])                      \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot v16, v4, v8, i8                 \n\t"
        "smt.vmadot v24, v6, v8, i8                 \n\t"
        "vle8.v     v10, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot v18, v4, v9, i8                 \n\t"
        "smt.vmadot v26, v6, v9, i8                 \n\t"
        "vle8.v     v11, (%[B])                     \n\t"
        "addi       %[B], %[B], 128                 \n\t"
        "smt.vmadot v20, v4, v10, i8                \n\t"
        "smt.vmadot v28, v6, v10, i8                \n\t"
        "smt.vmadot v22, v4, v11, i8                \n\t"
        "smt.vmadot v30, v6, v11, i8                \n\t"

        "add        %[A_BASE], %[A_BASE], %[ARS]    \n\t"
        "addi       t4, t4, -1                      \n\t"
        "bnez       t4, KH_LOOP%=                   \n\t"

        "vsetvli    t0, zero, e32, m1, tu, mu       \n\t"
        "vfcvt.f.x.v v16, v16                       \n\t"
        "vfcvt.f.x.v v17, v17                       \n\t"
        "vfcvt.f.x.v v18, v18                       \n\t"
        "vfcvt.f.x.v v19, v19                       \n\t"
        "vfcvt.f.x.v v20, v20                       \n\t"
        "vfcvt.f.x.v v21, v21                       \n\t"
        "vfcvt.f.x.v v22, v22                       \n\t"
        "vfcvt.f.x.v v23, v23                       \n\t"
        "vfcvt.f.x.v v24, v24                       \n\t"
        "vfcvt.f.x.v v25, v25                       \n\t"
        "vle32.v     v0, (%[SCALE])                 \n\t"
        "vfcvt.f.x.v v26, v26                       \n\t"
        "vfcvt.f.x.v v27, v27                       \n\t"
        "vfcvt.f.x.v v28, v28                       \n\t"
        "vfcvt.f.x.v v29, v29                       \n\t"
        "vfcvt.f.x.v v30, v30                       \n\t"
        "vfcvt.f.x.v v31, v31                       \n\t"
        "smt.vpack.vv v2, v0, v0, 2                 \n\t"
        "smt.vpack.vv v4, v2, v2, 3                 \n\t"
        "smt.vpack.vv v6, v3, v3, 3                 \n\t"
        "vfmul.vv    v16, v4, v16                   \n\t"
        "vfmul.vv    v17, v4, v17                   \n\t"
        "vfmul.vv    v24, v4, v24                   \n\t"
        "vfmul.vv    v25, v4, v25                   \n\t"
        "vfmul.vv    v18, v5, v18                   \n\t"
        "vfmul.vv    v19, v5, v19                   \n\t"
        "vfmul.vv    v26, v5, v26                   \n\t"
        "vfmul.vv    v27, v5, v27                   \n\t"
        "vfmul.vv    v20, v6, v20                   \n\t"
        "vfmul.vv    v21, v6, v21                   \n\t"
        "vfmul.vv    v28, v6, v28                   \n\t"
        "vfmul.vv    v29, v6, v29                   \n\t"
        "vfmul.vv    v22, v7, v22                   \n\t"
        "vfmul.vv    v23, v7, v23                   \n\t"
        "vfmul.vv    v30, v7, v30                   \n\t"
        "vfmul.vv    v31, v7, v31                   \n\t"
        "beqz        %[BIAS], BIAS_DONE%=           \n\t"
        "vle32.v     v0, (%[BIAS])                  \n\t"
        "smt.vpack.vv v2, v0, v0, 2                 \n\t"
        "smt.vpack.vv v4, v2, v2, 3                 \n\t"
        "smt.vpack.vv v6, v3, v3, 3                 \n\t"
        "vfadd.vv    v16, v4, v16                   \n\t"
        "vfadd.vv    v17, v4, v17                   \n\t"
        "vfadd.vv    v24, v4, v24                   \n\t"
        "vfadd.vv    v25, v4, v25                   \n\t"
        "vfadd.vv    v18, v5, v18                   \n\t"
        "vfadd.vv    v19, v5, v19                   \n\t"
        "vfadd.vv    v26, v5, v26                   \n\t"
        "vfadd.vv    v27, v5, v27                   \n\t"
        "vfadd.vv    v20, v6, v20                   \n\t"
        "vfadd.vv    v21, v6, v21                   \n\t"
        "vfadd.vv    v28, v6, v28                   \n\t"
        "vfadd.vv    v29, v6, v29                   \n\t"
        "vfadd.vv    v22, v7, v22                   \n\t"
        "vfadd.vv    v23, v7, v23                   \n\t"
        "vfadd.vv    v30, v7, v30                   \n\t"
        "vfadd.vv    v31, v7, v31                   \n\t"
        "BIAS_DONE%=:                               \n\t"

        "smt.vpack.vv v0, v16, v18, 2               \n\t"
        "smt.vpack.vv v2, v20, v22, 2               \n\t"
        "smt.vpack.vv v4, v17, v19, 2               \n\t"
        "smt.vpack.vv v6, v21, v23, 2               \n\t"
        "smt.vpack.vv v8, v24, v26, 2               \n\t"
        "smt.vpack.vv v10, v28, v30, 2              \n\t"
        "smt.vpack.vv v12, v25, v27, 2              \n\t"
        "smt.vpack.vv v14, v29, v31, 2              \n\t"
        "smt.vpack.vv v16, v0, v2, 3                \n\t"
        "smt.vpack.vv v18, v1, v3, 3                \n\t"
        "smt.vpack.vv v20, v4, v6, 3                \n\t"
        "smt.vpack.vv v22, v5, v7, 3                \n\t"
        "smt.vpack.vv v24, v8, v10, 3               \n\t"
        "smt.vpack.vv v26, v9, v11, 3               \n\t"
        "smt.vpack.vv v28, v12, v14, 3              \n\t"
        "smt.vpack.vv v30, v13, v15, 3              \n\t"

        "vfcvt.x.f.v v16, v16                       \n\t"
        "vfcvt.x.f.v v17, v17                       \n\t"
        "vfcvt.x.f.v v18, v18                       \n\t"
        "vfcvt.x.f.v v19, v19                       \n\t"
        "vfcvt.x.f.v v20, v20                       \n\t"
        "vfcvt.x.f.v v21, v21                       \n\t"
        "vfcvt.x.f.v v22, v22                       \n\t"
        "vfcvt.x.f.v v23, v23                       \n\t"
        "vfcvt.x.f.v v24, v24                       \n\t"
        "vfcvt.x.f.v v25, v25                       \n\t"
        "vfcvt.x.f.v v26, v26                       \n\t"
        "vfcvt.x.f.v v27, v27                       \n\t"
        "vfcvt.x.f.v v28, v28                       \n\t"
        "vfcvt.x.f.v v29, v29                       \n\t"
        "vfcvt.x.f.v v30, v30                       \n\t"
        "vfcvt.x.f.v v31, v31                       \n\t"
        "vadd.vx     v16, v16, %[ZP]                \n\t"
        "vadd.vx     v17, v17, %[ZP]                \n\t"
        "vadd.vx     v18, v18, %[ZP]                \n\t"
        "vadd.vx     v19, v19, %[ZP]                \n\t"
        "vadd.vx     v20, v20, %[ZP]                \n\t"
        "vadd.vx     v21, v21, %[ZP]                \n\t"
        "vadd.vx     v22, v22, %[ZP]                \n\t"
        "vadd.vx     v23, v23, %[ZP]                \n\t"
        "vadd.vx     v24, v24, %[ZP]                \n\t"
        "vadd.vx     v25, v25, %[ZP]                \n\t"
        "vadd.vx     v26, v26, %[ZP]                \n\t"
        "vadd.vx     v27, v27, %[ZP]                \n\t"
        "vadd.vx     v28, v28, %[ZP]                \n\t"
        "vadd.vx     v29, v29, %[ZP]                \n\t"
        "vadd.vx     v30, v30, %[ZP]                \n\t"
        "vadd.vx     v31, v31, %[ZP]                \n\t"
        "vmax.vx     v16, v16, %[MIN]               \n\t"
        "vmax.vx     v17, v17, %[MIN]               \n\t"
        "vmax.vx     v18, v18, %[MIN]               \n\t"
        "vmax.vx     v19, v19, %[MIN]               \n\t"
        "vmax.vx     v20, v20, %[MIN]               \n\t"
        "vmax.vx     v21, v21, %[MIN]               \n\t"
        "vmax.vx     v22, v22, %[MIN]               \n\t"
        "vmax.vx     v23, v23, %[MIN]               \n\t"
        "vmax.vx     v24, v24, %[MIN]               \n\t"
        "vmax.vx     v25, v25, %[MIN]               \n\t"
        "vmax.vx     v26, v26, %[MIN]               \n\t"
        "vmax.vx     v27, v27, %[MIN]               \n\t"
        "vmax.vx     v28, v28, %[MIN]               \n\t"
        "vmax.vx     v29, v29, %[MIN]               \n\t"
        "vmax.vx     v30, v30, %[MIN]               \n\t"
        "vmax.vx     v31, v31, %[MIN]               \n\t"
        "vmin.vx     v16, v16, %[MAX]               \n\t"
        "vmin.vx     v17, v17, %[MAX]               \n\t"
        "vmin.vx     v18, v18, %[MAX]               \n\t"
        "vmin.vx     v19, v19, %[MAX]               \n\t"
        "vmin.vx     v20, v20, %[MAX]               \n\t"
        "vmin.vx     v21, v21, %[MAX]               \n\t"
        "vmin.vx     v22, v22, %[MAX]               \n\t"
        "vmin.vx     v23, v23, %[MAX]               \n\t"
        "vmin.vx     v24, v24, %[MAX]               \n\t"
        "vmin.vx     v25, v25, %[MAX]               \n\t"
        "vmin.vx     v26, v26, %[MAX]               \n\t"
        "vmin.vx     v27, v27, %[MAX]               \n\t"
        "vmin.vx     v28, v28, %[MAX]               \n\t"
        "vmin.vx     v29, v29, %[MAX]               \n\t"
        "vmin.vx     v30, v30, %[MAX]               \n\t"
        "vmin.vx     v31, v31, %[MAX]               \n\t"
        "vsetvli    t0, zero, e16, mf2, tu, mu     \n\t"
        "vnclip.wx  v16, v16, zero                  \n\t"
        "vnclip.wx  v17, v17, zero                  \n\t"
        "vnclip.wx  v18, v18, zero                  \n\t"
        "vnclip.wx  v19, v19, zero                  \n\t"
        "vnclip.wx  v20, v20, zero                  \n\t"
        "vnclip.wx  v21, v21, zero                  \n\t"
        "vnclip.wx  v22, v22, zero                  \n\t"
        "vnclip.wx  v23, v23, zero                  \n\t"
        "vnclip.wx  v24, v24, zero                  \n\t"
        "vnclip.wx  v25, v25, zero                  \n\t"
        "vnclip.wx  v26, v26, zero                  \n\t"
        "vnclip.wx  v27, v27, zero                  \n\t"
        "vnclip.wx  v28, v28, zero                  \n\t"
        "vnclip.wx  v29, v29, zero                  \n\t"
        "vnclip.wx  v30, v30, zero                  \n\t"
        "vnclip.wx  v31, v31, zero                  \n\t"
        "vsetvli    t0, %[N], e8, mf4, tu, mu       \n\t"
        "vnclip.wx  v16, v16, zero                  \n\t"
        "vnclip.wx  v17, v17, zero                  \n\t"
        "vnclip.wx  v18, v18, zero                  \n\t"
        "vnclip.wx  v19, v19, zero                  \n\t"
        "vnclip.wx  v20, v20, zero                  \n\t"
        "vnclip.wx  v21, v21, zero                  \n\t"
        "vnclip.wx  v22, v22, zero                  \n\t"
        "vnclip.wx  v23, v23, zero                  \n\t"
        "vnclip.wx  v24, v24, zero                  \n\t"
        "vnclip.wx  v25, v25, zero                  \n\t"
        "vnclip.wx  v26, v26, zero                  \n\t"
        "vnclip.wx  v27, v27, zero                  \n\t"
        "vnclip.wx  v28, v28, zero                  \n\t"
        "vnclip.wx  v29, v29, zero                  \n\t"
        "vnclip.wx  v30, v30, zero                  \n\t"
        "vnclip.wx  v31, v31, zero                  \n\t"
        "mv         t1, %[C]                        \n\t"
        "vse8.v     v16, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v17, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v18, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v19, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v20, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v21, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v22, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v23, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v24, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v25, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v26, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v27, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v28, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v29, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v30, (t1)                       \n\t"
        "add        t1, t1, %[CS]                   \n\t"
        "vse8.v     v31, (t1)                       \n\t"
        : [A_BASE] "+r"(a_base), [B] "+r"(b_ptr)
        : [C] "r"(c), [CS] "r"(c_stride), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride), [COLS_SUM] "r"(cols_sum),
          [SCALE] "r"(scale), [BIAS] "r"(bias), [N] "r"(n), [MIN] "r"(min_value), [MAX] "r"(max_value),
          [ZP] "r"(zero_point)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6");
}

}  // namespace mlir::speir::spekernel::ime2
