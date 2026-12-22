// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_f16f16_asm.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

static inline void _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1(size_t       m,
                                                                  size_t       n,
                                                                  size_t       kc,
                                                                  const void * a,
                                                                  const void * w,
                                                                  const void * bias,
                                                                  void *       c,
                                                                  size_t       a_row_stride,
                                                                  size_t       a_tile_stride,
                                                                  size_t       c_stride,
                                                                  _spe_fp16_   min_value,
                                                                  _spe_fp16_   max_value) {
    __asm__ volatile(
        // set kh
        "li                   t3, 3                            \n\t"
        "li                   t4, 7*32*8*2                     \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vxor.vv              v16, v16, v16                    \n\t"
        "vxor.vv              v24, v24, v24                    \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu        \n\t"

        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 8*8*2                  \n\t"
        "addi                 s3, %[W], 8*8*4                  \n\t"
        "addi                 s4, %[W], 8*8*6                  \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "addi                 a2, %[A], 8*8*2                  \n\t"
        "add                  a3, %[A], %[ATS]                 \n\t"
        "add                  %[A], %[A], %[ARS]               \n\t"
        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" DIRECT_CONV2D_F16_PRELOAD_8x16c8

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2

                DIRECT_CONV2D_F16_8x16c8s3_M1 DIRECT_CONV2D_F16_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t" DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2

                DIRECT_CONV2D_F16_8x16c8s3_M1 DIRECT_CONV2D_F16_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"
        DIRECT_CONV2D_F16_PRELOAD_8x16c8 DIRECT_CONV2D_F16_8x16c8s3_T1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x16c8s3_KC1%=      \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 %[W], %[W], 3*32*8*2             \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        "vsetvli              t0, zero, e32, m1                \n\t" DIRECT_CONV2D_F16_UNPACK_M16N32

        "beq                  %[BIAS], zero, CLIP%=            \n\t"
        "vsetvli              t0, %[N], e32, m1                \n\t"
        "vle32.v              v0, (%[BIAS])                    \n\t" DIRECT_CONV2D_F16_ADD_BIAS_M16N32

        "CLIP%=:                                               \n\t"
        "vsetvli              t0, %[N], e16, mf2               \n\t"
        "srli                 t2, %[M], 4                      \n\t"
        DIRECT_CONV2D_F16_CONVERT_M16N32 DIRECT_CONV2D_F16_MINMAX_M16N32

        "bnez                 t2, STORE_M8%=                   \n\t" DIRECT_CONV2D_F16_SAVING_LT16

        "STORE_M8%=:                                           \n\t" DIRECT_CONV2D_F16_SAVING_M16

        "END%=:                                                \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
          [CS] "r"(c_stride), [BIAS] "r"(bias)
        : "cc", "t0", "t2", "t3", "t4", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5");

    return;
}

static inline void _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1_hpbias(size_t       m,
                                                                         size_t       n,
                                                                         size_t       kc,
                                                                         const void * a,
                                                                         const void * w,
                                                                         const void * bias,
                                                                         void *       c,
                                                                         size_t       a_row_stride,
                                                                         size_t       a_tile_stride,
                                                                         size_t       c_stride,
                                                                         _spe_fp16_   min_value,
                                                                         _spe_fp16_   max_value) {
    __asm__ volatile(
        // set kh
        "li                   t3, 3                            \n\t"
        "li                   t4, 7*32*8*2                     \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vxor.vv              v16, v16, v16                    \n\t"
        "vxor.vv              v24, v24, v24                    \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu        \n\t"

        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 8*8*2                  \n\t"
        "addi                 s3, %[W], 8*8*4                  \n\t"
        "addi                 s4, %[W], 8*8*6                  \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "addi                 a2, %[A], 8*8*2                  \n\t"
        "add                  a3, %[A], %[ATS]                 \n\t"
        "add                  %[A], %[A], %[ARS]               \n\t"
        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" DIRECT_CONV2D_F16_PRELOAD_8x16c8

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2

                DIRECT_CONV2D_F16_8x16c8s3_M1 DIRECT_CONV2D_F16_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t" DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2

                DIRECT_CONV2D_F16_8x16c8s3_M1 DIRECT_CONV2D_F16_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"
        DIRECT_CONV2D_F16_PRELOAD_8x16c8 DIRECT_CONV2D_F16_8x16c8s3_T1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x16c8s3_KC1%=      \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 %[W], %[W], 3*32*8*2             \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        "vsetvli              t0, zero, e32, m1                \n\t" DIRECT_CONV2D_F16_UNPACK_M16N32

        "vsetvli              t0, %[N], e16, mf2               \n\t"
        "srli                 t2, %[M], 4                      \n\t" DIRECT_CONV2D_F16_CONVERT_M16N32

        "beq                  %[BIAS], zero, MINMAX%=          \n\t"
        "vsetvli              t0, %[N], e16, mf2               \n\t"
        "vle16.v              v0, (%[BIAS])                    \n\t" DIRECT_CONV2D_F16_ADD_BIAS_M16N32

        "MINMAX%=:                                             \n\t" DIRECT_CONV2D_F16_MINMAX_M16N32

        "bnez                 t2, STORE_M8%=                   \n\t" DIRECT_CONV2D_F16_SAVING_LT16

        "STORE_M8%=:                                           \n\t" DIRECT_CONV2D_F16_SAVING_M16

        "END%=:                                                \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
          [CS] "r"(c_stride), [BIAS] "r"(bias)
        : "cc", "t0", "t2", "t3", "t4", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5");

    return;
}

SPINE_FORCE_INLINE void _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1_tail(size_t       m,
                                                                            size_t       n,
                                                                            size_t       kc,
                                                                            const void * a,
                                                                            const void * w,
                                                                            const void * bias,
                                                                            void *       c,
                                                                            size_t       a_row_stride,
                                                                            size_t       c_stride,
                                                                            _spe_fp16_   min_value,
                                                                            _spe_fp16_   max_value) {
    __asm__ volatile(
                     "li                   t3, 3                            \n\t"
                     "li                   t4, 7*32*8*2                     \n\t"
                     "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
                     "vxor.vv              v16, v16, v16                    \n\t"
                     "vxor.vv              v24, v24, v24                    \n\t"
                     "vsetvli              t0, zero, e16, m1, tu, mu        \n\t"

                     "START%=:                                              \n\t"
                     "vmv.v.i              v3, 0                            \n\t"
                     "vmv.v.i              v7, 0                            \n\t"
                     "addi                 s1, %[W], 0                      \n\t"
                     "addi                 s2, %[W], 8*8*2                  \n\t"
                     "addi                 s3, %[W], 8*8*4                  \n\t"
                     "addi                 s4, %[W], 8*8*6                  \n\t"
                     "addi                 a1, %[A], 0                      \n\t"
                     "addi                 a2, %[A], 8*8*2                  \n\t"
                     "add                  %[A], %[A], %[ARS]               \n\t"
                     "srli                 t2, %[KC], 2                     \n\t"
                     "blez                 t2, TAIL_KC1%=                   \n\t"
                     DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL

                     "addi                 t2, t2, -1                       \n\t"
                     "blez                 t2, TAIL_KC4%=                   \n\t"

                     "MAINLOOP_KC4%=:                                       \n\t"
                     DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                       DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
                         DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                           DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL

                     "addi                 t2, t2, -1                       \n\t"
                     "bgtz                 t2, MAINLOOP_KC4%=               \n\t"

                     "TAIL_KC4%=:                                           \n\t"
                     DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                       DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
                         DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                           DIRECT_CONV2D_F16_8x16c8s3_E2

                     "TAIL_KC1%=:                                           \n\t"
                     "andi                 t2, %[KC], 3                     \n\t"
                     "blez                 t2, SLIDEDOWN%=                  \n\t"

                     "TAILLOOP_KC1%=:                                       \n\t"
                     DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL
                       DIRECT_CONV2D_F16_8x16c8s3_T1

                     "addi                 t2, t2, -1                       \n\t"
                     "bgtz                 t2, TAILLOOP_KC1%=               \n\t"

                     "SLIDEDOWN%=:                                          \n\t"
                     "addi                 %[W], %[W], 3*32*8*2             \n\t"
                     "addi                 t3, t3, -1                       \n\t"
                     "bgtz                 t3, START%=                      \n\t"

                     "vsetvli              t0, zero, e32, m1                \n\t"
                     DIRECT_CONV2D_F16_UNPACK_M16N32

                     "beq                  %[BIAS], zero, CLIP%=            \n\t"
                     "vsetvli              t0, %[N], e32, m1                \n\t"
                     "vle32.v              v0, (%[BIAS])                    \n\t"
                     DIRECT_CONV2D_F16_ADD_BIAS_M16N32

                     "CLIP%=:                                               \n\t"
                     "vsetvli              t0, %[N], e16, mf2               \n\t"
                     DIRECT_CONV2D_F16_CONVERT_M16N32
                       DIRECT_CONV2D_F16_MINMAX_M16N32
                         DIRECT_CONV2D_F16_SAVING_LT16

                     "END%=:                                                \n\t"
                     : [M] "+&r"(m), [C] "+&r"(c), [A] "+&r"(a), [W] "+&r"(w)
                     : [N] "r"(n), [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ARS] "r"(a_row_stride),
                       [CS] "r"(c_stride), [BIAS] "r"(bias)
                     : "memory", "cc", "t0", "t2", "t3", "t4", "a1", "a2", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s1d1_tail_hpbias(size_t       m,
                                                                                   size_t       n,
                                                                                   size_t       kc,
                                                                                   const void * a,
                                                                                   const void * w,
                                                                                   const void * bias,
                                                                                   void *       c,
                                                                                   size_t       a_row_stride,
                                                                                   size_t       c_stride,
                                                                                   _spe_fp16_   min_value,
                                                                                   _spe_fp16_   max_value) {
    __asm__ volatile(
                     "li                   t3, 3                            \n\t"
                     "li                   t4, 7*32*8*2                     \n\t"
                     "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
                     "vxor.vv              v16, v16, v16                    \n\t"
                     "vxor.vv              v24, v24, v24                    \n\t"
                     "vsetvli              t0, zero, e16, m1, tu, mu        \n\t"

                     "START%=:                                              \n\t"
                     "vmv.v.i              v3, 0                            \n\t"
                     "vmv.v.i              v7, 0                            \n\t"
                     "addi                 s1, %[W], 0                      \n\t"
                     "addi                 s2, %[W], 8*8*2                  \n\t"
                     "addi                 s3, %[W], 8*8*4                  \n\t"
                     "addi                 s4, %[W], 8*8*6                  \n\t"
                     "addi                 a1, %[A], 0                      \n\t"
                     "addi                 a2, %[A], 8*8*2                  \n\t"
                     "add                  %[A], %[A], %[ARS]               \n\t"
                     "srli                 t2, %[KC], 2                     \n\t"
                     "blez                 t2, TAIL_KC1%=                   \n\t"
                     DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL

                     "addi                 t2, t2, -1                       \n\t"
                     "blez                 t2, TAIL_KC4%=                   \n\t"

                     "MAINLOOP_KC4%=:                                       \n\t"
                     DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                       DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
                         DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                           DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL

                     "addi                 t2, t2, -1                       \n\t"
                     "bgtz                 t2, MAINLOOP_KC4%=               \n\t"

                     "TAIL_KC4%=:                                           \n\t"
                     DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                       DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
                         DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
                           DIRECT_CONV2D_F16_8x16c8s3_E2

                     "TAIL_KC1%=:                                           \n\t"
                     "andi                 t2, %[KC], 3                     \n\t"
                     "blez                 t2, SLIDEDOWN%=                  \n\t"

                     "TAILLOOP_KC1%=:                                       \n\t"
                     DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL
                       DIRECT_CONV2D_F16_8x16c8s3_T1

                     "addi                 t2, t2, -1                       \n\t"
                     "bgtz                 t2, TAILLOOP_KC1%=               \n\t"

                     "SLIDEDOWN%=:                                          \n\t"
                     "addi                 %[W], %[W], 3*32*8*2             \n\t"
                     "addi                 t3, t3, -1                       \n\t"
                     "bgtz                 t3, START%=                      \n\t"

                     "vsetvli              t0, zero, e32, m1                \n\t"
                     DIRECT_CONV2D_F16_UNPACK_M16N32

                     "vsetvli              t0, %[N], e16, mf2               \n\t"
                     DIRECT_CONV2D_F16_CONVERT_M16N32

                     "beq                  %[BIAS], zero, MINMAX%=          \n\t"
                     "vle16.v              v0, (%[BIAS])                    \n\t"
                     DIRECT_CONV2D_F16_ADD_BIAS_M16N32

                     "MINMAX%=:                                             \n\t"
                     DIRECT_CONV2D_F16_MINMAX_M16N32
                       DIRECT_CONV2D_F16_SAVING_LT16

                     "END%=:                                                \n\t"
                     : [M] "+&r"(m), [C] "+&r"(c), [A] "+&r"(a), [W] "+&r"(w)
                     : [N] "r"(n), [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ARS] "r"(a_row_stride),
                       [CS] "r"(c_stride), [BIAS] "r"(bias)
                     : "memory", "cc", "t0", "t2", "t3", "t4", "a1", "a2", "s1", "s2", "s3", "s4");
}

static inline void _spe_sliding_hpgemm_impl_16x32c8s3_conv3x3s2d1(size_t       m,
                                                                  size_t       n,
                                                                  size_t       kc,
                                                                  const void * a,
                                                                  const void * w,
                                                                  const void * bias,
                                                                  void *       c,
                                                                  size_t       a_row_stride,
                                                                  size_t       a_tile_stride,
                                                                  size_t       c_stride,
                                                                  _spe_fp16_   min_value,
                                                                  _spe_fp16_   max_value) {
    __asm__ volatile(
        // set kh
        "li                   t3, 3                            \n\t"
        "li                   t4, 7*32*8*2                     \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vxor.vv              v16, v16, v16                    \n\t"
        "vxor.vv              v24, v24, v24                    \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu        \n\t"

        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 8*8*2                  \n\t"
        "addi                 s3, %[W], 8*8*4                  \n\t"
        "addi                 s4, %[W], 8*8*6                  \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "addi                 a2, %[A], 8*8*2                  \n\t"
        "add                  a3, %[A], %[ATS]                 \n\t"
        "add                  %[A], %[A], %[ARS]               \n\t"
        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" DIRECT_CONV2D_F16_PRELOAD_8x16c8

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2

                DIRECT_CONV2D_F16_8x16c8s3_M1 DIRECT_CONV2D_F16_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t" DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2

                DIRECT_CONV2D_F16_8x16c8s3_M1 DIRECT_CONV2D_F16_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"
        DIRECT_CONV2D_F16_PRELOAD_8x16c8 DIRECT_CONV2D_F16_8x16c8s3_T1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x16c8s3_KC1%=      \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 %[W], %[W], 3*32*8*2             \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        "vsetvli              t0, zero, e32, m1                \n\t" DIRECT_CONV2D_F16_UNPACK_M16N32

        "beq                  %[BIAS], zero, CLIP%=            \n\t"
        "vsetvli              t0, %[N], e32, m1                \n\t"
        "vle32.v              v0, (%[BIAS])                    \n\t" DIRECT_CONV2D_F16_ADD_BIAS_M16N32

        "CLIP%=:                                               \n\t"
        "vsetvli              t0, %[N], e16, mf2               \n\t" DIRECT_CONV2D_F16_CONVERT_M16N32
            DIRECT_CONV2D_F16_MINMAX_M16N32

        DIRECT_CONV2D_F16_SAVING_LT8

        "END%=:                                                \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
          [CS] "r"(c_stride), [BIAS] "r"(bias)
        : "cc", "t0", "t2", "t3", "t4", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5");

    return;
}
}  // namespace mlir::speir::spekernel::ime2
