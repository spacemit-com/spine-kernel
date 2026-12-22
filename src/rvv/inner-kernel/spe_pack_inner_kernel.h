// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void _spe_pack_x8x8_m8n8_inner1_outer1(const void * in,
                                                          int64_t      in_size0,
                                                          int64_t      in_size1,
                                                          int64_t      in_stride,
                                                          void *       out,
                                                          int64_t      out_size0,
                                                          int64_t      out_size1,
                                                          int64_t      out_stride0,
                                                          int64_t      out_stride1,
                                                          int8_t       pad) {
    asm volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu      \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "addi                   t3, %[isz0], 7                \n\t"
        "addi                   t2, %[isz1], 7                \n\t"
        "srli                   t3, t3, 3                     \n\t"
        "srli                   t2, t2, 3                     \n\t"
        "sub                    %[osz0], %[osz0], t2          \n\t"
        "mul                    s1, t3, %[os1]                \n\t"
        "add                    s1, s1, %[DST]                \n\t"
        "sub                    t3, %[osz1], t3               \n\t"
        "mul                    a1, t2, %[os0]                \n\t"
        "add                    a1, a1, %[DST]                \n\t"
        "blez                   t3, PADDING_BOTTOM%=          \n\t"

        "PADDING_M%=:                                         \n\t"
        "addi                   t1, t3, 0                     \n\t"
        "addi                   s2, s1, 0                     \n\t"
        "add                    s1, s1, %[os0]                \n\t"
        "PADDING_N%=:                                         \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vssseg8e64.v           v24, (s2), %[os1]             \n\t"
        "sh2add                 s2, %[os1], s2                \n\t"
        "bnez                   t1, PADDING_N%=               \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, PADDING_M%=               \n\t"

        "PADDING_BOTTOM%=:                                    \n\t"
        "blez                   %[osz0], START%=              \n\t"
        "PADDING_MM%=:                                        \n\t"
        "addi                   t1, %[osz1], 0                \n\t"
        "addi                   s2, a1, 0                     \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "PADDING_NN%=:                                        \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vssseg8e64.v           v24, (s2), %[os1]             \n\t"
        "sh2add                 s2, %[os1], s2                \n\t"
        "bnez                   t1, PADDING_NN%=              \n\t"
        "addi                   %[osz0], %[osz0], -1          \n\t"
        "bnez                   %[osz0], PADDING_MM%=         \n\t"

        "START%=:                                             \n\t"
        "li                     t3, 8                         \n\t"
        "srli                   t2, %[isz0], 3                \n\t"
        "blez                   t2, M8_TAIL%=                 \n\t"

        "LOOP_M8%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 3                \n\t"
        "blez                   t1, M8N8_TAIL%=               \n\t"

        "LOOP_M8N32%=:                                        \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 8                     \n\t"
        "vle8.v                 v9, (s2)                      \n\t"
        "addi                   s2, s2, 8                     \n\t"
        "vle8.v                 v10, (s3)                     \n\t"
        "addi                   s3, s3, 8                     \n\t"
        "vle8.v                 v11, (s4)                     \n\t"
        "addi                   s4, s4, 8                     \n\t"
        "vle8.v                 v12, (s5)                     \n\t"
        "addi                   s5, s5, 8                     \n\t"
        "vle8.v                 v13, (s6)                     \n\t"
        "addi                   s6, s6, 8                     \n\t"
        "vle8.v                 v14, (s7)                     \n\t"
        "addi                   s7, s7, 8                     \n\t"
        "vle8.v                 v15, (s8)                     \n\t"
        "addi                   s8, s8, 8                     \n\t"
        "vssseg8e8.v            v8, (a1), t3                  \n\t"
        "add                    a1, %[os0], a1                \n\t"
        "bnez                   t1, LOOP_M8N32%=              \n\t"

        "M8N8_TAIL%=:                                         \n\t"
        "andi                   t1, %[isz1], 7                \n\t"
        "blez                   t1, M8_END%=                  \n\t"
        "vsetvli                t0, t1, e8, mf4, tu, mu       \n\t"
        "addi                   t1, t1, 7                     \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "vle8.v                 v25, (s2)                     \n\t"
        "vle8.v                 v26, (s3)                     \n\t"
        "vle8.v                 v27, (s4)                     \n\t"
        "vle8.v                 v28, (s5)                     \n\t"
        "vle8.v                 v29, (s6)                     \n\t"
        "vle8.v                 v30, (s7)                     \n\t"
        "vle8.v                 v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vssseg8e8.v            v24, (a1), t3                 \n\t"

        "M8_END%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os1]        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M8%=                 \n\t"

        "M8_TAIL%=:                                           \n\t"
        "andi                   t2, %[isz0], 7                \n\t"
        "blez                   t2, QUIT%=                    \n\t"

        "M8_TAIL_LOOP%=:                                      \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 3                \n\t"
        "blez                   t1, M8_TAIL_N8_TAIL%=         \n\t"

        "M8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 8                     \n\t"
        "vsse8.v                v8, (a1), t3                  \n\t"
        "add                    a1, %[os0], a1                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, M8_TAIL_N8_LOOP%=         \n\t"

        "M8_TAIL_N8_TAIL%=:                                   \n\t"
        "andi                   t1, %[isz1], 7                \n\t"
        "blez                   t1, M8_TAIL_END%=             \n\t"
        "vsetvli                t0, t1, e8, mf4, tu, mu       \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vsse8.v                v24, (a1), t3                 \n\t"

        "M8_TAIL_END%=:                                       \n\t"
        "add                    %[SRC], %[SRC], %[is0]        \n\t"
        "addi                   %[DST], %[DST], 1             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, M8_TAIL_LOOP%=            \n\t"
        "addi                   t2, x0, 8                     \n\t"
        "andi                   t1, %[isz0], 7                \n\t"
        "sub                    t2, t2, t1                    \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"

        "T8_TAIL_LOOP%=:                                      \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   t1, %[isz1], 7                \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"

        "T8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsse8.v                v16, (a1), t3                 \n\t"
        "add                    a1, %[os0], a1                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, T8_TAIL_N8_LOOP%=         \n\t"

        "T8_TAIL_END%=:                                       \n\t"
        "add                    %[DST], %[DST], 1             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, T8_TAIL_LOOP%=            \n\t"

        "QUIT%=:                                              \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8x8_m8n8_inner0_outer1(const void * in,
                                                          int64_t      in_size0,
                                                          int64_t      in_size1,
                                                          int64_t      in_stride,
                                                          void *       out,
                                                          int64_t      out_size0,
                                                          int64_t      out_size1,
                                                          int64_t      out_stride0,
                                                          int64_t      out_stride1,
                                                          int8_t       pad) {
    asm volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu      \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "addi                   t3, %[isz0], 7                \n\t"
        "addi                   t2, %[isz1], 7                \n\t"
        "srli                   t3, t3, 3                     \n\t"
        "srli                   t2, t2, 3                     \n\t"
        "sub                    %[osz0], %[osz0], t2          \n\t"
        "mul                    s1, t3, %[os1]                \n\t"
        "add                    s1, s1, %[DST]                \n\t"
        "sub                    t3, %[osz1], t3               \n\t"
        "mul                    a1, t2, %[os0]                \n\t"
        "add                    a1, a1, %[DST]                \n\t"
        "blez                   t3, PADDING_BOTTOM%=          \n\t"

        "PADDING_M%=:                                         \n\t"
        "addi                   t1, t3, 0                     \n\t"
        "addi                   s2, s1, 0                     \n\t"
        "add                    s1, s1, %[os0]                \n\t"
        "PADDING_N%=:                                         \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vssseg8e64.v           v24, (s2), %[os1]             \n\t"
        "sh2add                 s2, %[os1], s2                \n\t"
        "bnez                   t1, PADDING_N%=               \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, PADDING_M%=               \n\t"

        "PADDING_BOTTOM%=:                                    \n\t"
        "blez                   %[osz0], START%=              \n\t"

        "PADDING_MM%=:                                        \n\t"
        "addi                   t1, %[osz1], 0                \n\t"
        "addi                   s2, a1, 0                     \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "PADDING_NN%=:                                        \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vssseg8e64.v           v24, (s2), %[os1]             \n\t"
        "sh2add                 s2, %[os1], s2                \n\t"
        "bnez                   t1, PADDING_NN%=              \n\t"
        "addi                   %[osz0], %[osz0], -1          \n\t"
        "bnez                   %[osz0], PADDING_MM%=         \n\t"

        "START%=:                                             \n\t"
        "srli                   t2, %[isz0], 3                \n\t"
        "blez                   t2, M8_TAIL%=                 \n\t"

        "LOOP_M8%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 5                \n\t"
        "blez                   t1, M8N8_TAIL%=               \n\t"

        "LOOP_M8N32%=:                                        \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vle8.v                 v9, (s2)                      \n\t"
        "addi                   s2, s2, 32                    \n\t"
        "vle8.v                 v10, (s3)                     \n\t"
        "addi                   s3, s3, 32                    \n\t"
        "vle8.v                 v11, (s4)                     \n\t"
        "addi                   s4, s4, 32                    \n\t"
        "vle8.v                 v12, (s5)                     \n\t"
        "addi                   s5, s5, 32                    \n\t"
        "vle8.v                 v13, (s6)                     \n\t"
        "addi                   s6, s6, 32                    \n\t"
        "vle8.v                 v14, (s7)                     \n\t"
        "addi                   s7, s7, 32                    \n\t"
        "vle8.v                 v15, (s8)                     \n\t"
        "addi                   s8, s8, 32                    \n\t"
        "vsetivli               t0, 4, e64, m1, tu, mu        \n\t"
        "vssseg8e64.v           v8, (a1), %[os0]              \n\t"
        "sh2add                 a1, %[os0], a1                \n\t"
        "bnez                   t1, LOOP_M8N32%=              \n\t"

        "M8N8_TAIL%=:                                         \n\t"
        "andi                   t1, %[isz1], 31               \n\t"
        "blez                   t1, M8_END%=                  \n\t"
        "vsetvli                t0, t1, e8, m1, tu, mu        \n\t"
        "addi                   t1, t1, 7                     \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "vle8.v                 v25, (s2)                     \n\t"
        "vle8.v                 v26, (s3)                     \n\t"
        "vle8.v                 v27, (s4)                     \n\t"
        "vle8.v                 v28, (s5)                     \n\t"
        "vle8.v                 v29, (s6)                     \n\t"
        "vle8.v                 v30, (s7)                     \n\t"
        "vle8.v                 v31, (s8)                     \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "vssseg8e64.v           v24, (a1), %[os0]             \n\t"

        "M8_END%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os1]        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M8%=                 \n\t"

        "M8_TAIL%=:                                           \n\t"
        "andi                   t2, %[isz0], 7                \n\t"
        "blez                   t2, QUIT%=                    \n\t"

        "M8_TAIL_LOOP%=:                                      \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 5                \n\t"
        "blez                   t1, M8_TAIL_N8_TAIL%=         \n\t"

        "M8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vsetvli                t0, zero, e64, m1, tu, mu     \n\t"
        "vsse64.v               v8, (a1), %[os0]              \n\t"
        "sh2add                 a1, %[os0], a1                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, M8_TAIL_N8_LOOP%=         \n\t"

        "M8_TAIL_N8_TAIL%=:                                   \n\t"
        "andi                   t1, %[isz1], 31               \n\t"
        "vsetvli                t0, t1, e8, m1, tu, mu        \n\t"
        "addi                   t1, t1, 7                     \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "vsse64.v               v24, (a1), %[os0]             \n\t"

        "M8_TAIL_END%=:                                       \n\t"
        "add                    %[SRC], %[SRC], %[is0]        \n\t"
        "add                    %[DST], %[DST], 8             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, M8_TAIL_LOOP%=            \n\t"
        "addi                   t2, x0, 8                     \n\t"
        "andi                   t1, %[isz0], 7                \n\t"
        "sub                    t2, t2, t1                    \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"

        "T8_TAIL_LOOP%=:                                      \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 5                \n\t"
        "blez                   t1, T8_TAIL_N8_TAIL%=         \n\t"
        "vsetvli                t0, zero, e64, m1, tu, mu     \n\t"

        "T8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsse64.v               v16, (a1), %[os0]             \n\t"
        "sh2add                 a1, %[os0], a1                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, T8_TAIL_N8_LOOP%=         \n\t"

        "T8_TAIL_N8_TAIL%=:                                   \n\t"
        "andi                   t1, %[isz1], 31               \n\t"
        "addi                   t1, t1, 7                     \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "vsse64.v               v16, (a1), %[os0]             \n\t"

        "T8_TAIL_END%=:                                       \n\t"
        "add                    %[DST], %[DST], 8             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, T8_TAIL_LOOP%=            \n\t"
        "QUIT%=:                                              \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8x8_m8n8_inner1_outer0(const void * in,
                                                          int64_t      in_size0,
                                                          int64_t      in_size1,
                                                          int64_t      in_stride,
                                                          void *       out,
                                                          int64_t      out_size0,
                                                          int64_t      out_size1,
                                                          int64_t      out_stride0,
                                                          int64_t      out_stride1,
                                                          int8_t       pad) {
    asm volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu      \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"

        "addi                   t3, %[isz1], 7                \n\t"
        "addi                   t2, %[isz0], 7                \n\t"
        "srli                   t3, t3, 3                     \n\t"
        "srli                   t2, t2, 3                     \n\t"
        "sub                    %[osz0], %[osz0], t2          \n\t"
        "mul                    s1, t3, %[os1]                \n\t"
        "add                    s1, s1, %[DST]                \n\t"
        "sub                    t3, %[osz1], t3               \n\t"
        "blez                   t3, START%=                   \n\t"

        "PADDING_M%=:                                         \n\t"
        "addi                   t1, t3, 0                     \n\t"
        "addi                   s2, s1, 0                     \n\t"
        "add                    s1, s1, %[os0]                \n\t"
        "PADDING_N%=:                                         \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vssseg8e64.v           v24, (s2), %[os1]             \n\t"
        "sh2add                 s2, %[os1], s2                \n\t"
        "bnez                   t1, PADDING_N%=               \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, PADDING_M%=               \n\t"

        "START%=:                                             \n\t"
        "li                     t3, 8                         \n\t"
        "srli                   t2, %[isz0], 3                \n\t"
        "blez                   t2, M8_TAIL%=                 \n\t"

        "LOOP_M8%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a0, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 3                \n\t"
        "blez                   t1, M8N8_TAIL%=               \n\t"

        "LOOP_M8N8%=:                                         \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 8                     \n\t"
        "vle8.v                 v9, (s2)                      \n\t"
        "addi                   s2, s2, 8                     \n\t"
        "vle8.v                 v10, (s3)                     \n\t"
        "addi                   s3, s3, 8                     \n\t"
        "vle8.v                 v11, (s4)                     \n\t"
        "addi                   s4, s4, 8                     \n\t"
        "vle8.v                 v12, (s5)                     \n\t"
        "addi                   s5, s5, 8                     \n\t"
        "vle8.v                 v13, (s6)                     \n\t"
        "addi                   s6, s6, 8                     \n\t"
        "vle8.v                 v14, (s7)                     \n\t"
        "addi                   s7, s7, 8                     \n\t"
        "vle8.v                 v15, (s8)                     \n\t"
        "addi                   s8, s8, 8                     \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vssseg8e8.v            v8, (a0), t3                  \n\t"
        "add                    a0, a0, %[os1]                \n\t"
        "addi                   t1 ,t1, -1                    \n\t"
        "bnez                   t1, LOOP_M8N8%=               \n\t"

        "M8N8_TAIL%=:                                         \n\t"
        "andi                   t1, %[isz1], 7                \n\t"
        "blez                   t1, M8_END%=                  \n\t"
        "vsetvli                t0, t1, e8, mf4, tu, mu       \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "vle8.v                 v25, (s2)                     \n\t"
        "vle8.v                 v26, (s3)                     \n\t"
        "vle8.v                 v27, (s4)                     \n\t"
        "vle8.v                 v28, (s5)                     \n\t"
        "vle8.v                 v29, (s6)                     \n\t"
        "vle8.v                 v30, (s7)                     \n\t"
        "vle8.v                 v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vssseg8e8.v            v24, (a0), t3                 \n\t"

        "M8_END%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M8%=                 \n\t"

        "M8_TAIL%=:                                           \n\t"
        "andi                   t2, %[isz0], 7                \n\t"
        "blez                   t2, PADDING%=                 \n\t"
        "addi                   s2, %[DST], 0                 \n\t"

        "M8_TAIL_LOOP%=:                                      \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "addi                   a0, s2, 0                     \n\t"
        "srli                   t1, %[isz1], 3                \n\t"
        "blez                   t1, M8_TAIL_N8_TAIL%=         \n\t"

        "M8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 8                     \n\t"
        "vsse8.v                v8, (a0), t3                  \n\t"
        "add                    a0, %[os1], a0                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, M8_TAIL_N8_LOOP%=         \n\t"

        "M8_TAIL_N8_TAIL%=:                                   \n\t"
        "andi                   t1, %[isz1], 7                \n\t"
        "blez                   t1, M8_TAIL_END%=             \n\t"
        "vsetvli                t0, t1, e8, mf4, tu, mu       \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"
        "vsse8.v                v24, (a0), t3                 \n\t"

        "M8_TAIL_END%=:                                       \n\t"
        "add                    %[SRC], %[SRC], %[is0]        \n\t"
        "addi                   s2, s2, 1                     \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, M8_TAIL_LOOP%=            \n\t"
        "addi                   t2, x0, 8                     \n\t"
        "andi                   t1, %[isz0], 7                \n\t"
        "sub                    t2, t2, t1                    \n\t"

        "T8_TAIL_LOOP%=:                                      \n\t"
        "addi                   a0, s2, 0                     \n\t"
        "addi                   t1, %[isz1], 7                \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "blez                   t1, T8_TAIL_N8_TAIL%=         \n\t"
        "vsetvli                t0, zero, e8, mf4, tu, mu     \n\t"

        "T8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsse8.v                v16, (a0), t3                 \n\t"
        "add                    a0, %[os1], a0                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, T8_TAIL_N8_LOOP%=         \n\t"

        "T8_TAIL_N8_TAIL%=:                                   \n\t"
        "T8_TAIL_END%=:                                       \n\t"
        "add                    s2, s2, 1                     \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, T8_TAIL_LOOP%=            \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"

        "PADDING%=:                                           \n\t"
        "blez                   %[osz0], QUIT%=               \n\t"
        "LOOP_OSZ0%=:                                         \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   t3, %[osz1], 0                \n\t"
        "LOOP_OSZ0_ROW%=:                                     \n\t"
        "vsetvli                t0, t3, e64, m1, tu, mu       \n\t"
        "sub                    t3, t3, t0                    \n\t"
        "vssseg8e64.v           v16, (a1), %[os1]             \n\t"
        "sh2add                 a1, %[os1], a1                \n\t"
        "bnez                   t3, LOOP_OSZ0_ROW%=           \n\t"
        "addi                   %[osz0], %[osz0], -1          \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "bnez                   %[osz0], LOOP_OSZ0%=          \n\t"
        "QUIT%=:                                              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8x8_m8n8_inner0_outer0(const void * in,
                                                          int64_t      in_size0,
                                                          int64_t      in_size1,
                                                          int64_t      in_stride,
                                                          void *       out,
                                                          int64_t      out_size0,
                                                          int64_t      out_size1,
                                                          int64_t      out_stride0,
                                                          int64_t      out_stride1,
                                                          int8_t       pad) {
    asm volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu      \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "addi                   t3, %[isz1], 7                \n\t"
        "addi                   t2, %[isz0], 7                \n\t"
        "srli                   t3, t3, 3                     \n\t"
        "srli                   t2, t2, 3                     \n\t"
        "sub                    %[osz0], %[osz0], t2          \n\t"
        "mul                    s1, t3, %[os1]                \n\t"
        "add                    s1, s1, %[DST]                \n\t"
        "sub                    t3, %[osz1], t3               \n\t"
        "blez                   t3, START%=                   \n\t"

        "PADDING_M%=:                                         \n\t"
        "addi                   t1, t3, 0                     \n\t"
        "addi                   s2, s1, 0                     \n\t"
        "add                    s1, s1, %[os0]                \n\t"
        "PADDING_N%=:                                         \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vssseg8e64.v           v24, (s2), %[os1]             \n\t"
        "sh2add                 s2, %[os1], s2                \n\t"
        "bnez                   t1, PADDING_N%=               \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, PADDING_M%=               \n\t"

        "START%=:                                             \n\t"
        "srli                   t2, %[isz0], 3                \n\t"
        "blez                   t2, M8_TAIL%=                 \n\t"
        "LOOP_M8%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 5                \n\t"
        "blez                   t1, M8N8_TAIL%=               \n\t"

        "LOOP_M8N32%=:                                        \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vle8.v                 v9, (s2)                      \n\t"
        "addi                   s2, s2, 32                    \n\t"
        "vle8.v                 v10, (s3)                     \n\t"
        "addi                   s3, s3, 32                    \n\t"
        "vle8.v                 v11, (s4)                     \n\t"
        "addi                   s4, s4, 32                    \n\t"
        "vle8.v                 v12, (s5)                     \n\t"
        "addi                   s5, s5, 32                    \n\t"
        "vle8.v                 v13, (s6)                     \n\t"
        "addi                   s6, s6, 32                    \n\t"
        "vle8.v                 v14, (s7)                     \n\t"
        "addi                   s7, s7, 32                    \n\t"
        "vle8.v                 v15, (s8)                     \n\t"
        "addi                   s8, s8, 32                    \n\t"
        "vsetivli               t0, 4, e64, m1, tu, mu        \n\t"
        "vssseg8e64.v           v8, (a1), %[os1]              \n\t"
        "sh2add                 a1, %[os1], a1                \n\t"
        "bnez                   t1, LOOP_M8N32%=              \n\t"

        "M8N8_TAIL%=:                                         \n\t"
        "andi                   t1, %[isz1], 31               \n\t"
        "blez                   t1, M8_END%=                  \n\t"
        "vsetvli                t0, t1, e8, m1, tu, mu        \n\t"
        "addi                   t1, t1, 7                     \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "vle8.v                 v25, (s2)                     \n\t"
        "vle8.v                 v26, (s3)                     \n\t"
        "vle8.v                 v27, (s4)                     \n\t"
        "vle8.v                 v28, (s5)                     \n\t"
        "vle8.v                 v29, (s6)                     \n\t"
        "vle8.v                 v30, (s7)                     \n\t"
        "vle8.v                 v31, (s8)                     \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "vssseg8e64.v           v24, (a1), %[os1]             \n\t"

        "M8_END%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M8%=                 \n\t"

        "M8_TAIL%=:                                           \n\t"
        "andi                   t2, %[isz0], 7                \n\t"
        "blez                   t2, PADDING%=                 \n\t"

        "M8_TAIL_LOOP%=:                                      \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 5                \n\t"
        "blez                   t1, M8_TAIL_N8_TAIL%=         \n\t"

        "M8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "vle8.v                 v8, (s1)                      \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vsetvli                t0, zero, e64, m1, tu, mu     \n\t"
        "vsse64.v               v8, (a1), %[os1]              \n\t"
        "sh2add                 a1, %[os1], a1                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, M8_TAIL_N8_LOOP%=         \n\t"

        "M8_TAIL_N8_TAIL%=:                                   \n\t"
        "andi                   t1, %[isz1], 31               \n\t"
        "vsetvli                t0, t1, e8, m1, tu, mu        \n\t"
        "addi                   t1, t1, 7                     \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vle8.v                 v24, (s1)                     \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "vsse64.v               v24, (a1), %[os1]             \n\t"

        "M8_TAIL_END%=:                                       \n\t"
        "add                    %[SRC], %[SRC], %[is0]        \n\t"
        "add                    %[DST], %[DST], 8             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, M8_TAIL_LOOP%=            \n\t"
        "addi                   t2, x0, 8                     \n\t"
        "andi                   t1, %[isz0], 7                \n\t"
        "sub                    t2, t2, t1                    \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"

        "T8_TAIL_LOOP%=:                                      \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t1, %[isz1], 5                \n\t"
        "blez                   t1, T8_TAIL_N8_TAIL%=         \n\t"

        "vsetvli                t0, zero, e64, m1, tu, mu     \n\t"
        "T8_TAIL_N8_LOOP%=:                                   \n\t"
        "vsse64.v               v16, (a1), %[os1]             \n\t"
        "sh2add                 a1, %[os1], a1                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, T8_TAIL_N8_LOOP%=         \n\t"

        "T8_TAIL_N8_TAIL%=:                                   \n\t"
        "andi                   t1, %[isz1], 31               \n\t"
        "addi                   t1, t1, 7                     \n\t"
        "srli                   t1, t1, 3                     \n\t"
        "vsetvli                t0, t1, e64, m1, tu, mu       \n\t"
        "vsse64.v               v16, (a1), %[os1]             \n\t"

        "T8_TAIL_END%=:                                       \n\t"
        "add                    %[DST], %[DST], 8             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, T8_TAIL_LOOP%=            \n\t"
        "addi                   %[DST], %[DST], -8*8          \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"

        "PADDING%=:                                           \n\t"
        "blez                   %[osz0], QUIT%=               \n\t"
        "LOOP_OSZ0%=:                                         \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   t3, %[osz1], 0                \n\t"
        "LOOP_OSZ0_ROW%=:                                     \n\t"
        "vsetvli                t0, t3, e64, m1, tu, mu       \n\t"
        "sub                    t3, t3, t0                    \n\t"
        "vssseg8e64.v           v16, (a1), %[os1]             \n\t"
        "sh2add                 a1, %[os1], a1                \n\t"
        "bnez                   t3, LOOP_OSZ0_ROW%=           \n\t"
        "addi                   %[osz0], %[osz0], -1          \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "bnez                   %[osz0], LOOP_OSZ0%=          \n\t"
        "QUIT%=:                                              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n8_inner0_outer0_p0(const void *  in,
                                                            const int64_t in_size,
                                                            const int64_t in_stride,
                                                            void *        out,
                                                            const int64_t out_size0,
                                                            const int64_t out_size1,
                                                            const int64_t out_stride_0,
                                                            const int64_t out_stride_1,
                                                            const int16_t pad_val,
                                                            const int64_t mcount) {
    int64_t mc   = mcount;
    int64_t osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"

        "LOOP_MC%=:                                             \n\t"
        "mv                     s1, %[SRC]                      \n\t"
        "add                    s2, s1, %[is0]                  \n\t"
        "add                    s3, s2, %[is0]                  \n\t"
        "add                    s4, s3, %[is0]                  \n\t"
        "add                    s5, s4, %[is0]                  \n\t"
        "add                    s6, s5, %[is0]                  \n\t"
        "add                    s7, s6, %[is0]                  \n\t"
        "add                    s8, s7, %[is0]                  \n\t"
        "mv                     a1, %[DST]                      \n\t"
        "addi                   t1, %[isz1], 7                  \n\t"
        "srli                   t1, t1, 3                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"

        "andi                   t4, %[isz1], 7                  \n\t"
        // make the main loop is multiple of 8.
        "sub                    t5, %[isz1], t4                 \n\t"
        "blez                   t5, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "li                     t4, 128                         \n\t"
        "LOOP_NC%=:                                             \n\t"
        "vsetvli                t3, t5, e8, m1, tu, mu          \n\t"
        "slli                   t0, %[is0], 3                   \n\t"
        "sub                    t0, t0, t3                      \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"

        "sub                    t5, t5, t3                      \n\t"
        "srli                   t3, t3, 3                       \n\t"

        "vsetvli                t3, t3, e64, m1, tu, mu         \n\t"
        "vssseg4e64.v           v0, (a1), t4                    \n\t"
        "addi                   a2, a1, 32                      \n\t"
        "vssseg4e64.v           v4, (a2), t4                    \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vssseg4e64.v           v8, (a2), t4                    \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vssseg4e64.v           v12, (a2), t4                   \n\t"

        "slli                   t3, t3, 7                       \n\t"
        "add                    a1, a1, t3                      \n\t"
        "bnez                   t5, LOOP_NC%=                   \n\t"

        // val + pad
        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 7                  \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t3, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t3, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "vle8.v                 v15, (s8)                       \n\t"

        "vsetvli                t3, t2, e64, m1, tu, mu         \n\t"
        "slli                   t3, t3, 5                       \n\t"
        "vssseg4e64.v           v0, (a1), t4                    \n\t"
        "add                    a2, a1, t3                      \n\t"
        "vssseg4e64.v           v4, (a2), t4                    \n\t"
        "add                    a2, a2, t3                      \n\t"
        "vssseg4e64.v           v8, (a2), t4                    \n\t"
        "add                    a2, a2, t3                      \n\t"
        "vssseg4e64.v           v12, (a2), t4                   \n\t"
        "slli                   t3, t2, 7                       \n\t"
        "add                    a1, a1, t3                      \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1),
          [pad] "r"((int16_t) pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
          "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n8_inner0_outer0_p1(const void *  in,
                                                            const int64_t in_size,
                                                            const int64_t in_stride,
                                                            void *        out,
                                                            const int64_t out_size,
                                                            const int64_t out_stride_0,
                                                            const int64_t out_stride_1,
                                                            const int8_t  pad_val,
                                                            const int64_t mcount) {
    __asm__ volatile(
        "mv                     t3, %[SRC]                      \n\t"

        "addi                   a1, %[DST], 0                   \n\t"
        "srli                   t2, %[isz1], 6                  \n\t"
        "addi                   t1, %[isz1], 7                  \n\t"
        "srli                   t1, t1, 3                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"

        "andi                   t2, %[isz1], 7                  \n\t"
        // make the main loop is multiple of 8.
        "sub                    t2, %[isz1], t2                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"

        "LOOP_NC%=:                                             \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "sub                    t2, t2, t0                      \n\t"

        "mv                     t4, t3                          \n\t"
        "mv                     t5, %[mc]                       \n\t"
        "vle8.v                 v0, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v1, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v2, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v3, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v4, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v5, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v6, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v7, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v8, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v9, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v10, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v11, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v12, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v13, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v14, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v15, (t4)                       \n\t"

        "LOADED_NC%=:                                           \n\t"
        "add                    t3, t3, t0                      \n\t"

        "srli                   t0, t0, 3                       \n\t"

        "vsetvli                t0, t0, e64, m1, tu, mu         \n\t"
        "slli                   a2, t0, 7                       \n\t"
        "li                     t0, 128                         \n\t"
        "vssseg4e64.v           v0, (a1), t0                    \n\t"
        "add                    t0, a1, a2                      \n\t"
        "addi                   a2, a1, 32                      \n\t"
        "mv                     a1, t0                          \n\t"
        "li                     t0, 128                         \n\t"
        "vssseg4e64.v           v4, (a2), t0                    \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vssseg4e64.v           v8, (a2), t0                    \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vssseg4e64.v           v12, (a2), t0                   \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 7                  \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"

        "mv                     t4, t3                          \n\t"
        "mv                     t5, %[mc]                       \n\t"
        "vle8.v                 v0, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v1, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v2, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v3, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v4, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v5, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v6, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v7, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v8, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v9, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v10, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v11, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v12, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v13, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v14, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v15, (t4)                       \n\t"

        "LOADED_TAIL%=:                                         \n\t"

        "vsetivli               t0, 1, e64, m1, tu, mu          \n\t"
        "li                     t0, 128                         \n\t"
        "vssseg4e64.v           v0, (a1), t0                    \n\t"
        "addi                   a2, a1, 32                      \n\t"
        "addi                   a1, a1, 128                     \n\t"
        "vssseg4e64.v           v4, (a2), t0                    \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vssseg4e64.v           v8, (a2), t0                    \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vssseg4e64.v           v12, (a2), t0                   \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "addi                   a1, a1, 128                     \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [isz1] "r"(in_size), [is0] "r"(in_stride), [osz1] "r"(out_size),
          [pad] "r"(pad_val), [mc] "r"(mcount)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n8_inner0_outer0_p2(const void *  in,
                                                            const int64_t in_size0,
                                                            const int64_t in_size1,
                                                            const int64_t in_stride,
                                                            void *        out,
                                                            const int64_t out_size0,
                                                            const int64_t out_size1,
                                                            const int64_t out_stride_0,
                                                            const int64_t out_stride_1,
                                                            const int8_t  pad_val,
                                                            const int64_t mcount) {
    int64_t mc   = mcount;
    auto    osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   t2, %[osz1],  0                 \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "LOOP_NC%=:                                             \n\t"
        "vse8.v                 v24, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p0_vlen256(const void *  in,
                                                                     const int64_t in_size,
                                                                     const int64_t in_stride,
                                                                     void *        out,
                                                                     const int64_t out_size0,
                                                                     const int64_t out_size1,
                                                                     const int64_t out_stride_0,
                                                                     const int64_t out_stride_1,
                                                                     const int8_t  pad_val,
                                                                     const int64_t mcount) {
    int64_t mc   = mcount;
    int64_t osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   s1, %[SRC], 0                   \n\t"
        "add                    s2, s1, %[is0]                  \n\t"
        "add                    s3, s2, %[is0]                  \n\t"
        "add                    s4, s3, %[is0]                  \n\t"
        "add                    s5, s4, %[is0]                  \n\t"
        "add                    s6, s5, %[is0]                  \n\t"
        "add                    s7, s6, %[is0]                  \n\t"
        "add                    s8, s7, %[is0]                  \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 16*16               \n\t"
        "srli                   t2, %[isz1], 5                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "slli                   t0, %[is0], 3                   \n\t"
        "addi                   t0, t0, -32                     \n\t"

        "LOOP_NC%=:                                             \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"

        // PACK_X16_M16N8
        "vslidedown.vi          v16, v0, 16                     \n\t"
        "vslidedown.vi          v17, v1, 16                     \n\t"
        "vslidedown.vi          v18, v2, 16                     \n\t"
        "vslidedown.vi          v19, v3, 16                     \n\t"
        "vslidedown.vi          v20, v4, 16                     \n\t"
        "vslidedown.vi          v21, v5, 16                     \n\t"
        "vslidedown.vi          v22, v6, 16                     \n\t"
        "vslidedown.vi          v23, v7, 16                     \n\t"
        "vslidedown.vi          v24, v8, 16                     \n\t"
        "vslidedown.vi          v25, v9, 16                     \n\t"
        "vslidedown.vi          v26,v10, 16                     \n\t"
        "vslidedown.vi          v27,v11, 16                     \n\t"
        "vslidedown.vi          v28,v12, 16                     \n\t"
        "vslidedown.vi          v29,v13, 16                     \n\t"
        "vslidedown.vi          v30,v14, 16                     \n\t"
        "vslidedown.vi          v31,v15, 16                     \n\t"

        "vslideup.vi            v0, v1, 16                      \n\t"
        "vslideup.vi            v16,v17,16                      \n\t"

        "vslideup.vi            v2, v3, 16                      \n\t"
        "vslideup.vi            v18,v19, 16                     \n\t"

        "vslideup.vi            v4, v5, 16                      \n\t"
        "vslideup.vi            v20,v21,16                      \n\t"

        "vslideup.vi            v6, v7, 16                      \n\t"
        "vslideup.vi            v22,v23,16                      \n\t"

        "vslideup.vi            v8, v9, 16                      \n\t"
        "vslideup.vi            v24,v25,16                      \n\t"

        "vslideup.vi            v10,v11,16                      \n\t"
        "vslideup.vi            v26,v27,16                      \n\t"

        "vslideup.vi            v12,v13,16                      \n\t"
        "vslideup.vi            v28,v29,16                      \n\t"

        "vslideup.vi            v14,v15,16                      \n\t"
        "vslideup.vi            v30,v31,16                      \n\t"

        "vse8.v                 v0, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v2, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v4, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v6, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v8, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v10,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v12,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v14,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"

        "vse8.v                 v16,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v18,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v20,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v22,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v24,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v26,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v28,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v30,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"

        "addi                   a1, a1, 256                     \n\t"
        "addi                   a2, a2, 256                     \n\t"

        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 31                 \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 15                      \n\t"
        "srli                   t2, t2, 4                       \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        "vslidedown.vi          v16, v0, 16                     \n\t"
        "vslidedown.vi          v17, v1, 16                     \n\t"
        "vslidedown.vi          v18, v2, 16                     \n\t"
        "vslidedown.vi          v19, v3, 16                     \n\t"
        "vslidedown.vi          v20, v4, 16                     \n\t"
        "vslidedown.vi          v21, v5, 16                     \n\t"
        "vslidedown.vi          v22, v6, 16                     \n\t"
        "vslidedown.vi          v23, v7, 16                     \n\t"
        "vslidedown.vi          v24, v8, 16                     \n\t"
        "vslidedown.vi          v25, v9, 16                     \n\t"
        "vslidedown.vi          v26,v10, 16                     \n\t"
        "vslidedown.vi          v27,v11, 16                     \n\t"
        "vslidedown.vi          v28,v12, 16                     \n\t"
        "vslidedown.vi          v29,v13, 16                     \n\t"
        "vslidedown.vi          v30,v14, 16                     \n\t"
        "vslidedown.vi          v31,v15, 16                     \n\t"

        "vslideup.vi            v0, v1, 16                      \n\t"
        "vslideup.vi            v16,v17,16                      \n\t"

        "vslideup.vi            v2, v3, 16                      \n\t"
        "vslideup.vi            v18,v19, 16                     \n\t"

        "vslideup.vi            v4, v5, 16                      \n\t"
        "vslideup.vi            v20,v21,16                      \n\t"

        "vslideup.vi            v6, v7, 16                      \n\t"
        "vslideup.vi            v22,v23,16                      \n\t"

        "vslideup.vi            v8, v9, 16                      \n\t"
        "vslideup.vi            v24,v25,16                      \n\t"

        "vslideup.vi            v10,v11,16                      \n\t"
        "vslideup.vi            v26,v27,16                      \n\t"

        "vslideup.vi            v12,v13,16                      \n\t"
        "vslideup.vi            v28,v29,16                      \n\t"

        "vslideup.vi            v14,v15,16                      \n\t"
        "vslideup.vi            v30,v31,16                      \n\t"

        "vse8.v                 v0, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v2, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v4, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v6, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v8, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v10,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v12,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v14,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"

        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "addi                   a1, a1, 256                     \n\t"

        "vse8.v                 v16,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v18,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v20,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v22,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v24,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v26,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v28,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v30,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"

        "addi                   a2, a2, 256                     \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1),
          [pad] "r"((int16_t) pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p1_vlen256(const void *  in,
                                                                     const int64_t in_size,
                                                                     const int64_t in_stride,
                                                                     void *        out,
                                                                     const int64_t out_size,
                                                                     const int64_t out_stride_0,
                                                                     const int64_t out_stride_1,
                                                                     const int8_t  pad_val,
                                                                     const int64_t mcount) {
    __asm__ volatile(
        "mv                     t3, %[SRC]                      \n\t"

        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 16*16               \n\t"
        "srli                   t2, %[isz1], 5                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"

        "LOOP_NC%=:                                             \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        "mv                     t4, t3                          \n\t"
        "mv                     t5, %[mc]                       \n\t"
        "vle8.v                 v0, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v1, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v2, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v3, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v4, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v5, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v6, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v7, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v8, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v9, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v10, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v11, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v12, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v13, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v14, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_NC%=                 \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v15, (t4)                       \n\t"

        "LOADED_NC%=:                                           \n\t"
        "addi                   t3, t3, 32                      \n\t"

        // PACK_X16_M16N8
        "vslidedown.vi          v16, v0, 16                     \n\t"
        "vslidedown.vi          v17, v1, 16                     \n\t"
        "vslidedown.vi          v18, v2, 16                     \n\t"
        "vslidedown.vi          v19, v3, 16                     \n\t"
        "vslidedown.vi          v20, v4, 16                     \n\t"
        "vslidedown.vi          v21, v5, 16                     \n\t"
        "vslidedown.vi          v22, v6, 16                     \n\t"
        "vslidedown.vi          v23, v7, 16                     \n\t"
        "vslidedown.vi          v24, v8, 16                     \n\t"
        "vslidedown.vi          v25, v9, 16                     \n\t"
        "vslidedown.vi          v26,v10, 16                     \n\t"
        "vslidedown.vi          v27,v11, 16                     \n\t"
        "vslidedown.vi          v28,v12, 16                     \n\t"
        "vslidedown.vi          v29,v13, 16                     \n\t"
        "vslidedown.vi          v30,v14, 16                     \n\t"
        "vslidedown.vi          v31,v15, 16                     \n\t"

        "vslideup.vi            v0, v1, 16                      \n\t"
        "vslideup.vi            v16,v17,16                      \n\t"

        "vslideup.vi            v2, v3, 16                      \n\t"
        "vslideup.vi            v18,v19, 16                     \n\t"

        "vslideup.vi            v4, v5, 16                      \n\t"
        "vslideup.vi            v20,v21,16                      \n\t"

        "vslideup.vi            v6, v7, 16                      \n\t"
        "vslideup.vi            v22,v23,16                      \n\t"

        "vslideup.vi            v8, v9, 16                      \n\t"
        "vslideup.vi            v24,v25,16                      \n\t"

        "vslideup.vi            v10,v11,16                      \n\t"
        "vslideup.vi            v26,v27,16                      \n\t"

        "vslideup.vi            v12,v13,16                      \n\t"
        "vslideup.vi            v28,v29,16                      \n\t"

        "vslideup.vi            v14,v15,16                      \n\t"
        "vslideup.vi            v30,v31,16                      \n\t"

        "vse8.v                 v0, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v2, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v4, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v6, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v8, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v10,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v12,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v14,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"

        "vse8.v                 v16,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v18,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v20,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v22,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v24,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v26,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v28,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v30,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"

        "addi                   a1, a1, 256                     \n\t"
        "addi                   a2, a2, 256                     \n\t"

        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 31                 \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 15                      \n\t"
        "srli                   t2, t2, 4                       \n\t"

        "mv                     t4, t3                          \n\t"
        "mv                     t5, %[mc]                       \n\t"
        "vle8.v                 v0, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v1, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v2, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v3, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v4, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v5, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v6, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v7, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v8, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v9, (t4)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v10, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v11, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v12, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v13, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v14, (t4)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, LOADED_TAIL%=               \n\t"
        "add                    t4, t4, %[is0]                  \n\t"
        "vle8.v                 v15, (t4)                       \n\t"

        "LOADED_TAIL%=:                                         \n\t"

        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        "vslidedown.vi          v16, v0, 16                     \n\t"
        "vslidedown.vi          v17, v1, 16                     \n\t"
        "vslidedown.vi          v18, v2, 16                     \n\t"
        "vslidedown.vi          v19, v3, 16                     \n\t"
        "vslidedown.vi          v20, v4, 16                     \n\t"
        "vslidedown.vi          v21, v5, 16                     \n\t"
        "vslidedown.vi          v22, v6, 16                     \n\t"
        "vslidedown.vi          v23, v7, 16                     \n\t"
        "vslidedown.vi          v24, v8, 16                     \n\t"
        "vslidedown.vi          v25, v9, 16                     \n\t"
        "vslidedown.vi          v26,v10, 16                     \n\t"
        "vslidedown.vi          v27,v11, 16                     \n\t"
        "vslidedown.vi          v28,v12, 16                     \n\t"
        "vslidedown.vi          v29,v13, 16                     \n\t"
        "vslidedown.vi          v30,v14, 16                     \n\t"
        "vslidedown.vi          v31,v15, 16                     \n\t"

        "vslideup.vi            v0, v1, 16                      \n\t"
        "vslideup.vi            v16,v17,16                      \n\t"

        "vslideup.vi            v2, v3, 16                      \n\t"
        "vslideup.vi            v18,v19, 16                     \n\t"

        "vslideup.vi            v4, v5, 16                      \n\t"
        "vslideup.vi            v20,v21,16                      \n\t"

        "vslideup.vi            v6, v7, 16                      \n\t"
        "vslideup.vi            v22,v23,16                      \n\t"

        "vslideup.vi            v8, v9, 16                      \n\t"
        "vslideup.vi            v24,v25,16                      \n\t"

        "vslideup.vi            v10,v11,16                      \n\t"
        "vslideup.vi            v26,v27,16                      \n\t"

        "vslideup.vi            v12,v13,16                      \n\t"
        "vslideup.vi            v28,v29,16                      \n\t"

        "vslideup.vi            v14,v15,16                      \n\t"
        "vslideup.vi            v30,v31,16                      \n\t"

        "vse8.v                 v0, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v2, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v4, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v6, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v8, (a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v10,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v12,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"
        "vse8.v                 v14,(a1)                        \n\t"
        "addi                   a1, a1, 32                      \n\t"

        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "addi                   a1, a1, 256                     \n\t"

        "vse8.v                 v16,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v18,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v20,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v22,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v24,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v26,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v28,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"
        "vse8.v                 v30,(a2)                        \n\t"
        "addi                   a2, a2, 32                      \n\t"

        "addi                   a2, a2, 256                     \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [isz1] "r"(in_size), [is0] "r"(in_stride), [osz1] "r"(out_size),
          [pad] "r"(pad_val), [mc] "r"(mcount)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p2_vlen256(const void *  in,
                                                                     const int64_t in_size0,
                                                                     const int64_t in_size1,
                                                                     const int64_t in_stride,
                                                                     void *        out,
                                                                     const int64_t out_size0,
                                                                     const int64_t out_size1,
                                                                     const int64_t out_stride_0,
                                                                     const int64_t out_stride_1,
                                                                     const int8_t  pad_val,
                                                                     const int64_t mcount) {
    int64_t mc   = mcount;
    auto    osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   t2, %[osz1],  0                 \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "LOOP_NC%=:                                             \n\t"
        "vse8.v                 v24, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

// X16

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n8_inner0_outer0_p0(const void * in,
                                                               int64_t      in_size,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      mc,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "LOOP_MC%=:                                           \n\t"

        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t2, %[isz1], 3                \n\t"
        "sub                    t1, %[osz1], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"

        "LOOP_NC%=:                                           \n\t"
        "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
        "vle16.v                v0, (s1)                      \n\t"
        "addi                   s1, s1, 16                    \n\t"
        "vle16.v                v1, (s2)                      \n\t"
        "addi                   s2, s2, 16                    \n\t"
        "vle16.v                v2, (s3)                      \n\t"
        "addi                   s3, s3, 16                    \n\t"
        "vle16.v                v3, (s4)                      \n\t"
        "addi                   s4, s4, 16                    \n\t"
        "vle16.v                v4, (s5)                      \n\t"
        "addi                   s5, s5, 16                    \n\t"
        "vle16.v                v5, (s6)                      \n\t"
        "addi                   s6, s6, 16                    \n\t"
        "vle16.v                v6, (s7)                      \n\t"
        "addi                   s7, s7, 16                    \n\t"
        "vle16.v                v7, (s8)                      \n\t"
        "addi                   s8, s8, 16                    \n\t"

        "vse16.v                v0, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v1, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v2, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v3, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v4, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v5, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v6, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v7, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "addi                   a1, a1, -16*8                 \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 7                \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, t2, e16, mf2, tu, mu      \n\t"
        "vle16.v                v24, (s1)                     \n\t"
        "vle16.v                v25, (s2)                     \n\t"
        "vle16.v                v26, (s3)                     \n\t"
        "vle16.v                v27, (s4)                     \n\t"
        "vle16.v                v28, (s5)                     \n\t"
        "vle16.v                v29, (s6)                     \n\t"
        "vle16.v                v30, (s7)                     \n\t"
        "vle16.v                v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
        "vse16.v                v24, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v25, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v26, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v27, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v28, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v29, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v30, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vse16.v                v31, (a1)                     \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "addi                   a1, a1, -16*8                 \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"

        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"

        "LOOP_PADDING%=:                                      \n\t"
        "vsetvli                t0, zero, e16, m4, tu, mu     \n\t"
        "vse16.v                v16, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n8_inner0_outer0_p1(const void * in,
                                                               int64_t      in_offset,
                                                               int64_t      in_size0,
                                                               int64_t      in_size1,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_offset,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int64_t      mc,
                                                               int16_t      pad) {
    const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset;

    for (size_t mi = 0; mi < mc; ++mi) {
        const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset + (in_size0 / 8 * 8 + mi) * in_stride;
        auto *       dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + mi * 16;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
            "vmv.v.x                v16, %[pad]                   \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   s1, %[SRC], 0                 \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "srli                   t2, %[isz1], 3                \n\t"
            "sub                    t1, %[osz1], t2               \n\t"
            "blez                   t2, TAIL_NC%=                 \n\t"
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"

            "LOOP_NC%=:                                           \n\t"
            "vle16.v                v0, (s1)                      \n\t"
            "addi                   s1, s1, 16                    \n\t"
            "vse16.v                v0, (a1)                      \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            "TAIL_NC%=:                                           \n\t"
            "andi                   t2, %[isz1], 7                \n\t"
            "blez                   t2, PADDING_NC%=              \n\t"
            "vsetvli                t0, t2, e16, mf2, tu, mu      \n\t"
            "vle16.v                v24, (s1)                     \n\t"
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
            "vse16.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"

            "PADDING_NC%=:                                        \n\t"
            "blez                   t1, END_NC%=                  \n\t"

            "LOOP_PADDING%=:                                      \n\t"
            "vse16.v                v16, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "bnez                   t1, PADDING_NC%=              \n\t"
            "END_NC%=:                                            \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
    for (size_t mi = mc; mi < 8; ++mi) {
        auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + 16 * mi;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   t2, %[osz1],  0               \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vse16.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n8_inner0_outer0_p2(const void * in,
                                                               int64_t      in_size0,
                                                               int64_t      in_size1,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int64_t      mc,
                                                               int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m4, tu, mu     \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "vsetvli                t0, zero, e16, m4, tu, mu     \n\t"
        "LOOP_MC%=:                                           \n\t"
        "addi                   t2, %[osz1],  0               \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vse16.v                v24, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n8_inner1_outer0_p0(const void * in,
                                                               int64_t      in_size,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      mc,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "li                     t3, 16                        \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "LOOP_MC%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t2, %[isz1], 3                \n\t"
        "sub                    t1, %[osz1], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"

        "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vle16.v                v0, (s1)                      \n\t"
        "addi                   s1, s1, 16                    \n\t"
        "vle16.v                v1, (s2)                      \n\t"
        "addi                   s2, s2, 16                    \n\t"
        "vle16.v                v2, (s3)                      \n\t"
        "addi                   s3, s3, 16                    \n\t"
        "vle16.v                v3, (s4)                      \n\t"
        "addi                   s4, s4, 16                    \n\t"
        "vle16.v                v4, (s5)                      \n\t"
        "addi                   s5, s5, 16                    \n\t"
        "vle16.v                v5, (s6)                      \n\t"
        "addi                   s6, s6, 16                    \n\t"
        "vle16.v                v6, (s7)                      \n\t"
        "addi                   s7, s7, 16                    \n\t"
        "vle16.v                v7, (s8)                      \n\t"
        "addi                   s8, s8, 16                    \n\t"
        "vssseg8e16.v           v0, (a1), t3                  \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 7                \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, t2, e16, mf2, tu, mu      \n\t"
        "vle16.v                v24, (s1)                     \n\t"
        "vle16.v                v25, (s2)                     \n\t"
        "vle16.v                v26, (s3)                     \n\t"
        "vle16.v                v27, (s4)                     \n\t"
        "vle16.v                v28, (s5)                     \n\t"
        "vle16.v                v29, (s6)                     \n\t"
        "vle16.v                v30, (s7)                     \n\t"
        "vle16.v                v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
        "vssseg8e16.v           v24, (a1), t3                 \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"

        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"

        "vsetvli                t0, zero, e16, m4, tu, mu     \n\t"
        "LOOP_PADDING%=:                                      \n\t"
        "vse16.v                v16, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n8_inner1_outer0_p1(const void * in,
                                                               int64_t      in_offset,
                                                               int64_t      in_size0,
                                                               int64_t      in_size1,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_offset,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int64_t      mc,
                                                               int16_t      pad) {
    const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset;

    for (size_t mi = 0; mi < mc; ++mi) {
        const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset + (in_size0 / 8 * 8 + mi) * in_stride;
        auto *       dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + mi * 2;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
            "li                     t3, 16                        \n\t"
            "vmv.v.x                v16, %[pad]                   \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   s1, %[SRC], 0                 \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "srli                   t2, %[isz1], 3                \n\t"
            "sub                    t1, %[osz1], t2               \n\t"
            "blez                   t2, TAIL_NC%=                 \n\t"

            "LOOP_NC%=:                                           \n\t"
            "vle16.v                v0, (s1)                      \n\t"
            "addi                   s1, s1, 16                    \n\t"
            "vsse16.v               v0, (a1),t3                   \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            "TAIL_NC%=:                                           \n\t"
            "andi                   t2, %[isz1], 7                \n\t"
            "blez                   t2, PADDING_NC%=              \n\t"
            "vsetvli                t0, t2, e16, mf2, tu, mu      \n\t"
            "vle16.v                v24, (s1)                     \n\t"
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
            "vsse16.v               v24, (a1),t3                  \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"

            "PADDING_NC%=:                                        \n\t"
            "blez                   t1, END_NC%=                  \n\t"
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
            "LOOP_PADDING%=:                                      \n\t"
            "vsse16.v               v16, (a1),t3                  \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "bnez                   t1, PADDING_NC%=              \n\t"
            "END_NC%=:                                            \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
    for (size_t mi = mc; mi < 8; ++mi) {
        auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + 2 * mi;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, mf2, tu, mu    \n\t"
            "li                     t0, 16                        \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   t2, %[osz1],  0               \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vsse16.v               v24, (a1), t0                 \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n8_inner1_outer0_p2(const void * in,
                                                               int64_t      in_size0,
                                                               int64_t      in_size1,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int64_t      mc,
                                                               int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m4, tu, mu     \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "LOOP_MC%=:                                           \n\t"
        "addi                   t2, %[osz1],  0               \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vse16.v                v24, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n16_inner0_outer0_p0(const void * in,
                                                                int64_t      in_size,
                                                                int64_t      in_stride,
                                                                void *       out,
                                                                int64_t      out_size0,
                                                                int64_t      out_size1,
                                                                int64_t      mc,
                                                                int64_t      out_stride0,
                                                                int64_t      out_stride1,
                                                                int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "LOOP_MC%=:                                           \n\t"

        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t2, %[isz1], 4                \n\t"
        "sub                    t1, %[osz1], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"

        "LOOP_NC%=:                                           \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
        "vle16.v                v0, (s1)                      \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vle16.v                v1, (s2)                      \n\t"
        "addi                   s2, s2, 32                    \n\t"
        "vle16.v                v2, (s3)                      \n\t"
        "addi                   s3, s3, 32                    \n\t"
        "vle16.v                v3, (s4)                      \n\t"
        "addi                   s4, s4, 32                    \n\t"
        "vle16.v                v4, (s5)                      \n\t"
        "addi                   s5, s5, 32                    \n\t"
        "vle16.v                v5, (s6)                      \n\t"
        "addi                   s6, s6, 32                    \n\t"
        "vle16.v                v6, (s7)                      \n\t"
        "addi                   s7, s7, 32                    \n\t"
        "vle16.v                v7, (s8)                      \n\t"
        "addi                   s8, s8, 32                    \n\t"

        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vse16.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 15               \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu       \n\t"
        "vle16.v                v24, (s1)                     \n\t"
        "vle16.v                v25, (s2)                     \n\t"
        "vle16.v                v26, (s3)                     \n\t"
        "vle16.v                v27, (s4)                     \n\t"
        "vle16.v                v28, (s5)                     \n\t"
        "vle16.v                v29, (s6)                     \n\t"
        "vle16.v                v30, (s7)                     \n\t"
        "vle16.v                v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vse16.v                v24, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"

        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"

        "LOOP_PADDING%=:                                      \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vse16.v                v16, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n16_inner0_outer0_p1(const void * in,
                                                                int64_t      in_offset,
                                                                int64_t      in_size0,
                                                                int64_t      in_size1,
                                                                int64_t      in_stride,
                                                                void *       out,
                                                                int64_t      out_offset,
                                                                int64_t      out_size0,
                                                                int64_t      out_size1,
                                                                int64_t      out_stride0,
                                                                int64_t      out_stride1,
                                                                int64_t      mc,
                                                                int16_t      pad) {
    const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset;

    for (size_t mi = 0, mc = in_size0 % 8; mi < mc; ++mi) {
        const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset + (in_size0 / 8 * 8 + mi) * in_stride;
        auto *       dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + mi * 32;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "vmv.v.x                v16, %[pad]                   \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   s1, %[SRC], 0                 \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "srli                   t2, %[isz1], 4                \n\t"
            "sub                    t1, %[osz1], t2               \n\t"
            "blez                   t2, TAIL_NC%=                 \n\t"
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"

            "LOOP_NC%=:                                           \n\t"
            "vle16.v                v0, (s1)                      \n\t"
            "addi                   s1, s1, 32                    \n\t"
            "vse16.v                v0, (a1)                      \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            "TAIL_NC%=:                                           \n\t"
            "andi                   t2, %[isz1], 15               \n\t"
            "blez                   t2, PADDING_NC%=              \n\t"
            "vsetvli                t0, t2, e16, m1, tu, mu       \n\t"
            "vle16.v                v24, (s1)                     \n\t"
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "vse16.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"

            "PADDING_NC%=:                                        \n\t"
            "blez                   t1, END_NC%=                  \n\t"

            "LOOP_PADDING%=:                                      \n\t"
            "vse16.v                v16, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "bnez                   t1, PADDING_NC%=              \n\t"
            "END_NC%=:                                            \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
    for (size_t mi = in_size0 % 8; mi < 8; ++mi) {
        auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + 32 * mi;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   t2, %[osz1],  0               \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vse16.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m8n16_inner0_outer0_p2(const void * in,
                                                                int64_t      in_size0,
                                                                int64_t      in_size1,
                                                                int64_t      in_stride,
                                                                void *       out,
                                                                int64_t      out_size0,
                                                                int64_t      out_size1,
                                                                int64_t      out_stride0,
                                                                int64_t      out_stride1,
                                                                int64_t      mc,
                                                                int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "LOOP_MC%=:                                           \n\t"
        "addi                   t2, %[osz1],  0               \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vse16.v                v24, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m16n16_inner0_outer1_p0(const void * in,
                                                                 int64_t      in_size,
                                                                 int64_t      in_stride,
                                                                 void *       out,
                                                                 int64_t      out_size0,
                                                                 int64_t      out_size1,
                                                                 int64_t      mc,
                                                                 int64_t      out_stride0,
                                                                 int64_t      out_stride1,
                                                                 int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "LOOP_MC%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   a2, %[DST], 16*16             \n\t"
        "srli                   t2, %[isz1], 4                \n\t"
        "sub                    t1, %[osz0], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
        "slli                   t0, %[is0], 3                 \n\t"
        "addi                   t0, t0, -32                   \n\t"

        "LOOP_NC%=:                                           \n\t"
        "vsetvli                t3, zero, e16, m1, tu, mu     \n\t"
        "vle16.v                v0, (s1)                      \n\t"
        "sh3add                 s1, %[is0], s1                \n\t"
        "vle16.v                v1, (s2)                      \n\t"
        "sh3add                 s2, %[is0], s2                \n\t"
        "vle16.v                v2, (s3)                      \n\t"
        "sh3add                 s3, %[is0], s3                \n\t"
        "vle16.v                v3, (s4)                      \n\t"
        "sh3add                 s4, %[is0], s4                \n\t"
        "vle16.v                v4, (s5)                      \n\t"
        "sh3add                 s5, %[is0], s5                \n\t"
        "vle16.v                v5, (s6)                      \n\t"
        "sh3add                 s6, %[is0], s6                \n\t"
        "vle16.v                v6, (s7)                      \n\t"
        "sh3add                 s7, %[is0], s7                \n\t"
        "vle16.v                v7, (s8)                      \n\t"
        "sh3add                 s8, %[is0], s8                \n\t"
        "vle16.v                v8, (s1)                      \n\t"
        "sub                    s1, s1, t0                    \n\t"
        "vle16.v                v9, (s2)                      \n\t"
        "sub                    s2, s2, t0                    \n\t"
        "vle16.v                v10, (s3)                     \n\t"
        "sub                    s3, s3, t0                    \n\t"
        "vle16.v                v11, (s4)                     \n\t"
        "sub                    s4, s4, t0                    \n\t"
        "vle16.v                v12, (s5)                     \n\t"
        "sub                    s5, s5, t0                    \n\t"
        "vle16.v                v13, (s6)                     \n\t"
        "sub                    s6, s6, t0                    \n\t"
        "vle16.v                v14, (s7)                     \n\t"
        "sub                    s7, s7, t0                    \n\t"
        "vle16.v                v15, (s8)                     \n\t"
        "sub                    s8, s8, t0                    \n\t"
        "vsetvli                t3, zero, e16, m8, tu, mu     \n\t"
        "vse16.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "vse16.v                v8, (a2)                      \n\t"
        "add                    a2, a2, %[os0]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 15               \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu       \n\t"
        "vle16.v                v16, (s1)                     \n\t"
        "sh3add                 s1, %[is0], s1                \n\t"
        "vle16.v                v17, (s2)                     \n\t"
        "sh3add                 s2, %[is0], s2                \n\t"
        "vle16.v                v18, (s3)                     \n\t"
        "sh3add                 s3, %[is0], s3                \n\t"
        "vle16.v                v19, (s4)                     \n\t"
        "sh3add                 s4, %[is0], s4                \n\t"
        "vle16.v                v20, (s5)                     \n\t"
        "sh3add                 s5, %[is0], s5                \n\t"
        "vle16.v                v21, (s6)                     \n\t"
        "sh3add                 s6, %[is0], s6                \n\t"
        "vle16.v                v22, (s7)                     \n\t"
        "sh3add                 s7, %[is0], s7                \n\t"
        "vle16.v                v23, (s8)                     \n\t"
        "sh3add                 s8, %[is0], s8                \n\t"
        "vle16.v                v24, (s1)                     \n\t"
        "vle16.v                v25, (s2)                     \n\t"
        "vle16.v                v26, (s3)                     \n\t"
        "vle16.v                v27, (s4)                     \n\t"
        "vle16.v                v28, (s5)                     \n\t"
        "vle16.v                v29, (s6)                     \n\t"
        "vle16.v                v30, (s7)                     \n\t"
        "vle16.v                v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vse16.v                v16, (a1)                     \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "vse16.v                v24, (a2)                     \n\t"
        "add                    a2, a2, %[os0]                \n\t"
        "addi                   t1, t1, -1                    \n\t"

        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v0, %[pad]                    \n\t"

        "LOOP_PADDING%=:                                      \n\t"
        "vse16.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "vse16.v                v0, (a2)                      \n\t"
        "add                    a2, a2, %[os0]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os1]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m16n16_inner0_outer1_p1(const void * in,
                                                                 int64_t      in_offset,
                                                                 int64_t      in_size0,
                                                                 int64_t      in_size1,
                                                                 int64_t      in_stride,
                                                                 void *       out,
                                                                 int64_t      out_offset,
                                                                 int64_t      out_size0,
                                                                 int64_t      out_size1,
                                                                 int64_t      out_stride0,
                                                                 int64_t      out_stride1,
                                                                 int64_t      mc,
                                                                 int16_t      pad) {
    const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset;

    for (size_t mi = 0, mc = in_size0 % 16; mi < mc; ++mi) {
        const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset + (in_size0 / 16 * 16 + mi) * in_stride;
        auto *       dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride1 + mi * 32;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "vmv.v.x                v16, %[pad]                   \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   s1, %[SRC], 0                 \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "srli                   t2, %[isz1], 4                \n\t"
            "sub                    t1, %[osz0], t2               \n\t"
            "blez                   t2, TAIL_NC%=                 \n\t"

            "LOOP_NC%=:                                           \n\t"
            "vle16.v                v0, (s1)                      \n\t"
            "addi                   s1, s1, 32                    \n\t"
            "vse16.v                v0, (a1)                      \n\t"
            "add                    a1, a1, %[os0]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            "TAIL_NC%=:                                           \n\t"
            "andi                   t2, %[isz1], 15               \n\t"
            "blez                   t2, PADDING_NC%=              \n\t"
            "vsetvli                t0, t2, e16, m1, tu, mu       \n\t"
            "vle16.v                v24, (s1)                     \n\t"
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "vse16.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os0]                \n\t"
            "addi                   t1, t1, -1                    \n\t"

            "PADDING_NC%=:                                        \n\t"
            "blez                   t1, END_NC%=                  \n\t"
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "LOOP_PADDING%=:                                      \n\t"
            "vse16.v                v16, (a1)                     \n\t"
            "add                    a1, a1, %[os0]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "bnez                   t1, PADDING_NC%=              \n\t"
            "END_NC%=:                                            \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
    for (size_t mi = in_size0 % 16; mi < 16; ++mi) {
        auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride1 + 32 * mi;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   t2, %[osz0],  0               \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vse16.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os0]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m16n16_inner0_outer1_p2(const void * in,
                                                                 int64_t      in_size0,
                                                                 int64_t      in_size1,
                                                                 int64_t      in_stride,
                                                                 void *       out,
                                                                 int64_t      out_size0,
                                                                 int64_t      out_size1,
                                                                 int64_t      out_stride0,
                                                                 int64_t      out_stride1,
                                                                 int64_t      mc,
                                                                 int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "LOOP_MC%=:                                           \n\t"
        "addi                   t2, %[osz0],  0               \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   a2, %[DST], 8*16*2            \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vse16.v                v24, (a1)                     \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "vse16.v                v24, (a2)                     \n\t"
        "add                    a2, a2, %[os0]                \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "add                    %[DST], %[DST], %[os1]        \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m16n16_inner1_outer0_p0(const void * in,
                                                                 int64_t      in_size,
                                                                 int64_t      in_stride,
                                                                 void *       out,
                                                                 int64_t      out_size0,
                                                                 int64_t      out_size1,
                                                                 int64_t      mc,
                                                                 int64_t      out_stride0,
                                                                 int64_t      out_stride1,
                                                                 int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "li                     t3, 32                        \n\t"
        "vmv.v.x               v16, %[pad]                   \n\t"
        "vmv.v.x               v24, %[pad]                   \n\t"

        "LOOP_MC%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   a2, %[DST], 16                \n\t"
        "srli                   t2, %[isz1], 4                \n\t"
        "sub                    t1, %[osz1], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
        "slli                   t0, %[is0], 3                 \n\t"
        "addi                   t0, t0, -32                   \n\t"

        "LOOP_NC%=:                                           \n\t"
        "vle16.v                v0, (s1)                      \n\t"
        "sh3add                 s1, %[is0], s1                \n\t"
        "vle16.v                v1, (s2)                      \n\t"
        "sh3add                 s2, %[is0], s2                \n\t"
        "vle16.v                v2, (s3)                      \n\t"
        "sh3add                 s3, %[is0], s3                \n\t"
        "vle16.v                v3, (s4)                      \n\t"
        "sh3add                 s4, %[is0], s4                \n\t"
        "vle16.v                v4, (s5)                      \n\t"
        "sh3add                 s5, %[is0], s5                \n\t"
        "vle16.v                v5, (s6)                      \n\t"
        "sh3add                 s6, %[is0], s6                \n\t"
        "vle16.v                v6, (s7)                      \n\t"
        "sh3add                 s7, %[is0], s7                \n\t"
        "vle16.v                v7, (s8)                      \n\t"
        "sh3add                 s8, %[is0], s8                \n\t"
        "vle16.v                v8, (s1)                      \n\t"
        "sub                    s1, s1, t0                    \n\t"
        "vle16.v                v9, (s2)                      \n\t"
        "sub                    s2, s2, t0                    \n\t"
        "vle16.v                v10, (s3)                     \n\t"
        "sub                    s3, s3, t0                    \n\t"
        "vle16.v                v11, (s4)                     \n\t"
        "sub                    s4, s4, t0                    \n\t"
        "vle16.v                v12, (s5)                     \n\t"
        "sub                    s5, s5, t0                    \n\t"
        "vle16.v                v13, (s6)                     \n\t"
        "sub                    s6, s6, t0                    \n\t"
        "vle16.v                v14, (s7)                     \n\t"
        "sub                    s7, s7, t0                    \n\t"
        "vle16.v                v15, (s8)                     \n\t"
        "sub                    s8, s8, t0                    \n\t"
        "vssseg8e16.v           v0, (a1), t3                  \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vssseg8e16.v           v8, (a2), t3                  \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 15               \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu       \n\t"
        "vle16.v                v16, (s1)                     \n\t"
        "sh3add                 s1, %[is0], s1                \n\t"
        "vle16.v                v17, (s2)                     \n\t"
        "sh3add                 s2, %[is0], s2                \n\t"
        "vle16.v                v18, (s3)                     \n\t"
        "sh3add                 s3, %[is0], s3                \n\t"
        "vle16.v                v19, (s4)                     \n\t"
        "sh3add                 s4, %[is0], s4                \n\t"
        "vle16.v                v20, (s5)                     \n\t"
        "sh3add                 s5, %[is0], s5                \n\t"
        "vle16.v                v21, (s6)                     \n\t"
        "sh3add                 s6, %[is0], s6                \n\t"
        "vle16.v                v22, (s7)                     \n\t"
        "sh3add                 s7, %[is0], s7                \n\t"
        "vle16.v                v23, (s8)                     \n\t"
        "sh3add                 s8, %[is0], s8                \n\t"
        "vle16.v                v24, (s1)                     \n\t"
        "vle16.v                v25, (s2)                     \n\t"
        "vle16.v                v26, (s3)                     \n\t"
        "vle16.v                v27, (s4)                     \n\t"
        "vle16.v                v28, (s5)                     \n\t"
        "vle16.v                v29, (s6)                     \n\t"
        "vle16.v                v30, (s7)                     \n\t"
        "vle16.v                v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
        "vssseg8e16.v           v16, (a1), t3                 \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vssseg8e16.v           v24, (a2), t3                 \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"

        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v0, %[pad]                    \n\t"
        "addi                   a2, a1, 8*16*2                \n\t"

        "LOOP_PADDING%=:                                      \n\t"
        "vse16.v                v0, (a1)                      \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse16.v                v0, (a2)                      \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m16n16_inner1_outer0_p1(const void * in,
                                                                 int64_t      in_offset,
                                                                 int64_t      in_size0,
                                                                 int64_t      in_size1,
                                                                 int64_t      in_stride,
                                                                 void *       out,
                                                                 int64_t      out_offset,
                                                                 int64_t      out_size0,
                                                                 int64_t      out_size1,
                                                                 int64_t      out_stride0,
                                                                 int64_t      out_stride1,
                                                                 int64_t      mc,
                                                                 int16_t      pad) {
    const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset;

    for (size_t mi = 0, mc = in_size0 % 16; mi < mc; ++mi) {
        const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset + (in_size0 / 16 * 16 + mi) * in_stride;
        auto *       dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride0 + mi * 2;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "li                     t3, 32                        \n\t"
            "vmv.v.x                v16, %[pad]                   \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   s1, %[SRC], 0                 \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "srli                   t2, %[isz1], 4                \n\t"
            "sub                    t1, %[osz1], t2               \n\t"
            "blez                   t2, TAIL_NC%=                 \n\t"

            "LOOP_NC%=:                                           \n\t"
            "vle16.v                v0, (s1)                      \n\t"
            "addi                   s1, s1, 32                    \n\t"
            "vsse16.v               v0, (a1),t3                   \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            "TAIL_NC%=:                                           \n\t"
            "andi                   t2, %[isz1], 15               \n\t"
            "blez                   t2, PADDING_NC%=              \n\t"
            "vsetvli                t0, t2, e16, m1, tu, mu       \n\t"
            "vle16.v                v24, (s1)                     \n\t"
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "vsse16.v               v24, (a1),t3                  \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"

            "PADDING_NC%=:                                        \n\t"
            "blez                   t1, END_NC%=                  \n\t"
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "LOOP_PADDING%=:                                      \n\t"
            "vsse16.v               v16, (a1),t3                  \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "bnez                   t1, PADDING_NC%=              \n\t"
            "END_NC%=:                                            \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
    for (size_t mi = in_size0 % 16; mi < 16; ++mi) {
        auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride0 + 2 * mi;
        __asm__ volatile(
            "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
            "li                     t0, 32                        \n\t"
            "vmv.v.x               v24, %[pad]                   \n\t"
            "addi                   t2, %[osz1],  0               \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vsse16.v               v24, (a1), t0                 \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16x16_m16n16_inner1_outer0_p2(const void * in,
                                                                 int64_t      in_size0,
                                                                 int64_t      in_size1,
                                                                 int64_t      in_stride,
                                                                 void *       out,
                                                                 int64_t      out_size0,
                                                                 int64_t      out_size1,
                                                                 int64_t      out_stride0,
                                                                 int64_t      out_stride1,
                                                                 int64_t      mc,
                                                                 int16_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu     \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "LOOP_MC%=:                                           \n\t"
        "addi                   t2, %[osz1],  0               \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   a2, %[DST], 8*16*2            \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vse16.v                v24, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "vse16.v                v24, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
          [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2");
}

// X32

SPINE_FORCE_INLINE void _spe_pack_x32x32_m8n8_inner0_outer0_p0(const void * in,
                                                               int64_t      in_size,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      mc,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int32_t      pad) {
    // Each tile row has eight elements (VLEN >= 256). Store rows separately:
    // an m8 store would include the unused lanes between registers at larger VLEN.
    // After seven row increments, rewind 224 bytes before applying the tile stride.
    __asm__ volatile(
        "vsetivli               t0, 8, e32, m1, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"

        "LOOP_MC%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t2, %[isz1], 3                \n\t"
        "sub                    t1, %[osz1], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"

        "LOOP_NC%=:                                           \n\t"
        "vsetivli               t0, 8, e32, m1, tu, mu        \n\t"
        "vle32.v                v0, (s1)                      \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vle32.v                v1, (s2)                      \n\t"
        "addi                   s2, s2, 32                    \n\t"
        "vle32.v                v2, (s3)                      \n\t"
        "addi                   s3, s3, 32                    \n\t"
        "vle32.v                v3, (s4)                      \n\t"
        "addi                   s4, s4, 32                    \n\t"
        "vle32.v                v4, (s5)                      \n\t"
        "addi                   s5, s5, 32                    \n\t"
        "vle32.v                v5, (s6)                      \n\t"
        "addi                   s6, s6, 32                    \n\t"
        "vle32.v                v6, (s7)                      \n\t"
        "addi                   s7, s7, 32                    \n\t"
        "vle32.v                v7, (s8)                      \n\t"
        "addi                   s8, s8, 32                    \n\t"
        "vse32.v                v0, (a1)                      \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v1, (a1)                      \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v2, (a1)                      \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v3, (a1)                      \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v4, (a1)                      \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v5, (a1)                      \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v6, (a1)                      \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v7, (a1)                      \n\t"
        "addi                   a1, a1, -224                  \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 7                \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetivli               t0, 8, e32, m1, tu, mu        \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"
        "vmv.v.x                v25, %[pad]                   \n\t"
        "vmv.v.x                v26, %[pad]                   \n\t"
        "vmv.v.x                v27, %[pad]                   \n\t"
        "vmv.v.x                v28, %[pad]                   \n\t"
        "vmv.v.x                v29, %[pad]                   \n\t"
        "vmv.v.x                v30, %[pad]                   \n\t"
        "vmv.v.x                v31, %[pad]                   \n\t"
        "vsetvli                t0, t2, e32, m1, tu, mu       \n\t"
        "vle32.v                v24, (s1)                     \n\t"
        "vle32.v                v25, (s2)                     \n\t"
        "vle32.v                v26, (s3)                     \n\t"
        "vle32.v                v27, (s4)                     \n\t"
        "vle32.v                v28, (s5)                     \n\t"
        "vle32.v                v29, (s6)                     \n\t"
        "vle32.v                v30, (s7)                     \n\t"
        "vle32.v                v31, (s8)                     \n\t"
        "vsetivli               t0, 8, e32, m1, tu, mu        \n\t"
        "vse32.v                v24, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v25, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v26, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v27, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v28, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v29, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v30, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v31, (a1)                     \n\t"
        "addi                   a1, a1, -224                  \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"

        "LOOP_PADDING%=:                                      \n\t"
        "vsetivli               t0, 8, e32, m1, tu, mu        \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, 32                    \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   a1, a1, -224                  \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x32x32_m8n8_inner0_outer0_p1(const void * in,
                                                               int64_t      in_offset,
                                                               int64_t      in_size0,
                                                               int64_t      in_size1,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_offset,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int64_t      mc,
                                                               int32_t      pad) {
    const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset;

    size_t m_load_tail = in_size0 < (out_size0 * 8) ? in_size0 % 8 : 0;
    for (size_t mi = 0; mi < m_load_tail; ++mi) {
        const int8_t * src = reinterpret_cast<const int8_t *>(in) + in_offset + mi * in_stride;
        auto *         dst = reinterpret_cast<int8_t *>(out) + out_offset + mi * 8 * sizeof(uint32_t);
        __asm__ volatile(
            "vsetivli               t0, 8, e32, m1, tu, mu     \n\t"
            "vmv.v.x                v16, %[pad]                   \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   s1, %[SRC], 0                 \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "srli                   t2, %[isz1], 3                \n\t"
            "sub                    t1, %[osz1], t2               \n\t"
            "blez                   t2, TAIL_NC%=                 \n\t"
            "vsetivli               t0, 8, e32, m1, tu, mu     \n\t"

            "LOOP_NC%=:                                           \n\t"
            "vle32.v                v0, (s1)                      \n\t"
            "addi                   s1, s1, 32                    \n\t"
            "vse32.v                v0, (a1)                      \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            "TAIL_NC%=:                                           \n\t"
            "andi                   t2, %[isz1], 7                \n\t"
            "blez                   t2, PADDING_NC%=              \n\t"
            "vsetvli                t0, t2, e32, m1, tu, mu       \n\t"
            "vle32.v                v24, (s1)                     \n\t"
            "vsetivli               t0, 8, e32, m1, tu, mu     \n\t"
            "vse32.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "PADDING_NC%=:                                        \n\t"
            "blez                   t1, END_NC%=                  \n\t"

            "LOOP_PADDING%=:                                      \n\t"
            "vse32.v                v16, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "bnez                   t1, PADDING_NC%=              \n\t"
            "END_NC%=:                                            \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
    if (m_load_tail > 0) {
        for (size_t mi = m_load_tail; mi < 8; ++mi) {
            int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset + mi * 8 * sizeof(uint32_t);
            __asm__ volatile(
                "vsetivli               t0, 8, e32, m1, tu, mu     \n\t"
                "vmv.v.x                v24, %[pad]                   \n\t"
                "addi                   t2, %[osz1],  0               \n\t"
                "addi                   a1, %[DST], 0                 \n\t"
                "LOOP_NC%=:                                           \n\t"
                "vse32.v                v24, (a1)                     \n\t"
                "add                    a1, a1, %[os1]                \n\t"
                "addi                   t2, t2, -1                    \n\t"
                "bnez                   t2, LOOP_NC%=                 \n\t"

                : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
                : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
                  [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
                : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
        }

        out_offset += out_stride0;
        mc += 1;
    }

    if (out_size0 > mc) {
        mc         = out_size0 - mc;
        auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
        __asm__ volatile(
            "li                     t3, 64                        \n\t"
            "vsetvli                t0, t3, e32, m8, tu, mu     \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "li                     t3, 64                        \n\t"
            "vsetvli                t0, t3, e32, m8, tu, mu     \n\t"
            "LOOP_MC%=:                                           \n\t"
            "addi                   t2, %[osz1], 0                \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vse32.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"
            "addi                   %[mc], %[mc], -1              \n\t"
            "add                    %[DST], %[DST], %[os0]        \n\t"
            "bnez                   %[mc], LOOP_MC%=              \n\t"

            : [DST] "+r"(dst), [osz0] "+r"(out_size0), [mc] "+r"(mc)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

SPINE_FORCE_INLINE void _spe_pack_x32x32_m8n8_inner1_outer0_p0(const void * in,
                                                               int64_t      in_size,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      mc,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int32_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
        "li                     t3, 32                        \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "LOOP_MC%=:                                           \n\t"

        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t2, %[isz1], 3                \n\t"
        "sub                    t1, %[osz1], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"

        "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vle32.v                v0, (s1)                      \n\t"
        "addi                   s1, s1, 32                    \n\t"
        "vle32.v                v1, (s2)                      \n\t"
        "addi                   s2, s2, 32                    \n\t"
        "vle32.v                v2, (s3)                      \n\t"
        "addi                   s3, s3, 32                    \n\t"
        "vle32.v                v3, (s4)                      \n\t"
        "addi                   s4, s4, 32                    \n\t"
        "vle32.v                v4, (s5)                      \n\t"
        "addi                   s5, s5, 32                    \n\t"
        "vle32.v                v5, (s6)                      \n\t"
        "addi                   s6, s6, 32                    \n\t"
        "vle32.v                v6, (s7)                      \n\t"
        "addi                   s7, s7, 32                    \n\t"
        "vle32.v                v7, (s8)                      \n\t"
        "addi                   s8, s8, 32                    \n\t"
        "vssseg8e32.v           v0, (a1), t3                  \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 7                \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, t2, e32, m1, tu, mu       \n\t"
        "vle32.v                v24, (s1)                     \n\t"
        "vle32.v                v25, (s2)                     \n\t"
        "vle32.v                v26, (s3)                     \n\t"
        "vle32.v                v27, (s4)                     \n\t"
        "vle32.v                v28, (s5)                     \n\t"
        "vle32.v                v29, (s6)                     \n\t"
        "vle32.v                v30, (s7)                     \n\t"
        "vle32.v                v31, (s8)                     \n\t"
        "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"
        "vssseg8e32.v           v24, (a1), t3                 \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"

        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"

        "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
        "LOOP_PADDING%=:                                      \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os0]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x32x32_m8n8_inner1_outer0_p1(const void * in,
                                                               int64_t      in_offset,
                                                               int64_t      in_size0,
                                                               int64_t      in_size1,
                                                               int64_t      in_stride,
                                                               void *       out,
                                                               int64_t      out_offset,
                                                               int64_t      out_size0,
                                                               int64_t      out_size1,
                                                               int64_t      out_stride0,
                                                               int64_t      out_stride1,
                                                               int64_t      mc,
                                                               int32_t      pad) {
    for (size_t mi = 0, mc = in_size0 % 8; mi < mc; ++mi) {
        const auto * src = reinterpret_cast<const int8_t *>(in) + in_offset + (in_size0 / 8 * 8 + mi) * in_stride;
        int8_t *     dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + mi * 4;
        __asm__ volatile(
            "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"
            "slli                   t3, t0, 2                     \n\t"
            "vmv.v.x                v16, %[pad]                   \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "addi                   s1, %[SRC], 0                 \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "srli                   t2, %[isz1], 3                \n\t"
            "sub                    t1, %[osz1], t2               \n\t"
            "blez                   t2, TAIL_NC%=                 \n\t"
            "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"

            "LOOP_NC%=:                                           \n\t"
            "vle32.v                v0, (s1)                      \n\t"
            "addi                   s1, s1, 32                    \n\t"
            "vsse32.v               v0, (a1),t3                   \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"

            "TAIL_NC%=:                                           \n\t"
            "andi                   t2, %[isz1], 7                \n\t"
            "blez                   t2, PADDING_NC%=              \n\t"
            "vsetvli                t0, t2, e32, m1, tu, mu       \n\t"
            "vle32.v                v24, (s1)                     \n\t"
            "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"
            "vsse32.v               v24, (a1),t3                  \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "PADDING_NC%=:                                        \n\t"
            "blez                   t1, END_NC%=                  \n\t"

            "LOOP_PADDING%=:                                      \n\t"
            "vsse32.v               v16, (a1),t3                  \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t1, t1, -1                    \n\t"
            "bnez                   t1, PADDING_NC%=              \n\t"
            "END_NC%=:                                            \n\t"

            : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
    size_t mi = in_size0 % 8;
    if (mi != 0) {
        for (; mi < 8; ++mi) {
            int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride0 + 4 * mi;
            __asm__ volatile(
                "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"
                "slli                   t0, t0, 2                     \n\t"
                "vmv.v.x                v24, %[pad]                   \n\t"
                "addi                   t2, %[osz1],  0               \n\t"
                "addi                   a1, %[DST], 0                 \n\t"
                "LOOP_NC%=:                                           \n\t"
                "vsse32.v               v24, (a1), t0                 \n\t"
                "add                    a1, a1, %[os1]                \n\t"
                "addi                   t2, t2, -1                    \n\t"
                "bnez                   t2, LOOP_NC%=                 \n\t"

                : [SRC] "+r"(in), [DST] "+r"(dst), [osz0] "+r"(out_size0)
                : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
                  [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
                : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
        }
    }
    mc = out_size0 - (in_size0 + 7) / 8;
    if (mc != 0) {
        int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 7) / 8 * out_stride0;

        __asm__ volatile(
            "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
            "LOOP_MC%=:                                           \n\t"
            "addi                   t2, %[osz1],  0               \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vse32.v                v24, (a1)                     \n\t"
            "add                    a1, a1, %[os1]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"
            "addi                   %[mc], %[mc], -1              \n\t"
            "add                    %[DST], %[DST], %[os0]        \n\t"
            "bnez                   %[mc], LOOP_MC%=              \n\t"

            : [DST] "+r"(dst), [osz0] "+r"(out_size0), [mc] "+r"(mc)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

SPINE_FORCE_INLINE void _spe_pack_x32x32_m8n16_inner0_outer1_p0(const void * in,
                                                                int64_t      in_size,
                                                                int64_t      in_stride,
                                                                void *       out,
                                                                int64_t      out_size0,
                                                                int64_t      out_size1,
                                                                int64_t      mc,
                                                                int64_t      out_stride0,
                                                                int64_t      out_stride1,
                                                                int32_t      pad) {
    __asm__ volatile(
        "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "LOOP_MC%=:                                           \n\t"
        "addi                   s1, %[SRC], 0                 \n\t"
        "add                    s2, s1, %[is0]                \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   a1, %[DST], 0                 \n\t"
        "srli                   t2, %[isz1], 4                \n\t"
        "sub                    t1, %[osz0], t2               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"

        "LOOP_NC%=:                                           \n\t"
        "vsetvli                t0, zero, e32, m2, tu, mu     \n\t"
        "vle32.v                v0, (s1)                      \n\t"
        "addi                   s1, s1, 64                    \n\t"
        "vle32.v                v2, (s2)                      \n\t"
        "addi                   s2, s2, 64                    \n\t"
        "vle32.v                v4, (s3)                      \n\t"
        "addi                   s3, s3, 64                    \n\t"
        "vle32.v                v6, (s4)                      \n\t"
        "addi                   s4, s4, 64                    \n\t"
        "vle32.v                v8, (s5)                      \n\t"
        "addi                   s5, s5, 64                    \n\t"
        "vle32.v                v10, (s6)                     \n\t"
        "addi                   s6, s6, 64                    \n\t"
        "vle32.v                v12, (s7)                     \n\t"
        "addi                   s7, s7, 64                    \n\t"
        "vle32.v                v14, (s8)                     \n\t"
        "addi                   s8, s8, 64                    \n\t"
        "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
        "vse32.v                v0, (a1)                      \n\t"
        "addi                   t0, a1, 4*16*4                \n\t"
        "vse32.v                v8, (t0)                      \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 15               \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, t2, e32, m2, tu, mu       \n\t"
        "vle32.v                v16, (s1)                     \n\t"
        "vle32.v                v18, (s2)                     \n\t"
        "vle32.v                v20, (s3)                     \n\t"
        "vle32.v                v22, (s4)                     \n\t"
        "vle32.v                v24, (s5)                     \n\t"
        "vle32.v                v26, (s6)                     \n\t"
        "vle32.v                v28, (s7)                     \n\t"
        "vle32.v                v30, (s8)                     \n\t"
        "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "addi                   t0, a1, 4*16*4                \n\t"
        "vse32.v                v24, (t0)                     \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"
        "vmv.v.x                v24, %[pad]                   \n\t"

        "LOOP_PADDING%=:                                      \n\t"
        "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
        "vse32.v                v16, (a1)                     \n\t"
        "sh2add                 t0, t0, a1                    \n\t"
        "vse32.v                v24, (t0)                     \n\t"
        "add                    a1, a1, %[os0]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"

        "END_NC%=:                                            \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]        \n\t"
        "add                    %[DST], %[DST], %[os1]        \n\t"
        "addi                   %[mc], %[mc], -1              \n\t"
        "bnez                   %[mc], LOOP_MC%=              \n\t"
        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(out_size0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride0), [os1] "r"(out_stride1), [pad] "r"(pad),
          [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x32x32_m8n16_inner0_outer1_p1(const void * in,
                                                                int64_t      in_offset,
                                                                int64_t      in_size0,
                                                                int64_t      in_size1,
                                                                int64_t      in_stride,
                                                                void *       out,
                                                                int64_t      out_offset,
                                                                int64_t      out_size0,
                                                                int64_t      out_size1,
                                                                int64_t      out_stride0,
                                                                int64_t      out_stride1,
                                                                int64_t      mc,
                                                                int32_t      pad) {
    if (in_size0 % 8 != 0) {
        size_t mi = 0;
        for (size_t mc = in_size0 % 8; mi < mc; ++mi) {
            const int8_t * src = reinterpret_cast<const int8_t *>(in) + in_offset + (in_size0 / 8 * 8 + mi) * in_stride;
            int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride1 + mi * 16 * 4;
            __asm__ volatile(
                "vsetvli                t0, zero, e32, m2, tu, mu     \n\t"
                "vmv.v.x                v16, %[pad]                   \n\t"
                "vmv.v.x                v24, %[pad]                   \n\t"
                "addi                   s1, %[SRC], 0                 \n\t"
                "addi                   a1, %[DST], 0                 \n\t"
                "srli                   t2, %[isz1], 4                \n\t"
                "sub                    t1, %[osz0], t2               \n\t"
                "blez                   t2, TAIL_NC%=                 \n\t"
                "vsetvli                t0, zero, e32, m2, tu, mu     \n\t"

                "LOOP_NC%=:                                           \n\t"
                "vle32.v                v0, (s1)                      \n\t"
                "addi                   s1, s1, 64                    \n\t"
                "vse32.v                v0, (a1)                      \n\t"
                "add                    a1, a1, %[os0]                \n\t"
                "addi                   t2, t2, -1                    \n\t"
                "bnez                   t2, LOOP_NC%=                 \n\t"

                "TAIL_NC%=:                                           \n\t"
                "andi                   t2, %[isz1], 15               \n\t"
                "blez                   t2, PADDING_NC%=              \n\t"
                "vsetvli                t0, t2, e32, m2, tu, mu       \n\t"
                "vle32.v                v24, (s1)                     \n\t"
                "vsetvli                t0, zero, e32, m2, tu, mu     \n\t"
                "vse32.v                v24, (a1)                     \n\t"
                "add                    a1, a1, %[os0]                \n\t"
                "addi                   t1, t1, -1                    \n\t"
                "PADDING_NC%=:                                        \n\t"
                "blez                   t1, END_NC%=                  \n\t"

                "LOOP_PADDING%=:                                      \n\t"
                "vse32.v                v16, (a1)                     \n\t"
                "add                    a1, a1, %[os0]                \n\t"
                "addi                   t1, t1, -1                    \n\t"
                "bnez                   t1, PADDING_NC%=              \n\t"
                "END_NC%=:                                            \n\t"

                : [SRC] "+r"(src), [DST] "+r"(dst), [osz0] "+r"(out_size0)
                : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
                  [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
                : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
        }
        for (; mi < 8; ++mi) {
            int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 8 * out_stride1 + mi * 16 * 4;
            __asm__ volatile(
                "vsetvli                t0, zero, e32, m2, tu, mu     \n\t"
                "vmv.v.x                v24, %[pad]                   \n\t"
                "addi                   t2, %[osz0],  0               \n\t"
                "addi                   a1, %[DST], 0                 \n\t"
                "LOOP_NC%=:                                           \n\t"
                "vse32.v                v24, (a1)                     \n\t"
                "add                    a1, a1, %[os0]                \n\t"
                "addi                   t2, t2, -1                    \n\t"
                "bnez                   t2, LOOP_NC%=                 \n\t"

                : [SRC] "+r"(in), [DST] "+r"(dst), [osz0] "+r"(out_size0)
                : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
                  [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
                : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
        }
    }

    mc = out_size1 - (in_size0 + 7) / 8;
    if (mc != 0) {
        int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 7) / 8 * out_stride1;

        __asm__ volatile(
            "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
            "vmv.v.x                v24, %[pad]                   \n\t"
            "vsetvli                t0, zero, e32, m8, tu, mu     \n\t"
            "LOOP_MC%=:                                           \n\t"
            "addi                   t2, %[osz0],  0               \n\t"
            "addi                   a1, %[DST], 0                 \n\t"
            "LOOP_NC%=:                                           \n\t"
            "vse32.v                v24, (a1)                     \n\t"
            "addi                   s1, a1, 4*16*4                \n\t"
            "vse32.v                v24, (s1)                     \n\t"
            "add                    a1, a1, %[os0]                \n\t"
            "addi                   t2, t2, -1                    \n\t"
            "bnez                   t2, LOOP_NC%=                 \n\t"
            "addi                   %[mc], %[mc], -1              \n\t"
            "add                    %[DST], %[DST], %[os1]        \n\t"
            "bnez                   %[mc], LOOP_MC%=              \n\t"

            : [DST] "+r"(dst), [osz0] "+r"(out_size0), [mc] "+r"(mc)
            : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride0),
              [os1] "r"(out_stride1), [pad] "r"(pad), [osz1] "r"(out_size1)
            : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
    }
}

}  // namespace mlir::speir::spekernel::rvv
