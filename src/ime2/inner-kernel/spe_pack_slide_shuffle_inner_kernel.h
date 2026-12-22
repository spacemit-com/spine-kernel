// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

#define PACK_X16_M16N8                                          \
    "smt.vpack.vv           v16, v0, v1, 1                \n\t" \
    "smt.vpack.vv           v18, v2, v3, 1                \n\t" \
    "smt.vpack.vv           v20, v4, v5, 1                \n\t" \
    "smt.vpack.vv           v22, v6, v7, 1                \n\t" \
                                                                \
    "smt.vpack.vv           v0, v16, v18, 2               \n\t" \
    "smt.vpack.vv           v2, v17, v19, 2               \n\t" \
    "smt.vpack.vv           v4, v20, v22, 2               \n\t" \
    "smt.vpack.vv           v6, v21, v23, 2               \n\t" \
                                                                \
    "smt.vpack.vv           v16, v0, v4, 3                \n\t" \
    "smt.vpack.vv           v18, v1, v5, 3                \n\t" \
    "smt.vpack.vv           v20, v2, v6, 3                \n\t" \
    "smt.vpack.vv           v22, v3, v7, 3                \n\t" \
                                                                \
    "smt.vpack.vv           v24, v8, v9, 1                \n\t" \
    "smt.vpack.vv           v26, v10, v11, 1              \n\t" \
    "smt.vpack.vv           v28, v12, v13, 1              \n\t" \
    "smt.vpack.vv           v30, v14, v15, 1              \n\t" \
                                                                \
    "smt.vpack.vv           v8, v24, v26, 2               \n\t" \
    "smt.vpack.vv           v10, v25, v27, 2              \n\t" \
    "smt.vpack.vv           v12, v28, v30, 2              \n\t" \
    "smt.vpack.vv           v14, v29, v31, 2              \n\t" \
                                                                \
    "smt.vpack.vv           v24, v8, v12, 3               \n\t" \
    "smt.vpack.vv           v26, v9, v13, 3               \n\t" \
    "smt.vpack.vv           v28, v10, v14, 3              \n\t" \
    "smt.vpack.vv           v30, v11, v15, 3              \n\t"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p0(const void *  in,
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
        "addi                   a2, %[DST], 8*16                \n\t"
        "srli                   t2, %[isz1], 7                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "slli                   t0, %[is0], 3                   \n\t"
        "addi                   t0, t0, -128                    \n\t"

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

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 127                \n\t"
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
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vsetvli                t0, zero, e8, m2, tu, mu        \n\t"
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

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p1(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const void *  pad_raw,
                                                             const int8_t  pad_val,
                                                             const int8_t  mcount) {
    int64_t        mi = 0;
    const int8_t * addr[16];
    addr[0]  = reinterpret_cast<const int8_t *>(in);
    addr[1]  = mcount >= (2 + mi) ? (addr[0] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[2]  = mcount >= (3 + mi) ? (addr[1] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[3]  = mcount >= (4 + mi) ? (addr[2] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[4]  = mcount >= (5 + mi) ? (addr[3] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[5]  = mcount >= (6 + mi) ? (addr[4] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[6]  = mcount >= (7 + mi) ? (addr[5] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[7]  = mcount >= (8 + mi) ? (addr[6] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[8]  = mcount >= (9 + mi) ? (addr[7] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[9]  = mcount >= (10 + mi) ? (addr[8] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[10] = mcount >= (11 + mi) ? (addr[9] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[11] = mcount >= (12 + mi) ? (addr[10] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[12] = mcount >= (13 + mi) ? (addr[11] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[13] = mcount >= (14 + mi) ? (addr[12] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[14] = mcount >= (15 + mi) ? (addr[13] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    addr[15] = mcount >= (16 + mi) ? (addr[14] + in_stride) : (reinterpret_cast<const int8_t *>(pad_raw));
    __asm__ volatile(
        "ld                     t3, 0(%[addr])                  \n\t"
        "ld                     t4, 8(%[addr])                  \n\t"
        "ld                     t5, 16(%[addr])                 \n\t"
        "ld                     t6, 24(%[addr])                 \n\t"

        "ld                     s1, 32(%[addr])                 \n\t"
        "ld                     s2, 40(%[addr])                 \n\t"
        "ld                     s3, 48(%[addr])                 \n\t"
        "ld                     s4, 56(%[addr])                 \n\t"
        "ld                     s5, 64(%[addr])                 \n\t"

        "ld                     s6, 72(%[addr])                 \n\t"
        "ld                     s7, 80(%[addr])                 \n\t"
        "ld                     s8, 88(%[addr])                 \n\t"
        "ld                     s9, 96(%[addr])                 \n\t"
        "ld                     s10, 104(%[addr])               \n\t"
        "ld                     s11, 112(%[addr])               \n\t"
        "ld                     a3, 120(%[addr])                \n\t"

        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 8*8*2               \n\t"
        "srli                   t2, %[isz1], 7                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        "LOOP_NC%=:                                             \n\t"

        "vle8.v                 v0, (t3)                        \n\t"
        "addi                   t3, t3, 128                     \n\t"
        "vle8.v                 v1, (t4)                        \n\t"
        "addi                   t4, t4, 128                     \n\t"
        "vle8.v                 v2, (t5)                        \n\t"
        "addi                   t5, t5, 128                     \n\t"
        "vle8.v                 v3, (t6)                        \n\t"
        "addi                   t6, t6, 128                     \n\t"
        "vle8.v                 v4, (s1)                        \n\t"
        "addi                   s1, s1, 128                     \n\t"
        "vle8.v                 v5, (s2)                        \n\t"
        "addi                   s2, s2, 128                     \n\t"
        "vle8.v                 v6, (s3)                        \n\t"
        "addi                   s3, s3, 128                     \n\t"
        "vle8.v                 v7, (s4)                        \n\t"
        "addi                   s4, s4, 128                     \n\t"
        "vle8.v                 v8, (s5)                        \n\t"
        "addi                   s5, s5, 128                     \n\t"
        "vle8.v                 v9, (s6)                        \n\t"
        "addi                   s6, s6, 128                     \n\t"
        "vle8.v                 v10, (s7)                       \n\t"
        "addi                   s7, s7, 128                     \n\t"
        "vle8.v                 v11, (s8)                       \n\t"
        "addi                   s8, s8, 128                     \n\t"
        "vle8.v                 v12, (s9)                       \n\t"
        "addi                   s9, s9, 128                     \n\t"
        "vle8.v                 v13, (s10)                      \n\t"
        "addi                   s10, s10, 128                   \n\t"
        "vle8.v                 v14, (s11)                      \n\t"
        "addi                   s11, s11, 128                   \n\t"
        "vle8.v                 v15, (a3)                       \n\t"
        "addi                   a3, a3, 128                     \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 127                \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 15                      \n\t"
        "srli                   t2, t2, 4                       \n\t"

        "vle8.v                 v0, (t3)                        \n\t"
        "vle8.v                 v1, (t4)                        \n\t"
        "vle8.v                 v2, (t5)                        \n\t"
        "vle8.v                 v3, (t6)                        \n\t"
        "vle8.v                 v4, (s1)                        \n\t"
        "vle8.v                 v5, (s2)                        \n\t"
        "vle8.v                 v6, (s3)                        \n\t"
        "vle8.v                 v7, (s4)                        \n\t"
        "vle8.v                 v8, (s5)                        \n\t"
        "vle8.v                 v9, (s6)                        \n\t"
        "vle8.v                 v10, (s7)                       \n\t"
        "vle8.v                 v11, (s8)                       \n\t"
        "vle8.v                 v12, (s9)                       \n\t"
        "vle8.v                 v13, (s10)                      \n\t"
        "vle8.v                 v14, (s11)                      \n\t"
        "vle8.v                 v15, (a3)                       \n\t"

        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m2, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        :
        : [DST] "r"(out), [isz1] "r"(in_size), [os0] "r"(out_stride_0), [osz1] "r"(out_size), [pad] "r"(pad_val),
          [addr] "r"(addr)
        : "cc", "memory", "t0", "t1", "t2", "a1", "a2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6",
          "s7", "s8", "s9", "s10", "s11", "a3");
}
SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p2(const void *  in,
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
        "vsetvli                t0, zero, e8, m2, tu, mu        \n\t"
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


SPINE_FORCE_INLINE void _spe_pack_slide0_x8_m16n16_inner0_outer0_mc1(const void *  in,
                                                                     const int64_t in_size0,
                                                                     const int64_t in_size1,
                                                                     const int64_t in_stride,
                                                                     void *        out,
                                                                     const int64_t out_size,
                                                                     const int64_t out_stride_0,
                                                                     const int64_t out_stride_1,
                                                                     const void *  pad_raw,
                                                                     const int8_t  pad_val,
                                                                     const int64_t slide0) {
    const int8_t * A1      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A2      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A3      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A4      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A5      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A6      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A7      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A8      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A9      = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A10     = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A11     = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A12     = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A13     = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A14     = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * A15     = reinterpret_cast<const int8_t *>(pad_raw);
    const int8_t * src_raw = reinterpret_cast<const int8_t *>(in);
    if ((1 >= slide0 && (1 - slide0) < in_size0)) {
        A1      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((2 >= slide0 && (2 - slide0) < in_size0)) {
        A2      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((3 >= slide0 && (3 - slide0) < in_size0)) {
        A3      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((4 >= slide0 && (4 - slide0) < in_size0)) {
        A4      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((5 >= slide0 && (5 - slide0) < in_size0)) {
        A5      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((6 >= slide0 && (6 - slide0) < in_size0)) {
        A6      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((7 >= slide0 && (7 - slide0) < in_size0)) {
        A7      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((8 >= slide0 && (8 - slide0) < in_size0)) {
        A8      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((9 >= slide0 && (9 - slide0) < in_size0)) {
        A9      = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((10 >= slide0 && (10 - slide0) < in_size0)) {
        A10     = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((11 >= slide0 && (11 - slide0) < in_size0)) {
        A11     = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((12 >= slide0 && (12 - slide0) < in_size0)) {
        A12     = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((13 >= slide0 && (13 - slide0) < in_size0)) {
        A13     = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((14 >= slide0 && (14 - slide0) < in_size0)) {
        A14     = src_raw;
        src_raw = src_raw + in_stride;
    }
    if ((15 >= slide0 && (15 - slide0) < in_size0)) {
        A15     = src_raw;
        src_raw = src_raw + in_stride;
    }

    __asm__ volatile(
        "addi                   a1, %[DST], 0                 \n\t"
        "addi                   a2, %[DST], 8*16              \n\t"
        "srli                   t2, %[isz1], 7                \n\t"
        "addi                   t1, %[isz1], 15               \n\t"
        "srli                   t1, t1, 4                     \n\t"
        "sub                    t1, %[osz1], t1               \n\t"
        "blez                   t2, TAIL_NC%=                 \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"

        "LOOP_NC%=:                                           \n\t"
        "vmv.v.x                v0, %[pad]                   \n\t"
        "vle8.v                 v1, (%[A1])                   \n\t"
        "addi                   %[A1], %[A1], 128             \n\t"
        "vle8.v                 v2, (%[A2])                   \n\t"
        "addi                   %[A2], %[A2], 128             \n\t"
        "vle8.v                 v3, (%[A3])                   \n\t"
        "addi                   %[A3], %[A3], 128             \n\t"
        "vle8.v                 v4, (%[A4])                   \n\t"
        "addi                   %[A4], %[A4], 128             \n\t"
        "vle8.v                 v5, (%[A5])                   \n\t"
        "addi                   %[A5], %[A5], 128             \n\t"
        "vle8.v                 v6, (%[A6])                   \n\t"
        "addi                   %[A6], %[A6], 128             \n\t"
        "vle8.v                 v7, (%[A7])                   \n\t"
        "addi                   %[A7], %[A7], 128             \n\t"
        "vle8.v                 v8, (%[A8])                   \n\t"
        "addi                   %[A8], %[A8], 128             \n\t"
        "vle8.v                 v9, (%[A9])                   \n\t"
        "addi                   %[A9], %[A9], 128             \n\t"
        "vle8.v                 v10, (%[A10])                 \n\t"
        "addi                   %[A10], %[A10], 128           \n\t"
        "vle8.v                 v11, (%[A11])                 \n\t"
        "addi                   %[A11], %[A11], 128           \n\t"
        "vle8.v                 v12, (%[A12])                 \n\t"
        "addi                   %[A12], %[A12], 128           \n\t"
        "vle8.v                 v13, (%[A13])                 \n\t"
        "addi                   %[A13], %[A13], 128           \n\t"
        "vle8.v                 v14, (%[A14])                 \n\t"
        "addi                   %[A14], %[A14], 128           \n\t"
        "vle8.v                 v15, (%[A15])                 \n\t"
        "addi                   %[A15], %[A15], 128           \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v24, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "vse8.v                 v17, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v25, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "vse8.v                 v18, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v26, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "vse8.v                 v19, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v27, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "vse8.v                 v20, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v28, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "vse8.v                 v21, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v29, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "vse8.v                 v22, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v30, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "vse8.v                 v23, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v31, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"

        "TAIL_NC%=:                                           \n\t"
        "andi                   t2, %[isz1], 127              \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu      \n\t"
        "vmv.v.x                v0, %[pad]                    \n\t"
        "vmv.v.x                v8, %[pad]                    \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu        \n\t"
        "addi                   t2, t2, 15                    \n\t"
        "srli                   t2, t2, 4                     \n\t"
        "vle8.v                 v1, (%[A1])                   \n\t"
        "vle8.v                 v2, (%[A2])                   \n\t"
        "vle8.v                 v3, (%[A3])                   \n\t"
        "vle8.v                 v4, (%[A4])                   \n\t"
        "vle8.v                 v5, (%[A5])                   \n\t"
        "vle8.v                 v6, (%[A6])                   \n\t"
        "vle8.v                 v7, (%[A7])                   \n\t"
        "vle8.v                 v8, (%[A8])                   \n\t"
        "vle8.v                 v9, (%[A9])                   \n\t"
        "vle8.v                 v10, (%[A10])                  \n\t"
        "vle8.v                 v11, (%[A11])                 \n\t"
        "vle8.v                 v12, (%[A12])                 \n\t"
        "vle8.v                 v13, (%[A13])                 \n\t"
        "vle8.v                 v14, (%[A14])                 \n\t"
        "vle8.v                 v15, (%[A15])                 \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v24, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vse8.v                 v17, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v25, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vse8.v                 v18, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v26, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vse8.v                 v19, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v27, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vse8.v                 v20, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v28, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vse8.v                 v21, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v29, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vse8.v                 v22, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v30, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "blez                   t2, PADDING_NC%=              \n\t"
        "vse8.v                 v23, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "vse8.v                 v31, (a2)                     \n\t"
        "add                    a2, a2, %[os1]                \n\t"

        "PADDING_NC%=:                                        \n\t"
        "blez                   t1, END_NC%=                  \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu      \n\t"
        "vmv.v.x                v16, %[pad]                   \n\t"

        "LOOP_PADDING%=:                                      \n\t"
        "vsetvli                t0, zero, e8, m2, tu, mu      \n\t"
        "vse8.v                 v16, (a1)                     \n\t"
        "add                    a1, a1, %[os1]                \n\t"
        "addi                   t1, t1, -1                    \n\t"
        "bnez                   t1, LOOP_PADDING%=            \n\t"
        "END_NC%=:                                            \n\t"

        :
        : [A1] "r"(A1), [A2] "r"(A2), [A3] "r"(A3), [A4] "r"(A4), [A5] "r"(A5), [A6] "r"(A6), [A7] "r"(A7),
          [A8] "r"(A8), [A9] "r"(A9), [A10] "r"(A10), [A11] "r"(A11), [A12] "r"(A12), [A13] "r"(A13), [A14] "r"(A14),
          [A15] "r"(A15), [DST] "r"(out), [isz1] "r"(in_size1), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1),
          [osz1] "r"(out_size), [pad] "r"(pad_val)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2");
}


} // namespace mlir::speir::spekernel::ime2
