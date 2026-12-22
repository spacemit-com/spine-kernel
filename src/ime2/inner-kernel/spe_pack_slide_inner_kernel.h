// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"
#include "spe_pack_asm.h"
#include "spe_pack_slide_asm.h"

namespace mlir::speir::spekernel::ime2 {

// First M block with slide1 == 0; 0 <= mb_pad_before <= 15.
// Requires 0 <= mb_valid <= 16 - mb_pad_before.
SPINE_FORCE_INLINE void _spe_pack_slide0_x8_m16n16_inner0_outer0_mc1(const void *  in,
                                                                     const int64_t in_size1,
                                                                     const int64_t in_stride,
                                                                     void *        out,
                                                                     const int64_t out_size,
                                                                     const int64_t out_stride_1,
                                                                     const int8_t  pad_val,
                                                                     const int64_t mb_pad_before,
                                                                     const int64_t mb_valid) {
    __asm__ volatile(
        "mv                     a1, %[DST]                      \n\t"
        "mv                     t1, %[osz1]                     \n\t"
        "beqz                   %[rows], PADDING_NC%=           \n\t"
        "addi                   a2, %[DST], 8*16                \n\t"
        "srli                   t2, %[isz1], 7                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"

        "LOOP_NC%=:                                             \n\t"
        "li                     t0, 16                          \n\t"
        "beq                    %[rows], t0, LOAD_NC%=          \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "LOAD_NC%=:                                             \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[before]                   \n\t"
        "mv                     t5, %[rows]                     \n\t"
        "beqz                   t4, LOAD_NC_ROW0%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW1%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW2%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW3%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW4%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW5%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW6%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW7%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW8%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW9%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW10%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW11%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW12%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW13%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW14%=             \n\t"
        "j                      LOAD_NC_ROW15%=                 \n\t"

        "LOAD_NC_ROW0%=:                                        \n\t"
        "vle8.v                 v0, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW1%=:                                        \n\t"
        "vle8.v                 v1, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW2%=:                                        \n\t"
        "vle8.v                 v2, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW3%=:                                        \n\t"
        "vle8.v                 v3, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW4%=:                                        \n\t"
        "vle8.v                 v4, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW5%=:                                        \n\t"
        "vle8.v                 v5, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW6%=:                                        \n\t"
        "vle8.v                 v6, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW7%=:                                        \n\t"
        "vle8.v                 v7, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW8%=:                                        \n\t"
        "vle8.v                 v8, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW9%=:                                        \n\t"
        "vle8.v                 v9, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW10%=:                                       \n\t"
        "vle8.v                 v10, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW11%=:                                       \n\t"
        "vle8.v                 v11, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW12%=:                                       \n\t"
        "vle8.v                 v12, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW13%=:                                       \n\t"
        "vle8.v                 v13, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW14%=:                                       \n\t"
        "vle8.v                 v14, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW15%=:                                       \n\t"
        "vle8.v                 v15, (t3)                       \n\t"
        "PACK_NC%=:                                             \n\t"
        "addi                   %[SRC], %[SRC], 128             \n\t"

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
        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[before]                   \n\t"
        "mv                     t5, %[rows]                     \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW0%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW1%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW2%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW3%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW4%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW5%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW6%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW7%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW8%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW9%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW10%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW11%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW12%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW13%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW14%=        \n\t"
        "j                      LOAD_TAIL_NC_ROW15%=            \n\t"

        "LOAD_TAIL_NC_ROW0%=:                                   \n\t"
        "vle8.v                 v0, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW1%=:                                   \n\t"
        "vle8.v                 v1, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW2%=:                                   \n\t"
        "vle8.v                 v2, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW3%=:                                   \n\t"
        "vle8.v                 v3, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW4%=:                                   \n\t"
        "vle8.v                 v4, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW5%=:                                   \n\t"
        "vle8.v                 v5, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW6%=:                                   \n\t"
        "vle8.v                 v6, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW7%=:                                   \n\t"
        "vle8.v                 v7, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW8%=:                                   \n\t"
        "vle8.v                 v8, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW9%=:                                   \n\t"
        "vle8.v                 v9, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW10%=:                                  \n\t"
        "vle8.v                 v10, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW11%=:                                  \n\t"
        "vle8.v                 v11, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW12%=:                                  \n\t"
        "vle8.v                 v12, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW13%=:                                  \n\t"
        "vle8.v                 v13, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW14%=:                                  \n\t"
        "vle8.v                 v14, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW15%=:                                  \n\t"
        "vle8.v                 v15, (t3)                       \n\t"
        "PACK_TAIL_NC%=:                                        \n\t"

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
        "vsetvli                t0, zero, e8, m2, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"
        "END_NC%=:                                              \n\t"
        : [SRC] "+&r"(in)
        : [DST] "r"(out), [isz1] "r"(in_size1), [is0] "r"(in_stride), [osz1] "r"(out_size), [os1] "r"(out_stride_1),
          [pad] "r"(pad_val), [before] "r"(mb_pad_before), [rows] "r"(mb_valid)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_pack_slide_x8_m16n16_inner0_outer0_slide1(const void *  in,
                                                                       const int64_t in_size0,
                                                                       const int64_t in_size1,
                                                                       void *        out,
                                                                       const int64_t out_size0,
                                                                       const int64_t out_size1,
                                                                       const int8_t  pad_val,
                                                                       const int64_t in_stride) {
    asm volatile(

        "li                   t0, 56                \n\t"
        "addi                 t1, x0, 28            \n\t"
        "li                   t2, 14                \n\t"
        "addi                 t3, x0, 7             \n\t"

        "mv                   a1, %[SRC]            \n\t"
        "add                  a0, %[SRC], %[ist0]   \n\t"
        "mv                   t6, %[SRC]            \n\t"
        "slli                 s1, %[ist0], 1        \n\t"
        "mv                   a2, %[DST]            \n\t"
        "addi                 a3, %[DST], 128       \n\t"

        "beq                  %[isz0], t0, _Br_M56%=      \n\t"
        "beq                  %[isz0], t1, _Br_M28%=      \n\t"
        "beq                  %[isz0], t2, _Br_M14%=      \n\t"
        "beq                  %[isz0], t3, _Br_M7N512%=   \n\t"
        "j                    _Br_Normal%=          \n\t"

        "_Br_M56%=:                                 \n\t"
        "li                   t0, 64                \n\t"
        "beq                  %[isz1], t0, _Br_M56N64%=   \n\t"
        "j                    _Br_Normal%=          \n\t"

        "_Br_M28%=:                                 \n\t"
        "li                   t0, 128               \n\t"
        "beq                  %[isz1], t0, _Br_M28N128%=  \n\t"
        "j                    _Br_Normal%=          \n\t"

        "_Br_M14%=:                                 \n\t"
        "li                   t2, 256               \n\t"
        "addi                 t3, x0, 512           \n\t"

        "beq                  %[isz1], t2, _Br_M14N256%=  \n\t"
        "beq                  %[isz1], t3, _Br_M14N512%=  \n\t"

        "j                    _Br_Normal%=          \n\t"

        ".align 4                                   \n\t"
        "_Br_M56N64%=:                              \n\t"

        "addi                 t3, %[isz0], -15      \n\t"
        "andi                 t4, %[isz0], 15       \n\t"  // M%16
        "srli                 t3, t3, 4             \n\t"  // M/16

        // INIT
        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v0, %[pad]            \n\t"
        "vsetvli              t0, x0, e8, mf2, tu, mu   \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "smt.vpack.vv         v16, v0, v1, 1        \n\t"  // Row0|Row1
        "smt.vpack.vv         v18, v2, v3, 1        \n\t"  // Row2|Row3
        "smt.vpack.vv         v20, v4, v5, 1        \n\t"  // Row4|Row5
        "smt.vpack.vv         v22, v6, v7, 1        \n\t"  // Row6|Row7
        "smt.vpack.vv         v0, v16, v18, 2       \n\t"  // Row0|Row1|Row2|Row3
        "smt.vpack.vv         v4, v20, v22, 2       \n\t"  // Row4|Row5|Row6|Row7
        "smt.vpack.vv         v16, v0, v4, 3        \n\t"  // 8 Row
        "smt.vpack.vv         v18, v1, v5, 3        \n\t"

        "vsetvli              t0, x0, e8, mf2, tu, mu   \n\t"

        PACK_SLIDE_M16N16_VLD_M8_1

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "smt.vpack.vv         v24, v8, v9, 1        \n\t"
        "smt.vpack.vv         v26, v10, v11, 1      \n\t"
        "smt.vpack.vv         v28, v12, v13, 1      \n\t"
        "smt.vpack.vv         v30, v14, v15, 1      \n\t"
        "smt.vpack.vv         v8, v24, v26, 2       \n\t"  // Row8|Row9
        "smt.vpack.vv         v12, v28, v30, 2      \n\t"
        "smt.vpack.vv         v24, v8, v12, 3       \n\t"  // 8 Row
        "smt.vpack.vv         v26, v9, v13, 3       \n\t"
        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        "_M16N64_LPST%=:                            \n\t"

        "vsetvli              t0, x0, e8, mf2, tu, mu   \n\t"
        "vle8.v               v0, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "smt.vpack.vv         v16, v0, v1, 1        \n\t"  // Row0|Row1
        "smt.vpack.vv         v18, v2, v3, 1        \n\t"  // Row2|Row3
        "smt.vpack.vv         v20, v4, v5, 1        \n\t"  // Row4|Row5
        "smt.vpack.vv         v22, v6, v7, 1        \n\t"  // Row6|Row7
        "smt.vpack.vv         v0, v16, v18, 2       \n\t"  // Row0|Row1|Row2|Row3
        "smt.vpack.vv         v4, v20, v22, 2       \n\t"  // Row4|Row5|Row6|Row7
        "smt.vpack.vv         v16, v0, v4, 3        \n\t"  // 8 Row
        "smt.vpack.vv         v18, v1, v5, 3        \n\t"

        "vsetvli              t0, x0, e8, mf2, tu, mu   \n\t"

        PACK_SLIDE_M16N16_VLD_M8_1

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "smt.vpack.vv         v24, v8, v9, 1        \n\t"
        "smt.vpack.vv         v26, v10, v11, 1      \n\t"
        "smt.vpack.vv         v28, v12, v13, 1      \n\t"
        "smt.vpack.vv         v30, v14, v15, 1      \n\t"
        "smt.vpack.vv         v8, v24, v26, 2       \n\t"  // Row8|Row9
        "smt.vpack.vv         v12, v28, v30, 2      \n\t"
        "smt.vpack.vv         v24, v8, v12, 3       \n\t"  // 8 Row
        "smt.vpack.vv         v26, v9, v13, 3       \n\t"

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        "addi                 t3, t3, -1            \n\t"  // M/16
        "bgtz                 t3, _M16N64_LPST%=    \n\t"

        "_MTail_N64_ST%=:                           \n\t"

        "vsetvli              t0, x0, e8, mf2, tu, mu   \n\t"
        "vle8.v               v0, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "smt.vpack.vv         v16, v0, v1, 1        \n\t"  // Row0|Row1
        "smt.vpack.vv         v18, v2, v3, 1        \n\t"  // Row2|Row3
        "smt.vpack.vv         v20, v4, v5, 1        \n\t"  // Row4|Row5
        "smt.vpack.vv         v22, v6, v7, 1        \n\t"  // Row6|Row7
        "smt.vpack.vv         v0, v16, v18, 2       \n\t"  // Row0|Row1|Row2|Row3
        "smt.vpack.vv         v4, v20, v22, 2       \n\t"  // Row4|Row5|Row6|Row7
        "smt.vpack.vv         v16, v0, v4, 3        \n\t"  // 8 Row
        "smt.vpack.vv         v18, v1, v5, 3        \n\t"
        "vmv.v.x              v9, %[pad]            \n\t"

        "vsetvli              t0, x0, e8, mf2, tu, mu   \n\t"
        "vle8.v               v8, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "vor.vv               v10, v9, v9           \n\t"
        "vor.vv               v11, v9, v9           \n\t"
        "vor.vv               v12, v9, v9           \n\t"
        "vor.vv               v13, v9, v9           \n\t"
        "vor.vv               v14, v9, v9           \n\t"
        "vor.vv               v15, v9, v9           \n\t"

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "smt.vpack.vv         v24, v8, v9, 1        \n\t"
        "smt.vpack.vv         v26, v10, v11, 1      \n\t"
        "smt.vpack.vv         v28, v12, v13, 1      \n\t"
        "smt.vpack.vv         v30, v14, v15, 1      \n\t"
        "smt.vpack.vv         v8, v24, v26, 2       \n\t"  // Row8|Row9
        "smt.vpack.vv         v12, v28, v30, 2      \n\t"
        "smt.vpack.vv         v24, v8, v12, 3       \n\t"  // 8 Row
        "smt.vpack.vv         v26, v9, v13, 3       \n\t"

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        ////  if (Slide != 0xff) OutSize0 += 1;
        //"vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        //"vmv.v.x              v0, %[pad]            \n\t"
        //"vsetvli              t0, x0, e64, m1, tu, mu   \n\t"
        // PACK_SLIDE_M16N64_ST_PAD_0

        "j                    _END%=                \n\t"

        // Special Branch for M=28 N=128
        ".align 4                                   \n\t"
        "_Br_M28N128%=:                             \n\t"

        "addi                 t3, %[isz0], -15      \n\t"
        "andi                 t4, %[isz0], 15       \n\t"  // M%16
        "srli                 t3, t3, 4             \n\t"  // M/16

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v0, %[pad]            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0 PACK_SLIDE_M16N16_VPACK_N128_0

            PACK_SLIDE_M16N16_VLD_M8_1 PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vle8.v               v0, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0

        PACK_SLIDE_M16N16_VPACK_N128_0

        "vle8.v               v8, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v9, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v10, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v11, (a1)             \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v12, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v13, %[pad]           \n\t"
        "vor.vv               v14, v13, v13         \n\t"
        "vor.vv               v15, v13, v13         \n\t"

        PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        ////  if (Slide != 0xff) OutSize0 += 1;
        //"vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        //"vmv.v.x              v0, %[pad]            \n\t"
        //"vsetvli              t0, x0, e64, m1, tu, mu   \n\t"
        // PACK_SLIDE_M16N64_ST_PAD_0
        //    PACK_SLIDE_M16N64_ST_PAD_1

        "j                    _END%=                \n\t"

        // Special Branch for M=14 N=256
        ".align 4                                   \n\t"
        "_Br_M14N256%=:                             \n\t"

        "addi                 t3, %[isz0], -15      \n\t"
        "andi                 t4, %[isz0], 15       \n\t"  // M%16
        "srli                 t3, t3, 4             \n\t"  // M/16
        "srli                 t5, %[isz1], 7        \n\t"  // N/128

        "INIT_M14N128_LPST%=:                       \n\t"
        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v0, %[pad]            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0

        PACK_SLIDE_M16N16_VPACK_N128_0

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vle8.v               v8, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v9, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v10, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v11, (a1)             \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v12, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v13, (a1)             \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v14, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vmv.v.x              v15, %[pad]           \n\t"

        PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        "addi                 a1, t6, 128                 \n\t"
        "add                  a0, a1, %[ist0]             \n\t"
        "addi                 t5, t5, -1                  \n\t"  // N/128
        "bgtz                 t5, INIT_M14N128_LPST%=     \n\t"

        ////  if (Slide != 0xff) OutSize0 += 1;
        //"vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        //"vmv.v.x              v0, %[pad]            \n\t"
        //"vsetvli              t0, x0, e64, m1, tu, mu   \n\t"
        // PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1
        //    PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1

        "j                    _END%=                \n\t"

        // Special Branch for M=7 N=512
        ".align 4                                   \n\t"
        "_Br_M7N512%=:                              \n\t"

        "addi                 t3, %[isz0], -15      \n\t"
        "andi                 t4, %[isz0], 15       \n\t"  // M%16
        "srli                 t3, t3, 4             \n\t"  // M/16
        "srli                 t5, %[isz1], 7        \n\t"  // N/128

        "INIT_M7N128_LPST%=:                        \n\t"

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v0, %[pad]            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0

        "vor.vv               v8, v0, v0            \n\t"
        "vor.vv               v9, v0, v0            \n\t"
        "vor.vv               v10, v0, v0           \n\t"
        "vor.vv               v11, v0, v0           \n\t"
        "vor.vv               v12, v0, v0           \n\t"
        "vor.vv               v13, v0, v0           \n\t"
        "vor.vv               v14, v0, v0           \n\t"
        "vor.vv               v15, v0, v0           \n\t"

        PACK_SLIDE_M16N16_VPACK_N128_0

        PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        "addi                 a1, t6, 128           \n\t"
        "addi                 t6, t6, 128           \n\t"
        "add                  a0, a1, %[ist0]       \n\t"

        "addi                 t5, t5, -1             \n\t"  // N/128
        "bgtz                 t5, INIT_M7N128_LPST%= \n\t"

        ////  if (Slide != 0xff) OutSize0 += 1;
        //"vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        //"vmv.v.x              v0, %[pad]            \n\t"
        //"vsetvli              t0, x0, e64, m1, tu, mu   \n\t"
        // PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1
        //    PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1
        //        PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1
        //            PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1

        "j                    _END%=                \n\t"

        // Special Branch for M=14 N=512
        ".align 4                                   \n\t"
        "_Br_M14N512%=:                              \n\t"

        "addi                 t3, %[isz0], -15      \n\t"
        "andi                 t4, %[isz0], 15       \n\t"  // M%16
        "srli                 t3, t3, 4             \n\t"  // M/16
        "srli                 t5, %[isz1], 7        \n\t"  // N/128

        "INIT_M14N128_LPST_N%=:                     \n\t"

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v0, %[pad]            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0

        "vle8.v               v8, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v9, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v10, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v11, (a1)             \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v12, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vle8.v               v13, (a1)             \n\t"
        "add                  a1, a1, s1            \n\t"
        "vle8.v               v14, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "vor.vv               v15, v0, v0           \n\t"

        PACK_SLIDE_M16N16_VPACK_N128_0

        PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        "addi                 a1, t6, 128           \n\t"
        "addi                 t6, t6, 128           \n\t"
        "add                  a0, a1, %[ist0]       \n\t"

        "addi                 t5, t5, -1             \n\t"  // N/128
        "bgtz                 t5, INIT_M14N128_LPST_N%= \n\t"

        ////  if (Slide != 0xff) OutSize0 += 1;
        //"vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        //"vmv.v.x              v0, %[pad]            \n\t"
        //"vsetvli              t0, x0, e64, m1, tu, mu   \n\t"
        // PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1
        //    PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1
        //        PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1
        //            PACK_SLIDE_M16N64_ST_PAD_0 PACK_SLIDE_M16N64_ST_PAD_1

        "j                    _END%=                \n\t"

        ".align 4                                   \n\t"
        "_Br_Normal%=:                              \n\t"  // M > 16, N = 128n

        "addi                 t3, %[isz0], 1        \n\t"
        "andi                 t4, t3, 15            \n\t"  // (M+1)%16
        "srli                 t3, t3, 4             \n\t"  // (M+1)/16
        "srli                 t5, %[isz1], 7        \n\t"  // N/128

        // first 16 Row
        "INIT_M15N128_NLPST%=:                      \n\t"

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v0, %[pad]            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0 PACK_SLIDE_M16N16_VPACK_N128_0

            PACK_SLIDE_M16N16_VLD_M8_1 PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        "addi                 a1, t6, 128           \n\t"
        "addi                 t6, t6, 128           \n\t"
        "add                  a0, a1, %[ist0]       \n\t"

        "addi                 t5, t5, -1            \n\t"  // N/128
        "bgtz                 t5, INIT_M15N128_NLPST%= \n\t"

        // adjust the addr of SRC
        "slli                 a4, %[ist0], 4        \n\t"
        "add                  %[SRC], %[SRC], a4    \n\t"
        "mv                   a1, %[SRC]            \n\t"
        "sub                  a0, %[SRC], %[ist0]   \n\t"
        "mv                   t6, %[SRC]            \n\t"

        "srli                 t5, %[isz1], 7        \n\t"  // N/128
        "addi                 t3, t3, -1            \n\t"
        "beqz                 t3, END_M16N128_NLPST%= \n\t"

        // middle 16n Row
        "MID_M16N128_MLPST%=:                       \n\t"
        "MID_M16N128_NLPST%=:                       \n\t"

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vle8.v               v0, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"

        PACK_SLIDE_M16N16_VLD_M7_0 PACK_SLIDE_M16N16_VPACK_N128_0

            PACK_SLIDE_M16N16_VLD_M8_1 PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        "addi                 a1, t6, 128           \n\t"
        "addi                 t6, t6, 128           \n\t"
        "sub                  a0, a1, %[ist0]       \n\t"

        "addi                 t5, t5, -1              \n\t"
        "bgtz                 t5, MID_M16N128_NLPST%= \n\t"

        "slli                 a4, %[ist0], 4        \n\t"
        "add                  %[SRC], %[SRC], a4    \n\t"
        "mv                   a1, %[SRC]            \n\t"
        "sub                  a0, %[SRC], %[ist0]   \n\t"
        "mv                   t6, %[SRC]            \n\t"

        "srli                 t5, %[isz1], 7          \n\t"  // N / 128
        "addi                 t3, t3, -1              \n\t"  // M - 16
        "bgtz                 t3, MID_M16N128_MLPST%= \n\t"

        // end 16 Row
        "END_M16N128_NLPST%=:                       \n\t"

        "vsetvli              t0, x0, e8, m1, tu, mu\n\t"
        "vmv.v.x              v15, %[pad]           \n\t"
        "li                   a4, 0                 \n\t"
        "beq                  t4, a4, Br_0%=        \n\t"

        "vle8.v               v0, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "li                   a4, 1                 \n\t"
        "beq                  t4, a4, Br_1%=        \n\t"
        "vle8.v               v1, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "li                   a4, 2                 \n\t"
        "beq                  t4, a4, Br_2%=        \n\t"
        "vle8.v               v2, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "li                   a4, 3                 \n\t"
        "beq                  t4, a4, Br_3%=        \n\t"
        "vle8.v               v3, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "li                   a4, 4                 \n\t"
        "beq                  t4, a4, Br_4%=        \n\t"
        "vle8.v               v4, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "li                   a4, 5                 \n\t"
        "beq                  t4, a4, Br_5%=        \n\t"
        "vle8.v               v5, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "li                   a4, 6                 \n\t"
        "beq                  t4, a4, Br_6%=        \n\t"
        "vle8.v               v6, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "li                   a4, 7                 \n\t"
        "beq                  t4, a4, Br_7%=        \n\t"
        "vle8.v               v7, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "li                   a4, 8                 \n\t"
        "beq                  t4, a4, Br_8%=        \n\t"

        "vle8.v               v8, (a0)              \n\t"
        "add                  a0, a0, s1            \n\t"
        "li                   a4, 9                 \n\t"
        "beq                  t4, a4, Br_9%=        \n\t"
        "vle8.v               v9, (a1)              \n\t"
        "add                  a1, a1, s1            \n\t"
        "li                   a4, 10                \n\t"
        "beq                  t4, a4, Br_10%=       \n\t"
        "vle8.v               v10, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "li                   a4, 11                \n\t"
        "beq                  t4, a4, Br_11%=       \n\t"
        "vle8.v               v11, (a1)             \n\t"
        "add                  a1, a1, s1            \n\t"
        "li                   a4, 12                \n\t"
        "beq                  t4, a4, Br_12%=       \n\t"
        "vle8.v               v12, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "li                   a4, 13                \n\t"
        "beq                  t4, a4, Br_13%=       \n\t"
        "vle8.v               v13, (a1)             \n\t"
        "add                  a1, a1, s1            \n\t"
        "li                   a4, 14                \n\t"
        "beq                  t4, a4, Br_14%=       \n\t"
        "vle8.v               v14, (a0)             \n\t"
        "add                  a0, a0, s1            \n\t"
        "j                    Br_15%=               \n\t"

        "Br_0%=:                                    \n\t"
        "vor.vv               v0, v15, v15          \n\t"
        "Br_1%=:                                    \n\t"
        "vor.vv               v1, v15, v15          \n\t"
        "Br_2%=:                                    \n\t"
        "vor.vv               v2, v15, v15          \n\t"
        "Br_3%=:                                    \n\t"
        "vor.vv               v3, v15, v15          \n\t"
        "Br_4%=:                                    \n\t"
        "vor.vv               v4, v15, v15          \n\t"
        "Br_5%=:                                    \n\t"
        "vor.vv               v5, v15, v15          \n\t"
        "Br_6%=:                                    \n\t"
        "vor.vv               v6, v15, v15          \n\t"
        "Br_7%=:                                    \n\t"
        "vor.vv               v7, v15, v15          \n\t"

        "Br_8%=:                                    \n\t"
        "vor.vv               v8, v15, v15          \n\t"
        "Br_9%=:                                    \n\t"
        "vor.vv               v9, v15, v15          \n\t"
        "Br_10%=:                                   \n\t"
        "vor.vv               v10, v15, v15         \n\t"
        "Br_11%=:                                   \n\t"
        "vor.vv               v11, v15, v15         \n\t"
        "Br_12%=:                                   \n\t"
        "vor.vv               v12, v15, v15         \n\t"
        "Br_13%=:                                   \n\t"
        "vor.vv               v13, v15, v15         \n\t"
        "Br_14%=:                                   \n\t"
        "vor.vv               v14, v15, v15         \n\t"
        "Br_15%=:                                   \n\t"

        PACK_SLIDE_M16N16_VPACK_N128_0 PACK_SLIDE_M16N16_VPACK_N128_1

        "vsetvli              t0, x0, e64, m1, tu, mu   \n\t"

        PACK_SLIDE_M16N64_ST_0

        PACK_SLIDE_M16N64_ST_1

        "addi                 a1, t6, 128           \n\t"
        "addi                 t6, t6, 128           \n\t"
        "sub                  a0, a1, %[ist0]       \n\t"

        "addi                 t5, t5, -1              \n\t"
        "bgtz                 t5, END_M16N128_NLPST%= \n\t"

        "_END%=:                                    \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [osz0] "r"(out_size0), [osz1] "r"(out_size1), [pad] "r"(pad_val),
          [ist0] "r"(in_stride)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3", "a4", "s1", "s2", "s3",
          "s4", "s5");
}

SPINE_FORCE_INLINE void _spe_pack_slide_x8_m16n16_inner0_outer0_slide(const void *  in,
                                                                      const int64_t in_size0,
                                                                      const int64_t in_size1,
                                                                      void *        out,
                                                                      const int64_t out_size0,
                                                                      const int64_t out_size1,
                                                                      const int8_t  pad_val,
                                                                      const int64_t slide) {
    asm volatile(
        // init the mask
        "li                   t2, 1                       \n\t"
        "vsetvli              t0, x0, e8, m1, tu, mu      \n\t"
        "vmv.v.x              v1, %[pad]                  \n\t"
        "vmv.v.x              v2, %[pad]                  \n\t"
        "vmv.v.x              v3, %[pad]                  \n\t"
        "li                   s11, 0x5555                 \n\t"
        "andi                 t4, %[isz1], 15             \n\t"
        "sll                  t6, t2, t4                  \n\t"
        "addi                 t5, t6, -1                  \n\t"
        "not                  s9, t5                      \n\t"
        "vsetvli              t0, x0, e8, m1, tu, mu      \n\t"

        "vmv.v.x              v0, s11                     \n\t"

        "li                   t6, 128                     \n\t"
        "mv                   s10, %[isz0]                \n\t"

        // process the slide0 part
        "li                   t2, 16                      \n\t"
        "sub                  t2, t2, %[isd0]             \n\t"
        "mv                   s3, t2                      \n\t"
        "sub                  t2, %[isz0], t2             \n\t"
        "bgtz                 t2, SLIDE_CTR%=             \n\t"
        "mv                   s3, s10                     \n\t"

        "SLIDE_CTR%=:                                     \n\t"
        "srli                 t5, %[isz1], 4              \n\t"
        "sgtz                 t3, t4                      \n\t"
        "add                  t3, t5, t3                  \n\t"
        "mv                   s1, %[isd0]                 \n\t"
        "mv                   s8, %[DST]                  \n\t"
        "slli                 s4, %[osz1], 8              \n\t"
        "add                  s4, s4, %[DST]              \n\t"

        // slide pad
        "LOOP_1_SLIDE%=:                                  \n\t"
        "slli                 t1, t3, 0                   \n\t"

        "vsetivli             t0, 2, e64, m1, tu, mu      \n\t"
        "LOOP_1_ST_PAD%=:                                 \n\t"
        "vse64.v              v1, (%[DST])                \n\t"
        "addi                 t1, t1, -1                  \n\t"
        "li                   t0, 256                     \n\t"
        "add                  %[DST], t0, %[DST]          \n\t"

        "bgtz                 t1, LOOP_1_ST_PAD%=         \n\t"

        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s1, s1, -1                  \n\t"
        "bgtz                 s1, LOOP_1_SLIDE%=          \n\t"

        "BLOCK_2_3_BEGIN%=:                               \n\t"
        "mv                   s1, s3                      \n\t"
        "LOOP_2_3_SLIDE_VA%=:                             \n\t"
        "vmv.v.x              v0, s11                     \n\t"
        "sub                  t5, %[isz1], t4             \n\t"
        "blez                 t5, LOOP_2_3_ST_VA_END_%=   \n\t"

        "LOOP_2_3_ST_VA%=:                                \n\t"
        "vsetvli              t0, t5, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  %[SRC], %[SRC], t0          \n\t"
        "sub                  t5, t5, t0                  \n\t"
        "srli                 t1, t0, 3                   \n\t"
        "vsetvli              t1, t1, e64, m1, tu, mu     \n\t"
        "vslide1down.vx       v5, v4, x0                  \n\t"
        "vssseg2e64.v         v4, (%[DST]), t6, v0.t      \n\t"
        "slli                 t1, t1, 7                   \n\t"
        "add                  %[DST], t1, %[DST]          \n\t"
        "bgtz                 t5, LOOP_2_3_ST_VA%=        \n\t"

        "blez                 t4, LOOP_2_3_ST_VA_END%=    \n\t"

        "LOOP_2_3_ST_VA_END_%=:                           \n\t"
        "vmv.v.x              v0, s9                      \n\t"
        "vsetvli              t0, t4, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  %[SRC], %[SRC], t0          \n\t"
        "vsetivli             t1, 16, e8, m1, tu, mu      \n\t"
        "vmerge.vxm           v8, v4, %[pad], v0          \n\t"
        "vsetivli             t1, 2, e64, m1, tu, mu      \n\t"
        "vse64.v              v8, (%[DST])                \n\t"

        "LOOP_2_3_ST_VA_END%=:                            \n\t"
        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s3, s3, -1                  \n\t"
        "bgtz                 s3, LOOP_2_3_SLIDE_VA%=     \n\t"

        "add s1, s1, %[isd0]                              \n\t"
        "li                   s3, 16                      \n\t"
        "bgt                  s3, s1, SmallCase%=         \n\t"

        "add                  s3,  %[isz0], %[isd0]       \n\t"
        "li                   t5, 16                      \n\t"
        "sub                  s3,  s3, t5                 \n\t"
        "blez                 s3, END%=                   \n\t"

        "sub                  s1, s3, t5                  \n\t"
        "ble                  s3, t5, BLOCK_6_7_BEGIN%=   \n\t"

        "BLOCK_4_5_BEGIN%=:                               \n\t"
        "mv                   t2, s1                      \n\t"

        "srli                 s1, s3, 4                   \n\t"
        "BLOCK_4_5_MC_LOOP%=:                             \n\t"
        "mv                   s8, s4                      \n\t"
        "mv                   %[DST], s8                  \n\t"

        "LOOP_4_5_SLIDE_VA%=:                             \n\t"
        "vmv.v.x              v0, s11                     \n\t"
        "sub                  t5, %[isz1], t4             \n\t"
        "blez                 t5, LOOP_4_5_ST_VA_END_%=   \n\t"

        "LOOP_4_5_ST_VA%=:                                \n\t"
        "vsetvli              t0, t5, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  s6, %[SRC], %[isz1]         \n\t"
        "vle8.v               v6, (s6)                    \n\t"
        "add                  s2, s6, %[isz1]             \n\t"
        "vle8.v               v8, (s2)                    \n\t"
        "add                  s3, s2, %[isz1]             \n\t"
        "vle8.v               v10, (s3)                   \n\t"
        "add                  s7, s3, %[isz1]             \n\t"
        "vle8.v               v12, (s7)                   \n\t"
        "add                  s5, s7, %[isz1]             \n\t"
        "vle8.v               v14, (s5)                   \n\t"
        "add                  s6, s5, %[isz1]             \n\t"
        "vle8.v               v16, (s6)                   \n\t"
        "srli                 t1, t0, 3                   \n\t"
        "add                  s7, s6, %[isz1]             \n\t"
        "vle8.v               v18, (s7)                   \n\t"
        "add                  s8, s7, %[isz1]             \n\t"

        "vsetvli              t1, t1, e64, m1, tu, mu     \n\t"
        "vslide1down.vx       v5, v4, x0                  \n\t"
        "vslide1down.vx       v7, v6, x0                  \n\t"
        "vslide1down.vx       v9, v8, x0                  \n\t"
        "vslide1down.vx       v11, v10, x0                \n\t"
        "vslide1down.vx       v13, v12, x0                \n\t"
        "vslide1down.vx       v15, v14, x0                \n\t"
        "vslide1down.vx       v17, v16, x0                \n\t"
        "vslide1down.vx       v19, v18, x0                \n\t"
        "vssseg4e64.v         v4, (%[DST]), t6, v0.t      \n\t"
        "addi                 s6, %[DST], 32              \n\t"
        "vssseg4e64.v         v8, (s6), t6, v0.t          \n\t"
        "addi                 s2, s6, 32                  \n\t"
        "vssseg4e64.v         v12, (s2), t6, v0.t         \n\t"
        "addi                 s3, s2, 32                  \n\t"
        "vssseg4e64.v         v16, (s3), t6, v0.t         \n\t"
        "addi                 s7, s3, 32                  \n\t"

        "vsetvli              t0, t5, e8, m1, tu, mu      \n\t"
        "vle8.v               v20, (s8)                   \n\t"
        "add                  s6, s8, %[isz1]             \n\t"
        "vle8.v               v22, (s6)                   \n\t"
        "add                  s2, s6, %[isz1]             \n\t"
        "vle8.v               v24, (s2)                   \n\t"
        "add                  s3, s2, %[isz1]             \n\t"
        "vle8.v               v26, (s3)                   \n\t"
        "add                  s5, s3, %[isz1]             \n\t"
        "vle8.v               v28, (s5)                   \n\t"
        "add                  s6, s5, %[isz1]             \n\t"
        "vle8.v               v30, (s6)                   \n\t"
        "add                  s8, s6, %[isz1]             \n\t"
        "vle8.v               v4, (s8)                    \n\t"
        "add                  s2, s8, %[isz1]             \n\t"
        "vle8.v               v6, (s2)                    \n\t"

        "vsetvli              t1, t1, e64, m1, tu, mu     \n\t"
        "vslide1down.vx       v21, v20, x0                \n\t"
        "vslide1down.vx       v23, v22, x0                \n\t"
        "vslide1down.vx       v25, v24, x0                \n\t"
        "vslide1down.vx       v27, v26, x0                \n\t"
        "vslide1down.vx       v29, v28, x0                \n\t"
        "vslide1down.vx       v31, v30, x0                \n\t"
        "vslide1down.vx       v5, v4, x0                  \n\t"
        "vslide1down.vx       v7, v6, x0                  \n\t"
        "vssseg4e64.v         v20, (s7), t6, v0.t         \n\t"
        "addi                 s5, s7, 32                  \n\t"
        "vssseg4e64.v         v24, (s5), t6, v0.t         \n\t"
        "addi                 s6, s5, 32                  \n\t"
        "vssseg4e64.v         v28, (s6), t6, v0.t         \n\t"
        "addi                 s8, s6, 32                  \n\t"
        "vssseg4e64.v         v4, (s8), t6, v0.t          \n\t"

        "add                  %[SRC], %[SRC], t0          \n\t"
        "sub                  t5, t5, t0                  \n\t"
        "slli                 t1, t0, 4                   \n\t"
        "add                  %[DST], t1, %[DST]          \n\t"

        "bgtz                 t5, LOOP_4_5_ST_VA%=        \n\t"

        "blez                 t4, LOOP_4_5_ST_VA_END%=    \n\t"

        "LOOP_4_5_ST_VA_END_%=:                           \n\t"

        "vsetvli              t0, x0, e32, m1, tu, mu     \n\t"
        "vmv.v.x              v0, s9                      \n\t"

        "vsetvli              t0, t4, e8, mf2, tu, mu     \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  s7, %[SRC], %[isz1]         \n\t"
        "vle8.v               v5, (s7)                    \n\t"
        "add                  s2, s7, %[isz1]             \n\t"
        "vle8.v               v6, (s2)                    \n\t"
        "add                  s3, s2, %[isz1]             \n\t"
        "vle8.v               v7, (s3)                    \n\t"
        "add                  s7, s3, %[isz1]             \n\t"
        "vle8.v               v8, (s7)                    \n\t"
        "add                  s5, s7, %[isz1]             \n\t"
        "vle8.v               v9, (s5)                    \n\t"
        "add                  s6, s5, %[isz1]             \n\t"
        "vle8.v               v10, (s6)                   \n\t"
        "add                  s7, s6, %[isz1]             \n\t"
        "vle8.v               v11, (s7)                   \n\t"
        "add                  s8, s7, %[isz1]             \n\t"
        "vle8.v               v12, (s8)                   \n\t"
        "add                  s7, s8, %[isz1]             \n\t"
        "vle8.v               v13, (s7)                   \n\t"
        "add                  s2, s7, %[isz1]             \n\t"
        "vle8.v               v14, (s2)                   \n\t"
        "add                  s3, s2, %[isz1]             \n\t"
        "vle8.v               v15, (s3)                   \n\t"
        "add                  s7, s3, %[isz1]             \n\t"
        "vle8.v               v16, (s7)                   \n\t"
        "add                  s5, s7, %[isz1]             \n\t"
        "vle8.v               v17, (s5)                   \n\t"
        "add                  s6, s5, %[isz1]             \n\t"
        "vle8.v               v18, (s6)                   \n\t"
        "add                  s2, s6, %[isz1]             \n\t"
        "vle8.v               v19, (s2)                   \n\t"
        "vsetivli             t1, 16, e8, mf2, tu, mu     \n\t"
        "vmerge.vxm           v20, v4, %[pad], v0         \n\t"
        "vmerge.vxm           v21, v5, %[pad], v0         \n\t"
        "vmerge.vxm           v22, v6, %[pad], v0         \n\t"
        "vmerge.vxm           v23, v7, %[pad], v0         \n\t"
        "vmerge.vxm           v24, v8, %[pad], v0         \n\t"
        "vmerge.vxm           v25, v9, %[pad], v0         \n\t"
        "vmerge.vxm           v26, v10, %[pad], v0        \n\t"
        "vmerge.vxm           v27, v11, %[pad], v0        \n\t"
        "vmerge.vxm           v28, v12, %[pad], v0        \n\t"
        "vmerge.vxm           v29, v13, %[pad], v0        \n\t"
        "vmerge.vxm           v30, v14, %[pad], v0        \n\t"
        "vmerge.vxm           v31, v15, %[pad], v0        \n\t"
        "vmerge.vxm           v2, v16, %[pad],  v0        \n\t"
        "vmerge.vxm           v3, v17, %[pad],  v0        \n\t"
        "vmerge.vxm           v4, v18, %[pad],  v0        \n\t"
        "vmerge.vxm           v5, v19, %[pad],  v0        \n\t"

        "vsetivli             t1, 2, e64, m1, tu, mu      \n\t"
        "vse64.v              v20, (%[DST])               \n\t"
        "addi                 s8, %[DST], 16              \n\t"
        "vse64.v              v21, (s8)                   \n\t"
        "addi                 s3, s8, 16                  \n\t"
        "vse64.v              v22, (s3)                   \n\t"
        "addi                 s7, s3, 16                  \n\t"
        "vse64.v              v23, (s7)                   \n\t"
        "addi                 s6, s7, 16                  \n\t"
        "vse64.v              v24, (s6)                   \n\t"
        "addi                 s3, s6, 16                  \n\t"
        "vse64.v              v25, (s3)                   \n\t"
        "addi                 s7, s3, 16                  \n\t"
        "vse64.v              v26, (s7)                   \n\t"
        "addi                 s5, s7, 16                  \n\t"
        "vse64.v              v27, (s5)                   \n\t"
        "addi                 s6, s5, 16                  \n\t"
        "vse64.v              v28, (s6)                   \n\t"
        "addi                 s8, s6, 16                  \n\t"
        "vse64.v              v29, (s8)                   \n\t"
        "addi                 s3, s8, 16                  \n\t"
        "vse64.v              v30, (s3)                   \n\t"
        "addi                 s7, s3, 16                  \n\t"
        "vse64.v              v31, (s7)                   \n\t"
        "addi                 s6, s7, 16                  \n\t"
        "vse64.v              v2, (s6)                    \n\t"
        "addi                 s3, s6, 16                  \n\t"
        "vse64.v              v3, (s3)                    \n\t"
        "addi                 s7, s3, 16                  \n\t"
        "vse64.v              v4, (s7)                    \n\t"
        "addi                 s8, s7, 16                  \n\t"
        "vse64.v              v5, (s8)                    \n\t"

        "LOOP_4_5_ST_VA_END%=:                            \n\t"
        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "add                  %[SRC], s2, t0              \n\t"

        "slli                 t5, %[osz1], 8              \n\t"
        "add                  s4, s4, t5                  \n\t"
        "addi                 s1, s1, -1                  \n\t"
        "bgtz                 s1, BLOCK_4_5_MC_LOOP%=     \n\t"

        "BLOCK_4_5_Finish%=:                              \n\t"
        "add                  t2, %[isz0], %[isd0]        \n\t"
        "andi                 t2,t2,15                    \n\t"
        "mv                   s3, t2                      \n\t"
        "beqz                 t2, AREA_9_BEGIN%=          \n\t"

        "BLOCK_6_7_BEGIN%=:                               \n\t"
        "mv                   s8, s4                      \n\t"
        "mv                   %[DST], s4                  \n\t"

        "LOOP_6_7_SLIDE_VA%=:                             \n\t"
        "vmv.v.x              v0, s11                     \n\t"
        "sub                  t5, %[isz1], t4             \n\t"
        "blez                 t5, LOOP_6_7_ST_VA_END_%=   \n\t"

        "LOOP_6_7_ST_VA%=:                                \n\t"
        "vsetvli              t0, t5, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  %[SRC], %[SRC], t0          \n\t"
        "sub                  t5, t5, t0                  \n\t"
        "srli                 t1, t0, 3                   \n\t"
        "vsetvli              t1, t1, e64, m1, tu, mu     \n\t"
        "vslide1down.vx       v5, v4, x0                  \n\t"
        "vssseg2e64.v         v4, (%[DST]), t6, v0.t      \n\t"
        "slli                 t1, t1, 7                   \n\t"
        "add                  %[DST], t1, %[DST]          \n\t"
        "bgtz                 t5, LOOP_6_7_ST_VA%=        \n\t"

        "blez                 t4, LOOP_6_7_ST_VA_END%=    \n\t"

        "LOOP_6_7_ST_VA_END_%=:                           \n\t"
        "vmv.v.x              v0, s9                      \n\t"
        "vsetvli              t0, t4, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  %[SRC], %[SRC], t0          \n\t"
        "vsetivli             t1, 16, e8, m1, tu, mu      \n\t"
        "vmerge.vxm           v8, v4, %[pad], v0          \n\t"
        "vsetivli             t1, 2, e64, m1, tu, mu      \n\t"
        "vse64.v              v8, (%[DST])                \n\t"

        "LOOP_6_7_ST_VA_END%=:                            \n\t"
        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s3, s3, -1                  \n\t"
        "bgtz                 s3, LOOP_6_7_SLIDE_VA%=     \n\t"

        "slli                 t4, %[osz1], 8              \n\t"
        "add                  s4, s4, t4                  \n\t"

        "END%=:                                           \n\t"

        "slli                 %[osz0], %[osz0], 4         \n\t"
        "sub                  s1, %[osz0], %[isz0]        \n\t"
        "sub                  s1, s1, %[isd0]             \n\t"

        "li                   t1, 16                      \n\t"

        "beq                  s1, t1,    AREA_9_BEGIN%=   \n\t"

        "sub                  s2, s1, t1                  \n\t"
        "blt                  s1, t1,    LOOP_8_SLIDE%=   \n\t"
        "sub                  s1, s1, t1                  \n\t"

        "LOOP_8_SLIDE%=:                                  \n\t"
        "slli                 t1, t3, 0                   \n\t"

        "vsetivli             t0, 2, e64, m1, tu, mu      \n\t"
        "LOOP_8_ST_PAD%=:                                 \n\t"
        "vse64.v              v1, (%[DST])                \n\t"
        "addi                 t1, t1, -1                  \n\t"
        "li                   t0, 256                     \n\t"
        "add                  %[DST], t0, %[DST]          \n\t"

        "bgtz                 t1, LOOP_8_ST_PAD%=         \n\t"

        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s1, s1, -1                  \n\t"
        "bgtz                 s1, LOOP_8_SLIDE%=          \n\t"

        "blez                 s2, OUT%=                   \n\t"

        "jal                  x0, AREA_9_BEGIN%=          \n\t"

        "SmallCase%=:                                     \n\t"
        "sub                  s1, s3, s1                  \n\t"
        "blez                 s1, AREA_9_BEGIN%=          \n\t"

        "LOOP_2_4_SLIDE%=:                                \n\t"
        "slli                 t1, t3, 0                   \n\t"

        "vsetivli             t0, 2, e64, m1, tu, mu      \n\t"
        "LOOP_2_4_ST_PAD%=:                               \n\t"
        "vse64.v              v1, (%[DST])                \n\t"
        "addi                 t1, t1, -1                  \n\t"
        "li                   t0, 256                     \n\t"
        "add                  %[DST], t0, %[DST]          \n\t"

        "bgtz                 t1, LOOP_2_4_ST_PAD%=       \n\t"

        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s1, s1, -1                  \n\t"
        "bgtz                 s1, LOOP_2_4_SLIDE%=        \n\t"

        "AREA_9_BEGIN%=:                                  \n\t"
        "mv                   s8, s4                      \n\t"

        "li                   s1, 16                      \n\t"
        "LOOP_9_SLIDE%=:                                  \n\t"
        "mv                   %[DST], s8                  \n\t"
        "slli                 t1, t3, 0                   \n\t"

        "vsetivli             t0, 2, e64, m1, tu, mu      \n\t"
        "LOOP_9_ST_PAD%=:                                 \n\t"
        "vse64.v              v1, (%[DST])                \n\t"
        "addi                 t1, t1, -1                  \n\t"
        "li                   t0, 256                     \n\t"
        "add                  %[DST], t0, %[DST]          \n\t"

        "bgtz                 t1, LOOP_9_ST_PAD%=         \n\t"

        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s1, s1, -1                  \n\t"
        "bgtz                 s1, LOOP_9_SLIDE%=          \n\t"

        "OUT%=:                                           \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [osz0] "r"(out_size0), [osz1] "r"(out_size1), [pad] "r"(pad_val),
          [isd0] "r"(slide)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s8", "s9", "s1", "s2", "s3", "s4", "s5", "s6",
          "s7", "s10", "s11");
}

SPINE_FORCE_INLINE void _spe_pack_slide_x8_m8n16_inner0_outer0(const void *  in,
                                                               const int64_t in_stride,
                                                               void *        out,
                                                               const int64_t out_size,
                                                               const int8_t  pad_val) {
    asm volatile(
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "vmv.v.x                v0, %[pad]                    \n\t"

        "addi                   a0, %[SRC], 0                 \n\t"
        "add                    a1, %[SRC], %[ist0]           \n\t"
        "add                    a2, a1, %[ist0]               \n\t"
        "add                    a3, a2, %[ist0]               \n\t"
        "add                    a4, a3, %[ist0]               \n\t"
        "add                    a5, a4, %[ist0]               \n\t"
        "add                    a6, a5, %[ist0]               \n\t"

        "addi                   s1, %[DST], 0                 \n\t"
        "addi                   s2, %[DST], 8*16              \n\t"
        "addi                   s3, %[DST], 8*16*2            \n\t"
        "addi                   s4, %[DST], 8*16*3            \n\t"

        "srli                   t2, %[NC], 3                  \n\t"
        "blez                   t2, TAIL%=                    \n\t"
        "LOOP_NC%=:                                           \n\t"
        "vle8.v                 v1, (a0)                      \n\t"
        "addi                   a0, a0, 8*16                  \n\t"
        "vle8.v                 v2, (a1)                      \n\t"
        "addi                   a1, a1, 8*16                  \n\t"
        "vle8.v                 v3, (a2)                      \n\t"
        "addi                   a2, a2, 8*16                  \n\t"
        "vle8.v                 v4, (a3)                      \n\t"
        "addi                   a3, a3, 8*16                  \n\t"
        "vle8.v                 v5, (a4)                      \n\t"
        "addi                   a4, a4, 8*16                  \n\t"
        "vle8.v                 v6, (a5)                      \n\t"
        "addi                   a5, a5, 8*16                  \n\t"
        "vle8.v                 v7, (a6)                      \n\t"
        "addi                   a6, a6, 8*16                  \n\t"

        "smt.vpack.vv           v8, v0, v1, 1                 \n\t"
        "smt.vpack.vv           v10, v2, v3, 1                \n\t"
        "smt.vpack.vv           v12, v4, v5, 1                \n\t"
        "smt.vpack.vv           v14, v6, v7, 1                \n\t"

        "smt.vpack.vv           v16, v8, v10, 2               \n\t"
        "smt.vpack.vv           v18, v9, v11, 2               \n\t"
        "smt.vpack.vv           v20, v12, v14, 2              \n\t"
        "smt.vpack.vv           v22, v13, v15, 2              \n\t"

        "smt.vpack.vv           v24, v16, v20, 3              \n\t"
        "smt.vpack.vv           v26, v17, v21, 3              \n\t"
        "smt.vpack.vv           v28, v18, v22, 3              \n\t"
        "smt.vpack.vv           v30, v19, v23, 3              \n\t"
        "vse8.v                 v24, (s1)                     \n\t"
        "addi                   s1, s1, 8*16*4                \n\t"
        "vse8.v                 v25, (s2)                     \n\t"
        "addi                   s2, s2, 8*16*4                \n\t"
        "vse8.v                 v26, (s3)                     \n\t"
        "addi                   s3, s3, 8*16*4                \n\t"
        "vse8.v                 v27, (s4)                     \n\t"
        "addi                   s4, s4, 8*16*4                \n\t"

        "vse8.v                 v28, (s1)                     \n\t"
        "addi                   s1, s1, 8*16*4                \n\t"
        "vse8.v                 v29, (s2)                     \n\t"
        "addi                   s2, s2, 8*16*4                \n\t"
        "vse8.v                 v30, (s3)                     \n\t"
        "addi                   s3, s3, 8*16*4                \n\t"
        "vse8.v                 v31, (s4)                     \n\t"
        "addi                   s4, s4, 8*16*4                \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_NC%=                 \n\t"
        "TAIL%=:                                              \n\t"
        "andi                   t2, %[NC], 7                  \n\t"
        "blez                   t2, END%=                     \n\t"
        "LOOP_TAIL%=:                                         \n\t"
        "vsetvli                t0, zero, e8, mf8, tu, mu     \n\t"
        "vle8.v                 v1, (a0)                      \n\t"
        "addi                   a0, a0, 16                    \n\t"
        "vle8.v                 v2, (a1)                      \n\t"
        "addi                   a1, a1, 16                    \n\t"
        "vle8.v                 v3, (a2)                      \n\t"
        "addi                   a2, a2, 16                    \n\t"

        "vle8.v                 v4, (a3)                      \n\t"
        "addi                   a3, a3, 16                    \n\t"
        "vle8.v                 v5, (a4)                      \n\t"
        "addi                   a4, a4, 16                    \n\t"
        "vle8.v                 v6, (a5)                      \n\t"
        "addi                   a5, a5, 16                    \n\t"
        "vle8.v                 v7, (a6)                      \n\t"
        "addi                   a6, a6, 16                    \n\t"

        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "smt.vpack.vv           v8, v0, v1, 1                 \n\t"
        "smt.vpack.vv           v10, v2, v3, 1                \n\t"
        "smt.vpack.vv           v12, v4, v5, 1                \n\t"
        "smt.vpack.vv           v14, v6, v7, 1                \n\t"

        "smt.vpack.vv           v16, v8, v10, 2               \n\t"
        "smt.vpack.vv           v20, v12, v14, 2              \n\t"

        "smt.vpack.vv           v24, v16, v20, 3              \n\t"

        "vse8.v                 v24, (s1)                     \n\t"
        "addi                   s1, s1, 8*16                  \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_TAIL%=               \n\t"

        "END%=:                                               \n\t"

        :
        : [SRC] "r"(in), [DST] "r"(out), [ist0] "r"(in_stride), [NC] "r"(out_size), [pad] "r"(pad_val)
        : "cc", "memory", "t0", "t2", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4");
}

// First M block with slide1 == 0; 0 <= mb_pad_before <= 15.
// Requires 0 <= mb_valid <= 16 - mb_pad_before.
SPINE_FORCE_INLINE void _spe_pack_slide0_x16_m16n8_inner0_outer0_mc1(const void *  in,
                                                                     const int64_t in_size1,
                                                                     const int64_t in_stride,
                                                                     void *        out,
                                                                     const int64_t out_size,
                                                                     const int64_t out_stride_1,
                                                                     const int16_t pad_val,
                                                                     const int64_t mb_pad_before,
                                                                     const int64_t mb_valid) {
    __asm__ volatile(
        "mv                     a1, %[DST]                      \n\t"
        "mv                     t1, %[osz1]                     \n\t"
        "beqz                   %[rows], PADDING_NC%=           \n\t"
        "addi                   a2, %[DST], 8*16                \n\t"
        "srli                   t2, %[isz1], 6                  \n\t"
        "addi                   t1, %[isz1], 7                  \n\t"
        "srli                   t1, t1, 3                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"

        "LOOP_NC%=:                                             \n\t"
        "li                     t0, 16                          \n\t"
        "beq                    %[rows], t0, LOAD_NC%=          \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "LOAD_NC%=:                                             \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[before]                   \n\t"
        "mv                     t5, %[rows]                     \n\t"
        "beqz                   t4, LOAD_NC_ROW0%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW1%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW2%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW3%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW4%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW5%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW6%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW7%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW8%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW9%=              \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW10%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW11%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW12%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW13%=             \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_NC_ROW14%=             \n\t"
        "j                      LOAD_NC_ROW15%=                 \n\t"

        "LOAD_NC_ROW0%=:                                        \n\t"
        "vle16.v                v0, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW1%=:                                        \n\t"
        "vle16.v                v1, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW2%=:                                        \n\t"
        "vle16.v                v2, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW3%=:                                        \n\t"
        "vle16.v                v3, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW4%=:                                        \n\t"
        "vle16.v                v4, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW5%=:                                        \n\t"
        "vle16.v                v5, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW6%=:                                        \n\t"
        "vle16.v                v6, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW7%=:                                        \n\t"
        "vle16.v                v7, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW8%=:                                        \n\t"
        "vle16.v                v8, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW9%=:                                        \n\t"
        "vle16.v                v9, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW10%=:                                       \n\t"
        "vle16.v                v10, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW11%=:                                       \n\t"
        "vle16.v                v11, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW12%=:                                       \n\t"
        "vle16.v                v12, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW13%=:                                       \n\t"
        "vle16.v                v13, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW14%=:                                       \n\t"
        "vle16.v                v14, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_NC_ROW15%=:                                       \n\t"
        "vle16.v                v15, (t3)                       \n\t"
        "PACK_NC%=:                                             \n\t"
        "addi                   %[SRC], %[SRC], 128             \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 63                 \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu         \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"
        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[before]                   \n\t"
        "mv                     t5, %[rows]                     \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW0%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW1%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW2%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW3%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW4%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW5%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW6%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW7%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW8%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW9%=         \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW10%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW11%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW12%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW13%=        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, LOAD_TAIL_NC_ROW14%=        \n\t"
        "j                      LOAD_TAIL_NC_ROW15%=            \n\t"

        "LOAD_TAIL_NC_ROW0%=:                                   \n\t"
        "vle16.v                v0, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW1%=:                                   \n\t"
        "vle16.v                v1, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW2%=:                                   \n\t"
        "vle16.v                v2, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW3%=:                                   \n\t"
        "vle16.v                v3, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW4%=:                                   \n\t"
        "vle16.v                v4, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW5%=:                                   \n\t"
        "vle16.v                v5, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW6%=:                                   \n\t"
        "vle16.v                v6, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW7%=:                                   \n\t"
        "vle16.v                v7, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW8%=:                                   \n\t"
        "vle16.v                v8, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW9%=:                                   \n\t"
        "vle16.v                v9, (t3)                        \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW10%=:                                  \n\t"
        "vle16.v                v10, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW11%=:                                  \n\t"
        "vle16.v                v11, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW12%=:                                  \n\t"
        "vle16.v                v12, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW13%=:                                  \n\t"
        "vle16.v                v13, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW14%=:                                  \n\t"
        "vle16.v                v14, (t3)                       \n\t"
        "addi                   t5, t5, -1                      \n\t"
        "beqz                   t5, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "LOAD_TAIL_NC_ROW15%=:                                  \n\t"
        "vle16.v                v15, (t3)                       \n\t"
        "PACK_TAIL_NC%=:                                        \n\t"

        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e16, m2, tu, mu       \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"
        "END_NC%=:                                              \n\t"
        : [SRC] "+&r"(in)
        : [DST] "r"(out), [isz1] "r"(in_size1), [is0] "r"(in_stride), [osz1] "r"(out_size), [os1] "r"(out_stride_1),
          [pad] "r"(pad_val), [before] "r"(mb_pad_before), [rows] "r"(mb_valid)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "a1", "a2");
}
}  // namespace mlir::speir::spekernel::ime2
