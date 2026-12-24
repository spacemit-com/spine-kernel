// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_common_inner.h"
#include "spe_kernel_common_inner_v2.h"
#include <algorithm>

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void _spe_pack_slide_x8x8_m8n8_inner0_outer0(const void * in,
                                                                int64_t      in_size0,
                                                                int64_t      in_size1,
                                                                int64_t      in_stride,
                                                                int64_t      in_slide,
                                                                void *       out,
                                                                int64_t      out_stride,
                                                                int8_t       pad) {
    __asm__ volatile(
        // init the mask
        "li                   t2, 1                   \n\t"
        "vsetvli              t0, x0, e8, m1, tu, mu  \n\t"
        "vmv.v.x              v1, %[pad]              \n\t"
        "andi                 t4, %[isz1], 7          \n\t"
        "sll                  t6, t2, t4              \n\t"
        "addi                 t5, t6, -1              \n\t"
        "not                  t6, t5                  \n\t"
        "vmv.v.x              v0, t6                  \n\t"

        "li                   t6, 64                  \n\t"
        "mv                   s10, %[isz0]            \n\t"

        // process the slide0 part
        "li                   t2, 8                   \n\t"
        "sub                  t2, t2, %[isd0]         \n\t"
        "sub                  %[isz0], %[isz0], t2    \n\t"
        "mv                   s3, t2                  \n\t"
        "bgtz                 %[isz0], SLIDE_CTR%=    \n\t"

        "mv                   s3, s10                 \n\t"

        "SLIDE_CTR%=:                                 \n\t"

        "srli                 t5, %[isz1], 3          \n\t"
        "sgtz                 t3, t4                  \n\t"
        "add                  t3, t5, t3              \n\t"  // +1
        "mv                   s1, %[isd0]             \n\t"
        "mv                   s8, %[DST]              \n\t"
        "add                  s4, %[osd0], %[DST]     \n\t"
        "mv                   s5, %[SRC]              \n\t"

        "beqz                 s1, LOOP_SLIDE_VA%=     \n\t"
        // slide pad
        "LOOP_SLIDE%=:                                \n\t"
        "mv                   t1, t3                  \n\t"

        "LOOP_ST_PAD%=:                               \n\t"
        "vsetvli              t0, t1, e64, m1, tu, mu \n\t"
        "vsse64.v             v1, (%[DST]), t6        \n\t"
        "sub                  t1, t1, t0              \n\t"
        "slli                 t0, t0, 3               \n\t"
        "sh3add               %[DST], t0, %[DST]      \n\t"

        "bgtz                 t1, LOOP_ST_PAD%=       \n\t"

        "addi                 s8, s8, 8               \n\t"
        "mv                   %[DST], s8              \n\t"

        "addi                 s1, s1, -1              \n\t"
        "bgtz                 s1, LOOP_SLIDE%=        \n\t"

        "LOOP_SLIDE_VA%=:                             \n\t"
        "sub                  t5, %[isz1], t4         \n\t"
        "blez                 t5,LOOP_ST_VA_END_%=    \n\t"

        "LOOP_ST_VA%=:                                \n\t"
        "vsetvli              t0, t5, e8, m1, tu, mu  \n\t"
        "vle8.v               v4, (%[SRC])            \n\t"
        "add                  %[SRC], %[SRC], t0      \n\t"
        "sub                  t5, t5, t0              \n\t"
        "srli                 t1, t0, 3               \n\t"
        "vsetvli              t1, t1, e64, m1, tu, mu \n\t"
        "vsse64.v             v4, (%[DST]), t6        \n\t"
        "sh3add               %[DST], t0, %[DST]      \n\t"

        "bgtz                 t5, LOOP_ST_VA%=        \n\t"

        "blez                 t4, LOOP_ST_VA_END%=    \n\t"

        "LOOP_ST_VA_END_%=:                           \n\t"
        "vsetvli              t0, t4, e8, mf2, tu, mu \n\t"
        "vle8.v               v4, (%[SRC])            \n\t"
        "add                  %[SRC], %[SRC], t0      \n\t"
        "vsetivli             t1, 8, e8, mf2, tu, mu  \n\t"
        "vmerge.vxm           v12, v4, %[pad], v0     \n\t"
        "vsetivli             t1, 1, e64, m1, tu, mu  \n\t"
        "vse64.v              v12, (%[DST])           \n\t"

        "LOOP_ST_VA_END%=:                            \n\t"
        "addi                 s8, s8, 8               \n\t"
        "mv                   %[DST], s8              \n\t"
        "add                  s5, s5, %[is0]          \n\t"
        "mv                   %[SRC], s5              \n\t"

        "addi                 s3, s3, -1              \n\t"
        "bgtz                 s3, LOOP_SLIDE_VA%=     \n\t"

        "sub                  s1, t2, s10             \n\t"
        "blez                 s1, SLIDE_END%=         \n\t"

        "LOOP_SLIDE_%=:                               \n\t"
        "mv                   t1, t3                  \n\t"

        "LOOP_ST_PAD_%=:                              \n\t"
        "vsetvli              t0, t1, e64, m1, tu, mu \n\t"
        "vsse64.v             v1, (%[DST]), t6        \n\t"
        "sub                  t1, t1, t0              \n\t"
        "slli                 t0, t0, 3               \n\t"
        "sh3add               %[DST], t0, %[DST]      \n\t"

        "bgtz                 t1, LOOP_ST_PAD_%=      \n\t"

        "addi                 s8, s8, 8               \n\t"
        "mv                   %[DST], s8              \n\t"

        "addi                 s1, s1, -1              \n\t"
        "bgtz                 s1, LOOP_SLIDE_%=       \n\t"

        "SLIDE_END%=:"
        "mv                   %[DST], s4              \n\t"
        "blez                 %[isz0], END%=          \n\t"

        // end of slide pad
        "mv                   s9, %[SRC]              \n\t"
        "addi                 s8, %[DST], 32          \n\t"
        "mv                   s5, %[DST]              \n\t"
        "srli                 t2, %[isz0], 3          \n\t"  // m8
        "blez                 t2, M8_TAIL%=           \n\t"

        "LOOP_M8%=:                                   \n\t"
        "srli                 t3, %[isz1], 3          \n\t"  // n8
        "blez                 t3, M8N8_TAIL%=         \n\t"

        // make the main loop is multiple of 8.
        "sub                  t5, %[isz1], t4         \n\t"

        "LOOP_M8N8%=:                                 \n\t"
        "vsetvli              t0, t5, e8, m1, tu, mu  \n\t"
        "add                  s1, s9, %[is0]          \n\t"
        "vle8.v               v4, (s9)                \n\t"
        "add                  s2, s1, %[is0]          \n\t"
        "vle8.v               v5, (s1)                \n\t"
        "add                  s3, s2, %[is0]          \n\t"
        "vle8.v               v6, (s2)                \n\t"
        "add                  s4, s3, %[is0]          \n\t"
        "vle8.v               v7, (s3)                \n\t"
        "add                  s1, s4, %[is0]          \n\t"
        "vle8.v               v8, (s4)                \n\t"
        "add                  s2, s1, %[is0]          \n\t"
        "vle8.v               v9, (s1)                \n\t"
        "add                  s3, s2, %[is0]          \n\t"
        "vle8.v               v10, (s2)               \n\t"
        "vle8.v               v11, (s3)               \n\t"
        "add                  s9, s9, t0              \n\t"
        "sub                  t5, t5, t0              \n\t"
        "srli                 t1, t0, 3               \n\t"
        "vsetvli              t1, t1, e64, m1, tu, mu \n\t"
        "vssseg4e64.v         v4, (%[DST]), t6        \n\t"
        "sh3add               %[DST], t0, %[DST]      \n\t"
        "vssseg4e64.v         v8, (s8), t6            \n\t"
        "addi                 s8, %[DST], 32          \n\t"

        "bgtz                 t5, LOOP_M8N8%=         \n\t"

        "M8N8_TAIL%=:                                 \n\t"
        "blez                 t4, M8N8_LOOP_END%=     \n\t"

        "vsetvli              t0, t4, e8, mf2, tu, mu \n\t"
        "add                  s1, s9, %[is0]          \n\t"
        "vle8.v               v4, (s9)                \n\t"
        "add                  s2, s1, %[is0]          \n\t"
        "vle8.v               v5, (s1)                \n\t"
        "add                  s3, s2, %[is0]          \n\t"
        "vle8.v               v6, (s2)                \n\t"
        "add                  s4, s3, %[is0]          \n\t"
        "vle8.v               v7, (s3)                \n\t"
        "add                  s1, s4, %[is0]          \n\t"
        "vle8.v               v8, (s4)                \n\t"
        "add                  s2, s1, %[is0]          \n\t"
        "vle8.v               v9, (s1)                \n\t"
        "add                  s3, s2, %[is0]          \n\t"
        "vle8.v               v10, (s2)               \n\t"
        "vle8.v               v11, (s3)               \n\t"
        "add                  s9, s9, t0              \n\t"
        "vsetivli             t1, 8, e8, mf2, tu, mu  \n\t"
        "vmerge.vxm           v12, v4, %[pad], v0     \n\t"
        "vmerge.vxm           v13, v5, %[pad], v0     \n\t"
        "vmerge.vxm           v14, v6, %[pad], v0     \n\t"
        "vmerge.vxm           v15, v7, %[pad], v0     \n\t"
        "vmerge.vxm           v16, v8, %[pad], v0     \n\t"
        "vmerge.vxm           v17, v9, %[pad], v0     \n\t"
        "vmerge.vxm           v18, v10, %[pad], v0    \n\t"
        "vmerge.vxm           v19, v11, %[pad], v0    \n\t"
        "vsetivli             t1, 1, e64, m1, tu, mu  \n\t"
        "vssseg4e64.v         v12, (%[DST]), t6       \n\t"
        "add                  %[DST], %[DST], 64      \n\t"
        "vssseg4e64.v         v16, (s8), t6           \n\t"
        "addi                 s8, %[DST], 32          \n\t"

        "M8N8_LOOP_END%=:                             \n\t"
        "sh3add               %[SRC], %[is0], %[SRC]  \n\t"
        "add                  s5, s5, %[osd0]         \n\t"
        "mv                   %[DST], s5              \n\t"
        "addi                 s8, s5, 32              \n\t"
        "mv                   s9, %[SRC]              \n\t"

        "addi                 t2, t2, -1              \n\t"
        "bgtz                 t2, LOOP_M8%=           \n\t"

        // for row tail
        "M8_TAIL%=:                                   \n\t"
        "mv                   s7, %[DST]              \n\t"
        "andi                 t2, %[isz0], 7          \n\t"
        "blez                 t2, END%=               \n\t"
        "li                   t3, 8                   \n\t"
        "sub                  s1, t3, t2              \n\t"
        "mv                   s8, %[DST]              \n\t"
        "add                  s4, s9, %[isz1]         \n\t"
        "sub                  s4, s4, t4              \n\t"

        "srli                 t3, %[isz1], 3          \n\t"
        "blez                 t3, TAIL_LOOP%=         \n\t"

        "M8_TAIL_LOOP%=:                              \n\t"
        "sub                  t5, %[isz1], t4         \n\t"

        "M8_TAIL_N8_LOOP%=:                           \n\t"
        "vsetvli              t0, t5, e8, m1, tu, mu  \n\t"
        "vle8.v               v2, (s9)                \n\t"
        "add                  s9, s9, t0              \n\t"
        "srli                 t1, t0, 3               \n\t"
        "vsetvli              t1, t1, e64, m1, tu, mu \n\t"
        "vsse64.v             v2, (%[DST]), t6        \n\t"
        "sh3add               %[DST], t0, %[DST]      \n\t"

        "sub                  t5, t5, t0              \n\t"
        "bgtz                 t5,M8_TAIL_N8_LOOP%=    \n\t"

        "add                  %[SRC], %[SRC], %[is0]  \n\t"
        "mv                   s9, %[SRC]              \n\t"
        "addi                 s8, s8, 8               \n\t"
        "mv                   %[DST], s8              \n\t"
        "addi                 t2, t2, -1              \n\t"
        "bgtz                 t2, M8_TAIL_LOOP%=      \n\t"

        // padding
        "mv                   t2, s1                  \n\t"

        "M8_TAIL_N8_PAD%=:                            \n\t"
        "srli                 t5, %[isz1], 3          \n\t"

        "M8_TAIL_N8PAD%=:                             \n\t"
        "vsetvli              t0, t5, e64, m1, tu, mu \n\t"
        "vsse64.v             v1, (%[DST]), t6        \n\t"
        "slli                 s2, t0, 6               \n\t"
        "add                  %[DST], %[DST], s2      \n\t"
        "sub                  t5, t5, t0              \n\t"
        "bgtz                 t5, M8_TAIL_N8PAD%=     \n\t"

        "addi                 s8, s8, 8               \n\t"
        "mv                   %[DST], s8              \n\t"
        "addi                 t2, t2, -1              \n\t"
        "bgtz                 t2, M8_TAIL_N8_PAD%=    \n\t"

        "sub                  t5, %[isz1], t4         \n\t"
        "sh3add               %[DST], t5, s7          \n\t"

        "TAIL_LOOP%=:                                 \n\t"
        "blez                 t4, END%=               \n\t"
        "andi                 t2, %[isz0], 7          \n\t"
        "mv                   s9, s4                  \n\t"

        "TAIL_LOOP_%=:                                \n\t"
        "vsetvli              t0, t4, e8, m1, tu, mu  \n\t"
        "vle8.v               v2, (s9)                \n\t"
        "vsetivli             t1, 8, e8, mf2, tu, mu  \n\t"
        "vmerge.vxm           v2, v2, %[pad], v0      \n\t"
        "vsetivli             t1, 1, e64, m1, tu, mu  \n\t"
        "vse64.v              v2, (%[DST])            \n\t"
        "addi                 %[DST], %[DST], 8       \n\t"
        "add                  s9, s9, %[is0]          \n\t"
        "addi                 t2, t2, -1              \n\t"
        "bnez                 t2, TAIL_LOOP_%=        \n\t"

        "TAIL_LOOP_END%=:                             \n\t"

        // padding
        "mv                   t3, s1                  \n\t"

        "M8_TAIL_PAD%=:                               \n\t"
        "vsetivli             t0, 1, e64, m1, tu, mu  \n\t"
        "vse64.v              v1, (%[DST])            \n\t"
        "addi                 t3, t3, -1              \n\t"
        "addi                 %[DST], %[DST], 8       \n\t"
        "bgtz                 t3, M8_TAIL_PAD%=       \n\t"

        "add                  %[DST], %[osd0], s7     \n\t"

        "END%=:                                       \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out), [isz0] "+&r"(in_size0)
        : [isz1] "r"(in_size1), [is0] "r"(in_stride), [pad] "r"(pad), [isd0] "r"(in_slide), [osd0] "r"(out_stride)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s8", "s9", "s10", "s1", "s2", "s3", "s4", "s5",
          "s6", "s7");
}

SPINE_FORCE_INLINE void _spe_pack_slide_x8x8_m16n16_inner0_outer0(const void * in,
                                                                  int64_t      in_size0,
                                                                  int64_t      in_size1,
                                                                  int64_t      in_stride,
                                                                  int64_t      in_slide,
                                                                  void *       out,
                                                                  int64_t      out_stride,
                                                                  int8_t       pad) {
    // t3 = (isz1+15) / 16
    // t4 = isz1 % 16
    // t6 = 128
    // s9 = mask of padding lanes in the last column tile
    __asm__ volatile(
        // init the mask
        "li                   t2, 1                       \n\t"
        "vsetvli              t0, x0, e8, m1, tu, mu      \n\t"
        "vmv.v.x              v1, %[pad]                  \n\t"
        "li                   s11, 0x5555                 \n\t"
        "andi                 t4, %[isz1], 15             \n\t"
        "sll                  t6, t2, t4                  \n\t"
        "addi                 t5, t6, -1                  \n\t"
        "not                  s9, t5                      \n\t"
        "vsetvli              t0, x0, e8, m1, tu, mu      \n\t"

        "vmv.v.x              v0, s11                     \n\t"

        "li                   t6, 128                     \n\t"

        // The first block can hold at most 16 - slide input rows.
        "li                   t2, 16                      \n\t"
        "sub                  s3, t2, %[isd0]             \n\t"
        "bge                  %[isz0], s3, SLIDE_CTR%=    \n\t"
        "mv                   s3, %[isz0]                 \n\t"

        "SLIDE_CTR%=:                                     \n\t"
        "srli                 t5, %[isz1], 4              \n\t"
        "sgtz                 t3, t4                      \n\t"
        "add                  t3, t5, t3                  \n\t"
        "mv                   s1, %[isd0]                 \n\t"
        "mv                   s8, %[DST]                  \n\t"
        "add                  s4, %[DST], %[osd0]         \n\t"

        "beqz                 s1, BLOCK_2_3_BEGIN%=       \n\t"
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
        "LOOP_2_3_SLIDE_VA%=:                             \n\t"
        "mv                   s10, %[SRC]                 \n\t"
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
        "vsetivli             t0, 1, e16, m1, tu, mu      \n\t"
        "vmv.v.x              v0, s9                      \n\t"
        "vsetvli              t0, t4, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "vsetivli             t1, 16, e8, m1, tu, mu      \n\t"
        "vmerge.vxm           v8, v4, %[pad], v0          \n\t"
        "vsetivli             t1, 2, e64, m1, tu, mu      \n\t"
        "vse64.v              v8, (%[DST])                \n\t"

        "LOOP_2_3_ST_VA_END%=:                            \n\t"
        "add                  %[SRC], s10, %[is0]         \n\t"
        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s3, s3, -1                  \n\t"
        "bgtz                 s3, LOOP_2_3_SLIDE_VA%=     \n\t"

        "add                  s3, %[isz0], %[isd0]        \n\t"
        "addi                 s3, s3, -16                 \n\t"
        "blez                 s3, PAD_LAST_ROWS%=         \n\t"
        "srli                 s1, s3, 4                   \n\t"
        "beqz                 s1, BLOCK_6_7_BEGIN%=       \n\t"

        "BLOCK_4_5_MC_LOOP%=:                             \n\t"
        "mv                   s10, %[SRC]                 \n\t"
        "mv                   s8, s4                      \n\t"
        "mv                   %[DST], s8                  \n\t"
        "vmv.v.x              v0, s11                     \n\t"
        "sub                  t5, %[isz1], t4             \n\t"
        "blez                 t5, LOOP_4_5_ST_VA_END_%=   \n\t"

        "LOOP_4_5_ST_VA%=:                                \n\t"
        "vsetvli              t0, t5, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  s6, %[SRC], %[is0]          \n\t"
        "vle8.v               v6, (s6)                    \n\t"
        "add                  s2, s6, %[is0]              \n\t"
        "vle8.v               v8, (s2)                    \n\t"
        "add                  s3, s2, %[is0]              \n\t"
        "vle8.v               v10, (s3)                   \n\t"
        "add                  s7, s3, %[is0]              \n\t"
        "vle8.v               v12, (s7)                   \n\t"
        "add                  s5, s7, %[is0]              \n\t"
        "vle8.v               v14, (s5)                   \n\t"
        "add                  s6, s5, %[is0]              \n\t"
        "vle8.v               v16, (s6)                   \n\t"
        "srli                 t1, t0, 3                   \n\t"
        "add                  s7, s6, %[is0]              \n\t"
        "vle8.v               v18, (s7)                   \n\t"
        "add                  s8, s7, %[is0]              \n\t"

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
        "add                  s6, s8, %[is0]              \n\t"
        "vle8.v               v22, (s6)                   \n\t"
        "add                  s2, s6, %[is0]              \n\t"
        "vle8.v               v24, (s2)                   \n\t"
        "add                  s3, s2, %[is0]              \n\t"
        "vle8.v               v26, (s3)                   \n\t"
        "add                  s5, s3, %[is0]              \n\t"
        "vle8.v               v28, (s5)                   \n\t"
        "add                  s6, s5, %[is0]              \n\t"
        "vle8.v               v30, (s6)                   \n\t"
        "add                  s8, s6, %[is0]              \n\t"
        "vle8.v               v4, (s8)                    \n\t"
        "add                  s2, s8, %[is0]              \n\t"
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

        "vsetvli              t0, t4, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "add                  s7, %[SRC], %[is0]          \n\t"
        "vle8.v               v5, (s7)                    \n\t"
        "add                  s2, s7, %[is0]              \n\t"
        "vle8.v               v6, (s2)                    \n\t"
        "add                  s3, s2, %[is0]              \n\t"
        "vle8.v               v7, (s3)                    \n\t"
        "add                  s7, s3, %[is0]              \n\t"
        "vle8.v               v8, (s7)                    \n\t"
        "add                  s5, s7, %[is0]              \n\t"
        "vle8.v               v9, (s5)                    \n\t"
        "add                  s6, s5, %[is0]              \n\t"
        "vle8.v               v10, (s6)                   \n\t"
        "add                  s7, s6, %[is0]              \n\t"
        "vle8.v               v11, (s7)                   \n\t"
        "add                  s8, s7, %[is0]              \n\t"
        "vle8.v               v12, (s8)                   \n\t"
        "add                  s7, s8, %[is0]              \n\t"
        "vle8.v               v13, (s7)                   \n\t"
        "add                  s2, s7, %[is0]              \n\t"
        "vle8.v               v14, (s2)                   \n\t"
        "add                  s3, s2, %[is0]              \n\t"
        "vle8.v               v15, (s3)                   \n\t"
        "add                  s7, s3, %[is0]              \n\t"
        "vle8.v               v16, (s7)                   \n\t"
        "add                  s5, s7, %[is0]              \n\t"
        "vle8.v               v17, (s5)                   \n\t"
        "add                  s6, s5, %[is0]              \n\t"
        "vle8.v               v18, (s6)                   \n\t"
        "add                  s2, s6, %[is0]              \n\t"
        "vle8.v               v19, (s2)                   \n\t"
        "vsetivli             t1, 16, e8, m1, tu, mu      \n\t"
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

        "slli                 t5, %[is0], 4               \n\t"
        "add                  %[SRC], s10, t5             \n\t"
        "add                  s4, s4, %[osd0]             \n\t"
        "addi                 s1, s1, -1                  \n\t"
        "bgtz                 s1, BLOCK_4_5_MC_LOOP%=     \n\t"

        "BLOCK_6_7_BEGIN%=:                               \n\t"
        "add                  s3, %[isz0], %[isd0]        \n\t"
        "andi                 s3, s3, 15                  \n\t"
        "beqz                 s3, OUT%=                   \n\t"
        "mv                   s8, s4                      \n\t"
        "mv                   %[DST], s4                  \n\t"

        "LOOP_6_7_SLIDE_VA%=:                             \n\t"
        "mv                   s10, %[SRC]                 \n\t"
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
        "vsetivli             t0, 1, e16, m1, tu, mu      \n\t"
        "vmv.v.x              v0, s9                      \n\t"
        "vsetvli              t0, t4, e8, m1, tu, mu      \n\t"
        "vle8.v               v4, (%[SRC])                \n\t"
        "vsetivli             t1, 16, e8, m1, tu, mu      \n\t"
        "vmerge.vxm           v8, v4, %[pad], v0          \n\t"
        "vsetivli             t1, 2, e64, m1, tu, mu      \n\t"
        "vse64.v              v8, (%[DST])                \n\t"

        "LOOP_6_7_ST_VA_END%=:                            \n\t"
        "add                  %[SRC], s10, %[is0]         \n\t"
        "addi                 s8, s8, 16                  \n\t"
        "mv                   %[DST], s8                  \n\t"

        "addi                 s3, s3, -1                  \n\t"
        "bgtz                 s3, LOOP_6_7_SLIDE_VA%=     \n\t"

        "PAD_LAST_ROWS%=:                                 \n\t"
        "add                  s1, %[isz0], %[isd0]        \n\t"
        "neg                  s1, s1                      \n\t"
        "andi                 s1, s1, 15                  \n\t"
        "beqz                 s1, OUT%=                   \n\t"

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

        "OUT%=:                                           \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [pad] "r"(pad), [isd0] "r"(in_slide),
          [osd0] "r"(out_stride)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s8", "s9", "s1", "s2", "s3", "s4", "s5", "s6",
          "s7", "s10", "s11");
}

// Pack row-major tiles with byte loads/stores when the wider element accesses are unaligned.
template <int64_t block_rows, int64_t row_bytes>
static void pack_slide_byte_rows(const int8_t *                 src,
                                 int64_t                        rows,
                                 int64_t                        columns_bytes,
                                 int64_t                        src_pitch,
                                 int64_t                        slide,
                                 int8_t *                       dst,
                                 const std::array<int64_t, 2> & out_stride,
                                 int64_t                        mc,
                                 int64_t                        nc,
                                 vint8m1_t                      fill) {
    for (int64_t i = 0; i < mc; ++i) {
        for (int64_t j = 0; j < nc; ++j) {
            const int64_t valid = std::clamp<int64_t>(columns_bytes - j * row_bytes, 0, row_bytes);
            auto *        tile  = dst + i * out_stride[0] + j * out_stride[1];
            for (int64_t m = 0; m < block_rows; ++m) {
                const int64_t row   = i * block_rows + m - slide;
                auto          value = fill;
                if (row >= 0 && row < rows && valid > 0) {
                    value = __riscv_vle8_v_i8m1_tu(fill, src + row * src_pitch + j * row_bytes, valid);
                }
                __riscv_vse8_v_i8m1(tile + m * row_bytes, value, row_bytes);
            }
        }
    }
}

template <int64_t block>
static void pack_slide_x8(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                          MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                          STATIC_RANGE_ARGS(in_size, 2),
                          STATIC_RANGE_ARGS(out_size, 4),
                          STATIC_RANGE_ARGS(slide, 2),
                          void * pad_raw) {
    constexpr int64_t tile_bytes = block * block;
    if (out_size[0] <= 0 || out_size[1] <= 0) {
        return;
    }
    if (in_stride[1] != 1 || out_stride[1] != tile_bytes || slide[0] < 0 || slide[0] >= block || slide[1] != 0) {
        scalar::spe_pack_slide_v2(ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>(
                                      reinterpret_cast<const std::array<std::byte, 1> *>(byte_offset(in, in_offset))),
                                  in_stride,
                                  PackedPtr<std::array<std::byte, 1>, Tile2D<block, block>>(
                                      reinterpret_cast<std::array<std::byte, 1> *>(byte_offset(out, out_offset))),
                                  out_stride, in_size, { out_size[0], out_size[1] }, slide, pad_raw);
        return;
    }
    const int64_t rows    = std::min(in_size[0], out_size[0] * block - slide[0]);
    const int64_t columns = std::min(in_size[1], out_size[1] * block);
    const int8_t  pad     = *static_cast<const int8_t *>(pad_raw);
    auto *        dst     = static_cast<int8_t *>(out) + out_offset;
    int64_t       mc      = 0;
    if (rows > 0 && columns > 0) {
        const auto *  src = static_cast<const int8_t *>(in) + in_offset;
        const int64_t nc  = (columns + block - 1) / block;
        mc                = (slide[0] + rows + block - 1) / block;
        // The assembly loads bytes and stores 64-bit words at each output block row.
        if (reinterpret_cast<uintptr_t>(dst) % sizeof(uint64_t) || out_stride[0] % sizeof(uint64_t)) {
            pack_slide_byte_rows<block, block>(src, rows, columns, in_stride[0], slide[0], dst, out_stride, mc, nc,
                                               __riscv_vmv_v_x_i8m1(pad, block));
        } else if constexpr (block == 8) {
            _spe_pack_slide_x8x8_m8n8_inner0_outer0(src, rows, columns, in_stride[0], slide[0], dst, out_stride[0],
                                                    pad);
        } else {
            _spe_pack_slide_x8x8_m16n16_inner0_outer0(src, rows, columns, in_stride[0], slide[0], dst, out_stride[0],
                                                      pad);
        }
        if (nc < out_size[1]) {
            for (int64_t i = 0; i < mc; ++i) {
                std::fill_n(dst + i * out_stride[0] + nc * tile_bytes, (out_size[1] - nc) * tile_bytes, pad);
            }
        }
    }
    for (; mc < out_size[0]; ++mc) {
        std::fill_n(dst + mc * out_stride[0], out_size[1] * tile_bytes, pad);
    }
}

}  // namespace mlir::speir::spekernel::rvv
