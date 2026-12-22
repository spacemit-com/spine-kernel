// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void repack_x8_mb32nb16(const void *  src,
                                           int64_t       in_size_0,
                                           int64_t       in_size_1,
                                           const int64_t in_stride_0,
                                           void *        dst,
                                           int64_t       out_size_0,
                                           int64_t       out_size_1,
                                           const int64_t out_stride_0,
                                           int8_t        pad_val) {
    __asm__ volatile(

        "vsetvli              t0, zero, e8, m8, tu, mu  \n\t"
        "vmv.v.x              v24, %[pad]               \n\t"

        "LOOP_M%=:                                      \n\t"
        "addi                 a1, %[src], 0             \n\t"
        "add                  a2, %[src], %[ist0]       \n\t"
        "add                  a3, a2, %[ist0]           \n\t"
        "add                  a4, a3, %[ist0]           \n\t"
        "addi                 s1, %[dst], 0             \n\t"
        "srli                 t1, %[isz1], 2            \n\t"
        "beqz                 t1, TAIL_N%=              \n\t"

        "LOOP_N%=:                                      \n\t"
        "vsetvli              t0, zero, e8, m2, tu, mu  \n\t"
        "vle8.v               v0, (a1)                  \n\t"
        "add                  a1, a1, t0                \n\t"
        "vle8.v               v2, (a2)                  \n\t"
        "add                  a2, a2, t0                \n\t"
        "vle8.v               v4, (a3)                  \n\t"
        "add                  a3, a3, t0                \n\t"
        "vle8.v               v6, (a4)                  \n\t"
        "add                  a4, a4, t0                \n\t"
        "vsetvli              t0, zero, e64, m1, tu, mu \n\t"
        "smt.vpack.vv         v8, v0, v2, 3             \n\t"
        "smt.vpack.vv         v10, v4, v6, 3            \n\t"
        "smt.vpack.vv         v12, v1, v3, 3            \n\t"
        "smt.vpack.vv         v14, v5, v7, 3            \n\t"
        "smt.vpack.vv         v16, v8, v9, 0            \n\t"
        "smt.vpack.vv         v18, v10, v11, 0          \n\t"
        "smt.vpack.vv         v20, v12, v13, 0          \n\t"
        "smt.vpack.vv         v22, v14, v15, 0          \n\t"
        "vsetvli              t0, zero, e8, m8, tu, mu  \n\t"
        "vse8.v               v16, (s1)                 \n\t"
        "add                  s1, s1, t0                \n\t"
        "addi                 t1, t1, -1                \n\t"
        "bnez                 t1, LOOP_N%=              \n\t"

        "TAIL_N%=:                                      \n\t"
        "andi                 t1, %[isz1], 3            \n\t"
        "beqz                 t1, TAIL_N_END%=          \n\t"
        "addi                 t4, t1, 1                 \n\t"
        "slli                 t3, t1, 6                 \n\t"
        "srli                 t4, t4, 1                 \n\t"
        "slli                 t4, t4, 9                 \n\t"
        "vsetvli              t0, t3, e8, m2, tu, mu    \n\t"
        "vle8.v               v24, (a1)                 \n\t"
        "add                  a1, a1, t0                \n\t"
        "vle8.v               v26, (a2)                 \n\t"
        "add                  a2, a2, t0                \n\t"
        "vle8.v               v28, (a3)                 \n\t"
        "add                  a3, a3, t0                \n\t"
        "vle8.v               v30, (a4)                 \n\t"
        "add                  a4, a4, t0                \n\t"
        "vsetvli              t0, zero, e64, m1, tu, mu \n\t"
        "smt.vpack.vv         v8, v24, v26, 3           \n\t"
        "smt.vpack.vv         v10, v28, v30, 3          \n\t"
        "smt.vpack.vv         v12, v25, v27, 3          \n\t"
        "smt.vpack.vv         v14, v29, v31, 3          \n\t"
        "smt.vpack.vv         v16, v8, v9, 0            \n\t"
        "smt.vpack.vv         v18, v10, v11, 0          \n\t"
        "smt.vpack.vv         v20, v12, v13, 0          \n\t"
        "smt.vpack.vv         v22, v14, v15, 0          \n\t"
        "vsetvli              t0, t4, e8, m8, tu, mu    \n\t"
        "vse8.v               v16, (s1)                 \n\t"

        "TAIL_N_END%=:                                  \n\t"

        "addi                 %[osz0], %[osz0], -1      \n\t"
        "sh2add               %[src], %[ist0], %[src]   \n\t"
        "add                  %[dst], %[dst], %[ost0]   \n\t"
        "bnez                 %[osz0], LOOP_M%=         \n\t"

        : [src] "+r"(src), [dst] "+r"(dst), [osz0] "+r"(out_size_0)
        : [ist0] "r"(in_stride_0), [isz0] "r"(in_size_0), [isz1] "r"(in_size_1), [osz1] "r"(out_size_1),
          [ost0] "r"(out_stride_0), [pad] "r"(pad_val)
        : "cc", "t0", "t1", "t2", "t3", "t4", "a1", "a2", "a3", "a4", "s1");
}

SPINE_FORCE_INLINE void repack_x8_mb16nb16(const void *  src,
                                           int64_t       in_size_0,
                                           int64_t       in_size_1,
                                           const int64_t in_stride_0,
                                           void *        dst,
                                           int64_t       out_size_0,
                                           int64_t       out_size_1,
                                           const int64_t out_stride_0,
                                           int8_t        pad_val) {
    __asm__ volatile(

        "vsetvli              t0, zero, e8, m8, tu, mu  \n\t"
        "vmv.v.x              v24, %[pad]               \n\t"

        "LOOP_M%=:                                      \n\t"
        "addi                 a1, %[src], 0             \n\t"
        "add                  a2, %[src], %[ist0]       \n\t"
        "addi                 s1, %[dst], 0             \n\t"
        "srli                 t1, %[isz1], 3            \n\t"
        "beqz                 t1, TAIL_N%=              \n\t"

        "LOOP_N%=:                                      \n\t"
        "vsetvli              t0, zero, e8, m4, tu, mu  \n\t"
        "vle8.v               v0, (a1)                  \n\t"
        "add                  a1, a1, t0                \n\t"
        "vle8.v               v4, (a2)                  \n\t"
        "add                  a2, a2, t0                \n\t"
        "vsetvli              t0, zero, e64, m1, tu, mu \n\t"
        "smt.vpack.vv         v8, v0, v4, 3             \n\t"
        "smt.vpack.vv         v10, v1, v5, 3            \n\t"
        "smt.vpack.vv         v12, v2, v6, 3            \n\t"
        "smt.vpack.vv         v14, v3, v7, 3            \n\t"
        "smt.vpack.vv         v16, v8, v9, 0            \n\t"
        "smt.vpack.vv         v18, v10, v11, 0          \n\t"
        "smt.vpack.vv         v20, v12, v13, 0          \n\t"
        "smt.vpack.vv         v22, v14, v15, 0          \n\t"
        "vsetvli              t0, zero, e8, m8, tu, mu  \n\t"
        "vse8.v               v16, (s1)                 \n\t"
        "add                  s1, s1, t0                \n\t"
        "addi                 t1, t1, -1                \n\t"
        "bnez                 t1, LOOP_N%=              \n\t"

        "TAIL_N%=:                                      \n\t"
        "andi                 t1, %[isz1], 7            \n\t"
        "beqz                 t1, TAIL_N_END%=          \n\t"
        "addi                 t4, t1, 1                 \n\t"
        "slli                 t3, t1, 6                 \n\t"
        "srli                 t4, t4, 1                 \n\t"
        "slli                 t4, t4, 8                 \n\t"
        "vsetvli              t0, t3, e8, m4, tu, mu    \n\t"
        "vle8.v               v24, (a1)                 \n\t"
        "add                  a1, a1, t0                \n\t"
        "vle8.v               v28, (a2)                 \n\t"
        "add                  a2, a2, t0                \n\t"
        "vsetvli              t0, zero, e64, m1, tu, mu \n\t"
        "smt.vpack.vv         v8, v24, v28, 3           \n\t"
        "smt.vpack.vv         v10, v25, v29, 3          \n\t"
        "smt.vpack.vv         v12, v26, v30, 3          \n\t"
        "smt.vpack.vv         v14, v27, v31, 3          \n\t"
        "smt.vpack.vv         v16, v8, v9, 0            \n\t"
        "smt.vpack.vv         v18, v10, v11, 0          \n\t"
        "smt.vpack.vv         v20, v12, v13, 0          \n\t"
        "smt.vpack.vv         v22, v14, v15, 0          \n\t"
        "vsetvli              t0, t4, e8, m8, tu, mu    \n\t"
        "vse8.v               v16, (s1)                 \n\t"

        "TAIL_N_END%=:                                  \n\t"
        "addi                 %[osz0], %[osz0], -1      \n\t"
        "sh1add               %[src], %[ist0], %[src]   \n\t"
        "add                  %[dst], %[dst], %[ost0]   \n\t"
        "bnez                 %[osz0], LOOP_M%=         \n\t"

        : [src] "+r"(src), [dst] "+r"(dst), [osz0] "+r"(out_size_0)
        : [ist0] "r"(in_stride_0), [isz0] "r"(in_size_0), [isz1] "r"(in_size_1), [osz1] "r"(out_size_1),
          [ost0] "r"(out_stride_0), [pad] "r"(pad_val)
        : "cc", "t0", "t1", "t2", "t3", "t4", "a1", "a2", "s1");
}

SPINE_FORCE_INLINE void repack_x8_mb8nb16_tail(const void *  src,
                                               const int64_t in_size1,
                                               void *        dst,
                                               const int64_t out_size1,
                                               const int64_t in_stride_0,
                                               const int64_t out_stride_1,
                                               const int8_t  pad_val) {
    __asm__ volatile(
        "vsetvli              t0, zero, e8, m4          \n\t"
        "vmv.v.x              v28, %[pad]               \n\t"
        "add                  a1, %[src], zero          \n\t"
        "add                  s1, %[dst], 0             \n\t"
        "srli                 t1, %[isz1], 1            \n\t"
        "blez                 t1, TAIL%=                \n\t"

        "LOOP_NC%=:                                     \n\t"
        "vsetvli              t0, zero, e8, mf2         \n\t"
        "vle8.v               v0, (a1)                  \n\t"
        "addi                 a1, a1, 8*8               \n\t"
        "vle8.v               v4, (a1)                  \n\t"
        "addi                 a1, a1, 8*8               \n\t"
        "vsetvli              t0, zero, e64, m1         \n\t"
        "smt.vpack.vv         v8, v0, v4, 0             \n\t"
        "vsetvli              t0, zero, e8, m1          \n\t"
        "vse8.v               v8, (s1)                  \n\t"
        "add                  s1, s1, %[os1]            \n\t"
        "addi                 t1, t1, -1                \n\t"
        "bnez                 t1, LOOP_NC%=             \n\t"

        "TAIL%=:                                        \n\t"
        "andi                 t1, %[isz1], 1            \n\t"
        "blez                 t1, PADDING%=             \n\t"
        "vsetvli              t0, zero, e8, mf2         \n\t"
        "vle8.v               v0, (a1)                  \n\t"
        "addi                 a1, a1, 8*8               \n\t"
        "vsetvli              t0, zero, e64, m1         \n\t"
        "smt.vpack.vv         v8, v0, v31, 0            \n\t"
        "vsetvli              t0, zero, e8, m1          \n\t"
        "vse8.v               v8, (s1)                  \n\t"
        "add                  s1, s1, %[os1]            \n\t"

        "PADDING%=:                                     \n\t"
        "addi                 t1, %[isz1], 1            \n\t"
        "srli                 t1, t1, 1                 \n\t"
        "sub                  t1, %[osz1], t1           \n\t"
        "blez                 t1, END%=                 \n\t"
        "vsetvli              t0, zero, e8, m1          \n\t"

        "LOOP_PADDING%=:                                \n\t"
        "vse8.v               v28, (s1)                 \n\t"
        "add                  s1, s1, %[os1]            \n\t"
        "addi                 t1, t1, -1                \n\t"
        "bnez                 t1, LOOP_PADDING%=        \n\t"

        "END%=:                                         \n\t"
        :
        : [src] "r"(src), [dst] "r"(dst), [is0] "r"(in_stride_0), [isz1] "r"(in_size1), [osz1] "r"(out_size1),
          [pad] "r"(pad_val), [os1] "r"(out_stride_1)
        : "cc", "t0", "t1", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void repack_x8_mb8nb16_tail_padding(const void *  src,
                                                       const int64_t in_size1,
                                                       void *        dst,
                                                       const int64_t out_size1,
                                                       const int64_t in_stride_0,
                                                       const int64_t out_stride_1,
                                                       const int8_t  pad_val) {
    __asm__ volatile(
        "vsetvli              t0, zero, e8, m1          \n\t"
        "vmv.v.x              v28, %[pad]               \n\t"
        "add                  s1, %[dst], 0             \n\t"
        "addi                 t1, %[osz1], 0            \n\t"
        "vsetvli              t0, zero, e8, m1          \n\t"

        "LOOP_PADDING%=:                                \n\t"
        "vse8.v               v28, (s1)                 \n\t"
        "add                  s1, s1, %[os1]            \n\t"
        "addi                 t1, t1, -1                \n\t"
        "bnez                 t1, LOOP_PADDING%=        \n\t"

        "END%=:                                         \n\t"
        :
        : [src] "r"(src), [dst] "r"(dst), [is0] "r"(in_stride_0), [isz1] "r"(in_size1), [osz1] "r"(out_size1),
          [pad] "r"(pad_val), [os1] "r"(out_stride_1)
        : "cc", "t0", "t1", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void repack_x16_mb16nb8_main(const void *     src,
                                                const int64_t    in_size1,
                                                void *           dst,
                                                int64_t          out_size0,
                                                const int64_t    out_size1,
                                                const int64_t    in_stride_0,
                                                const int64_t    out_stride_0,
                                                const _spe_fp16_ pad_val) {
    __asm__ volatile(
        "vsetvli              t0, zero, e16, m2, tu, mu \n\t"
        "vfmv.v.f             v30, %[pad_val]           \n\t"

        "LOOP_OSZ0%=:                                   \n\t"
        "addi                 a1, %[src], 0             \n\t"
        "add                  a2, %[src], %[is0]        \n\t"
        "addi                 s1, %[dst], 0             \n\t"
        "addi                 s2, %[dst], 128*2         \n\t"
        "addi                 s3, %[dst], 128           \n\t"
        "addi                 s4, %[dst], 128*3         \n\t"
        "srli                 t1, %[isz1], 3            \n\t"
        "beqz                 t1, NC_TAIL%=             \n\t"

        "LOOP_NC_MAIN%=:                                \n\t"
        "vsetvli              t0, zero, e16, m8, tu, mu \n\t"
        "addi                 t1, t1, -1                \n\t"
        "vle16.v              v0, (a1)                  \n\t"
        "addi                 a1, a1, 128*8             \n\t"
        "vle16.v              v8, (a2)                  \n\t"
        "addi                 a2, a2, 128*8             \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu \n\t"
        "vse16.v              v0, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v1, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v2, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v3, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v4, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v5, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v6, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v7, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v8, (s3)                  \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v9, (s4)                  \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "vse16.v              v10, (s3)                 \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v11, (s4)                 \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "vse16.v              v12, (s3)                 \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v13, (s4)                 \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "vse16.v              v14, (s3)                 \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v15, (s4)                 \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "bnez                 t1, LOOP_NC_MAIN%=        \n\t"

        "NC_TAIL%=:                                     \n\t"
        "andi                 t1, %[isz1], 7            \n\t"
        "beqz                 t1, NC_PADDING%=          \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu \n\t"

        "LOOP_NC_TAIL%=:                                \n\t"
        "addi                 t1, t1, -1                \n\t"
        "vle16.v              v0, (a1)                  \n\t"
        "addi                 a1, a1, 128               \n\t"
        "vle16.v              v1, (a2)                  \n\t"
        "addi                 a2, a2, 128               \n\t"
        "vse16.v              v0, (s1)                  \n\t"
        "addi                 s1, s1, 128*2             \n\t"
        "vse16.v              v1, (s3)                  \n\t"
        "addi                 s3, s3, 128*2             \n\t"
        "bnez                 t1, LOOP_NC_TAIL%=        \n\t"

        "NC_PADDING%=:                                  \n\t"
        "sub                  t1, %[osz1], %[isz1]      \n\t"
        "beqz                 t1, SLIDE_DOWN%=          \n\t"
        "vsetvli              t0, zero, e16, m2, tu, mu \n\t"

        "LOOP_NC_PADDING%=:                             \n\t"
        "addi                 t1, t1, -1                \n\t"
        "vse16.v              v30, (s1)                 \n\t"
        "addi                 s1, s1, 128*2             \n\t"
        "bnez                 t1, LOOP_NC_PADDING%=     \n\t"

        "SLIDE_DOWN%=:                                  \n\t"
        "addi                 %[osz0], %[osz0], -1      \n\t"
        "add                  %[dst], %[dst], %[os0]    \n\t"
        "sh1add               %[src], %[is0], %[src]    \n\t"
        "bnez                 %[osz0], LOOP_OSZ0%=      \n\t"

        : [src] "+r"(src), [dst] "+r"(dst), [osz0] "+r"(out_size0)
        : [is0] "r"(in_stride_0), [os0] "r"(out_stride_0), [isz1] "r"(in_size1), [osz1] "r"(out_size1),
          [pad_val] "f"(pad_val)
        : "cc", "t0", "t1", "a1", "a2", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void repack_x16_mb16nb8_tail(const void *     src,
                                                const int64_t    in_size1,
                                                void *           dst,
                                                const int64_t    out_size1,
                                                const _spe_fp16_ pad_val) {
    __asm__ volatile(
        "vsetvli              t0, zero, e16, m2, tu, mu \n\t"
        "vfmv.v.f             v30, %[pad_val]           \n\t"
        "addi                 a1, %[src], 0             \n\t"
        "addi                 s1, %[dst], 0             \n\t"
        "addi                 s2, %[dst], 128*2         \n\t"
        "addi                 s3, %[dst], 128           \n\t"
        "addi                 s4, %[dst], 128*3         \n\t"
        "srli                 t1, %[isz1], 3            \n\t"
        "beqz                 t1, NC_TAIL%=             \n\t"

        "LOOP_NC_MAIN%=:                                \n\t"
        "vsetvli              t0, zero, e16, m8, tu, mu \n\t"
        "addi                 t1, t1, -1                \n\t"
        "vle16.v              v0, (a1)                  \n\t"
        "addi                 a1, a1, 128*8             \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu \n\t"
        "vse16.v              v0, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v1, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v2, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v3, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v4, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v5, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v6, (s1)                  \n\t"
        "addi                 s1, s1, 128*4             \n\t"
        "vse16.v              v7, (s2)                  \n\t"
        "addi                 s2, s2, 128*4             \n\t"
        "vse16.v              v30, (s3)                 \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v30, (s4)                 \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "vse16.v              v30, (s3)                 \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v30, (s4)                 \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "vse16.v              v30, (s3)                 \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v30, (s4)                 \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "vse16.v              v30, (s3)                 \n\t"
        "addi                 s3, s3, 128*4             \n\t"
        "vse16.v              v30, (s4)                 \n\t"
        "addi                 s4, s4, 128*4             \n\t"
        "bnez                 t1, LOOP_NC_MAIN%=        \n\t"

        "NC_TAIL%=:                                     \n\t"
        "andi                 t1, %[isz1], 7            \n\t"
        "beqz                 t1, NC_PADDING%=          \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu \n\t"

        "LOOP_NC_TAIL%=:                                \n\t"
        "addi                 t1, t1, -1                \n\t"
        "vle16.v              v0, (a1)                  \n\t"
        "addi                 a1, a1, 128               \n\t"
        "vse16.v              v0, (s1)                  \n\t"
        "addi                 s1, s1, 128*2             \n\t"
        "vse16.v              v30, (s3)                 \n\t"
        "addi                 s3, s3, 128*2             \n\t"
        "bnez                 t1, LOOP_NC_TAIL%=        \n\t"

        "NC_PADDING%=:                                  \n\t"
        "sub                  t1, %[osz1], %[isz1]      \n\t"
        "beqz                 t1, END%=                 \n\t"
        "vsetvli              t0, zero, e16, m2, tu, mu \n\t"

        "LOOP_NC_PADDING%=:                             \n\t"
        "addi                 t1, t1, -1                \n\t"
        "vse16.v              v30, (s1)                 \n\t"
        "addi                 s1, s1, 128*2             \n\t"
        "bnez                 t1, LOOP_NC_PADDING%=     \n\t"
        "END%=:                                         \n\t"

        : [src] "+r"(src), [dst] "+r"(dst)
        : [isz1] "r"(in_size1), [osz1] "r"(out_size1), [pad_val] "f"(pad_val)
        : "cc", "t0", "t1", "a1", "a2", "s1", "s2", "s3", "s4");
}

// Each 8x8 source tile fills the left or right half of eight 16-byte rows.
SPINE_FORCE_INLINE void repack_x8_nb16_boundary(const int8_t * src,
                                                int64_t        src_mc,
                                                int64_t        src_nc,
                                                int64_t        in_stride_0,
                                                int64_t        in_stride_1,
                                                int8_t *       dst,
                                                int64_t        out_size_0,
                                                int64_t        out_size_1,
                                                int64_t        out_stride_0,
                                                int64_t        out_stride_1,
                                                int64_t        mb,
                                                int8_t         pad_val) {
    __asm__ volatile(
        // Initialize all eight fields of the padding segment in v16..v23.
        "vsetvli              t0, zero, e8, m8, tu, mu  \n\t"
        "vmv.v.x              v16, %[pad]               \n\t"
        "vsetivli             zero, 8, e8, m1, tu, mu   \n\t"

        "REPACK_M%=:                                    \n\t"
        "mv                   t0, %[dst]                \n\t"
        "mv                   t1, %[rows]               \n\t"

        "REPACK_ROW%=:                                  \n\t"
        "mv                   t2, %[src]                \n\t"
        "mv                   t3, t0                    \n\t"
        "slli                 t4, %[osz1], 1            \n\t"
        "li                   t5, 8                     \n\t"
        "li                   t6, 0                     \n\t"
        "blez                 %[isz0], REPACK_N%=       \n\t"
        "mv                   t6, %[isz1]               \n\t"

        "REPACK_N%=:                                    \n\t"
        "blez                 t6, REPACK_PAD%=          \n\t"
        "vlseg8e8.v           v8, (t2)                  \n\t"
        "add                  t2, t2, %[ist1]           \n\t"
        "addi                 t6, t6, -1                \n\t"
        "vssseg8e8.v          v8, (t3), %[width]        \n\t"
        "j                    REPACK_NEXT%=             \n\t"

        "REPACK_PAD%=:                                  \n\t"
        "vssseg8e8.v          v16, (t3), %[width]       \n\t"

        // Alternate between the right half (+8) and the next tile (+out_stride_1 - 8).
        "REPACK_NEXT%=:                                 \n\t"
        "add                  t3, t3, t5                \n\t"
        "sub                  t5, %[ost1], t5           \n\t"
        "addi                 t4, t4, -1                \n\t"
        "bnez                 t4, REPACK_N%=            \n\t"

        "add                  %[src], %[src], %[ist0]   \n\t"
        "addi                 %[isz0], %[isz0], -1      \n\t"
        "addi                 t0, t0, 8*16              \n\t"
        "addi                 t1, t1, -1                \n\t"
        "bnez                 t1, REPACK_ROW%=          \n\t"

        "add                  %[dst], %[dst], %[ost0]   \n\t"
        "addi                 %[osz0], %[osz0], -1      \n\t"
        "bnez                 %[osz0], REPACK_M%=       \n\t"
        : [src] "+&r"(src), [dst] "+&r"(dst), [isz0] "+&r"(src_mc), [osz0] "+&r"(out_size_0)
        : [isz1] "r"(src_nc), [osz1] "r"(out_size_1), [ist0] "r"(in_stride_0), [ist1] "r"(in_stride_1),
          [ost0] "r"(out_stride_0), [ost1] "r"(out_stride_1), [rows] "r"(mb / 8), [width] "r"(16), [pad] "r"(pad_val)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6");
}

}  // namespace mlir::speir::spekernel::rvv
