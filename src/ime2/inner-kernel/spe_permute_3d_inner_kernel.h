// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_permute_3d_b32x2_to_2b32_1B(const void *  src,
                                                         void *        dst,
                                                         int64_t       batch,
                                                         const int64_t in_stride_0,
                                                         const int64_t out_stride_0,
                                                         const int64_t out_stride_1) {
    __asm__ volatile(
        "srli             %[batch], %[batch], 3                 \n\t"
        "li               t1, 64                                \n\t"
        "vsetvli          t0, t1, e8, m2, tu, mu                \n\t"
        "add              a1, %[src], zero                      \n\t"

        "add              s1, %[dst], zero                      \n\t"
        "add              s3, %[dst], %[os0]                    \n\t"
        "add              s2, s1, %[os1]                        \n\t"
        "add              s4, s3, %[os1]                        \n\t"

        "LOOP_BATCH%=:                                          \n\t"
        "addi             %[batch], %[batch], -1                \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle8.v           v2, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle8.v           v4, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle8.v           v6, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle8.v           v8, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle8.v           v10, (a1)                             \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle8.v           v12, (a1)                             \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle8.v           v14, (a1)                             \n\t"
        "add              a1, a1, %[is0]                        \n\t"

        "li               t1, 32                                \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu                \n\t"
        "smt.vupack.vv    v16, v0, v1, 0                        \n\t"
        "smt.vupack.vv    v18, v2, v3, 0                        \n\t"
        "smt.vupack.vv    v20, v4, v5, 0                        \n\t"
        "smt.vupack.vv    v22, v6, v7, 0                        \n\t"
        "smt.vupack.vv    v24, v8, v9, 0                        \n\t"
        "smt.vupack.vv    v26, v10, v11, 0                      \n\t"
        "smt.vupack.vv    v28, v12, v13, 0                      \n\t"
        "smt.vupack.vv    v30, v14, v15, 0                      \n\t"

        "vse8.v           v16, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse8.v           v18, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse8.v           v20, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse8.v           v22, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse8.v           v24, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse8.v           v26, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse8.v           v28, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse8.v           v30, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"

        "vse8.v           v17, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse8.v           v19, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse8.v           v21, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse8.v           v23, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse8.v           v25, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse8.v           v27, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse8.v           v29, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse8.v           v31, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"

        "li               t1, 64                                \n\t"
        "vsetvli          t0, t1, e8, m2, tu, mu                \n\t"
        "bnez             %[batch], LOOP_BATCH%=                \n\t"
        : [batch] "+r"(batch)
        : [src] "r"(src), [dst] "r"(dst), [is0] "r"(in_stride_0), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1)
        : "cc", "memory", "t0", "t1", "a1", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_permute_3d_b32x2_to_2b32_2B(const void *  src,
                                                         void *        dst,
                                                         int64_t       batch,
                                                         const int64_t in_stride_0,
                                                         const int64_t out_stride_0,
                                                         const int64_t out_stride_1) {
    __asm__ volatile(
        "srli             %[batch], %[batch], 3                 \n\t"
        "li               t1, 64                                \n\t"
        "vsetvli          t0, t1, e16, m2, tu, mu                \n\t"
        "add              a1, %[src], zero                      \n\t"

        "add              s1, %[dst], zero                      \n\t"
        "add              s3, %[dst], %[os0]                    \n\t"
        "add              s2, s1, %[os1]                        \n\t"
        "add              s4, s3, %[os1]                        \n\t"

        "LOOP_BATCH%=:                                          \n\t"
        "addi             %[batch], %[batch], -1                \n\t"
        "vle16.v           v0, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle16.v           v2, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle16.v           v4, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle16.v           v6, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle16.v           v8, (a1)                              \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle16.v           v10, (a1)                             \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle16.v           v12, (a1)                             \n\t"
        "add              a1, a1, %[is0]                        \n\t"
        "vle16.v           v14, (a1)                             \n\t"
        "add              a1, a1, %[is0]                        \n\t"

        "li               t1, 32                                \n\t"
        "vsetvli          t0, t1, e16, m1, tu, mu                \n\t"
        "smt.vupack.vv    v16, v0, v1, 0                        \n\t"
        "smt.vupack.vv    v18, v2, v3, 0                        \n\t"
        "smt.vupack.vv    v20, v4, v5, 0                        \n\t"
        "smt.vupack.vv    v22, v6, v7, 0                        \n\t"
        "smt.vupack.vv    v24, v8, v9, 0                        \n\t"
        "smt.vupack.vv    v26, v10, v11, 0                      \n\t"
        "smt.vupack.vv    v28, v12, v13, 0                      \n\t"
        "smt.vupack.vv    v30, v14, v15, 0                      \n\t"

        "vse16.v           v16, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse16.v           v18, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse16.v           v20, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse16.v           v22, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse16.v           v24, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse16.v           v26, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse16.v           v28, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse16.v           v30, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"

        "vse16.v           v17, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse16.v           v19, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse16.v           v21, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse16.v           v23, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse16.v           v25, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse16.v           v27, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse16.v           v29, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse16.v           v31, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"

        "li               t1, 64                                \n\t"
        "vsetvli          t0, t1, e16, m2, tu, mu                \n\t"
        "bnez             %[batch], LOOP_BATCH%=                \n\t"
        : [batch] "+r"(batch)
        : [src] "r"(src), [dst] "r"(dst), [is0] "r"(in_stride_0), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1)
        : "cc", "memory", "t0", "t1", "a1", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_permute_3d_b32x2_to_2b32_4B(const void *  src,
                                                         void *        dst,
                                                         int64_t       batch,
                                                         const int64_t in_stride_0,
                                                         const int64_t out_stride_0,
                                                         const int64_t out_stride_1) {
    __asm__ volatile(
        "srli             %[batch], %[batch], 3                 \n\t"
        "add              a1, %[src], zero                      \n\t"
        "add              a2, %[src], %[is0]                    \n\t"

        "add              s1, %[dst], zero                      \n\t"
        "add              s3, %[dst], %[os0]                    \n\t"
        "add              s2, s1, %[os1]                        \n\t"
        "add              s4, s3, %[os1]                        \n\t"

        "LOOP_BATCH%=:                                          \n\t"
        "addi             %[batch], %[batch], -1                \n\t"
        "vsetvli          t0, zero, e32, m2, tu, mu             \n\t"
        "vle32.v          v0, (a1)                              \n\t"
        "sh1add           a1, %[is0], a1                        \n\t"
        "vle32.v          v2, (a2)                              \n\t"
        "sh1add           a2, %[is0], a2                        \n\t"
        "vle32.v          v4, (a1)                              \n\t"
        "sh1add           a1, %[is0], a1                        \n\t"
        "vle32.v          v6, (a2)                              \n\t"
        "sh1add           a2, %[is0], a2                        \n\t"
        "vle32.v          v8, (a1)                              \n\t"
        "sh1add           a1, %[is0], a1                        \n\t"
        "vle32.v          v10, (a2)                             \n\t"
        "sh1add           a2, %[is0], a2                        \n\t"
        "vle32.v          v12, (a1)                             \n\t"
        "sh1add           a1, %[is0], a1                        \n\t"
        "vle32.v          v14, (a2)                             \n\t"
        "sh1add           a2, %[is0], a2                        \n\t"

        "vsetvli          t0, zero, e32, m1, tu, mu             \n\t"
        "smt.vupack.vv    v16, v0, v1, 0                        \n\t"
        "smt.vupack.vv    v18, v2, v3, 0                        \n\t"
        "smt.vupack.vv    v20, v4, v5, 0                        \n\t"
        "smt.vupack.vv    v22, v6, v7, 0                        \n\t"
        "smt.vupack.vv    v24, v8, v9, 0                        \n\t"
        "smt.vupack.vv    v26, v10, v11, 0                      \n\t"
        "smt.vupack.vv    v28, v12, v13, 0                      \n\t"
        "smt.vupack.vv    v30, v14, v15, 0                      \n\t"

        "vse32.v          v16, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse32.v          v18, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse32.v          v20, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse32.v          v22, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse32.v          v24, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse32.v          v26, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"
        "vse32.v          v28, (s1)                             \n\t"
        "sh1add           s1, %[os1], s1                        \n\t"
        "vse32.v          v30, (s2)                             \n\t"
        "sh1add           s2, %[os1], s2                        \n\t"

        "vse32.v          v17, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse32.v          v19, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse32.v          v21, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse32.v          v23, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse32.v          v25, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse32.v          v27, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"
        "vse32.v          v29, (s3)                             \n\t"
        "sh1add           s3, %[os1], s3                        \n\t"
        "vse32.v          v31, (s4)                             \n\t"
        "sh1add           s4, %[os1], s4                        \n\t"

        "bnez             %[batch], LOOP_BATCH%=                \n\t"
        : [batch] "+r"(batch), [src] "+r"(src), [dst] "+r"(dst)
        : [is0] "r"(in_stride_0), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1)
        : "cc", "memory", "t0", "a1", "a2", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_permute_3d_2b32_to_b32x2_1B(const void * src,
                                                         void *       dst,
                                                         int64_t      batch,
                                                         int64_t      in_stride_0,
                                                         int64_t      in_stride_1,
                                                         int64_t      out_stride_0,
                                                         int64_t      out_stride_1) {
    __asm__ volatile(
        "add              a1, %[src], zero                      \n\t"
        "add              a2, %[src], %[is0]                    \n\t"
        "add              s1, %[dst], zero                      \n\t"
        "srli             %[batch], %[batch], 3                 \n\t"
        "li               t1, 32                                \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu                \n\t"

        "LOOP_BATCH%=:                                          \n\t"
        "addi             %[batch], %[batch], -1                \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v1, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle8.v           v2, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v3, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle8.v           v4, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v5, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle8.v           v6, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v7, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle8.v           v8, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v9, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle8.v           v10, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v11, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle8.v           v12, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v13, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle8.v           v14, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle8.v           v15, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"

        "smt.vpack.vv     v16, v0, v1, 0                        \n\t"
        "smt.vpack.vv     v18, v2, v3, 0                        \n\t"
        "smt.vpack.vv     v20, v4, v5, 0                        \n\t"
        "smt.vpack.vv     v22, v6, v7, 0                        \n\t"
        "smt.vpack.vv     v24, v8, v9, 0                        \n\t"
        "smt.vpack.vv     v26, v10, v11, 0                      \n\t"
        "smt.vpack.vv     v28, v12, v13, 0                      \n\t"
        "smt.vpack.vv     v30, v14, v15, 0                      \n\t"

        "li               t1, 64                                \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu                \n\t"
        "vse8.v           v16, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse8.v           v18, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse8.v           v20, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse8.v           v22, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse8.v           v24, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse8.v           v26, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse8.v           v28, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse8.v           v30, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "li               t1, 32                                \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu                \n\t"

        "bnez             %[batch], LOOP_BATCH%=                \n\t"
        : [batch] "+r"(batch)
        : [src] "r"(src), [dst] "r"(dst), [is0] "r"(in_stride_0), [is1] "r"(in_stride_1), [os0] "r"(out_stride_0)
        : "cc", "memory", "t0", "t1", "a1", "a2", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_3d_2b32_to_b32x2_2B(const void * src,
                                                         void *       dst,
                                                         int64_t      batch,
                                                         int64_t      in_stride_0,
                                                         int64_t      in_stride_1,
                                                         int64_t      out_stride_0,
                                                         int64_t      out_stride_1) {
    __asm__ volatile(
        "add              a1, %[src], zero                      \n\t"
        "add              a2, %[src], %[is0]                    \n\t"
        "add              s1, %[dst], zero                      \n\t"
        "srli             %[batch], %[batch], 3                 \n\t"
        "li               t1, 32                                \n\t"
        "vsetvli          t0, t1, e16, m1, tu, mu                \n\t"

        "LOOP_BATCH%=:                                          \n\t"
        "addi             %[batch], %[batch], -1                \n\t"
        "vle16.v           v0, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v1, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle16.v           v2, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v3, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle16.v           v4, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v5, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle16.v           v6, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v7, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle16.v           v8, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v9, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle16.v           v10, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v11, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle16.v           v12, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v13, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle16.v           v14, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle16.v           v15, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"

        "smt.vpack.vv     v16, v0, v1, 0                        \n\t"
        "smt.vpack.vv     v18, v2, v3, 0                        \n\t"
        "smt.vpack.vv     v20, v4, v5, 0                        \n\t"
        "smt.vpack.vv     v22, v6, v7, 0                        \n\t"
        "smt.vpack.vv     v24, v8, v9, 0                        \n\t"
        "smt.vpack.vv     v26, v10, v11, 0                      \n\t"
        "smt.vpack.vv     v28, v12, v13, 0                      \n\t"
        "smt.vpack.vv     v30, v14, v15, 0                      \n\t"

        "li               t1, 64                                \n\t"
        "vsetvli          t0, t1, e16, m1, tu, mu                \n\t"
        "vse16.v           v16, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse16.v           v18, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse16.v           v20, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse16.v           v22, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse16.v           v24, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse16.v           v26, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse16.v           v28, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse16.v           v30, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "li               t1, 32                                \n\t"
        "vsetvli          t0, t1, e16, m1, tu, mu                \n\t"

        "bnez             %[batch], LOOP_BATCH%=                \n\t"
        : [batch] "+r"(batch)
        : [src] "r"(src), [dst] "r"(dst), [is0] "r"(in_stride_0), [is1] "r"(in_stride_1), [os0] "r"(out_stride_0)
        : "cc", "memory", "t0", "t1", "a1", "a2", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_3d_2b32_to_b32x2_4B(const void * src,
                                                         void *       dst,
                                                         int64_t      batch,
                                                         int64_t      in_stride_0,
                                                         int64_t      in_stride_1,
                                                         int64_t      out_stride_0,
                                                         int64_t      out_stride_1) {
    __asm__ volatile(
        "add              a1, %[src], zero                      \n\t"
        "add              a2, %[src], %[is0]                    \n\t"
        "add              s1, %[dst], zero                      \n\t"
        "srli             %[batch], %[batch], 3                 \n\t"

        "LOOP_BATCH%=:                                          \n\t"
        "addi             %[batch], %[batch], -1                \n\t"
        "vsetvli          t0, zero, e32, m1, tu, mu             \n\t"
        "vle32.v          v0, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v1, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle32.v          v2, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v3, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle32.v          v4, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v5, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle32.v          v6, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v7, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle32.v          v8, (a1)                              \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v9, (a2)                              \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle32.v          v10, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v11, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle32.v          v12, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v13, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"
        "vle32.v          v14, (a1)                             \n\t"
        "add              a1, a1, %[is1]                        \n\t"
        "vle32.v          v15, (a2)                             \n\t"
        "add              a2, a2, %[is1]                        \n\t"

        "smt.vpack.vv     v16, v0, v1, 0                        \n\t"
        "smt.vpack.vv     v18, v2, v3, 0                        \n\t"
        "smt.vpack.vv     v20, v4, v5, 0                        \n\t"
        "smt.vpack.vv     v22, v6, v7, 0                        \n\t"
        "smt.vpack.vv     v24, v8, v9, 0                        \n\t"
        "smt.vpack.vv     v26, v10, v11, 0                      \n\t"
        "smt.vpack.vv     v28, v12, v13, 0                      \n\t"
        "smt.vpack.vv     v30, v14, v15, 0                      \n\t"

        "vsetvli          t0, zero, e32, m2, tu, mu             \n\t"
        "vse32.v          v16, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse32.v          v18, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse32.v          v20, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse32.v          v22, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse32.v          v24, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse32.v          v26, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse32.v          v28, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"
        "vse32.v          v30, (s1)                             \n\t"
        "add              s1, s1, %[os0]                        \n\t"

        "bnez             %[batch], LOOP_BATCH%=                \n\t"

        : [batch] "+r"(batch)
        : [src] "r"(src), [dst] "r"(dst), [is0] "r"(in_stride_0), [is1] "r"(in_stride_1), [os0] "r"(out_stride_0)
        : "cc", "memory", "t0", "a1", "a2", "s1");
}

}  // namespace mlir::speir::spekernel::ime2
