// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_permute_x8_m4n640_ime2(const void * in, void * out) {
    __asm__ volatile(
        "addi             s1, %[dst], 0                         \n\t"
        "addi             a1, %[src], 0                         \n\t"
        "addi             a2, %[src], 640                       \n\t"
        "addi             a3, a2, 640                           \n\t"
        "addi             a4, a3, 640                           \n\t"
        "li               t2, 2                                 \n\t"
        "LOOP%=:                                                \n\t"
        "vsetvli          t0, zero, e8, m2, tu, mu              \n\t"

        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v2, (a2)                              \n\t"
        "add              a2, a2, t0                            \n\t"
        "vle8.v           v4, (a3)                              \n\t"
        "add              a3, a3, t0                            \n\t"
        "vle8.v           v6, (a4)                              \n\t"
        "add              a4, a4, t0                            \n\t"

        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "smt.vpack.vv     v8, v0, v4, 0                         \n\t"
        "smt.vpack.vv     v10, v2, v6, 0                        \n\t"
        "smt.vpack.vv     v12, v1, v5, 0                        \n\t"
        "smt.vpack.vv     v14, v3, v7, 0                        \n\t"

        "smt.vpack.vv     v16, v8, v10, 0                       \n\t"
        "smt.vpack.vv     v18, v9, v11, 0                       \n\t"
        "smt.vpack.vv     v20, v12, v14, 0                      \n\t"
        "smt.vpack.vv     v22, v13, v15, 0                      \n\t"

        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vse8.v           v16, (s1)                             \n\t"
        "add              s1, s1, t0                            \n\t"
        "addi             t2, t2, -1                            \n\t"
        "bnez             t2, LOOP%=                            \n\t"

        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v2, (a2)                              \n\t"
        "add              a2, a2, t0                            \n\t"
        "vle8.v           v4, (a3)                              \n\t"
        "add              a3, a3, t0                            \n\t"
        "vle8.v           v6, (a4)                              \n\t"
        "add              a4, a4, t0                            \n\t"

        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "smt.vpack.vv     v8, v0, v4, 0                         \n\t"
        "smt.vpack.vv     v10, v2, v6, 0                        \n\t"
        "smt.vpack.vv     v16, v8, v10, 0                       \n\t"
        "smt.vpack.vv     v18, v9, v11, 0                       \n\t"
        "vsetvli          t0, zero, e8, m4, tu, mu              \n\t"
        "vse8.v           v16, (s1)                             \n\t"

        :
        : [src] "r"(in), [dst] "r"(out)
        : "cc", "t0", "t1", "t2", "a1", "a2", "a3", "a4", "s1", "s2");
}

SPINE_FORCE_INLINE void _spe_permute_x8_m128n16_ime2(const void * in, void * out) {
    __asm__ volatile(
        "addi             a1, %[src], 0                         \n\t"
        "addi             s1, %[dst], 0                         \n\t"

        // step0. load m128n16 -> v0-v15
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v8, (a1)                              \n\t"

        // step1. m128n16 -> n2m128n8
        "vsetvli          t0, zero, e64, m1, tu, mu             \n\t"
        "smt.vupack.vv     v16, v0, v1, 0                        \n\t"
        "smt.vupack.vv     v18, v2, v3, 0                        \n\t"
        "smt.vupack.vv     v20, v4, v5, 0                        \n\t"
        "smt.vupack.vv     v22, v6, v7, 0                        \n\t"
        "smt.vupack.vv     v24, v8, v9, 0                        \n\t"
        "smt.vupack.vv     v26, v10, v11, 0                      \n\t"
        "smt.vupack.vv     v28, v12, v13, 0                      \n\t"
        "smt.vupack.vv     v30, v14, v15, 0                      \n\t"

        // step2. n2m128n8 -> n4m128n4
        "vsetvli          t0, zero, e32, m1, tu, mu             \n\t"
        "smt.vupack.vv     v0, v16, v18, 0                       \n\t"
        "smt.vupack.vv     v2, v17, v19, 0                       \n\t"
        "smt.vupack.vv     v4, v20, v22, 0                       \n\t"
        "smt.vupack.vv     v6, v21, v23, 0                       \n\t"
        "smt.vupack.vv     v8, v24, v26, 0                       \n\t"
        "smt.vupack.vv     v10, v25, v27, 0                      \n\t"
        "smt.vupack.vv     v12, v28, v30, 0                      \n\t"
        "smt.vupack.vv     v14, v29, v31, 0                      \n\t"

        // step3. n4m128n4 -> n8m128n2
        "vsetvli          t0, zero, e16, m1, tu, mu             \n\t"
        "smt.vupack.vv     v16, v0, v4, 0                        \n\t"
        "smt.vupack.vv     v18, v1, v5, 0                        \n\t"
        "smt.vupack.vv     v20, v2, v6, 0                        \n\t"
        "smt.vupack.vv     v22, v3, v7, 0                        \n\t"
        "smt.vupack.vv     v24, v8, v12, 0                       \n\t"
        "smt.vupack.vv     v26, v9, v13, 0                       \n\t"
        "smt.vupack.vv     v28, v10, v14, 0                      \n\t"
        "smt.vupack.vv     v30, v11, v15, 0                      \n\t"

        // step4. n8m128n2 -> n16m128
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "smt.vupack.vv     v0, v16, v24, 0                       \n\t"
        "smt.vupack.vv     v2, v17, v25, 0                       \n\t"
        "smt.vupack.vv     v4, v18, v26, 0                       \n\t"
        "smt.vupack.vv     v6, v19, v27, 0                       \n\t"
        "smt.vupack.vv     v8, v20, v28, 0                       \n\t"
        "smt.vupack.vv     v10, v21, v29, 0                      \n\t"
        "smt.vupack.vv     v12, v22, v30, 0                      \n\t"
        "smt.vupack.vv     v14, v23, v31, 0                      \n\t"

        // step5. store n16m128
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vse8.v           v0, (s1)                              \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v8, (s1)                              \n\t"

        :
        : [src] "r"(in), [dst] "r"(out)
        : "cc", "memory", "t0", "a1", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x8_m16n128_ime2(const void * in, void * out) {
    // in and out must be contiguous
    __asm__ volatile(
        "addi                   a1, %[src], 0                 \n\t"
        "addi                   s1, %[dst], 0                 \n\t"

        // step0. load m16n128 -> v0~15
        "vsetvli                t0, zero, e8, m8, tu, mu      \n\t"
        "vle8.v                 v0, (a1)                      \n\t"
        "add                    a1, a1, t0                    \n\t"
        "vle8.v                 v8, (a1)                      \n\t"

        // step1. m16n128 -> m8n128m2
        "vsetvli                t0, zero, e8, m1, tu, mu      \n\t"
        "smt.vpack.vv           v16, v0, v1, 0                \n\t"
        "smt.vpack.vv           v18, v2, v3, 0                \n\t"
        "smt.vpack.vv           v20, v4, v5, 0                \n\t"
        "smt.vpack.vv           v22, v6, v7, 0                \n\t"
        "smt.vpack.vv           v24, v8, v9, 0                \n\t"
        "smt.vpack.vv           v26, v10, v11, 0              \n\t"
        "smt.vpack.vv           v28, v12, v13, 0              \n\t"
        "smt.vpack.vv           v30, v14, v15, 0              \n\t"

        // step2. m8n128m2 -> m4n128m4
        "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
        "smt.vpack.vv           v0, v16, v18, 0               \n\t"
        "smt.vpack.vv           v2, v17, v19, 0               \n\t"
        "smt.vpack.vv           v4, v20, v22, 0               \n\t"
        "smt.vpack.vv           v6, v21, v23, 0               \n\t"
        "smt.vpack.vv           v8, v24, v26, 0               \n\t"
        "smt.vpack.vv           v10, v25, v27, 0              \n\t"
        "smt.vpack.vv           v12, v28, v30, 0              \n\t"
        "smt.vpack.vv           v14, v29, v31, 0              \n\t"

        // step3. m4n128m4 -> m2n128m8
        "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"
        "smt.vpack.vv           v16, v0, v4, 0                \n\t"
        "smt.vpack.vv           v18, v1, v5, 0                \n\t"
        "smt.vpack.vv           v20, v2, v6, 0                \n\t"
        "smt.vpack.vv           v22, v3, v7, 0                \n\t"
        "smt.vpack.vv           v24, v8, v12, 0               \n\t"
        "smt.vpack.vv           v26, v9, v13, 0               \n\t"
        "smt.vpack.vv           v28, v10, v14, 0              \n\t"
        "smt.vpack.vv           v30, v11, v15, 0              \n\t"

        // step4. m2n128m8 -> n128m16
        "vsetvli          t0, zero, e64, m1, tu, mu           \n\t"
        "smt.vpack.vv     v0, v16, v24, 0                     \n\t"
        "smt.vpack.vv     v2, v17, v25, 0                     \n\t"
        "smt.vpack.vv     v4, v18, v26, 0                     \n\t"
        "smt.vpack.vv     v6, v19, v27, 0                     \n\t"
        "smt.vpack.vv     v8, v20, v28, 0                     \n\t"
        "smt.vpack.vv     v10, v21, v29, 0                    \n\t"
        "smt.vpack.vv     v12, v22, v30, 0                    \n\t"
        "smt.vpack.vv     v14, v23, v31, 0                    \n\t"

        // step5. store n128m16
        "vsetvli          t0, zero, e8, m8, tu, mu            \n\t"
        "vse8.v           v0, (s1)                            \n\t"
        "add              s1, s1, t0                          \n\t"
        "vse8.v           v8, (s1)                            \n\t"

        :
        : [src] "r"(in), [dst] "r"(out)
        : "cc", "memory", "t0", "a1", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x8_m8n16m16_ime2(const void * in, void * out, int64_t input_stride0) {
    __asm__ volatile(
        "addi             a2, %[src], 0                         \n\t"
        "addi             s1, %[dst], 0                         \n\t"

        // step0. load m8n2n8m16 -> v0~15
        "addi             t1, %[is0], 0                         \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        // m0
        "vle8.v           v0, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v1, (a1)                              \n\t"
        // m1
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v2, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v3, (a1)                              \n\t"
        // m2
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v4, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v5, (a1)                              \n\t"
        // m3
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v6, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v7, (a1)                              \n\t"
        // m4
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v8, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v9, (a1)                              \n\t"
        // m5
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v10, (a2)                             \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v11, (a1)                             \n\t"
        // m6
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v12, (a2)                             \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v13, (a1)                             \n\t"
        // m7
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v14, (a2)                             \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v15, (a1)                             \n\t"

        // step1. m8n16m16 -> m4n16m32
        "smt.vpack.vv           v16, v0, v2, 1                \n\t"
        "smt.vpack.vv           v18, v1, v3, 1                \n\t"
        "smt.vpack.vv           v20, v4, v6, 1                \n\t"
        "smt.vpack.vv           v22, v5, v7, 1                \n\t"
        "smt.vpack.vv           v24, v8, v10, 1               \n\t"
        "smt.vpack.vv           v26, v9, v11, 1               \n\t"
        "smt.vpack.vv           v28, v12, v14, 1              \n\t"
        "smt.vpack.vv           v30, v13, v15, 1              \n\t"

        // step2. m4n16m32 -> m2n16m64
        "smt.vpack.vv     v0, v16, v20, 2                     \n\t"
        "smt.vpack.vv     v2, v17, v21, 2                     \n\t"
        "smt.vpack.vv     v4, v18, v22, 2                     \n\t"
        "smt.vpack.vv     v6, v19, v23, 2                     \n\t"
        "smt.vpack.vv     v8, v24, v28, 2                     \n\t"
        "smt.vpack.vv     v10, v25, v29, 2                    \n\t"
        "smt.vpack.vv     v12, v26, v30, 2                    \n\t"
        "smt.vpack.vv     v14, v27, v31, 2                    \n\t"

        // step3. m2n16m64 -> n16m128
        "smt.vpack.vv     v16, v0, v8, 3                      \n\t"
        "smt.vpack.vv     v18, v1, v9, 3                      \n\t"
        "smt.vpack.vv     v20, v2, v10, 3                     \n\t"
        "smt.vpack.vv     v22, v3, v11, 3                     \n\t"
        "smt.vpack.vv     v24, v4, v12, 3                     \n\t"
        "smt.vpack.vv     v26, v5, v13, 3                     \n\t"
        "smt.vpack.vv     v28, v6, v14, 3                     \n\t"
        "smt.vpack.vv     v30, v7, v15, 3                     \n\t"

        // step5. store n128m16
        "vsetvli          t0, zero, e8, m8, tu, mu            \n\t"
        "vse8.v           v16, (s1)                            \n\t"
        "add              s1, s1, t0                          \n\t"
        "vse8.v           v24, (s1)                            \n\t"

        :
        : [src] "r"(in), [dst] "r"(out), [is0] "r"(input_stride0)
        : "cc", "memory", "t0", "t1", "s1", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_permute_x32_m16_ime2(const void * in, void * out, int64_t in_size1, int64_t in_stride_0) {
    __asm__ volatile(
        "mv               s1, %[dst]                            \n\t"
        "LOOP%=:                                                \n\t"
        "vsetvli          t0, %[col], e32, m1, tu, mu           \n\t"
        "sub              %[col], %[col], t0                    \n\t"
        "addi             a1, %[src], 0                         \n\t"
        "add              a2, %[src], %[ist0]                   \n\t"
        "add              a3, a2, %[ist0]                       \n\t"
        "add              a4, a3, %[ist0]                       \n\t"

        "sh2add           %[src], t0, %[src]                    \n\t"

        "vle32.v          v0, (a1)                              \n\t"
        "sh2add           a1, %[ist0], a1                       \n\t"
        "vle32.v          v1, (a2)                              \n\t"
        "sh2add           a2, %[ist0], a2                       \n\t"
        "vle32.v          v2, (a3)                              \n\t"
        "sh2add           a3, %[ist0], a3                       \n\t"
        "vle32.v          v3, (a4)                              \n\t"
        "sh2add           a4, %[ist0], a4                       \n\t"

        "vle32.v          v4, (a1)                              \n\t"
        "sh2add           a1, %[ist0], a1                       \n\t"
        "vle32.v          v5, (a2)                              \n\t"
        "sh2add           a2, %[ist0], a2                       \n\t"
        "vle32.v          v6, (a3)                              \n\t"
        "sh2add           a3, %[ist0], a3                       \n\t"
        "vle32.v          v7, (a4)                              \n\t"
        "sh2add           a4, %[ist0], a4                       \n\t"

        "vle32.v          v8, (a1)                              \n\t"
        "sh2add           a1, %[ist0], a1                       \n\t"
        "vle32.v          v9, (a2)                              \n\t"
        "sh2add           a2, %[ist0], a2                       \n\t"
        "vle32.v          v10, (a3)                             \n\t"
        "sh2add           a3, %[ist0], a3                       \n\t"
        "vle32.v          v11, (a4)                             \n\t"
        "sh2add           a4, %[ist0], a4                       \n\t"

        "vle32.v          v12, (a1)                             \n\t"
        "vle32.v          v13, (a2)                             \n\t"
        "vle32.v          v14, (a3)                             \n\t"
        "vle32.v          v15, (a4)                             \n\t"

        //step1
        "smt.vpack.vv     v16, v0, v4, 0                        \n\t"
        "smt.vpack.vv     v18, v1, v5, 0                        \n\t"
        "smt.vpack.vv     v20, v2, v6, 0                        \n\t"
        "smt.vpack.vv     v22, v3, v7, 0                        \n\t"
        "smt.vpack.vv     v24, v8, v12, 0                       \n\t"
        "smt.vpack.vv     v26, v9, v13, 0                       \n\t"
        "smt.vpack.vv     v28, v10, v14, 0                      \n\t"
        "smt.vpack.vv     v30, v11, v15, 0                      \n\t"

        //step2
        "smt.vpack.vv     v0, v16, v20, 0                       \n\t"
        "smt.vpack.vv     v2, v17, v21, 0                       \n\t"
        "smt.vpack.vv     v4, v18, v22, 0                       \n\t"
        "smt.vpack.vv     v6, v19, v23, 0                       \n\t"
        "smt.vpack.vv     v8, v24, v28, 0                       \n\t"
        "smt.vpack.vv     v10, v25, v29, 0                      \n\t"
        "smt.vpack.vv     v12, v26, v30, 0                      \n\t"
        "smt.vpack.vv     v14, v27, v31, 0                      \n\t"
        //step3
        "smt.vpack.vv     v16, v0, v4, 0                        \n\t"
        "smt.vpack.vv     v18, v1, v5, 0                        \n\t"
        "smt.vpack.vv     v20, v2, v6, 0                        \n\t"
        "smt.vpack.vv     v22, v3, v7, 0                        \n\t"
        "smt.vpack.vv     v24, v8, v12, 0                       \n\t"
        "smt.vpack.vv     v26, v9, v13, 0                       \n\t"
        "smt.vpack.vv     v28, v10, v14, 0                      \n\t"
        "smt.vpack.vv     v30, v11, v15, 0                      \n\t"
        //step4
        "smt.vpack.vv     v0, v16, v24, 2                       \n\t"
        "smt.vpack.vv     v2, v17, v25, 2                       \n\t"
        "smt.vpack.vv     v4, v18, v26, 2                       \n\t"
        "smt.vpack.vv     v6, v19, v27, 2                       \n\t"
        "smt.vpack.vv     v8, v20, v28, 2                       \n\t"
        "smt.vpack.vv     v10, v21, v29, 2                      \n\t"
        "smt.vpack.vv     v12, v22, v30, 2                      \n\t"
        "smt.vpack.vv     v14, v23, v31, 2                      \n\t"

        "slli             t3, t0, 4                             \n\t"
        "vsetvli          t0, t3, e32, m8, tu, mu               \n\t"
        "sub              t3, t3, t0                            \n\t"
        "vse32.v          v0, (s1)                              \n\t"
        "sh2add           s1, t0, s1                            \n\t"

        "vsetvli          t0, t3, e32, m8, tu, mu               \n\t"
        "vse32.v          v8, (s1)                              \n\t"
        "sh2add           s1, t0, s1                            \n\t"

        "bnez             %[col], LOOP%=                        \n\t"

        : [col] "+r"(in_size1), [src] "+r"(in)
        : [dst] "r"(out), [ist0] "r"(in_stride_0)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "a4", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x16_m16n64_ime2(const void * in, void * out) {
    // it's like x8 m16n64k2 -> n64m16k2

    __asm__ volatile(
        "addi             a1, %[src], 0                         \n\t"
        "addi             s1, %[dst], 0                         \n\t"

        // step0. load m16n64k2 -> v0~15
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v8, (a1)                              \n\t"

        // step1. m16n64k2 -> m8n64m2k2
        "vsetvli          t0, zero, e16, m1, tu, mu              \n\t"
        "smt.vpack.vv     v16, v0, v1, 0                         \n\t"
        "smt.vpack.vv     v18, v2, v3, 0                         \n\t"
        "smt.vpack.vv     v20, v4, v5, 0                         \n\t"
        "smt.vpack.vv     v22, v6, v7, 0                         \n\t"
        "smt.vpack.vv     v24, v8, v9, 0                         \n\t"
        "smt.vpack.vv     v26, v10, v11, 0                       \n\t"
        "smt.vpack.vv     v28, v12, v13, 0                       \n\t"
        "smt.vpack.vv     v30, v14, v15, 0                       \n\t"

        // step2. m8n64m2k2 -> m4n64m4k2
        "vsetvli          t0, zero, e32, m1, tu, mu              \n\t"
        "smt.vpack.vv     v0, v16, v18, 0                        \n\t"
        "smt.vpack.vv     v2, v17, v19, 0                        \n\t"
        "smt.vpack.vv     v4, v20, v22, 0                        \n\t"
        "smt.vpack.vv     v6, v21, v23, 0                        \n\t"
        "smt.vpack.vv     v8, v24, v26, 0                        \n\t"
        "smt.vpack.vv     v10, v25, v27, 0                       \n\t"
        "smt.vpack.vv     v12, v28, v30, 0                       \n\t"
        "smt.vpack.vv     v14, v29, v31, 0                       \n\t"

        // step3. m4n64m4k2 -> m2n64m8k2
        "vsetvli          t0, zero, e64, m1, tu, mu              \n\t"
        "smt.vpack.vv     v16, v0, v4,  0                        \n\t"
        "smt.vpack.vv     v18, v1, v5,  0                        \n\t"
        "smt.vpack.vv     v20, v2, v6,  0                        \n\t"
        "smt.vpack.vv     v22, v3, v7,  0                        \n\t"
        "smt.vpack.vv     v24, v8, v12, 0                        \n\t"
        "smt.vpack.vv     v26, v9, v13, 0                        \n\t"
        "smt.vpack.vv     v28, v10, v14, 0                       \n\t"
        "smt.vpack.vv     v30, v11, v15, 0                       \n\t"

        // step4. m2n64m8k2 -> n64m16k2
        "vsetvli          t0, zero, e8, m1, tu, mu               \n\t"
        "smt.vpack.vv     v0, v16, v24, 1                        \n\t"
        "smt.vpack.vv     v2, v17, v25, 1                        \n\t"
        "smt.vpack.vv     v4, v18, v26, 1                        \n\t"
        "smt.vpack.vv     v6, v19, v27, 1                        \n\t"
        "smt.vpack.vv     v8, v20, v28, 1                        \n\t"
        "smt.vpack.vv     v10, v21, v29, 1                       \n\t"
        "smt.vpack.vv     v12, v22, v30, 1                       \n\t"
        "smt.vpack.vv     v14, v23, v31, 1                       \n\t"

        // step5. store n64m16k2
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vse8.v           v0, (s1)                              \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v8, (s1)                              \n\t"

        :
        : [src] "r"(in), [dst] "r"(out)
        : "cc", "memory", "t0", "a1", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x8_m4n16k32_ime2(const void * in, void * out, int64_t input_stride0) {
    __asm__ volatile(
        "addi             a2, %[src], 0                         \n\t"
        "addi             s1, %[dst], 0                         \n\t"

        // step0. load m4n16k32 -> v0~15
        "addi             t1, %[input_stride0], 0               \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        // m0
        "vle8.v           v0, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v1, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v2, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v3, (a1)                              \n\t"
        // m1
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v4, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v5, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v6, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v7, (a1)                              \n\t"
        // m2
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v8, (a2)                              \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v9, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v10, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v11, (a1)                             \n\t"
        // m3
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v12, (a2)                             \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v13, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v14, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v15, (a1)                             \n\t"

        // step1. m4n16k32 -> m2n16k64
        "smt.vpack.vv     v16, v0, v4,  2                        \n\t"
        "smt.vpack.vv     v18, v1, v5,  2                        \n\t"
        "smt.vpack.vv     v20, v2, v6,  2                        \n\t"
        "smt.vpack.vv     v22, v3, v7,  2                        \n\t"
        "smt.vpack.vv     v24, v8, v12, 2                        \n\t"
        "smt.vpack.vv     v26, v9, v13, 2                        \n\t"
        "smt.vpack.vv     v28, v10, v14, 2                       \n\t"
        "smt.vpack.vv     v30, v11, v15, 2                       \n\t"

        // step2. m2n16k64 -> n16k128
        "smt.vpack.vv     v0, v16, v24, 3                        \n\t"
        "smt.vpack.vv     v2, v17, v25, 3                        \n\t"
        "smt.vpack.vv     v4, v18, v26, 3                        \n\t"
        "smt.vpack.vv     v6, v19, v27, 3                        \n\t"
        "smt.vpack.vv     v8, v20, v28, 3                        \n\t"
        "smt.vpack.vv     v10, v21, v29, 3                       \n\t"
        "smt.vpack.vv     v12, v22, v30, 3                       \n\t"
        "smt.vpack.vv     v14, v23, v31, 3                       \n\t"

        // step3. store n16k128
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vse8.v           v0, (s1)                              \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v8, (s1)                              \n\t"

        :
        : [src] "r"(in), [dst] "r"(out), [input_stride0] "r"(input_stride0)
        : "cc", "memory", "t0", "t1", "a1", "a2", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x8_m2n16k64_ime2(const void * in, void * out, int64_t input_stride0) {
    __asm__ volatile(
        "addi             a2, %[src], 0                         \n\t"
        "addi             s1, %[dst], 0                         \n\t"

        // step0. load m2n16k64 -> v0~15
        "addi             t1, %[input_stride0], 0               \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        // m0
        "vle8.v           v16, (a2)                             \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v17, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v18, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v19, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v20, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v21, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v22, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v23, (a1)                             \n\t"
        // m1
        "add              a2, a2, t1                            \n\t"
        "vle8.v           v24, (a2)                             \n\t"
        "add              a1, a2, t0                            \n\t"
        "vle8.v           v25, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v26, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v27, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v28, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v29, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v30, (a1)                             \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v31, (a1)                             \n\t"

        // step1. m2n16k64 -> n16k128
        "smt.vpack.vv     v0, v16, v24, 3                        \n\t"
        "smt.vpack.vv     v2, v17, v25, 3                        \n\t"
        "smt.vpack.vv     v4, v18, v26, 3                        \n\t"
        "smt.vpack.vv     v6, v19, v27, 3                        \n\t"
        "smt.vpack.vv     v8, v20, v28, 3                        \n\t"
        "smt.vpack.vv     v10, v21, v29, 3                       \n\t"
        "smt.vpack.vv     v12, v22, v30, 3                       \n\t"
        "smt.vpack.vv     v14, v23, v31, 3                       \n\t"

        // step3. store n16k128
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vse8.v           v0, (s1)                              \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v8, (s1)                              \n\t"

        :
        : [src] "r"(in), [dst] "r"(out), [input_stride0] "r"(input_stride0)
        : "cc", "memory", "t0", "t1", "a1", "a2", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x32_m16n32_ime2(const void * in, void * out) {
    // it's like x8 m16n32k4 -> n32m16k4

    __asm__ volatile(
        "addi             a1, %[src], 0                         \n\t"
        "addi             s1, %[dst], 0                         \n\t"

        // step0. load m16n32k4 -> v0~15
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v8, (a1)                              \n\t"

        // step1. m16n32k4 -> m8n32m2k4
        "vsetvli          t0, zero, e32, m1, tu, mu              \n\t"
        "smt.vpack.vv     v16, v0, v1, 0                         \n\t"
        "smt.vpack.vv     v18, v2, v3, 0                         \n\t"
        "smt.vpack.vv     v20, v4, v5, 0                         \n\t"
        "smt.vpack.vv     v22, v6, v7, 0                         \n\t"
        "smt.vpack.vv     v24, v8, v9, 0                         \n\t"
        "smt.vpack.vv     v26, v10, v11, 0                       \n\t"
        "smt.vpack.vv     v28, v12, v13, 0                       \n\t"
        "smt.vpack.vv     v30, v14, v15, 0                       \n\t"

        // step2. m8n32m2k4 -> m4n32m4k4
        "vsetvli          t0, zero, e64, m1, tu, mu             \n\t"
        "smt.vpack.vv     v0, v16, v18, 0                       \n\t"
        "smt.vpack.vv     v2, v17, v19, 0                       \n\t"
        "smt.vpack.vv     v4, v20, v22, 0                       \n\t"
        "smt.vpack.vv     v6, v21, v23, 0                       \n\t"
        "smt.vpack.vv     v8, v24, v26, 0                       \n\t"
        "smt.vpack.vv     v10, v25, v27, 0                      \n\t"
        "smt.vpack.vv     v12, v28, v30, 0                      \n\t"
        "smt.vpack.vv     v14, v29, v31, 0                      \n\t"

        // step3. m4n32m4k4 -> m2n32m8k4
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "smt.vpack.vv     v16, v0, v4,  1                       \n\t"
        "smt.vpack.vv     v18, v1, v5,  1                       \n\t"
        "smt.vpack.vv     v20, v2, v6,  1                       \n\t"
        "smt.vpack.vv     v22, v3, v7,  1                       \n\t"
        "smt.vpack.vv     v24, v8, v12, 1                       \n\t"
        "smt.vpack.vv     v26, v9, v13, 1                       \n\t"
        "smt.vpack.vv     v28, v10, v14, 1                      \n\t"
        "smt.vpack.vv     v30, v11, v15, 1                      \n\t"

        // step4. m2n32m8k4 -> n32m16k4
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "smt.vpack.vv     v0, v16, v24, 2                       \n\t"
        "smt.vpack.vv     v2, v17, v25, 2                       \n\t"
        "smt.vpack.vv     v4, v18, v26, 2                       \n\t"
        "smt.vpack.vv     v6, v19, v27, 2                       \n\t"
        "smt.vpack.vv     v8, v20, v28, 2                       \n\t"
        "smt.vpack.vv     v10, v21, v29, 2                      \n\t"
        "smt.vpack.vv     v12, v22, v30, 2                      \n\t"
        "smt.vpack.vv     v14, v23, v31, 2                      \n\t"

        // step5. store n16m32k4
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vse8.v           v0, (s1)                              \n\t"
        "add              s1, s1, t0                            \n\t"
        "vse8.v           v8, (s1)                              \n\t"

        :
        : [src] "r"(in), [dst] "r"(out)
        : "cc", "memory", "t0", "t1", "a1", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x32_m32n16_ime2(const void * in, void * out, int64_t out_stride0) {
    // it's like x8 m32n16k4 -> n16m32k4

    __asm__ volatile(
        "addi             a1, %[src], 0                         \n\t"
        "addi             s1, %[dst], 0                         \n\t"

        // step0. load m32n16k4 -> v0~15
        "vsetvli          t0, zero, e8, m8, tu, mu              \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v8, (a1)                              \n\t"

        // step1. m32n16k4 -> n2m32n8k4
        "vsetvli          t0, zero, e8, m1, tu, mu                \n\t"
        "smt.vupack.vv     v16, v0, v1, 2                         \n\t"
        "smt.vupack.vv     v18, v2, v3, 2                         \n\t"
        "smt.vupack.vv     v20, v4, v5, 2                         \n\t"
        "smt.vupack.vv     v22, v6, v7, 2                         \n\t"
        "smt.vupack.vv     v24, v8, v9, 2                         \n\t"
        "smt.vupack.vv     v26, v10, v11, 2                       \n\t"
        "smt.vupack.vv     v28, v12, v13, 2                       \n\t"
        "smt.vupack.vv     v30, v14, v15, 2                       \n\t"

        // step2. n2m32n8k4 -> n4m32n4k4
        "vsetvli          t0, zero, e8, m1, tu, mu               \n\t"
        "smt.vupack.vv     v0, v16, v18, 1                       \n\t"
        "smt.vupack.vv     v2, v17, v19, 1                       \n\t"
        "smt.vupack.vv     v4, v20, v22, 1                       \n\t"
        "smt.vupack.vv     v6, v21, v23, 1                       \n\t"
        "smt.vupack.vv     v8, v24, v26, 1                       \n\t"
        "smt.vupack.vv     v10, v25, v27, 1                      \n\t"
        "smt.vupack.vv     v12, v28, v30, 1                      \n\t"
        "smt.vupack.vv     v14, v29, v31, 1                      \n\t"

        // step3. n4m32n4k4 -> n8m32n2k4
        "vsetvli          t0, zero, e64, m1, tu, mu              \n\t"
        "smt.vupack.vv     v16, v0, v4,  0                       \n\t"
        "smt.vupack.vv     v18, v1, v5,  0                       \n\t"
        "smt.vupack.vv     v20, v2, v6,  0                       \n\t"
        "smt.vupack.vv     v22, v3, v7,  0                       \n\t"
        "smt.vupack.vv     v24, v8, v12, 0                       \n\t"
        "smt.vupack.vv     v26, v9, v13, 0                       \n\t"
        "smt.vupack.vv     v28, v10, v14, 0                      \n\t"
        "smt.vupack.vv     v30, v11, v15, 0                      \n\t"

        // step4. n8m32n2k4 -> n16m32k4
        "vsetvli          t0, zero, e32, m1, tu, mu              \n\t"
        "smt.vupack.vv     v0, v16, v24, 0                       \n\t"
        "smt.vupack.vv     v2, v17, v25, 0                       \n\t"
        "smt.vupack.vv     v4, v18, v26, 0                       \n\t"
        "smt.vupack.vv     v6, v19, v27, 0                       \n\t"
        "smt.vupack.vv     v8, v20, v28, 0                       \n\t"
        "smt.vupack.vv     v10, v21, v29, 0                      \n\t"
        "smt.vupack.vv     v12, v22, v30, 0                      \n\t"
        "smt.vupack.vv     v14, v23, v31, 0                      \n\t"

        // step5. store n16m32k4
        "vsetvli          t0, zero, e8, m1, tu, mu              \n\t"
        "addi             t1, %[out_stride0], 0                 \n\t"
        "vse8.v           v0, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v1, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v2, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v3, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v4, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v5, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v6, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v7, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v8, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v9, (s1)                              \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v10, (s1)                             \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v11, (s1)                             \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v12, (s1)                             \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v13, (s1)                             \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v14, (s1)                             \n\t"
        "add              s1, s1, t1                            \n\t"
        "vse8.v           v15, (s1)                             \n\t"

        :
        : [src] "r"(in), [dst] "r"(out), [out_stride0] "r"(out_stride0)
        : "cc", "memory", "t0", "t1", "a1", "s1");
}

SPINE_FORCE_INLINE void _spe_permute_x8_m4n224_ime2(const void * in, void * out) {
    __asm__ volatile(
        "addi             s1, %[dst], 0                         \n\t"
        "addi             a1, %[src], 0                         \n\t"
        "addi             a2, %[src], 224                       \n\t"
        "addi             a3, a2, 224                           \n\t"
        "addi             a4, a3, 224                           \n\t"

        /* block0: 128 cols, load with m1 and store 512B with m4 */
        "li               t1, 128                               \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu                \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v2, (a2)                              \n\t"
        "add              a2, a2, t0                            \n\t"
        "vle8.v           v4, (a3)                              \n\t"
        "add              a3, a3, t0                            \n\t"
        "vle8.v           v6, (a4)                              \n\t"
        "add              a4, a4, t0                            \n\t"
        "smt.vpack.vv     v8, v0, v4, 0                         \n\t"
        "smt.vpack.vv     v10, v2, v6, 0                        \n\t"
        "smt.vpack.vv     v16, v8, v10, 0                       \n\t"
        "smt.vpack.vv     v18, v9, v11, 0                       \n\t"
        "li               t1, 512                               \n\t"
        "vsetvli          t0, t1, e8, m4, tu, mu                \n\t"
        "vse8.v           v16, (s1)                             \n\t"
        "addi             s1, s1, 512                           \n\t"

        /* block1: 96 cols tail, load with m1 and store 384B with m4 */
        "li               t1, 96                                \n\t"
        "vsetvli          t0, t1, e8, m1, tu, mu                \n\t"
        "vle8.v           v0, (a1)                              \n\t"
        "add              a1, a1, t0                            \n\t"
        "vle8.v           v2, (a2)                              \n\t"
        "add              a2, a2, t0                            \n\t"
        "vle8.v           v4, (a3)                              \n\t"
        "add              a3, a3, t0                            \n\t"
        "vle8.v           v6, (a4)                              \n\t"
        "add              a4, a4, t0                            \n\t"
        "smt.vpack.vv     v8, v0, v4, 0                         \n\t"
        "smt.vpack.vv     v10, v2, v6, 0                        \n\t"
        "smt.vpack.vv     v16, v8, v10, 0                       \n\t"
        "smt.vpack.vv     v18, v9, v11, 0                       \n\t"
        "li               t1, 384                               \n\t"
        "vsetvli          t0, t1, e8, m4, tu, mu                \n\t"
        "vse8.v           v16, (s1)                             \n\t"

        :
        : [src] "r"(in), [dst] "r"(out)
        : "cc", "t0", "t1", "a1", "a2", "a3", "a4", "s1");
}

}  // namespace mlir::speir::spekernel::ime2
