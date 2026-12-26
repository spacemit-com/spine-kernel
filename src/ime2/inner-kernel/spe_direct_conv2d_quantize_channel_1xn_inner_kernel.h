// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel::ime2 {

struct SpeDirectConv1xnArgs {
    void *          c;           // offset 0
    int64_t         c_stride;    // offset 8
    const float *   scale;       // offset 16
    const float *   bias;        // offset 24 (nullable)
    const int32_t * col_sum;     // offset 32 (nullable)
    size_t          m_remain;    // offset 40 (1..16)
    size_t          n_remain;    // offset 48 (1..32)
    int32_t         min_i;       // offset 56
    int32_t         max_i;       // offset 60
    int32_t         zero_point;  // offset 64
};

static_assert(offsetof(SpeDirectConv1xnArgs, c) == 0);
static_assert(offsetof(SpeDirectConv1xnArgs, c_stride) == 8);
static_assert(offsetof(SpeDirectConv1xnArgs, scale) == 16);
static_assert(offsetof(SpeDirectConv1xnArgs, bias) == 24);
static_assert(offsetof(SpeDirectConv1xnArgs, col_sum) == 32);
static_assert(offsetof(SpeDirectConv1xnArgs, m_remain) == 40);
static_assert(offsetof(SpeDirectConv1xnArgs, n_remain) == 48);
static_assert(offsetof(SpeDirectConv1xnArgs, min_i) == 56);
static_assert(offsetof(SpeDirectConv1xnArgs, max_i) == 60);
static_assert(offsetof(SpeDirectConv1xnArgs, zero_point) == 64);

// Fixed 1x3/5/7/11, stride one. The assembler emits 3, 4+1, 4+3 or 4+4+3
// taps per KC with no width loop or runtime tail dispatch. Each additional
// group advances the activation window by 4 rows (64 bytes). The next MC
// tile is enough for all lookahead, including the third group of 1x11.
template <typename OutType, size_t KW>
inline void spe_direct_conv2d_quantize_channel_m16n32k16_1xn_kernel(  //
    const void *    a_ptr,
    const void *    w_ptr,
    void *          c_ptr,
    size_t          m_remain,
    size_t          n_remain,
    size_t          kc,
    int64_t         a_tile_stride,
    int64_t         c_stride,
    const float *   scale_ptr,
    const float *   bias_ptr,
    const int32_t * col_sum_ptr,
    float           min_f,
    float           max_f,
    int32_t         min_i,
    int32_t         max_i,
    int32_t         zero_point) {
    static_assert(KW == 3 || KW == 5 || KW == 7 || KW == 11);
    const int8_t *               a_base = reinterpret_cast<const int8_t *>(a_ptr);
    const int8_t *               b      = reinterpret_cast<const int8_t *>(w_ptr);
    SpeDirectConv1xnArgs         args{ c_ptr,    c_stride, scale_ptr, bias_ptr, col_sum_ptr,
                               m_remain, n_remain, min_i,     max_i,    zero_point };
    const SpeDirectConv1xnArgs * ctx = &args;

#define SPE_1XN_DOT_PREFETCH(OP)                                                                        \
    OP "        v16, v0, v8, i8              \n\t" OP                                                   \
       "        v24, v2, v8, i8              \n\t"                                                      \
       "vle8.v     v10, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v18, v0, v9, i8              \n\t" OP \
       "        v26, v2, v9, i8              \n\t"                                                      \
       "vle8.v     v11, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t"                                                   \
       "vle8.v     v8, (%[b])                   \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v20, v0, v10, i8             \n\t" OP \
       "        v28, v2, v10, i8             \n\t"                                                      \
       "vle8.v     v9, (%[b])                   \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v22, v0, v11, i8             \n\t" OP \
       "        v30, v2, v11, i8             \n\t"

#define SPE_1XN_DOT_FINAL(OP)                                                                           \
    OP "        v16, v0, v8, i8              \n\t" OP                                                   \
       "        v24, v2, v8, i8              \n\t"                                                      \
       "vle8.v     v10, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v18, v0, v9, i8              \n\t" OP \
       "        v26, v2, v9, i8              \n\t"                                                      \
       "vle8.v     v11, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v20, v0, v10, i8             \n\t" OP \
       "        v28, v2, v10, i8             \n\t" OP "        v22, v0, v11, i8             \n\t" OP    \
       "        v30, v2, v11, i8             \n\t"

#define SPE_1XN_SHIFT                                \
    "vslidedown.vx v0, v0, t3                  \n\t" \
    "vslideup.vx   v0, v1, t3                  \n\t" \
    "vslidedown.vx v1, v1, t3                  \n\t" \
    "vslideup.vx   v1, v3, t3                  \n\t" \
    "vmv.v.v       v2, v1                      \n\t"

#define SPE_1XN_FOUR                    \
    SPE_1XN_DOT_PREFETCH("smt.vmadot")  \
    SPE_1XN_DOT_PREFETCH("smt.vmadot1") \
    SPE_1XN_DOT_PREFETCH("smt.vmadot2") \
    SPE_1XN_DOT_PREFETCH("smt.vmadot3")

#define SPE_1XN_COMMON_BODY \
    "ld         t1, 32(%[ctx])                 \n\t" /* col_sum */              \
    "beqz       t1, ZERO_INIT%=                \n\t"                            \
    "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"                            \
    "vle32.v    v0, (t1)                       \n\t"                            \
    "smt.vpack.vv v2, v0, v0, 2                \n\t"                            \
    "smt.vpack.vv v4, v2, v2, 3                \n\t"                            \
    "smt.vpack.vv v6, v3, v3, 3                \n\t"                            \
    "vmv.v.v    v16, v4                        \n\t"                            \
    "vmv.v.v    v17, v4                        \n\t"                            \
    "vmv.v.v    v24, v4                        \n\t"                            \
    "vmv.v.v    v25, v4                        \n\t"                            \
    "vmv.v.v    v18, v5                        \n\t"                            \
    "vmv.v.v    v19, v5                        \n\t"                            \
    "vmv.v.v    v26, v5                        \n\t"                            \
    "vmv.v.v    v27, v5                        \n\t"                            \
    "vmv.v.v    v20, v6                        \n\t"                            \
    "vmv.v.v    v21, v6                        \n\t"                            \
    "vmv.v.v    v28, v6                        \n\t"                            \
    "vmv.v.v    v29, v6                        \n\t"                            \
    "vmv.v.v    v22, v7                        \n\t"                            \
    "vmv.v.v    v23, v7                        \n\t"                            \
    "vmv.v.v    v30, v7                        \n\t"                            \
    "vmv.v.v    v31, v7                        \n\t"                            \
    "j          DONE_INIT%=                    \n\t"                            \
                                                                                \
    "ZERO_INIT%=:                              \n\t"                            \
    "vsetvli    t0, zero, e32, m2, ta, ma      \n\t"                            \
    "vmv.v.i    v16, 0                         \n\t"                            \
    "vmv.v.i    v18, 0                         \n\t"                            \
    "vmv.v.i    v20, 0                         \n\t"                            \
    "vmv.v.i    v22, 0                         \n\t"                            \
    "vmv.v.i    v24, 0                         \n\t"                            \
    "vmv.v.i    v26, 0                         \n\t"                            \
    "vmv.v.i    v28, 0                         \n\t"                            \
    "vmv.v.i    v30, 0                         \n\t"                            \
                                                                                \
    "DONE_INIT%=:                              \n\t"                            \
    "beqz       %[kc], COMPUTE_DONE%=          \n\t"                            \
    "vsetvli    t0, zero, e8, m1, ta, ma       \n\t"                            \
    "li         t3, 64                         \n\t"                            \
                                                                                \
    "K_LOOP%=:                                 \n\t"                            \
    "add        t2, %[a_base], %[a_ts]         \n\t"                            \
    "vle8.v     v0, (%[a_base])                \n\t"                            \
    "addi       t1, %[a_base], 128             \n\t"                            \
    "vle8.v     v1, (t1)                       \n\t"                            \
    "vle8.v     v8, (%[b])                     \n\t"                            \
    "addi       %[b], %[b], 128                \n\t"                            \
    "vle8.v     v9, (%[b])                     \n\t"                            \
    "addi       %[b], %[b], 128                \n\t"                            \
    "vmv.v.v    v2, v1                         \n\t"                            \
    "vle8.v     v3, (t2)                       \n\t"                            \
    ".if        %c[kw] > 3                     \n\t"                            \
    SPE_1XN_FOUR                                                                \
    SPE_1XN_SHIFT                                                               \
    ".endif                                    \n\t"                            \
    ".if        %c[kw] == 5                    \n\t"                            \
    SPE_1XN_DOT_FINAL("smt.vmadot")                                             \
    ".else                                     \n\t"                            \
    ".if        %c[kw] >= 7                    \n\t"                            \
    "addi       t1, t2, 64                     \n\t"                            \
    "vle8.v     v3, (t1)                       \n\t"                            \
    ".endif                                    \n\t"                            \
    ".if        %c[kw] == 11                   \n\t"                            \
    SPE_1XN_FOUR                                                                \
    SPE_1XN_SHIFT                                                               \
    "addi       t1, t2, 128                    \n\t"                            \
    "vle8.v     v3, (t1)                       \n\t"                            \
    ".endif                                    \n\t"                            \
    SPE_1XN_DOT_PREFETCH("smt.vmadot")                                          \
    SPE_1XN_DOT_PREFETCH("smt.vmadot1")                                         \
    SPE_1XN_DOT_FINAL("smt.vmadot2")                                            \
    ".endif                                    \n\t"                            \
    "addi       %[a_base], %[a_base], 256      \n\t"                            \
    "addi       %[kc], %[kc], -1               \n\t"                            \
    "bnez       %[kc], K_LOOP%=                \n\t"                            \
                                                                                \
    "COMPUTE_DONE%=:                           \n\t"                            \
    /* int32 accumulators -> fp32, apply per-channel scale and optional bias */ \
    "vsetvli    t0, zero, e32, m1, tu, mu      \n\t"                            \
    "ld         t1, 16(%[ctx])                 \n\t" /* scale */                \
    "vfcvt.f.x.v v16, v16                      \n\t"                            \
    "vfcvt.f.x.v v17, v17                      \n\t"                            \
    "vfcvt.f.x.v v18, v18                      \n\t"                            \
    "vfcvt.f.x.v v19, v19                      \n\t"                            \
    "vfcvt.f.x.v v20, v20                      \n\t"                            \
    "vfcvt.f.x.v v21, v21                      \n\t"                            \
    "vfcvt.f.x.v v22, v22                      \n\t"                            \
    "vfcvt.f.x.v v23, v23                      \n\t"                            \
    "vfcvt.f.x.v v24, v24                      \n\t"                            \
    "vfcvt.f.x.v v25, v25                      \n\t"                            \
    "vle32.v     v0, (t1)                      \n\t"                            \
    "vfcvt.f.x.v v26, v26                      \n\t"                            \
    "vfcvt.f.x.v v27, v27                      \n\t"                            \
    "vfcvt.f.x.v v28, v28                      \n\t"                            \
    "vfcvt.f.x.v v29, v29                      \n\t"                            \
    "vfcvt.f.x.v v30, v30                      \n\t"                            \
    "vfcvt.f.x.v v31, v31                      \n\t"                            \
                                                                                \
    "smt.vpack.vv v2, v0, v0, 2                \n\t"                            \
    "smt.vpack.vv v4, v2, v2, 3                \n\t"                            \
    "smt.vpack.vv v6, v3, v3, 3                \n\t"                            \
    "vfmul.vv    v16, v4, v16                  \n\t"                            \
    "vfmul.vv    v17, v4, v17                  \n\t"                            \
    "vfmul.vv    v24, v4, v24                  \n\t"                            \
    "vfmul.vv    v25, v4, v25                  \n\t"                            \
    "vfmul.vv    v18, v5, v18                  \n\t"                            \
    "vfmul.vv    v19, v5, v19                  \n\t"                            \
    "vfmul.vv    v26, v5, v26                  \n\t"                            \
    "vfmul.vv    v27, v5, v27                  \n\t"                            \
    "vfmul.vv    v20, v6, v20                  \n\t"                            \
    "vfmul.vv    v21, v6, v21                  \n\t"                            \
    "vfmul.vv    v28, v6, v28                  \n\t"                            \
    "vfmul.vv    v29, v6, v29                  \n\t"                            \
    "vfmul.vv    v22, v7, v22                  \n\t"                            \
    "vfmul.vv    v23, v7, v23                  \n\t"                            \
    "vfmul.vv    v30, v7, v30                  \n\t"                            \
    "vfmul.vv    v31, v7, v31                  \n\t"                            \
                                                                                \
    "ld          t1, 24(%[ctx])                \n\t" /* bias */                 \
    "beqz        t1, BIAS_DONE%=               \n\t"                            \
    "vle32.v     v0, (t1)                      \n\t"                            \
    "smt.vpack.vv v2, v0, v0, 2                \n\t"                            \
    "smt.vpack.vv v4, v2, v2, 3                \n\t"                            \
    "smt.vpack.vv v6, v3, v3, 3                \n\t"                            \
    "vfadd.vv    v16, v4, v16                  \n\t"                            \
    "vfadd.vv    v17, v4, v17                  \n\t"                            \
    "vfadd.vv    v24, v4, v24                  \n\t"                            \
    "vfadd.vv    v25, v4, v25                  \n\t"                            \
    "vfadd.vv    v18, v5, v18                  \n\t"                            \
    "vfadd.vv    v19, v5, v19                  \n\t"                            \
    "vfadd.vv    v26, v5, v26                  \n\t"                            \
    "vfadd.vv    v27, v5, v27                  \n\t"                            \
    "vfadd.vv    v20, v6, v20                  \n\t"                            \
    "vfadd.vv    v21, v6, v21                  \n\t"                            \
    "vfadd.vv    v28, v6, v28                  \n\t"                            \
    "vfadd.vv    v29, v6, v29                  \n\t"                            \
    "vfadd.vv    v22, v7, v22                  \n\t"                            \
    "vfadd.vv    v23, v7, v23                  \n\t"                            \
    "vfadd.vv    v30, v7, v30                  \n\t"                            \
    "vfadd.vv    v31, v7, v31                  \n\t"                            \
                                                                                \
    "BIAS_DONE%=:                              \n\t"                            \
    /* Repack 2 x 4 8x8 tiles to 16 row vectors of N32 fp32 values */           \
    "vsetvli    t0, zero, e32, m1, tu, mu      \n\t"                            \
    "smt.vpack.vv v0, v16, v18, 2              \n\t"                            \
    "smt.vpack.vv v2, v20, v22, 2              \n\t"                            \
    "smt.vpack.vv v4, v17, v19, 2              \n\t"                            \
    "smt.vpack.vv v6, v21, v23, 2              \n\t"                            \
    "smt.vpack.vv v8, v24, v26, 2              \n\t"                            \
    "smt.vpack.vv v10, v28, v30, 2             \n\t"                            \
    "smt.vpack.vv v12, v25, v27, 2             \n\t"                            \
    "smt.vpack.vv v14, v29, v31, 2             \n\t"                            \
    "smt.vpack.vv v16, v0, v2, 3               \n\t"                            \
    "smt.vpack.vv v18, v1, v3, 3               \n\t"                            \
    "smt.vpack.vv v20, v4, v6, 3               \n\t"                            \
    "smt.vpack.vv v22, v5, v7, 3               \n\t"                            \
    "smt.vpack.vv v24, v8, v10, 3              \n\t"                            \
    "smt.vpack.vv v26, v9, v11, 3              \n\t"                            \
    "smt.vpack.vv v28, v12, v14, 3             \n\t"                            \
    "smt.vpack.vv v30, v13, v15, 3             \n\t"

#define SPE_1XN_STORE_ROWS(VSE_OP)                          \
    "ld         t1, 0(%[ctx])                  \n\t"        \
    "ld         t2, 40(%[ctx])                 \n\t"        \
    "ld         t3, 8(%[ctx])                  \n\t" VSE_OP \
    "    v16, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v17, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v18, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v19, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v20, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v21, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v22, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v23, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v24, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v25, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v26, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v27, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v28, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v29, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v30, (t1)                      \n\t"               \
    "addi       t2, t2, -1                     \n\t"        \
    "beqz       t2, STORE_DONE%=               \n\t"        \
    "add        t1, t1, t3                     \n\t" VSE_OP \
    "    v31, (t1)                      \n\t"               \
    "STORE_DONE%=:                             \n\t"

    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(
            SPE_1XN_COMMON_BODY
            "vsetvli    t0, zero, e32, m8, tu, mu      \n\t"
            "vfmax.vf   v16, v16, %[min_f]             \n\t"
            "vfmax.vf   v24, v24, %[min_f]             \n\t"
            "vfmin.vf   v16, v16, %[max_f]             \n\t"
            "vfmin.vf   v24, v24, %[max_f]             \n\t"
            "ld         t2, 40(%[ctx])                 \n\t" /* m_remain */
            "ld         t4, 48(%[ctx])                 \n\t" /* n_remain */
            "beqz       t2, STORE_DONE%=               \n\t"
            "beqz       t4, STORE_DONE%=               \n\t"
            "vsetvli    t0, t4, e32, m1, tu, mu        \n\t" SPE_1XN_STORE_ROWS("vse32.v")
            : [a_base] "+&r"(a_base), [b] "+&r"(b), [kc] "+&r"(kc)
            : [kw] "i"(KW), [a_ts] "r"(a_tile_stride), [ctx] "r"(ctx), [min_f] "f"(min_f), [max_f] "f"(max_f)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
              "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    } else if constexpr (std::is_same_v<OutType, _spe_fp16_>) {
        __asm__ volatile(
            SPE_1XN_COMMON_BODY
            "vsetvli      t0, zero, e32, m8, tu, mu      \n\t"
            "vfmax.vf     v16, v16, %[min_f]             \n\t"
            "vfmax.vf     v24, v24, %[min_f]             \n\t"
            "vfmin.vf     v16, v16, %[max_f]             \n\t"
            "vfmin.vf     v24, v24, %[max_f]             \n\t"
            "vsetvli      t0, zero, e16, mf2, tu, mu     \n\t"
            "vfncvt.f.f.w v16, v16                       \n\t"
            "vfncvt.f.f.w v17, v17                       \n\t"
            "vfncvt.f.f.w v18, v18                       \n\t"
            "vfncvt.f.f.w v19, v19                       \n\t"
            "vfncvt.f.f.w v20, v20                       \n\t"
            "vfncvt.f.f.w v21, v21                       \n\t"
            "vfncvt.f.f.w v22, v22                       \n\t"
            "vfncvt.f.f.w v23, v23                       \n\t"
            "vfncvt.f.f.w v24, v24                       \n\t"
            "vfncvt.f.f.w v25, v25                       \n\t"
            "vfncvt.f.f.w v26, v26                       \n\t"
            "vfncvt.f.f.w v27, v27                       \n\t"
            "vfncvt.f.f.w v28, v28                       \n\t"
            "vfncvt.f.f.w v29, v29                       \n\t"
            "vfncvt.f.f.w v30, v30                       \n\t"
            "vfncvt.f.f.w v31, v31                       \n\t"
            "ld           t2, 40(%[ctx])                 \n\t" /* m_remain */
            "ld           t4, 48(%[ctx])                 \n\t" /* n_remain */
            "beqz         t2, STORE_DONE%=               \n\t"
            "beqz         t4, STORE_DONE%=               \n\t"
            "vsetvli      t0, t4, e16, mf2, tu, mu       \n\t" SPE_1XN_STORE_ROWS("vse16.v")
            : [a_base] "+&r"(a_base), [b] "+&r"(b), [kc] "+&r"(kc)
            : [kw] "i"(KW), [a_ts] "r"(a_tile_stride), [ctx] "r"(ctx), [min_f] "f"(min_f), [max_f] "f"(max_f)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
              "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    } else {
        __asm__ volatile(SPE_1XN_COMMON_BODY
                         "lw         t3, 64(%[ctx])                 \n\t" /* zero_point */
                         "lw         t4, 56(%[ctx])                 \n\t" /* min_i */
                         "lw         t5, 60(%[ctx])                 \n\t" /* max_i */
                         "vsetvli    t0, zero, e32, m8, tu, mu      \n\t"
                         "vfcvt.x.f.v v16, v16                      \n\t"
                         "vfcvt.x.f.v v24, v24                      \n\t"
                         "vsadd.vx   v16, v16, t3                   \n\t"
                         "vsadd.vx   v24, v24, t3                   \n\t"
                         "vmax.vx    v16, v16, t4                   \n\t"
                         "vmax.vx    v24, v24, t4                   \n\t"
                         "vmin.vx    v16, v16, t5                   \n\t"
                         "vmin.vx    v24, v24, t5                   \n\t"
                         "vsetvli    t0, zero, e16, mf2, tu, mu     \n\t"
                         "vnclip.wx  v16, v16, zero                 \n\t"
                         "vnclip.wx  v17, v17, zero                 \n\t"
                         "vnclip.wx  v18, v18, zero                 \n\t"
                         "vnclip.wx  v19, v19, zero                 \n\t"
                         "vnclip.wx  v20, v20, zero                 \n\t"
                         "vnclip.wx  v21, v21, zero                 \n\t"
                         "vnclip.wx  v22, v22, zero                 \n\t"
                         "vnclip.wx  v23, v23, zero                 \n\t"
                         "vnclip.wx  v24, v24, zero                 \n\t"
                         "vnclip.wx  v25, v25, zero                 \n\t"
                         "vnclip.wx  v26, v26, zero                 \n\t"
                         "vnclip.wx  v27, v27, zero                 \n\t"
                         "vnclip.wx  v28, v28, zero                 \n\t"
                         "vnclip.wx  v29, v29, zero                 \n\t"
                         "vnclip.wx  v30, v30, zero                 \n\t"
                         "vnclip.wx  v31, v31, zero                 \n\t"
                         "vsetvli    t0, zero, e8, mf4, tu, mu      \n\t"
                         "vnclip.wx  v16, v16, zero                 \n\t"
                         "vnclip.wx  v17, v17, zero                 \n\t"
                         "vnclip.wx  v18, v18, zero                 \n\t"
                         "vnclip.wx  v19, v19, zero                 \n\t"
                         "vnclip.wx  v20, v20, zero                 \n\t"
                         "vnclip.wx  v21, v21, zero                 \n\t"
                         "vnclip.wx  v22, v22, zero                 \n\t"
                         "vnclip.wx  v23, v23, zero                 \n\t"
                         "vnclip.wx  v24, v24, zero                 \n\t"
                         "vnclip.wx  v25, v25, zero                 \n\t"
                         "vnclip.wx  v26, v26, zero                 \n\t"
                         "vnclip.wx  v27, v27, zero                 \n\t"
                         "vnclip.wx  v28, v28, zero                 \n\t"
                         "vnclip.wx  v29, v29, zero                 \n\t"
                         "vnclip.wx  v30, v30, zero                 \n\t"
                         "vnclip.wx  v31, v31, zero                 \n\t"
                         "ld         t2, 40(%[ctx])                 \n\t" /* m_remain */
                         "ld         t4, 48(%[ctx])                 \n\t" /* n_remain */
                         "beqz       t2, STORE_DONE%=               \n\t"
                         "beqz       t4, STORE_DONE%=               \n\t"
                         "vsetvli    t0, t4, e8, mf4, tu, mu        \n\t" SPE_1XN_STORE_ROWS("vse8.v")
                         : [a_base] "+&r"(a_base), [b] "+&r"(b), [kc] "+&r"(kc)
                         : [kw] "i"(KW), [a_ts] "r"(a_tile_stride), [ctx] "r"(ctx)
                         : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "v0", "v1", "v2", "v3", "v4", "v5",
                           "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
                           "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }

#undef SPE_1XN_STORE_ROWS
#undef SPE_1XN_COMMON_BODY
#undef SPE_1XN_FOUR
#undef SPE_1XN_SHIFT
#undef SPE_1XN_DOT_FINAL
#undef SPE_1XN_DOT_PREFETCH
}

}  // namespace mlir::speir::spekernel::ime2
