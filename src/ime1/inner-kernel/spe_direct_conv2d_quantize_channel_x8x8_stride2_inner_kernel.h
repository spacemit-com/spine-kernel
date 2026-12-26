// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_x8x8_stride2_asm.h"
#include "spe_kernel_helper.h"

#include <type_traits>

namespace mlir::speir::spekernel::ime1 {
#if new_version

static inline void _spe_sliding_gemm_requant_impl_8x16c8s3_conv3x3_stride2(size_t          m,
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
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(
        // set mask
        "li                   t1, 0XF0                         \n\t"
        // set kh
        "li                   t3, 3                            \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t1                           \n\t"
        // cols_sum ptr
        "addi                 s1, %[COLS_SUM], -4*4            \n\t"
        "addi                 s2, %[COLS_SUM], 0               \n\t"
        "addi                 s3, %[COLS_SUM], 4*4             \n\t"
        "addi                 s4, %[COLS_SUM], 4*4*2           \n\t"
        "addi                 s5, %[COLS_SUM], 4*4*3           \n\t"

        "vle32.v              v16, (s2)                        \n\t"
        "vle32.v              v18, (s3)                        \n\t"
        "vle32.v              v20, (s4)                        \n\t"
        "vle32.v              v22, (s5)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"

        "vle32.v              v16, (s1), v0.t                  \n\t"
        "vle32.v              v18, (s2), v0.t                  \n\t"
        "vle32.v              v20, (s3), v0.t                  \n\t"
        "vle32.v              v22, (s4), v0.t                  \n\t"

        "vmv.v.v              v17, v16                         \n\t"
        "vmv.v.v              v24, v16                         \n\t"
        "vmv.v.v              v25, v16                         \n\t"

        "vmv.v.v              v19, v18                         \n\t"
        "vmv.v.v              v26, v18                         \n\t"
        "vmv.v.v              v27, v18                         \n\t"

        "vmv.v.v              v21, v20                         \n\t"
        "vmv.v.v              v28, v20                         \n\t"
        "vmv.v.v              v29, v20                         \n\t"

        "vmv.v.v              v23, v22                         \n\t"
        "vmv.v.v              v30, v22                         \n\t"
        "vmv.v.v              v31, v22                         \n\t"
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t"

        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 4*8                    \n\t"
        "addi                 s3, %[W], 4*8*2                  \n\t"
        "addi                 s4, %[W], 4*8*3                  \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "add                  a2, %[A], %[ATS]                 \n\t"
        "add                  a3, a2, %[ATS]                   \n\t"

        "add                  %[A], %[A], %[ARS]               \n\t"

        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t"

        PRELOAD_8x16c8

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2

            KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2

            KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"

        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        PRELOAD_8x16c8

        KERNEL_8x16c8s3_T1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x16c8s3_KC1%=      \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 %[W], %[W], 3*8*16               \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        // set scale-ptr
        "addi                 s1, %[SCALE], -4*4               \n\t"
        "addi                 s2, %[SCALE], 0                  \n\t"
        "addi                 s3, %[SCALE], 4*4*1              \n\t"
        "addi                 s4, %[SCALE], 4*4*2              \n\t"
        "addi                 s5, %[SCALE], 4*4*3              \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t1                           \n\t"

        "vle32.v              v9, (s2)                         \n\t"
        "vle32.v              v11, (s3)                        \n\t"
        "vle32.v              v13, (s4)                        \n\t"
        "vle32.v              v15, (s5)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"

        "vle32.v              v9, (s1), v0.t                   \n\t"
        "vle32.v              v11, (s2), v0.t                  \n\t"
        "vle32.v              v13, (s3), v0.t                  \n\t"
        "vle32.v              v15, (s4), v0.t                  \n\t"

        "vmv.v.v              v8, v9                           \n\t"
        "vmv.v.v              v10, v11                         \n\t"
        "vmv.v.v              v12, v13                         \n\t"
        "vmv.v.v              v14, v15                         \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfcvt.f.x.v          v16, v16                         \n\t"
        "vfcvt.f.x.v          v24, v24                         \n\t"
        "vfmul.vv             v16, v16, v8                     \n\t"
        "vfmul.vv             v24, v24, v8                     \n\t"

        // bias
        "blez                 %[BIAS], CLIP%=                  \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"

        // set BIAS ptr
        "addi                 s1, %[BIAS], -4*4                \n\t"
        "addi                 s2, %[BIAS], 0                   \n\t"
        "addi                 s3, %[BIAS], 4*4                 \n\t"
        "addi                 s4, %[BIAS], 4*4*2               \n\t"
        "addi                 s5, %[BIAS], 4*4*3               \n\t"

        "vle32.v              v8, (s2)                         \n\t"
        "vle32.v              v10, (s3)                        \n\t"
        "vle32.v              v12, (s4)                        \n\t"
        "vle32.v              v14, (s5)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v8, (s1), v0.t                   \n\t"
        "vle32.v              v10, (s2), v0.t                  \n\t"
        "vle32.v              v12, (s3), v0.t                  \n\t"
        "vle32.v              v14, (s4), v0.t                  \n\t"

        "vmv.v.v              v9, v8                           \n\t"
        "vmv.v.v              v11, v10                         \n\t"
        "vmv.v.v              v13, v12                         \n\t"
        "vmv.v.v              v15, v14                         \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfadd.vv             v16, v16, v8                     \n\t"
        "vfadd.vv             v24, v24, v8                     \n\t"

        "CLIP%=:                                               \n\t"
        "vfcvt.x.f.v          v16, v16                         \n\t"
        "vfcvt.x.f.v          v24, v24                         \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vwadd.vx             v0, v16, zero                    \n\t"
        "vwadd.vx             v8, v20, zero                    \n\t"

        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t"
        "vmv.v.v              v16, v0                          \n\t"
        "vmv.v.v              v17, v4                          \n\t"
        "vmv.v.v              v18, v8                          \n\t"
        "vmv.v.v              v19, v12                         \n\t"

        "vmv.v.v              v20, v1                          \n\t"
        "vmv.v.v              v21, v5                          \n\t"
        "vmv.v.v              v22, v9                          \n\t"
        "vmv.v.v              v23, v13                         \n\t"

        "vmv.v.v              v4, v3                           \n\t"
        "vmv.v.v              v5, v7                           \n\t"

        "vmv.v.v              v0, v2                           \n\t"
        "vmv.v.v              v1, v6                           \n\t"

        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"

        "vmv.v.v              v2, v10                          \n\t"
        "vmv.v.v              v3, v14                          \n\t"

        "vsetvli              t0, zero, e32, m2, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v18, v20, zero                   \n\t"
        "vnclip.wx            v20, v0, zero                    \n\t"
        "vnclip.wx            v22, v4, zero                    \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vwadd.vx             v0, v24, zero                    \n\t"
        "vwadd.vx             v8, v28, zero                    \n\t"

        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t"
        "vmv.v.v              v24, v0                          \n\t"
        "vmv.v.v              v25, v4                          \n\t"
        "vmv.v.v              v26, v8                          \n\t"
        "vmv.v.v              v27, v12                         \n\t"

        "vmv.v.v              v28, v1                          \n\t"
        "vmv.v.v              v29, v5                          \n\t"
        "vmv.v.v              v30, v9                          \n\t"
        "vmv.v.v              v31, v13                         \n\t"

        "vmv.v.v              v4, v3                           \n\t"
        "vmv.v.v              v5, v7                           \n\t"

        "vmv.v.v              v0, v2                           \n\t"
        "vmv.v.v              v1, v6                           \n\t"

        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"

        "vmv.v.v              v2, v10                          \n\t"
        "vmv.v.v              v3, v14                          \n\t"

        "vsetvli              t0, zero, e32, m2, tu, mu        \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v26, v28, zero                   \n\t"
        "vnclip.wx            v28, v0, zero                    \n\t"
        "vnclip.wx            v30, v4, zero                    \n\t"

        "vsetvli              t0, zero, e16, m4, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v20, v24, zero                   \n\t"

        "vsadd.vx             v16, v16, %[ZP]                  \n\t"
        "vsadd.vx             v20, v20, %[ZP]                  \n\t"

        "SAVE_RESULT%=:                                        \n\t"
        "vsetvli              t0, zero, e8, mf2, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v17, v17, zero                   \n\t"
        "vnclip.wx            v18, v18, zero                   \n\t"
        "vnclip.wx            v19, v19, zero                   \n\t"
        "vnclip.wx            v20, v20, zero                   \n\t"
        "vnclip.wx            v21, v21, zero                   \n\t"
        "vnclip.wx            v22, v22, zero                   \n\t"
        "vnclip.wx            v23, v23, zero                   \n\t"

        "vmax.vx              v16, v16, %[MIN]                 \n\t"
        "vmax.vx              v17, v17, %[MIN]                 \n\t"
        "vmax.vx              v18, v18, %[MIN]                 \n\t"
        "vmax.vx              v19, v19, %[MIN]                 \n\t"
        "vmax.vx              v20, v20, %[MIN]                 \n\t"
        "vmax.vx              v21, v21, %[MIN]                 \n\t"
        "vmax.vx              v22, v22, %[MIN]                 \n\t"
        "vmax.vx              v23, v23, %[MIN]                 \n\t"

        "vmin.vx              v16, v16, %[MAX]                 \n\t"
        "vmin.vx              v17, v17, %[MAX]                 \n\t"
        "vmin.vx              v18, v18, %[MAX]                 \n\t"
        "vmin.vx              v19, v19, %[MAX]                 \n\t"
        "vmin.vx              v20, v20, %[MAX]                 \n\t"
        "vmin.vx              v21, v21, %[MAX]                 \n\t"
        "vmin.vx              v22, v22, %[MAX]                 \n\t"
        "vmin.vx              v23, v23, %[MAX]                 \n\t"

        "vsetvli              t0, %[N], e8, mf2, tu, mu        \n\t"

        "vse8.v               v16, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v17, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v18, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v19, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v20, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v21, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v22, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v23, (%[C])                      \n\t"

        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
          [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale)
        : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2",
          "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return;
}
#else

static inline void _spe_sliding_gemm_requant_impl_8x16c8s3_conv3x3_stride2(size_t          m,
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
    SPE_ASSERT(m <= 4);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(
        // set mask
        "li                   t1, 0XF0                         \n\t"
        // set kh
        "li                   t3, 3                            \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t1                           \n\t"
        // cols_sum ptr
        "addi                 s1, %[COLS_SUM], -4*4            \n\t"
        "addi                 s2, %[COLS_SUM], 0               \n\t"
        "addi                 s3, %[COLS_SUM], 4*4             \n\t"
        "addi                 s4, %[COLS_SUM], 4*4*2           \n\t"
        "addi                 s5, %[COLS_SUM], 4*4*3           \n\t"

        "vle32.v              v16, (s2)                        \n\t"
        "vle32.v              v18, (s3)                        \n\t"
        "vle32.v              v20, (s4)                        \n\t"
        "vle32.v              v22, (s5)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"

        "vle32.v              v16, (s1), v0.t                  \n\t"
        "vle32.v              v18, (s2), v0.t                  \n\t"
        "vle32.v              v20, (s3), v0.t                  \n\t"
        "vle32.v              v22, (s4), v0.t                  \n\t"

        "vmv.v.v              v17, v16                         \n\t"
        "vmv.v.v              v24, v16                         \n\t"
        "vmv.v.v              v25, v16                         \n\t"

        "vmv.v.v              v19, v18                         \n\t"
        "vmv.v.v              v26, v18                         \n\t"
        "vmv.v.v              v27, v18                         \n\t"

        "vmv.v.v              v21, v20                         \n\t"
        "vmv.v.v              v28, v20                         \n\t"
        "vmv.v.v              v29, v20                         \n\t"

        "vmv.v.v              v23, v22                         \n\t"
        "vmv.v.v              v30, v22                         \n\t"
        "vmv.v.v              v31, v22                         \n\t"
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t"

        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 4*8                    \n\t"
        "addi                 s3, %[W], 4*8*2                  \n\t"
        "addi                 s4, %[W], 4*8*3                  \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "addi                 a2, %[A], 4*8                    \n\t"
        "add                  a3, %[A], %[ATS]                 \n\t"

        "add                  %[A], %[A], %[ARS]               \n\t"

        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t"

        PRELOAD_8x16c8

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2

            KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2

            KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        PRELOAD_8x16c8

        KERNEL_8x16c8s3_T1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x16c8s3_KC1%=      \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 %[W], %[W], 3*8*16               \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        // set scale-ptr
        "addi                 s1, %[SCALE], -4*4               \n\t"
        "addi                 s2, %[SCALE], 0                  \n\t"
        "addi                 s3, %[SCALE], 4*4*1              \n\t"
        "addi                 s4, %[SCALE], 4*4*2              \n\t"
        "addi                 s5, %[SCALE], 4*4*3              \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t1                           \n\t"

        "vle32.v              v9, (s2)                         \n\t"
        "vle32.v              v11, (s3)                        \n\t"
        "vle32.v              v13, (s4)                        \n\t"
        "vle32.v              v15, (s5)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"

        "vle32.v              v9, (s1), v0.t                   \n\t"
        "vle32.v              v11, (s2), v0.t                  \n\t"
        "vle32.v              v13, (s3), v0.t                  \n\t"
        "vle32.v              v15, (s4), v0.t                  \n\t"

        "vmv.v.v              v8, v9                           \n\t"
        "vmv.v.v              v10, v11                         \n\t"
        "vmv.v.v              v12, v13                         \n\t"
        "vmv.v.v              v14, v15                         \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfcvt.f.x.v          v16, v16                         \n\t"
        "vfcvt.f.x.v          v24, v24                         \n\t"
        "vfmul.vv             v16, v16, v8                     \n\t"
        "vfmul.vv             v24, v24, v8                     \n\t"

        // bias
        "blez                 %[BIAS], CLIP%=                  \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"

        // set BIAS ptr
        "addi                 s1, %[BIAS], -4*4                \n\t"
        "addi                 s2, %[BIAS], 0                   \n\t"
        "addi                 s3, %[BIAS], 4*4                 \n\t"
        "addi                 s4, %[BIAS], 4*4*2               \n\t"
        "addi                 s5, %[BIAS], 4*4*3               \n\t"

        "vle32.v              v8, (s2)                         \n\t"
        "vle32.v              v10, (s3)                        \n\t"
        "vle32.v              v12, (s4)                        \n\t"
        "vle32.v              v14, (s5)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v8, (s1), v0.t                   \n\t"
        "vle32.v              v10, (s2), v0.t                  \n\t"
        "vle32.v              v12, (s3), v0.t                  \n\t"
        "vle32.v              v14, (s4), v0.t                  \n\t"

        "vmv.v.v              v9, v8                           \n\t"
        "vmv.v.v              v11, v10                         \n\t"
        "vmv.v.v              v13, v12                         \n\t"
        "vmv.v.v              v15, v14                         \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfadd.vv             v16, v16, v8                     \n\t"
        "vfadd.vv             v24, v24, v8                     \n\t"

        "CLIP%=:                                               \n\t"
        "vfcvt.x.f.v          v16, v16                         \n\t"
        "vfcvt.x.f.v          v24, v24                         \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vwadd.vx             v0, v16, zero                    \n\t"
        "vwadd.vx             v8, v20, zero                    \n\t"
        "vwadd.vx             v16, v24, zero                   \n\t"
        "vwadd.vx             v24, v28, zero                   \n\t"

        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t"

        "vmv.v.v              v1, v4                           \n\t"
        "vmv.v.v              v4, v2                           \n\t"

        "vmv.v.v              v2, v8                           \n\t"
        "vmv.v.v              v3, v12                          \n\t"

        "vmv.v.v              v5, v6                           \n\t"
        "vmv.v.v              v6, v10                          \n\t"
        "vmv.v.v              v7, v14                          \n\t"

        "vmv.v.v              v8, v16                          \n\t"
        "vmv.v.v              v9, v20                          \n\t"
        "vmv.v.v              v10, v24                         \n\t"
        "vmv.v.v              v11, v28                         \n\t"

        "vmv.v.v              v12, v18                         \n\t"
        "vmv.v.v              v13, v22                         \n\t"
        "vmv.v.v              v14, v26                         \n\t"
        "vmv.v.v              v15, v30                         \n\t"

        "vsetvli              t0, zero, e32, m2, tu, mu        \n\t"
        "vnclip.wx            v16, v0, zero                    \n\t"
        "vnclip.wx            v18, v4, zero                    \n\t"
        "vnclip.wx            v20, v8, zero                    \n\t"
        "vnclip.wx            v22, v12, zero                   \n\t"

        "vsetvli              t0, zero, e16, m4, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"

        "vsadd.vx             v16, v16, %[ZP]                  \n\t"

        "SAVE_RESULT%=:                                        \n\t"
        "vsetvli              t0, zero, e8, mf2, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v17, v17, zero                   \n\t"
        "vnclip.wx            v18, v18, zero                   \n\t"
        "vnclip.wx            v19, v19, zero                   \n\t"

        "vmax.vx              v16, v16, %[MIN]                 \n\t"
        "vmax.vx              v17, v17, %[MIN]                 \n\t"
        "vmax.vx              v18, v18, %[MIN]                 \n\t"
        "vmax.vx              v19, v19, %[MIN]                 \n\t"

        "vmin.vx              v16, v16, %[MAX]                 \n\t"
        "vmin.vx              v17, v17, %[MAX]                 \n\t"
        "vmin.vx              v18, v18, %[MAX]                 \n\t"
        "vmin.vx              v19, v19, %[MAX]                 \n\t"

        "vsetvli              t0, %[N], e8, mf2, tu, mu        \n\t"

        "vse8.v               v16, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v17, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v18, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse8.v               v19, (%[C])                      \n\t"

        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
          [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale)
        : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2",
          "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return;
}

// clang-format off
#define IME1_CONV3X3_S2_DQ_BODY \
        "li                   t1, 0XF0                         \n\t" \
        "li                   t3, 3                            \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "vmv.s.x              v0, t1                           \n\t" \
        "addi                 s1, %[COLS_SUM], -4*4            \n\t" \
        "addi                 s2, %[COLS_SUM], 0               \n\t" \
        "addi                 s3, %[COLS_SUM], 4*4             \n\t" \
        "addi                 s4, %[COLS_SUM], 4*4*2           \n\t" \
        "addi                 s5, %[COLS_SUM], 4*4*3           \n\t" \
        "vle32.v              v16, (s2)                        \n\t" \
        "vle32.v              v18, (s3)                        \n\t" \
        "vle32.v              v20, (s4)                        \n\t" \
        "vle32.v              v22, (s5)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v16, (s1), v0.t                  \n\t" \
        "vle32.v              v18, (s2), v0.t                  \n\t" \
        "vle32.v              v20, (s3), v0.t                  \n\t" \
        "vle32.v              v22, (s4), v0.t                  \n\t" \
        "vmv.v.v              v17, v16                         \n\t" \
        "vmv.v.v              v24, v16                         \n\t" \
        "vmv.v.v              v25, v16                         \n\t" \
        "vmv.v.v              v19, v18                         \n\t" \
        "vmv.v.v              v26, v18                         \n\t" \
        "vmv.v.v              v27, v18                         \n\t" \
        "vmv.v.v              v21, v20                         \n\t" \
        "vmv.v.v              v28, v20                         \n\t" \
        "vmv.v.v              v29, v20                         \n\t" \
        "vmv.v.v              v23, v22                         \n\t" \
        "vmv.v.v              v30, v22                         \n\t" \
        "vmv.v.v              v31, v22                         \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t" \
        "START%=:                                              \n\t" \
        "addi                 s1, %[W], 0                      \n\t" \
        "addi                 s2, %[W], 4*8                    \n\t" \
        "addi                 s3, %[W], 4*8*2                  \n\t" \
        "addi                 s4, %[W], 4*8*3                  \n\t" \
        "addi                 a1, %[A], 0                      \n\t" \
        "addi                 a2, %[A], 4*8                    \n\t" \
        "add                  a3, %[A], %[ATS]                 \n\t" \
        "add                  %[A], %[A], %[ARS]               \n\t" \
        "srli                 t2, %[KC], 2                     \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" \
        PRELOAD_8x16c8 \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t" \
        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" \
        KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2 \
            KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t" \
        "TAIL_8x16c8s3_KC4%=:                                  \n\t" \
        KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_M2 \
            KERNEL_8x16c8s3_M1 KERNEL_8x16c8s3_E2 \
        "TAIL_8x16c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 3                     \n\t" \
        "blez                 t2, SLIDEDOWN%=                  \n\t" \
        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t" \
        PRELOAD_8x16c8 \
            KERNEL_8x16c8s3_T1 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, TAILLOOP_8x16c8s3_KC1%=      \n\t" \
        "SLIDEDOWN%=:                                          \n\t" \
        "addi                 %[W], %[W], 3*8*16               \n\t" \
        "addi                 t3, t3, -1                       \n\t" \
        "bgtz                 t3, START%=                      \n\t" \
        "POST_PROCESS%=:                                       \n\t" \
        "addi                 s1, %[SCALE], -4*4               \n\t" \
        "addi                 s2, %[SCALE], 0                  \n\t" \
        "addi                 s3, %[SCALE], 4*4*1              \n\t" \
        "addi                 s4, %[SCALE], 4*4*2              \n\t" \
        "addi                 s5, %[SCALE], 4*4*3              \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "vmv.s.x              v0, t1                           \n\t" \
        "vle32.v              v9, (s2)                         \n\t" \
        "vle32.v              v11, (s3)                        \n\t" \
        "vle32.v              v13, (s4)                        \n\t" \
        "vle32.v              v15, (s5)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v9, (s1), v0.t                   \n\t" \
        "vle32.v              v11, (s2), v0.t                  \n\t" \
        "vle32.v              v13, (s3), v0.t                  \n\t" \
        "vle32.v              v15, (s4), v0.t                  \n\t" \
        "vmv.v.v              v8, v9                           \n\t" \
        "vmv.v.v              v10, v11                         \n\t" \
        "vmv.v.v              v12, v13                         \n\t" \
        "vmv.v.v              v14, v15                         \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfcvt.f.x.v          v16, v16                         \n\t" \
        "vfcvt.f.x.v          v24, v24                         \n\t" \
        "vfmul.vv             v16, v16, v8                     \n\t" \
        "vfmul.vv             v24, v24, v8                     \n\t" \
        "blez                 %[BIAS], CLIP%=                  \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "addi                 s1, %[BIAS], -4*4                \n\t" \
        "addi                 s2, %[BIAS], 0                   \n\t" \
        "addi                 s3, %[BIAS], 4*4                 \n\t" \
        "addi                 s4, %[BIAS], 4*4*2               \n\t" \
        "addi                 s5, %[BIAS], 4*4*3               \n\t" \
        "vle32.v              v8, (s2)                         \n\t" \
        "vle32.v              v10, (s3)                        \n\t" \
        "vle32.v              v12, (s4)                        \n\t" \
        "vle32.v              v14, (s5)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v8, (s1), v0.t                   \n\t" \
        "vle32.v              v10, (s2), v0.t                  \n\t" \
        "vle32.v              v12, (s3), v0.t                  \n\t" \
        "vle32.v              v14, (s4), v0.t                  \n\t" \
        "vmv.v.v              v9, v8                           \n\t" \
        "vmv.v.v              v11, v10                         \n\t" \
        "vmv.v.v              v13, v12                         \n\t" \
        "vmv.v.v              v15, v14                         \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfadd.vv             v16, v16, v8                     \n\t" \
        "vfadd.vv             v24, v24, v8                     \n\t" \
        "CLIP%=:                                               \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v0, v16, zero                    \n\t" \
        "vwadd.vx             v8, v20, zero                    \n\t" \
        "vwadd.vx             v16, v24, zero                   \n\t" \
        "vwadd.vx             v24, v28, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v1, v4                           \n\t" \
        "vmv.v.v              v4, v2                           \n\t" \
        "vmv.v.v              v2, v8                           \n\t" \
        "vmv.v.v              v3, v12                          \n\t" \
        "vmv.v.v              v5, v6                           \n\t" \
        "vmv.v.v              v6, v10                          \n\t" \
        "vmv.v.v              v7, v14                          \n\t" \
        "vmv.v.v              v8, v16                          \n\t" \
        "vmv.v.v              v9, v20                          \n\t" \
        "vmv.v.v              v10, v24                         \n\t" \
        "vmv.v.v              v11, v28                         \n\t" \
        "vmv.v.v              v12, v18                         \n\t" \
        "vmv.v.v              v13, v22                         \n\t" \
        "vmv.v.v              v14, v26                         \n\t" \
        "vmv.v.v              v15, v30                         \n\t" \
        "vsetvli              t0, zero, e32, m2, tu, mu        \n\t" \
        "vnclip.wx            v16, v0, zero                    \n\t" \
        "vnclip.wx            v18, v4, zero                    \n\t" \
        "vnclip.wx            v20, v8, zero                    \n\t" \
        "vnclip.wx            v22, v12, zero                   \n\t"
#define IME1_DEQUANT_STORE_4X16_F32                                \
    "SAVE_RESULT%=:                                        \n\t"   \
    "vfmax.vf             v16, v16, %[MIN]                 \n\t"   \
    "vfmax.vf             v18, v18, %[MIN]                 \n\t"   \
    "vfmax.vf             v20, v20, %[MIN]                 \n\t"   \
    "vfmax.vf             v22, v22, %[MIN]                 \n\t"   \
    "vfmin.vf             v16, v16, %[MAX]                 \n\t"   \
    "vfmin.vf             v18, v18, %[MAX]                 \n\t"   \
    "vfmin.vf             v20, v20, %[MAX]                 \n\t"   \
    "vfmin.vf             v22, v22, %[MAX]                 \n\t"   \
    "vsetvli              t0, %[N], e32, m2, tu, mu        \n\t"   \
    "vse32.v              v16, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse32.v              v18, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse32.v              v20, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse32.v              v22, (%[C])                      \n\t"   \
    "QUIT%=:                                               \n\t"

#define IME1_DEQUANT_STORE_4X16_F16                                \
    "SAVE_RESULT%=:                                        \n\t"   \
    "vfmax.vf             v16, v16, %[MIN]                 \n\t"   \
    "vfmax.vf             v18, v18, %[MIN]                 \n\t"   \
    "vfmax.vf             v20, v20, %[MIN]                 \n\t"   \
    "vfmax.vf             v22, v22, %[MIN]                 \n\t"   \
    "vfmin.vf             v16, v16, %[MAX]                 \n\t"   \
    "vfmin.vf             v18, v18, %[MAX]                 \n\t"   \
    "vfmin.vf             v20, v20, %[MAX]                 \n\t"   \
    "vfmin.vf             v22, v22, %[MAX]                 \n\t"   \
    "vsetvli              t0, %[N], e16, m1, tu, mu        \n\t"   \
    "vfncvt.f.f.w         v16, v16                         \n\t"   \
    "vfncvt.f.f.w         v18, v18                         \n\t"   \
    "vfncvt.f.f.w         v20, v20                         \n\t"   \
    "vfncvt.f.f.w         v22, v22                         \n\t"   \
    "vse16.v              v16, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse16.v              v18, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse16.v              v20, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse16.v              v22, (%[C])                      \n\t"   \
    "QUIT%=:                                               \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_8x16c8s3_conv3x3_stride2(size_t          m,
                                                                           size_t          n,
                                                                           size_t          kc,
                                                                           const int8_t *  a,
                                                                           const void *    w,
                                                                           const void *    bias,
                                                                           const int32_t * cols_sum,
                                                                           const float *   scale,
                                                                           OutType *       c,
                                                                           size_t          a_row_stride,
                                                                           size_t          a_tile_stride,
                                                                           size_t          c_stride,
                                                                           float           min_value,
                                                                           float           max_value) {
    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(IME1_CONV3X3_S2_DQ_BODY IME1_DEQUANT_STORE_4X16_F32
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_CONV3X3_S2_DQ_BODY IME1_DEQUANT_STORE_4X16_F16
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    }
}

#    undef IME1_CONV3X3_S2_DQ_BODY
#    undef IME1_DEQUANT_STORE_4X16_F32
#    undef IME1_DEQUANT_STORE_4X16_F16
#endif
}  // namespace mlir::speir::spekernel::ime1
