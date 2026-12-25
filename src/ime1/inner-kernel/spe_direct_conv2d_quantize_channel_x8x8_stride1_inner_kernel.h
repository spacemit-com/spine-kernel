// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_x8x8_stride1_asm.h"
#include "spe_kernel_helper.h"

#include <type_traits>

namespace mlir::speir::spekernel::ime1 {
// clang-format off
#define IME1_DEQUANT_STORE_8X16_F32                                \
    "SAVE_RESULT%=:                                        \n\t"   \
    "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"   \
    "vfmax.vf             v16, v0, %[MIN]                  \n\t"   \
    "vfmax.vf             v24, v8, %[MIN]                  \n\t"   \
    "vfmin.vf             v16, v16, %[MAX]                 \n\t"   \
    "vfmin.vf             v24, v24, %[MAX]                 \n\t"   \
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
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse32.v              v24, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse32.v              v26, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse32.v              v28, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse32.v              v30, (%[C])                      \n\t"   \
    "QUIT%=:                                               \n\t"

#define IME1_DEQUANT_STORE_8X16_F16                                \
    "SAVE_RESULT%=:                                        \n\t"   \
    "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"   \
    "vfmax.vf             v16, v0, %[MIN]                  \n\t"   \
    "vfmax.vf             v24, v8, %[MIN]                  \n\t"   \
    "vfmin.vf             v16, v16, %[MAX]                 \n\t"   \
    "vfmin.vf             v24, v24, %[MAX]                 \n\t"   \
    "vsetvli              t0, %[N], e16, m1, tu, mu        \n\t"   \
    "vfncvt.f.f.w         v16, v16                         \n\t"   \
    "vfncvt.f.f.w         v18, v18                         \n\t"   \
    "vfncvt.f.f.w         v20, v20                         \n\t"   \
    "vfncvt.f.f.w         v22, v22                         \n\t"   \
    "vfncvt.f.f.w         v24, v24                         \n\t"   \
    "vfncvt.f.f.w         v26, v26                         \n\t"   \
    "vfncvt.f.f.w         v28, v28                         \n\t"   \
    "vfncvt.f.f.w         v30, v30                         \n\t"   \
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
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse16.v              v24, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse16.v              v26, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse16.v              v28, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vse16.v              v30, (%[C])                      \n\t"   \
    "QUIT%=:                                               \n\t"

#define IME1_DEQUANT_STORE_H2_8X8(VSE_OP, SEW_LMUL, NARROW_SEQ)    \
    "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"   \
    "vfmax.vf             v16, v16, %[MIN]                 \n\t"   \
    "vfmax.vf             v24, v24, %[MIN]                 \n\t"   \
    "vfmin.vf             v16, v16, %[MAX]                 \n\t"   \
    "vfmin.vf             v24, v24, %[MAX]                 \n\t"   \
    NARROW_SEQ                                                     \
    "vsetvli              t0, %[N], " SEW_LMUL ", tu, mu   \n\t"   \
    "add                  s1, %[C], zero                   \n\t"   \
    "add                  s2, %[C], %[CRS]                 \n\t"   \
    "addi                 t3, %[M], 0                      \n\t"   \
    "addi                 t2, %[M], 0                      \n\t"   \
    VSE_OP "              v16, (s1)                        \n\t"   \
    "add                  s1, s1, %[CS]                    \n\t"   \
    "addi                 t3, t3, -1                       \n\t"   \
    "blez                 t3, H2%=                         \n\t"   \
    VSE_OP "              v17, (s1)                        \n\t"   \
    "add                  s1, s1, %[CS]                    \n\t"   \
    "addi                 t3, t3, -1                       \n\t"   \
    "blez                 t3, H2%=                         \n\t"   \
    VSE_OP "              v18, (s1)                        \n\t"   \
    "add                  s1, s1, %[CS]                    \n\t"   \
    "addi                 t3, t3, -1                       \n\t"   \
    "blez                 t3, H2%=                         \n\t"   \
    VSE_OP "              v19, (s1)                        \n\t"   \
    "add                  s1, s1, %[CS]                    \n\t"   \
    "addi                 t3, t3, -1                       \n\t"   \
    "blez                 t3, H2%=                         \n\t"   \
    VSE_OP "              v20, (s1)                        \n\t"   \
    "add                  s1, s1, %[CS]                    \n\t"   \
    "addi                 t3, t3, -1                       \n\t"   \
    "blez                 t3, H2%=                         \n\t"   \
    VSE_OP "              v21, (s1)                        \n\t"   \
    "add                  s1, s1, %[CS]                    \n\t"   \
    "addi                 t3, t3, -1                       \n\t"   \
    "blez                 t3, H2%=                         \n\t"   \
    VSE_OP "              v22, (s1)                        \n\t"   \
    "add                  s1, s1, %[CS]                    \n\t"   \
    "addi                 t3, t3, -1                       \n\t"   \
    "blez                 t3, H2%=                         \n\t"   \
    VSE_OP "              v23, (s1)                        \n\t"   \
    "H2%=:                                                 \n\t"   \
    "blez                 %[CRS], QUIT%=                   \n\t"   \
    VSE_OP "              v24, (s2)                        \n\t"   \
    "add                  s2, s2, %[CS]                    \n\t"   \
    "addi                 t2, t2, -1                       \n\t"   \
    "blez                 t2, QUIT%=                       \n\t"   \
    VSE_OP "              v25, (s2)                        \n\t"   \
    "add                  s2, s2, %[CS]                    \n\t"   \
    "addi                 t2, t2, -1                       \n\t"   \
    "blez                 t2, QUIT%=                       \n\t"   \
    VSE_OP "              v26, (s2)                        \n\t"   \
    "add                  s2, s2, %[CS]                    \n\t"   \
    "addi                 t2, t2, -1                       \n\t"   \
    "blez                 t2, QUIT%=                       \n\t"   \
    VSE_OP "              v27, (s2)                        \n\t"   \
    "add                  s2, s2, %[CS]                    \n\t"   \
    "addi                 t2, t2, -1                       \n\t"   \
    "blez                 t2, QUIT%=                       \n\t"   \
    VSE_OP "              v28, (s2)                        \n\t"   \
    "add                  s2, s2, %[CS]                    \n\t"   \
    "addi                 t2, t2, -1                       \n\t"   \
    "blez                 t2, QUIT%=                       \n\t"   \
    VSE_OP "              v29, (s2)                        \n\t"   \
    "add                  s2, s2, %[CS]                    \n\t"   \
    "addi                 t2, t2, -1                       \n\t"   \
    "blez                 t2, QUIT%=                       \n\t"   \
    VSE_OP "              v30, (s2)                        \n\t"   \
    "add                  s2, s2, %[CS]                    \n\t"   \
    "addi                 t2, t2, -1                       \n\t"   \
    "blez                 t2, QUIT%=                       \n\t"   \
    VSE_OP "              v31, (s2)                        \n\t"   \
    "QUIT%=:                                               \n\t"

#define IME1_NARROW_V16_V31_F16                                    \
    "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"   \
    "vfncvt.f.f.w         v16, v16                         \n\t"   \
    "vfncvt.f.f.w         v17, v17                         \n\t"   \
    "vfncvt.f.f.w         v18, v18                         \n\t"   \
    "vfncvt.f.f.w         v19, v19                         \n\t"   \
    "vfncvt.f.f.w         v20, v20                         \n\t"   \
    "vfncvt.f.f.w         v21, v21                         \n\t"   \
    "vfncvt.f.f.w         v22, v22                         \n\t"   \
    "vfncvt.f.f.w         v23, v23                         \n\t"   \
    "vfncvt.f.f.w         v24, v24                         \n\t"   \
    "vfncvt.f.f.w         v25, v25                         \n\t"   \
    "vfncvt.f.f.w         v26, v26                         \n\t"   \
    "vfncvt.f.f.w         v27, v27                         \n\t"   \
    "vfncvt.f.f.w         v28, v28                         \n\t"   \
    "vfncvt.f.f.w         v29, v29                         \n\t"   \
    "vfncvt.f.f.w         v30, v30                         \n\t"   \
    "vfncvt.f.f.w         v31, v31                         \n\t"

#define IME1_DEQUANT_STORE_16X4_ROWS(VSE_OP, SEW_LMUL)             \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vsetvli              t0, %[N], " SEW_LMUL ", tu, mu   \n\t"   \
    VSE_OP "              v24, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v16, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v25, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v17, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v26, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v18, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v27, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v19, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v28, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v20, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v29, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v21, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v30, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v22, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v31, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v23, (%[C])                      \n\t"   \
    "QUIT%=:                                               \n\t"

#define IME1_DEQUANT_STORE_16X8_ROWS(VSE_OP, SEW_LMUL)             \
    "blez                 %[M], QUIT%=                     \n\t"   \
    "vsetvli              t0, %[N], " SEW_LMUL ", tu, mu   \n\t"   \
    VSE_OP "              v16, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v17, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v18, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v19, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v20, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v21, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v22, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v23, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v24, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v25, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v26, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v27, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v28, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v29, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v30, (%[C])                      \n\t"   \
    "add                  %[C], %[C], %[CS]                \n\t"   \
    "addi                 %[M], %[M], -1                   \n\t"   \
    "blez                 %[M], QUIT%=                     \n\t"   \
    VSE_OP "              v31, (%[C])                      \n\t"   \
    "QUIT%=:                                               \n\t"
// clang-format on

static inline void _spe_sliding_gemm_requant_impl_8x16c8s3_conv1x3_stride1(size_t          m,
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

        "srli                 t2, %[KC], 1                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t"

        CONV1x3_8x16c8_PRELOAD

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        CONV1x3_8x16c8s3_M1 CONV1x3_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        CONV1x3_8x16c8s3_M1 CONV1x3_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 1                     \n\t"
        "blez                 t2, POST_PROCESS%=               \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        CONV1x3_8x16c8_PRELOAD CONV1x3_8x16c8s3_T1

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
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2", "v3",
          "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

    return;
}

// clang-format off
#define IME1_DQ_BODY_CONV1X3_STRIDE1 \
        "li                   t1, 0XF0                         \n\t" \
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
        "srli                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" \
        CONV1x3_8x16c8_PRELOAD \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t" \
        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" \
        CONV1x3_8x16c8s3_M1 CONV1x3_8x16c8s3_M2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t" \
        "TAIL_8x16c8s3_KC4%=:                                  \n\t" \
        CONV1x3_8x16c8s3_M1 CONV1x3_8x16c8s3_E2 \
        "TAIL_8x16c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, POST_PROCESS%=               \n\t" \
        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t" \
        CONV1x3_8x16c8_PRELOAD CONV1x3_8x16c8s3_T1 \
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
        "vwadd.vx             v8, v16, zero                    \n\t" \
        "vwadd.vx             v16, v20, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v16                          \n\t" \
        "vmv.v.v              v3, v20                          \n\t" \
        "vmv.v.v              v4, v9                           \n\t" \
        "vmv.v.v              v5, v13                          \n\t" \
        "vmv.v.v              v6, v17                          \n\t" \
        "vmv.v.v              v7, v21                          \n\t" \
        "vmv.v.v              v8, v10                          \n\t" \
        "vmv.v.v              v9, v14                          \n\t" \
        "vmv.v.v              v10, v18                         \n\t" \
        "vmv.v.v              v12, v11                         \n\t" \
        "vmv.v.v              v11, v22                         \n\t" \
        "vmv.v.v              v13, v15                         \n\t" \
        "vmv.v.v              v14, v19                         \n\t" \
        "vmv.v.v              v15, v23                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v0, v0, zero                     \n\t" \
        "vnclip.wx            v4, v8, zero                     \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v16, v24, zero                   \n\t" \
        "vwadd.vx             v24, v28, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v8, v16                          \n\t" \
        "vmv.v.v              v9, v20                          \n\t" \
        "vmv.v.v              v10, v24                         \n\t" \
        "vmv.v.v              v11, v28                         \n\t" \
        "vmv.v.v              v12, v17                         \n\t" \
        "vmv.v.v              v13, v21                         \n\t" \
        "vmv.v.v              v14, v25                         \n\t" \
        "vmv.v.v              v15, v29                         \n\t" \
        "vmv.v.v              v16, v18                         \n\t" \
        "vmv.v.v              v17, v22                         \n\t" \
        "vmv.v.v              v18, v26                         \n\t" \
        "vmv.v.v              v20, v19                         \n\t" \
        "vmv.v.v              v19, v30                         \n\t" \
        "vmv.v.v              v21, v23                         \n\t" \
        "vmv.v.v              v22, v27                         \n\t" \
        "vmv.v.v              v23, v31                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v8, v8, zero                     \n\t" \
        "vnclip.wx            v12, v16, zero                   \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x3_stride1(size_t          m,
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
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(IME1_DQ_BODY_CONV1X3_STRIDE1 IME1_DEQUANT_STORE_8X16_F32
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_DQ_BODY_CONV1X3_STRIDE1 IME1_DEQUANT_STORE_8X16_F16
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    }
}

#undef IME1_DQ_BODY_CONV1X3_STRIDE1

static inline void _spe_sliding_gemm_impl_8x16c8s3_conv1x5_stride1(size_t          m,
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

        "srli                 t2, %[KC], 1                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t"

        CONV1x5_8x16c8_PRELOAD

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        CONV1x5_8x16c8s3_M1 CONV1x5_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        CONV1x5_8x16c8s3_M1 CONV1x5_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 1                     \n\t"
        "blez                 t2, POST_PROCESS%=               \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        CONV1x5_8x16c8_PRELOAD CONV1x5_8x16c8s3_T1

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
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2", "v3",
          "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

    return;
}

// clang-format off
#define IME1_DQ_BODY_CONV1X5_STRIDE1 \
        "li                   t1, 0XF0                         \n\t" \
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
        "srli                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" \
        CONV1x5_8x16c8_PRELOAD \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t" \
        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" \
        CONV1x5_8x16c8s3_M1 CONV1x5_8x16c8s3_M2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t" \
        "TAIL_8x16c8s3_KC4%=:                                  \n\t" \
        CONV1x5_8x16c8s3_M1 CONV1x5_8x16c8s3_E2 \
        "TAIL_8x16c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, POST_PROCESS%=               \n\t" \
        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t" \
        CONV1x5_8x16c8_PRELOAD CONV1x5_8x16c8s3_T1 \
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
        "vwadd.vx             v8, v16, zero                    \n\t" \
        "vwadd.vx             v16, v20, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v16                          \n\t" \
        "vmv.v.v              v3, v20                          \n\t" \
        "vmv.v.v              v4, v9                           \n\t" \
        "vmv.v.v              v5, v13                          \n\t" \
        "vmv.v.v              v6, v17                          \n\t" \
        "vmv.v.v              v7, v21                          \n\t" \
        "vmv.v.v              v8, v10                          \n\t" \
        "vmv.v.v              v9, v14                          \n\t" \
        "vmv.v.v              v10, v18                         \n\t" \
        "vmv.v.v              v12, v11                         \n\t" \
        "vmv.v.v              v11, v22                         \n\t" \
        "vmv.v.v              v13, v15                         \n\t" \
        "vmv.v.v              v14, v19                         \n\t" \
        "vmv.v.v              v15, v23                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v0, v0, zero                     \n\t" \
        "vnclip.wx            v4, v8, zero                     \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v16, v24, zero                   \n\t" \
        "vwadd.vx             v24, v28, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v8, v16                          \n\t" \
        "vmv.v.v              v9, v20                          \n\t" \
        "vmv.v.v              v10, v24                         \n\t" \
        "vmv.v.v              v11, v28                         \n\t" \
        "vmv.v.v              v12, v17                         \n\t" \
        "vmv.v.v              v13, v21                         \n\t" \
        "vmv.v.v              v14, v25                         \n\t" \
        "vmv.v.v              v15, v29                         \n\t" \
        "vmv.v.v              v16, v18                         \n\t" \
        "vmv.v.v              v17, v22                         \n\t" \
        "vmv.v.v              v18, v26                         \n\t" \
        "vmv.v.v              v20, v19                         \n\t" \
        "vmv.v.v              v19, v30                         \n\t" \
        "vmv.v.v              v21, v23                         \n\t" \
        "vmv.v.v              v22, v27                         \n\t" \
        "vmv.v.v              v23, v31                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v8, v8, zero                     \n\t" \
        "vnclip.wx            v12, v16, zero                   \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x5_stride1(size_t          m,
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
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(IME1_DQ_BODY_CONV1X5_STRIDE1 IME1_DEQUANT_STORE_8X16_F32
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_DQ_BODY_CONV1X5_STRIDE1 IME1_DEQUANT_STORE_8X16_F16
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    }
}

#undef IME1_DQ_BODY_CONV1X5_STRIDE1

static inline void _spe_sliding_gemm_impl_8x16c8s3_conv1x7_stride1(size_t          m,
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

        "srli                 t2, %[KC], 1                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t"

        CONV1x7_8x16c8_PRELOAD

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        CONV1x7_8x16c8s3_M1 CONV1x7_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        CONV1x7_8x16c8s3_M1 CONV1x7_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 1                     \n\t"
        "blez                 t2, POST_PROCESS%=               \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        CONV1x7_8x16c8_PRELOAD CONV1x7_8x16c8s3_T1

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
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2", "v3",
          "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

    return;
}

// clang-format off
#define IME1_DQ_BODY_CONV1X7_STRIDE1 \
        "li                   t1, 0XF0                         \n\t" \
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
        "add                  a2, %[A], %[ATS]                 \n\t" \
        "srli                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" \
        CONV1x7_8x16c8_PRELOAD \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t" \
        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" \
        CONV1x7_8x16c8s3_M1 CONV1x7_8x16c8s3_M2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t" \
        "TAIL_8x16c8s3_KC4%=:                                  \n\t" \
        CONV1x7_8x16c8s3_M1 CONV1x7_8x16c8s3_E2 \
        "TAIL_8x16c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, POST_PROCESS%=               \n\t" \
        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t" \
        CONV1x7_8x16c8_PRELOAD CONV1x7_8x16c8s3_T1 \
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
        "vwadd.vx             v8, v16, zero                    \n\t" \
        "vwadd.vx             v16, v20, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v16                          \n\t" \
        "vmv.v.v              v3, v20                          \n\t" \
        "vmv.v.v              v4, v9                           \n\t" \
        "vmv.v.v              v5, v13                          \n\t" \
        "vmv.v.v              v6, v17                          \n\t" \
        "vmv.v.v              v7, v21                          \n\t" \
        "vmv.v.v              v8, v10                          \n\t" \
        "vmv.v.v              v9, v14                          \n\t" \
        "vmv.v.v              v10, v18                         \n\t" \
        "vmv.v.v              v12, v11                         \n\t" \
        "vmv.v.v              v11, v22                         \n\t" \
        "vmv.v.v              v13, v15                         \n\t" \
        "vmv.v.v              v14, v19                         \n\t" \
        "vmv.v.v              v15, v23                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v0, v0, zero                     \n\t" \
        "vnclip.wx            v4, v8, zero                     \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v16, v24, zero                   \n\t" \
        "vwadd.vx             v24, v28, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v8, v16                          \n\t" \
        "vmv.v.v              v9, v20                          \n\t" \
        "vmv.v.v              v10, v24                         \n\t" \
        "vmv.v.v              v11, v28                         \n\t" \
        "vmv.v.v              v12, v17                         \n\t" \
        "vmv.v.v              v13, v21                         \n\t" \
        "vmv.v.v              v14, v25                         \n\t" \
        "vmv.v.v              v15, v29                         \n\t" \
        "vmv.v.v              v16, v18                         \n\t" \
        "vmv.v.v              v17, v22                         \n\t" \
        "vmv.v.v              v18, v26                         \n\t" \
        "vmv.v.v              v20, v19                         \n\t" \
        "vmv.v.v              v19, v30                         \n\t" \
        "vmv.v.v              v21, v23                         \n\t" \
        "vmv.v.v              v22, v27                         \n\t" \
        "vmv.v.v              v23, v31                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v8, v8, zero                     \n\t" \
        "vnclip.wx            v12, v16, zero                   \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x7_stride1(size_t          m,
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
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(IME1_DQ_BODY_CONV1X7_STRIDE1 IME1_DEQUANT_STORE_8X16_F32
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_DQ_BODY_CONV1X7_STRIDE1 IME1_DEQUANT_STORE_8X16_F16
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    }
}

#undef IME1_DQ_BODY_CONV1X7_STRIDE1

static inline void _spe_sliding_gemm_impl_8x16c8s3_conv1x11_stride1(size_t          m,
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

        "srli                 t2, %[KC], 1                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t"

        CONV1x11_8x16c8_PRELOAD

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        CONV1x11_8x16c8s3_M1 CONV1x11_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        CONV1x11_8x16c8s3_M1 CONV1x11_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 1                     \n\t"
        "blez                 t2, POST_PROCESS%=               \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        CONV1x11_8x16c8_PRELOAD CONV1x11_8x16c8s3_T1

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
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2", "v3",
          "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

    return;
}

// clang-format off
#define IME1_DQ_BODY_CONV1X11_STRIDE1 \
        "li                   t1, 0XF0                         \n\t" \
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
        "add                  a2, %[A], %[ATS]                 \n\t" \
        "add                  a3, a2, %[ATS]                   \n\t" \
        "srli                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t" \
        CONV1x11_8x16c8_PRELOAD \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t" \
        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" \
        CONV1x11_8x16c8s3_M1 CONV1x11_8x16c8s3_M2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t" \
        "TAIL_8x16c8s3_KC4%=:                                  \n\t" \
        CONV1x11_8x16c8s3_M1 CONV1x11_8x16c8s3_E2 \
        "TAIL_8x16c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, POST_PROCESS%=               \n\t" \
        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t" \
        CONV1x11_8x16c8_PRELOAD CONV1x11_8x16c8s3_T1 \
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
        "vwadd.vx             v8, v16, zero                    \n\t" \
        "vwadd.vx             v16, v20, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v16                          \n\t" \
        "vmv.v.v              v3, v20                          \n\t" \
        "vmv.v.v              v4, v9                           \n\t" \
        "vmv.v.v              v5, v13                          \n\t" \
        "vmv.v.v              v6, v17                          \n\t" \
        "vmv.v.v              v7, v21                          \n\t" \
        "vmv.v.v              v8, v10                          \n\t" \
        "vmv.v.v              v9, v14                          \n\t" \
        "vmv.v.v              v10, v18                         \n\t" \
        "vmv.v.v              v12, v11                         \n\t" \
        "vmv.v.v              v11, v22                         \n\t" \
        "vmv.v.v              v13, v15                         \n\t" \
        "vmv.v.v              v14, v19                         \n\t" \
        "vmv.v.v              v15, v23                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v0, v0, zero                     \n\t" \
        "vnclip.wx            v4, v8, zero                     \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v16, v24, zero                   \n\t" \
        "vwadd.vx             v24, v28, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v8, v16                          \n\t" \
        "vmv.v.v              v9, v20                          \n\t" \
        "vmv.v.v              v10, v24                         \n\t" \
        "vmv.v.v              v11, v28                         \n\t" \
        "vmv.v.v              v12, v17                         \n\t" \
        "vmv.v.v              v13, v21                         \n\t" \
        "vmv.v.v              v14, v25                         \n\t" \
        "vmv.v.v              v15, v29                         \n\t" \
        "vmv.v.v              v16, v18                         \n\t" \
        "vmv.v.v              v17, v22                         \n\t" \
        "vmv.v.v              v18, v26                         \n\t" \
        "vmv.v.v              v20, v19                         \n\t" \
        "vmv.v.v              v19, v30                         \n\t" \
        "vmv.v.v              v21, v23                         \n\t" \
        "vmv.v.v              v22, v27                         \n\t" \
        "vmv.v.v              v23, v31                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v8, v8, zero                     \n\t" \
        "vnclip.wx            v12, v16, zero                   \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_8x16c8s3_conv1x11_stride1(size_t          m,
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
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(IME1_DQ_BODY_CONV1X11_STRIDE1 IME1_DEQUANT_STORE_8X16_F32
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_DQ_BODY_CONV1X11_STRIDE1 IME1_DEQUANT_STORE_8X16_F16
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    }
}

#undef IME1_DQ_BODY_CONV1X11_STRIDE1

static inline void _spe_sliding_gemm_requant_impl_8x8x2c8s3_conv3x3_stride1(size_t          m,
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
                                                                            size_t          c_row_stride,
                                                                            size_t          c_channel_stride,
                                                                            int32_t         min_value,
                                                                            int32_t         max_value,
                                                                            int32_t         zero_point) {
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 8);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(
        // set mask
        "li                   t3, 0XF0                         \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t3                           \n\t"
        // set kh
        "li                   t3, 3                            \n\t"
        // cols_sum ptr
        "addi                 a1, %[COLS_SUM], -4*4            \n\t"
        "addi                 a2, %[COLS_SUM], 0               \n\t"
        "addi                 a3, %[COLS_SUM], 4*4             \n\t"

        "vle32.v              v16, (a2)                        \n\t"
        "vle32.v              v18, (a3)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"

        "vle32.v              v16, (a1), v0.t                  \n\t"
        "vle32.v              v18, (a2), v0.t                  \n\t"

        "vmv.v.v              v17, v16                         \n\t"
        "vmv.v.v              v20, v16                         \n\t"
        "vmv.v.v              v21, v16                         \n\t"
        "vmv.v.v              v24, v16                         \n\t"
        "vmv.v.v              v25, v16                         \n\t"
        "vmv.v.v              v28, v16                         \n\t"
        "vmv.v.v              v29, v16                         \n\t"

        "vmv.v.v              v19, v18                         \n\t"
        "vmv.v.v              v22, v18                         \n\t"
        "vmv.v.v              v23, v18                         \n\t"
        "vmv.v.v              v26, v18                         \n\t"
        "vmv.v.v              v27, v18                         \n\t"
        "vmv.v.v              v30, v18                         \n\t"
        "vmv.v.v              v31, v18                         \n\t"

        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t"
        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 4*8                    \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "addi                 a2, %[A], 4*8                    \n\t"
        "add                  a3, %[A], %[ATS]                 \n\t"

        "add                  %[A], %[A], %[ARS]               \n\t"

        "addi                 a4, %[A], 0                      \n\t"
        "addi                 a5, %[A], 4*8                    \n\t"
        "add                  a6, %[A], %[ATS]                 \n\t"

        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x8x2c8s3_KC1%=         \n\t"

        CONV3x3_8x8x2c8_PRELOAD

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x8x2c8s3_KC4%=         \n\t"

        "MAINLOOP_8x8x2c8s3_KC4%=:                             \n\t"

        CONV3x3_8x8x2c8_M1 CONV3x3_8x8x2c8_M2

            CONV3x3_8x8x2c8_M3 CONV3x3_8x8x2c8_M4

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x8x2c8s3_KC4%=     \n\t"

        "TAIL_8x8x2c8s3_KC4%=:                                 \n\t"

        CONV3x3_8x8x2c8_M1 CONV3x3_8x8x2c8_M2

            CONV3x3_8x8x2c8_M3 CONV3x3_8x8x2c8_E4

        "TAIL_8x8x2c8s3_KC1%=:                                 \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x8x2c8s3_KC1%=:                             \n\t"

        CONV3x3_8x8x2c8_PRELOAD

        CONV3x3_8x8x2c8_T1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x8x2c8s3_KC1%=     \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 %[W], %[W], 3*8*8                \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        // set scale-ptr
        "addi                 a1, %[SCALE], -4*4               \n\t"
        "addi                 a2, %[SCALE], 0                  \n\t"
        "addi                 a3, %[SCALE], 4*4*1              \n\t"

        "li                   t3, 0XF0                         \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t3                           \n\t"

        "vle32.v              v9, (a2)                         \n\t"
        "vle32.v              v11, (a3)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"

        "vle32.v              v9, (a1), v0.t                   \n\t"
        "vle32.v              v11, (a2), v0.t                  \n\t"

        "vmv.v.v              v8, v9                           \n\t"
        "vmv.v.v              v10, v11                         \n\t"

        "vmv.v.v              v12, v9                          \n\t"
        "vmv.v.v              v13, v9                          \n\t"
        "vmv.v.v              v14, v11                         \n\t"
        "vmv.v.v              v15, v11                         \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfcvt.f.x.v          v16, v16                         \n\t"
        "vfcvt.f.x.v          v24, v24                         \n\t"
        "vfmul.vv             v16, v16, v8                     \n\t"
        "vfmul.vv             v24, v24, v8                     \n\t"

        // bias
        "blez                 %[BIAS], CLIP%=                  \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"

        // set BIAS ptr
        "addi                 a1, %[BIAS], -4*4                \n\t"
        "addi                 a2, %[BIAS], 0                   \n\t"
        "addi                 a3, %[BIAS], 4*4                 \n\t"

        "vle32.v              v8, (a2)                         \n\t"
        "vle32.v              v10, (a3)                        \n\t"

        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v8, (a1), v0.t                   \n\t"
        "vle32.v              v10, (a2), v0.t                  \n\t"

        "vmv.v.v              v9, v8                           \n\t"
        "vmv.v.v              v12, v8                          \n\t"
        "vmv.v.v              v13, v8                          \n\t"
        "vmv.v.v              v11, v10                         \n\t"
        "vmv.v.v              v14, v10                         \n\t"
        "vmv.v.v              v15, v10                         \n\t"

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

        "vmv.v.v              v18, v1                          \n\t"
        "vmv.v.v              v19, v5                          \n\t"

        "vmv.v.v              v20, v2                          \n\t"
        "vmv.v.v              v21, v6                          \n\t"

        "vmv.v.v              v22, v3                          \n\t"
        "vmv.v.v              v23, v7                          \n\t"

        "vmv.v.v              v0, v8                           \n\t"
        "vmv.v.v              v1, v12                          \n\t"

        "vmv.v.v              v2, v9                           \n\t"
        "vmv.v.v              v3, v13                          \n\t"

        "vmv.v.v              v4, v10                          \n\t"
        "vmv.v.v              v5, v14                          \n\t"

        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v20, v0, zero                    \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vwadd.vx             v0, v24, zero                    \n\t"
        "vwadd.vx             v8, v28, zero                    \n\t"

        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t"

        "vmv.v.v              v24, v0                          \n\t"
        "vmv.v.v              v25, v4                          \n\t"

        "vmv.v.v              v26, v1                          \n\t"
        "vmv.v.v              v27, v5                          \n\t"

        "vmv.v.v              v28, v2                          \n\t"
        "vmv.v.v              v29, v6                          \n\t"

        "vmv.v.v              v30, v3                          \n\t"
        "vmv.v.v              v31, v7                          \n\t"

        "vmv.v.v              v0, v8                           \n\t"
        "vmv.v.v              v1, v12                          \n\t"

        "vmv.v.v              v2, v9                           \n\t"
        "vmv.v.v              v3, v13                          \n\t"

        "vmv.v.v              v4, v10                          \n\t"
        "vmv.v.v              v5, v14                          \n\t"

        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v28, v0, zero                    \n\t"

        "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v17, v17, zero                   \n\t"
        "vnclip.wx            v18, v18, zero                   \n\t"
        "vnclip.wx            v19, v19, zero                   \n\t"
        "vnclip.wx            v20, v20, zero                   \n\t"
        "vnclip.wx            v21, v21, zero                   \n\t"
        "vnclip.wx            v22, v22, zero                   \n\t"
        "vnclip.wx            v23, v23, zero                   \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v25, v25, zero                   \n\t"
        "vnclip.wx            v26, v26, zero                   \n\t"
        "vnclip.wx            v27, v27, zero                   \n\t"
        "vnclip.wx            v28, v28, zero                   \n\t"
        "vnclip.wx            v29, v29, zero                   \n\t"
        "vnclip.wx            v30, v30, zero                   \n\t"
        "vnclip.wx            v31, v31, zero                   \n\t"

        "vsetvli              t0, zero, e16, m8, tu, mu        \n\t"
        "vsadd.vx             v16, v16, %[ZP]                  \n\t"
        "vsadd.vx             v24, v24, %[ZP]                  \n\t"

        "vsetvli              t0, zero, e8, mf4, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v17, v17, zero                   \n\t"
        "vnclip.wx            v18, v18, zero                   \n\t"
        "vnclip.wx            v19, v19, zero                   \n\t"
        "vnclip.wx            v20, v20, zero                   \n\t"
        "vnclip.wx            v21, v21, zero                   \n\t"
        "vnclip.wx            v22, v22, zero                   \n\t"
        "vnclip.wx            v23, v23, zero                   \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v25, v25, zero                   \n\t"
        "vnclip.wx            v26, v26, zero                   \n\t"
        "vnclip.wx            v27, v27, zero                   \n\t"
        "vnclip.wx            v28, v28, zero                   \n\t"
        "vnclip.wx            v29, v29, zero                   \n\t"
        "vnclip.wx            v30, v30, zero                   \n\t"
        "vnclip.wx            v31, v31, zero                   \n\t"
        "vsetvli              t0, zero, e8, m8, tu, mu         \n\t"
        "vmax.vx              v16, v16, %[MIN]                 \n\t"
        "vmax.vx              v24, v24, %[MIN]                 \n\t"
        "vmin.vx              v16, v16, %[MAX]                 \n\t"
        "vmin.vx              v24, v24, %[MAX]                 \n\t"

        "vsetvli              t0, %[N], e8, mf4, tu, mu        \n\t"
        "add                  s1, %[C], zero                   \n\t"
        "add                  s2, %[C], %[CRS]                 \n\t"

        "addi                 t3, %[M], 0                      \n\t"
        "addi                 t2, %[M], 0                      \n\t"

        "vse8.v               v16, (s1)                        \n\t"
        "add                  s1, s1, %[CS]                    \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "blez                 t3, H2%=                         \n\t"

        "vse8.v               v17, (s1)                        \n\t"
        "add                  s1, s1, %[CS]                    \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "blez                 t3, H2%=                         \n\t"

        "vse8.v               v18, (s1)                        \n\t"
        "add                  s1, s1, %[CS]                    \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "blez                 t3, H2%=                         \n\t"

        "vse8.v               v19, (s1)                        \n\t"
        "add                  s1, s1, %[CS]                    \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "blez                 t3, H2%=                         \n\t"

        "vse8.v               v20, (s1)                        \n\t"
        "add                  s1, s1, %[CS]                    \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "blez                 t3, H2%=                         \n\t"

        "vse8.v               v21, (s1)                        \n\t"
        "add                  s1, s1, %[CS]                    \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "blez                 t3, H2%=                         \n\t"

        "vse8.v               v22, (s1)                        \n\t"
        "add                  s1, s1, %[CS]                    \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "blez                 t3, H2%=                         \n\t"

        "vse8.v               v23, (s1)                        \n\t"

        "H2%=:                                                 \n\t"
        "blez                 %[CRS], QUIT%=                   \n\t"

        "vse8.v               v24, (s2)                        \n\t"
        "add                  s2, s2, %[CS]                    \n\t"
        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, QUIT%=                       \n\t"

        "vse8.v               v25, (s2)                        \n\t"
        "add                  s2, s2, %[CS]                    \n\t"
        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, QUIT%=                       \n\t"

        "vse8.v               v26, (s2)                        \n\t"
        "add                  s2, s2, %[CS]                    \n\t"
        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, QUIT%=                       \n\t"

        "vse8.v               v27, (s2)                        \n\t"
        "add                  s2, s2, %[CS]                    \n\t"
        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, QUIT%=                       \n\t"

        "vse8.v               v28, (s2)                        \n\t"
        "add                  s2, s2, %[CS]                    \n\t"
        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, QUIT%=                       \n\t"

        "vse8.v               v29, (s2)                        \n\t"
        "add                  s2, s2, %[CS]                    \n\t"
        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, QUIT%=                       \n\t"

        "vse8.v               v30, (s2)                        \n\t"
        "add                  s2, s2, %[CS]                    \n\t"
        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, QUIT%=                       \n\t"

        "vse8.v               v31, (s2)                        \n\t"

        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
          [ARS] "r"(a_row_stride), [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
          [SCALE] "r"(scale), [CRS] "r"(c_row_stride)
        : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "a6", "s1", "s2", "v0", "v1", "v2", "v3",
          "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

    return;
}

// clang-format off
#define IME1_DQ_BODY_8X8X2_CONV3X3_S1 \
        "li                   t3, 0XF0                         \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "vmv.s.x              v0, t3                           \n\t" \
        "li                   t3, 3                            \n\t" \
        "addi                 a1, %[COLS_SUM], -4*4            \n\t" \
        "addi                 a2, %[COLS_SUM], 0               \n\t" \
        "addi                 a3, %[COLS_SUM], 4*4             \n\t" \
        "vle32.v              v16, (a2)                        \n\t" \
        "vle32.v              v18, (a3)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v16, (a1), v0.t                  \n\t" \
        "vle32.v              v18, (a2), v0.t                  \n\t" \
        "vmv.v.v              v17, v16                         \n\t" \
        "vmv.v.v              v20, v16                         \n\t" \
        "vmv.v.v              v21, v16                         \n\t" \
        "vmv.v.v              v24, v16                         \n\t" \
        "vmv.v.v              v25, v16                         \n\t" \
        "vmv.v.v              v28, v16                         \n\t" \
        "vmv.v.v              v29, v16                         \n\t" \
        "vmv.v.v              v19, v18                         \n\t" \
        "vmv.v.v              v22, v18                         \n\t" \
        "vmv.v.v              v23, v18                         \n\t" \
        "vmv.v.v              v26, v18                         \n\t" \
        "vmv.v.v              v27, v18                         \n\t" \
        "vmv.v.v              v30, v18                         \n\t" \
        "vmv.v.v              v31, v18                         \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t" \
        "START%=:                                              \n\t" \
        "addi                 s1, %[W], 0                      \n\t" \
        "addi                 s2, %[W], 4*8                    \n\t" \
        "addi                 a1, %[A], 0                      \n\t" \
        "addi                 a2, %[A], 4*8                    \n\t" \
        "add                  a3, %[A], %[ATS]                 \n\t" \
        "add                  %[A], %[A], %[ARS]               \n\t" \
        "addi                 a4, %[A], 0                      \n\t" \
        "addi                 a5, %[A], 4*8                    \n\t" \
        "add                  a6, %[A], %[ATS]                 \n\t" \
        "srli                 t2, %[KC], 2                     \n\t" \
        "blez                 t2, TAIL_8x8x2c8s3_KC1%=         \n\t" \
        CONV3x3_8x8x2c8_PRELOAD \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x8x2c8s3_KC4%=         \n\t" \
        "MAINLOOP_8x8x2c8s3_KC4%=:                             \n\t" \
        CONV3x3_8x8x2c8_M1 CONV3x3_8x8x2c8_M2 \
            CONV3x3_8x8x2c8_M3 CONV3x3_8x8x2c8_M4 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x8x2c8s3_KC4%=     \n\t" \
        "TAIL_8x8x2c8s3_KC4%=:                                 \n\t" \
        CONV3x3_8x8x2c8_M1 CONV3x3_8x8x2c8_M2 \
            CONV3x3_8x8x2c8_M3 CONV3x3_8x8x2c8_E4 \
        "TAIL_8x8x2c8s3_KC1%=:                                 \n\t" \
        "andi                 t2, %[KC], 3                     \n\t" \
        "blez                 t2, SLIDEDOWN%=                  \n\t" \
        "TAILLOOP_8x8x2c8s3_KC1%=:                             \n\t" \
        CONV3x3_8x8x2c8_PRELOAD \
            CONV3x3_8x8x2c8_T1 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, TAILLOOP_8x8x2c8s3_KC1%=     \n\t" \
        "SLIDEDOWN%=:                                          \n\t" \
        "addi                 %[W], %[W], 3*8*8                \n\t" \
        "addi                 t3, t3, -1                       \n\t" \
        "bgtz                 t3, START%=                      \n\t" \
        "POST_PROCESS%=:                                       \n\t" \
        "addi                 a1, %[SCALE], -4*4               \n\t" \
        "addi                 a2, %[SCALE], 0                  \n\t" \
        "addi                 a3, %[SCALE], 4*4*1              \n\t" \
        "li                   t3, 0XF0                         \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "vmv.s.x              v0, t3                           \n\t" \
        "vle32.v              v9, (a2)                         \n\t" \
        "vle32.v              v11, (a3)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v9, (a1), v0.t                   \n\t" \
        "vle32.v              v11, (a2), v0.t                  \n\t" \
        "vmv.v.v              v8, v9                           \n\t" \
        "vmv.v.v              v10, v11                         \n\t" \
        "vmv.v.v              v12, v9                          \n\t" \
        "vmv.v.v              v13, v9                          \n\t" \
        "vmv.v.v              v14, v11                         \n\t" \
        "vmv.v.v              v15, v11                         \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfcvt.f.x.v          v16, v16                         \n\t" \
        "vfcvt.f.x.v          v24, v24                         \n\t" \
        "vfmul.vv             v16, v16, v8                     \n\t" \
        "vfmul.vv             v24, v24, v8                     \n\t" \
        "blez                 %[BIAS], CLIP%=                  \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "addi                 a1, %[BIAS], -4*4                \n\t" \
        "addi                 a2, %[BIAS], 0                   \n\t" \
        "addi                 a3, %[BIAS], 4*4                 \n\t" \
        "vle32.v              v8, (a2)                         \n\t" \
        "vle32.v              v10, (a3)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v8, (a1), v0.t                   \n\t" \
        "vle32.v              v10, (a2), v0.t                  \n\t" \
        "vmv.v.v              v9, v8                           \n\t" \
        "vmv.v.v              v12, v8                          \n\t" \
        "vmv.v.v              v13, v8                          \n\t" \
        "vmv.v.v              v11, v10                         \n\t" \
        "vmv.v.v              v14, v10                         \n\t" \
        "vmv.v.v              v15, v10                         \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfadd.vv             v16, v16, v8                     \n\t" \
        "vfadd.vv             v24, v24, v8                     \n\t" \
        "CLIP%=:                                               \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v0, v16, zero                    \n\t" \
        "vwadd.vx             v8, v20, zero                    \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v16, v0                          \n\t" \
        "vmv.v.v              v17, v4                          \n\t" \
        "vmv.v.v              v18, v1                          \n\t" \
        "vmv.v.v              v19, v5                          \n\t" \
        "vmv.v.v              v20, v2                          \n\t" \
        "vmv.v.v              v21, v6                          \n\t" \
        "vmv.v.v              v22, v3                          \n\t" \
        "vmv.v.v              v23, v7                          \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v9                           \n\t" \
        "vmv.v.v              v3, v13                          \n\t" \
        "vmv.v.v              v4, v10                          \n\t" \
        "vmv.v.v              v5, v14                          \n\t" \
        "vmv.v.v              v6, v11                          \n\t" \
        "vmv.v.v              v7, v15                          \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v16, v16, zero                   \n\t" \
        "vnclip.wx            v20, v0, zero                    \n\t" \
        "vwadd.vx             v0, v24, zero                    \n\t" \
        "vwadd.vx             v8, v28, zero                    \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v24, v0                          \n\t" \
        "vmv.v.v              v25, v4                          \n\t" \
        "vmv.v.v              v26, v1                          \n\t" \
        "vmv.v.v              v27, v5                          \n\t" \
        "vmv.v.v              v28, v2                          \n\t" \
        "vmv.v.v              v29, v6                          \n\t" \
        "vmv.v.v              v30, v3                          \n\t" \
        "vmv.v.v              v31, v7                          \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v9                           \n\t" \
        "vmv.v.v              v3, v13                          \n\t" \
        "vmv.v.v              v4, v10                          \n\t" \
        "vmv.v.v              v5, v14                          \n\t" \
        "vmv.v.v              v6, v11                          \n\t" \
        "vmv.v.v              v7, v15                          \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v24, v24, zero                   \n\t" \
        "vnclip.wx            v28, v0, zero                    \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_8x8x2c8s3_conv3x3_stride1(size_t          m,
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
                                                                            size_t          c_row_stride,
                                                                            size_t          c_channel_stride,
                                                                            float           min_value,
                                                                            float           max_value) {
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 8);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(IME1_DQ_BODY_8X8X2_CONV3X3_S1 IME1_DEQUANT_STORE_H2_8X8("vse32.v", "e32, m1", "")
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum),
                           [BIAS] "r"(bias), [SCALE] "r"(scale), [CRS] "r"(c_row_stride)
                         : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "a6", "s1", "s2", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    } else {
        __asm__ volatile(
            IME1_DQ_BODY_8X8X2_CONV3X3_S1 IME1_DEQUANT_STORE_H2_8X8("vse16.v", "e16, mf2", IME1_NARROW_V16_V31_F16)
            : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
            : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
              [ARS] "r"(a_row_stride), [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
              [SCALE] "r"(scale), [CRS] "r"(c_row_stride)
            : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "a6", "s1", "s2", "v0", "v1", "v2", "v3",
              "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
              "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

#undef IME1_DQ_BODY_8X8X2_CONV3X3_S1

static inline void _spe_sliding_gemm_requant_impl_16x4c8s3_conv3x3_stride1(size_t          m,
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
                                                                           int32_t         zero_point) {
    SPE_ASSERT(m <= 16);
    SPE_ASSERT(n <= 4);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(
        // set mask
        "li                   t2, 0XF0                         \n\t"
        // set kh
        "li                   t3, 3                            \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t2                           \n\t"
        // cols_sum ptr
        "addi                 a1, %[COLS_SUM], -4*4            \n\t"
        "addi                 a2, %[COLS_SUM], 0               \n\t"
        "vle32.v              v24, (a2)                        \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v24, (a1), v0.t                  \n\t"
        "vmv.v.v              v25, v24                         \n\t"
        "vmv.v.v              v26, v24                         \n\t"
        "vmv.v.v              v27, v24                         \n\t"
        "vmv.v.v              v28, v24                         \n\t"
        "vmv.v.v              v29, v24                         \n\t"
        "vmv.v.v              v30, v24                         \n\t"
        "vmv.v.v              v31, v24                         \n\t"
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t"

        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 4*8                    \n\t"
        "addi                 s3, %[W], 4*8*2                  \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "addi                 a2, %[A], 4*8                    \n\t"
        "addi                 a3, %[A], 4*8*2                  \n\t"
        "addi                 a4, %[A], 4*8*3                  \n\t"
        "add                  a5, %[A], %[ATS]                 \n\t"

        "add                  %[A], %[A], %[ARS]               \n\t"
        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_16x4c8s3_KC1%=          \n\t"

        CONV3x3_16x4c8s3_PRELOAD

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_16x4c8s3_KC4%=          \n\t"
        "MAINLOOP_16x4c8s3_KC4%=:                              \n\t"

        CONV3x3_16x4c8s3_M1 CONV3x3_16x4c8s3_M2

            CONV3x3_16x4c8s3_M1 CONV3x3_16x4c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_16x4c8s3_KC4%=      \n\t"

        "TAIL_16x4c8s3_KC4%=:                                  \n\t"

        CONV3x3_16x4c8s3_M1 CONV3x3_16x4c8s3_M2

            CONV3x3_16x4c8s3_E1 CONV3x3_16x4c8s3_E2

        "TAIL_16x4c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_16x4c8s3_KC1%=:                              \n\t"

        CONV3x3_16x4c8s3_PRELOAD_T CONV3x3_16x4c8s3_E2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_16x4c8s3_KC1%=      \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "addi                 %[W], %[W], 3*8*4                \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        // set scale-ptr
        "addi                 a1, %[SCALE], -4*4               \n\t"
        "addi                 a2, %[SCALE], 0                  \n\t"

        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vle32.v              v8, (a2)                         \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v8, (a1), v0.t                   \n\t"
        "vmv.v.v              v9, v8                           \n\t"
        "vmv.v.v              v10, v8                          \n\t"
        "vmv.v.v              v11, v8                          \n\t"
        "vmv.v.v              v12, v8                          \n\t"
        "vmv.v.v              v13, v8                          \n\t"
        "vmv.v.v              v14, v8                          \n\t"
        "vmv.v.v              v15, v8                          \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfcvt.f.x.v          v24, v24                         \n\t"
        "vfmul.vv             v24, v24, v8                     \n\t"
        // bias
        "blez                 %[BIAS], CLIP%=                  \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        // set BIAS ptr
        "addi                 a1, %[BIAS], -4*4                \n\t"
        "addi                 a2, %[BIAS], 0                   \n\t"
        "vle32.v              v16, (a2)                        \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v16, (a1), v0.t                  \n\t"
        "vmv.v.v              v17, v16                         \n\t"
        "vmv.v.v              v18, v16                         \n\t"
        "vmv.v.v              v19, v16                         \n\t"
        "vmv.v.v              v20, v16                         \n\t"
        "vmv.v.v              v21, v16                         \n\t"
        "vmv.v.v              v22, v16                         \n\t"
        "vmv.v.v              v23, v16                         \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfadd.vv             v24, v24, v16                    \n\t"

        "CLIP%=:                                               \n\t"
        "vfcvt.x.f.v          v24, v24                         \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vwadd.vx             v0, v24, zero                    \n\t"
        "vwadd.vx             v8, v28, zero                    \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vnclip.wx            v0, v0, zero                     \n\t"
        "vnclip.wx            v1, v1, zero                     \n\t"
        "vnclip.wx            v2, v2, zero                     \n\t"
        "vnclip.wx            v3, v3, zero                     \n\t"
        "vnclip.wx            v4, v4, zero                     \n\t"
        "vnclip.wx            v5, v5, zero                     \n\t"
        "vnclip.wx            v6, v6, zero                     \n\t"
        "vnclip.wx            v7, v7, zero                     \n\t"
        "vnclip.wx            v8, v8, zero                     \n\t"
        "vnclip.wx            v9, v9, zero                     \n\t"
        "vnclip.wx            v10, v10, zero                   \n\t"
        "vnclip.wx            v11, v11, zero                   \n\t"
        "vnclip.wx            v12, v12, zero                   \n\t"
        "vnclip.wx            v13, v13, zero                   \n\t"
        "vnclip.wx            v14, v14, zero                   \n\t"
        "vnclip.wx            v15, v15, zero                   \n\t"
        "srai                 a1, %[ZP], 16                    \n\t"
        "srai                 a2, %[ZP], 8                     \n\t"
        "andi                 a3, %[ZP], 0xff                  \n\t"
        "andi                 a2, a2, 0xff                     \n\t"

        "vsetvli              t0, zero, e16, mf4, tu, mu       \n\t"
        "vnclip.wx            v0, v0, zero                     \n\t"
        "vnclip.wx            v1, v1, zero                     \n\t"
        "vnclip.wx            v2, v2, zero                     \n\t"
        "vnclip.wx            v3, v3, zero                     \n\t"
        "vnclip.wx            v4, v4, zero                     \n\t"
        "vnclip.wx            v5, v5, zero                     \n\t"
        "vnclip.wx            v6, v6, zero                     \n\t"
        "vnclip.wx            v7, v7, zero                     \n\t"
        "vnclip.wx            v8, v8, zero                     \n\t"
        "vnclip.wx            v9, v9, zero                     \n\t"
        "vnclip.wx            v10, v10, zero                   \n\t"
        "vnclip.wx            v11, v11, zero                   \n\t"
        "vnclip.wx            v12, v12, zero                   \n\t"
        "vnclip.wx            v13, v13, zero                   \n\t"
        "vnclip.wx            v14, v14, zero                   \n\t"
        "vnclip.wx            v15, v15, zero                   \n\t"

        "vsadd.vx             v0, v0, a1                       \n\t"
        "vsadd.vx             v1, v1, a1                       \n\t"
        "vsadd.vx             v2, v2, a1                       \n\t"
        "vsadd.vx             v3, v3, a1                       \n\t"
        "vsadd.vx             v4, v4, a1                       \n\t"
        "vsadd.vx             v5, v5, a1                       \n\t"
        "vsadd.vx             v6, v6, a1                       \n\t"
        "vsadd.vx             v7, v7, a1                       \n\t"
        "vsadd.vx             v8, v8, a1                       \n\t"
        "vsadd.vx             v9, v9, a1                       \n\t"
        "vsadd.vx             v10, v10, a1                     \n\t"
        "vsadd.vx             v11, v11, a1                     \n\t"
        "vsadd.vx             v12, v12, a1                     \n\t"
        "vsadd.vx             v13, v13, a1                     \n\t"
        "vsadd.vx             v14, v14, a1                     \n\t"
        "vsadd.vx             v15, v15, a1                     \n\t"

        "SAVE_RESULT%=:                                        \n\t"
        "vsetvli              t0, zero, e8, mf8, tu, mu        \n\t"
        "vnclip.wx            v0, v0, zero                     \n\t"
        "vnclip.wx            v1, v1, zero                     \n\t"
        "vnclip.wx            v2, v2, zero                     \n\t"
        "vnclip.wx            v3, v3, zero                     \n\t"
        "vnclip.wx            v4, v4, zero                     \n\t"
        "vnclip.wx            v5, v5, zero                     \n\t"
        "vnclip.wx            v6, v6, zero                     \n\t"
        "vnclip.wx            v7, v7, zero                     \n\t"
        "vnclip.wx            v8, v8, zero                     \n\t"
        "vnclip.wx            v9, v9, zero                     \n\t"
        "vnclip.wx            v10, v10, zero                   \n\t"
        "vnclip.wx            v11, v11, zero                   \n\t"
        "vnclip.wx            v12, v12, zero                   \n\t"
        "vnclip.wx            v13, v13, zero                   \n\t"
        "vnclip.wx            v14, v14, zero                   \n\t"
        "vnclip.wx            v15, v15, zero                   \n\t"

        "vmax.vx              v0, v0, a3                       \n\t"
        "vmax.vx              v1, v1, a3                       \n\t"
        "vmax.vx              v2, v2, a3                       \n\t"
        "vmax.vx              v3, v3, a3                       \n\t"
        "vmax.vx              v4, v4, a3                       \n\t"
        "vmax.vx              v5, v5, a3                       \n\t"
        "vmax.vx              v6, v6, a3                       \n\t"
        "vmax.vx              v7, v7, a3                       \n\t"
        "vmax.vx              v8, v8, a3                       \n\t"
        "vmax.vx              v9, v9, a3                       \n\t"
        "vmax.vx              v10, v10, a3                     \n\t"
        "vmax.vx              v11, v11, a3                     \n\t"
        "vmax.vx              v12, v12, a3                     \n\t"
        "vmax.vx              v13, v13, a3                     \n\t"
        "vmax.vx              v14, v14, a3                     \n\t"
        "vmax.vx              v15, v15, a3                     \n\t"

        "vmin.vx              v16, v0, a2                      \n\t"
        "vmin.vx              v17, v1, a2                      \n\t"
        "vmin.vx              v18, v2, a2                      \n\t"
        "vmin.vx              v19, v3, a2                      \n\t"
        "vmin.vx              v20, v4, a2                      \n\t"
        "vmin.vx              v21, v5, a2                      \n\t"
        "vmin.vx              v22, v6, a2                      \n\t"
        "vmin.vx              v23, v7, a2                      \n\t"
        "vmin.vx              v24, v8, a2                      \n\t"
        "vmin.vx              v25, v9, a2                      \n\t"
        "vmin.vx              v26, v10, a2                     \n\t"
        "vmin.vx              v27, v11, a2                     \n\t"
        "vmin.vx              v28, v12, a2                     \n\t"
        "vmin.vx              v29, v13, a2                     \n\t"
        "vmin.vx              v30, v14, a2                     \n\t"
        "vmin.vx              v31, v15, a2                     \n\t"

        "vsetvli              t0, %[N], e8, mf8, tu, mu        \n\t"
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
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v24, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v25, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v26, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v27, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v28, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v29, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v30, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v31, (%[C])                      \n\t"

        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride), [CS] "r"(c_stride),
          [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale), [N] "r"(n)
        : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "s1", "s2", "s3", "v0", "v1", "v2", "v3",
          "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

    return;
}

// clang-format off
#define IME1_16X4_CONV3X3_S1_BODY \
        "li                   t2, 0XF0                         \n\t" \
        "li                   t3, 3                            \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "vmv.s.x              v0, t2                           \n\t" \
        "addi                 a1, %[COLS_SUM], -4*4            \n\t" \
        "addi                 a2, %[COLS_SUM], 0               \n\t" \
        "vle32.v              v24, (a2)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v24, (a1), v0.t                  \n\t" \
        "vmv.v.v              v25, v24                         \n\t" \
        "vmv.v.v              v26, v24                         \n\t" \
        "vmv.v.v              v27, v24                         \n\t" \
        "vmv.v.v              v28, v24                         \n\t" \
        "vmv.v.v              v29, v24                         \n\t" \
        "vmv.v.v              v30, v24                         \n\t" \
        "vmv.v.v              v31, v24                         \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t" \
        "START%=:                                              \n\t" \
        "addi                 s1, %[W], 0                      \n\t" \
        "addi                 s2, %[W], 4*8                    \n\t" \
        "addi                 s3, %[W], 4*8*2                  \n\t" \
        "addi                 a1, %[A], 0                      \n\t" \
        "addi                 a2, %[A], 4*8                    \n\t" \
        "addi                 a3, %[A], 4*8*2                  \n\t" \
        "addi                 a4, %[A], 4*8*3                  \n\t" \
        "add                  a5, %[A], %[ATS]                 \n\t" \
        "add                  %[A], %[A], %[ARS]               \n\t" \
        "srli                 t2, %[KC], 2                     \n\t" \
        "blez                 t2, TAIL_16x4c8s3_KC1%=          \n\t" \
        CONV3x3_16x4c8s3_PRELOAD \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_16x4c8s3_KC4%=          \n\t" \
        "MAINLOOP_16x4c8s3_KC4%=:                              \n\t" \
        CONV3x3_16x4c8s3_M1 CONV3x3_16x4c8s3_M2 \
            CONV3x3_16x4c8s3_M1 CONV3x3_16x4c8s3_M2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_16x4c8s3_KC4%=      \n\t" \
        "TAIL_16x4c8s3_KC4%=:                                  \n\t" \
        CONV3x3_16x4c8s3_M1 CONV3x3_16x4c8s3_M2 \
            CONV3x3_16x4c8s3_E1 CONV3x3_16x4c8s3_E2 \
        "TAIL_16x4c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 3                     \n\t" \
        "blez                 t2, SLIDEDOWN%=                  \n\t" \
        "TAILLOOP_16x4c8s3_KC1%=:                              \n\t" \
        CONV3x3_16x4c8s3_PRELOAD_T CONV3x3_16x4c8s3_E2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, TAILLOOP_16x4c8s3_KC1%=      \n\t" \
        "SLIDEDOWN%=:                                          \n\t" \
        "addi                 t3, t3, -1                       \n\t" \
        "addi                 %[W], %[W], 3*8*4                \n\t" \
        "bgtz                 t3, START%=                      \n\t" \
        "POST_PROCESS%=:                                       \n\t" \
        "addi                 a1, %[SCALE], -4*4               \n\t" \
        "addi                 a2, %[SCALE], 0                  \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "vle32.v              v8, (a2)                         \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v8, (a1), v0.t                   \n\t" \
        "vmv.v.v              v9, v8                           \n\t" \
        "vmv.v.v              v10, v8                          \n\t" \
        "vmv.v.v              v11, v8                          \n\t" \
        "vmv.v.v              v12, v8                          \n\t" \
        "vmv.v.v              v13, v8                          \n\t" \
        "vmv.v.v              v14, v8                          \n\t" \
        "vmv.v.v              v15, v8                          \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfcvt.f.x.v          v24, v24                         \n\t" \
        "vfmul.vv             v24, v24, v8                     \n\t" \
        "blez                 %[BIAS], CLIP%=                  \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "addi                 a1, %[BIAS], -4*4                \n\t" \
        "addi                 a2, %[BIAS], 0                   \n\t" \
        "vle32.v              v16, (a2)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v16, (a1), v0.t                  \n\t" \
        "vmv.v.v              v17, v16                         \n\t" \
        "vmv.v.v              v18, v16                         \n\t" \
        "vmv.v.v              v19, v16                         \n\t" \
        "vmv.v.v              v20, v16                         \n\t" \
        "vmv.v.v              v21, v16                         \n\t" \
        "vmv.v.v              v22, v16                         \n\t" \
        "vmv.v.v              v23, v16                         \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfadd.vv             v24, v24, v16                    \n\t" \
        "CLIP%=:                                               \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_16x4c8s3_conv3x3_stride1(size_t          m,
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
        __asm__ volatile(IME1_16X4_CONV3X3_S1_BODY
                         "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
                         "vfmax.vf             v24, v24, %[MIN]                 \n\t"
                         "vfmin.vf             v24, v24, %[MAX]                 \n\t"
                         "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
                         "vslidedown.vi        v16, v24, 4                      \n\t"
                         "vslidedown.vi        v17, v25, 4                      \n\t"
                         "vslidedown.vi        v18, v26, 4                      \n\t"
                         "vslidedown.vi        v19, v27, 4                      \n\t"
                         "vslidedown.vi        v20, v28, 4                      \n\t"
                         "vslidedown.vi        v21, v29, 4                      \n\t"
                         "vslidedown.vi        v22, v30, 4                      \n\t"
                         "vslidedown.vi        v23, v31, 4                      \n\t" IME1_DEQUANT_STORE_16X4_ROWS(
                             "vse32.v", "e32, mf2")
                         : [M] "+r"(m), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale), [N] "r"(n)
                         : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "s1", "s2", "s3", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_16X4_CONV3X3_S1_BODY
                         "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
                         "vfmax.vf             v24, v24, %[MIN]                 \n\t"
                         "vfmin.vf             v24, v24, %[MAX]                 \n\t"
                         "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"
                         "vfncvt.f.f.w         v24, v24                         \n\t"
                         "vfncvt.f.f.w         v25, v25                         \n\t"
                         "vfncvt.f.f.w         v26, v26                         \n\t"
                         "vfncvt.f.f.w         v27, v27                         \n\t"
                         "vfncvt.f.f.w         v28, v28                         \n\t"
                         "vfncvt.f.f.w         v29, v29                         \n\t"
                         "vfncvt.f.f.w         v30, v30                         \n\t"
                         "vfncvt.f.f.w         v31, v31                         \n\t"
                         "vslidedown.vi        v16, v24, 4                      \n\t"
                         "vslidedown.vi        v17, v25, 4                      \n\t"
                         "vslidedown.vi        v18, v26, 4                      \n\t"
                         "vslidedown.vi        v19, v27, 4                      \n\t"
                         "vslidedown.vi        v20, v28, 4                      \n\t"
                         "vslidedown.vi        v21, v29, 4                      \n\t"
                         "vslidedown.vi        v22, v30, 4                      \n\t"
                         "vslidedown.vi        v23, v31, 4                      \n\t" IME1_DEQUANT_STORE_16X4_ROWS(
                             "vse16.v", "e16, mf4")
                         : [M] "+r"(m), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale), [N] "r"(n)
                         : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "s1", "s2", "s3", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    }
}

#undef IME1_16X4_CONV3X3_S1_BODY

static inline void _spe_sliding_gemm_requant_impl_16x8c8s3_conv3x3_stride1(size_t          m,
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
                                                                           int32_t         zero_point) {
    SPE_ASSERT(m <= 16);
    SPE_ASSERT(n <= 8);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(
        // set mask
        "li                   t2, 0XF0                         \n\t"
        // set kh
        "li                   t3, 3                            \n\t"
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t"
        "vmv.s.x              v0, t2                           \n\t"
        // cols_sum ptr
        "addi                 a1, %[COLS_SUM], -4*4            \n\t"
        "addi                 a2, %[COLS_SUM], 0               \n\t"
        "addi                 a3, %[COLS_SUM], 4*4             \n\t"
        "vle32.v              v16, (a2)                        \n\t"
        "vle32.v              v18, (a3)                        \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v16, (a1), v0.t                  \n\t"
        "vle32.v              v18, (a2), v0.t                  \n\t"
        "vmv.v.v              v17, v16                         \n\t"
        "vmv.v.v              v20, v16                         \n\t"
        "vmv.v.v              v21, v16                         \n\t"
        "vmv.v.v              v24, v16                         \n\t"
        "vmv.v.v              v25, v16                         \n\t"
        "vmv.v.v              v28, v16                         \n\t"
        "vmv.v.v              v29, v16                         \n\t"
        "vmv.v.v              v19, v18                         \n\t"
        "vmv.v.v              v22, v18                         \n\t"
        "vmv.v.v              v23, v18                         \n\t"
        "vmv.v.v              v26, v18                         \n\t"
        "vmv.v.v              v27, v18                         \n\t"
        "vmv.v.v              v30, v18                         \n\t"
        "vmv.v.v              v31, v18                         \n\t"
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t"
        "START%=:                                              \n\t"
        // set weight ptr
        "addi                 s1, %[W], 0                      \n\t"
        "addi                 s2, %[W], 4*8                    \n\t"
        "addi                 s3, %[W], 4*8*2                  \n\t"
        "addi                 s4, %[W], 4*8*3                  \n\t"
        "addi                 s5, %[W], 4*8*4                  \n\t"
        "addi                 s6, %[W], 4*8*5                  \n\t"
        // set feature ptr
        "addi                 a1, %[A], 0                      \n\t"
        "addi                 a2, %[A], 4*8                    \n\t"
        "addi                 a3, %[A], 4*8*2                  \n\t"
        "addi                 a4, %[A], 4*8*3                  \n\t"
        "add                  a5, %[A], %[ATS]                 \n\t"
        "add                  %[A], %[A], %[ARS]               \n\t"
        "srli                 t2, %[KC], 1                     \n\t"
        "blez                 t2, TAIL_16x8c8s3_KC1%=          \n\t"

        CONV3x3_16x8c8s3_PRELOAD

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_16x8c8s3_KC4%=          \n\t"
        "MAINLOOP_16x8c8s3_KC4%=:                              \n\t"

        CONV3x3_16x8c8s3_M1 CONV3x3_16x8c8s3_M1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_16x8c8s3_KC4%=      \n\t"
        "TAIL_16x8c8s3_KC4%=:                                  \n\t"

        CONV3x3_16x8c8s3_M1 CONV3x3_16x8c8s3_E2

        "TAIL_16x8c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 1                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        CONV3x3_16x8c8s3_PRELOAD_T CONV3x3_16x8c8s3_T

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "addi                 %[W], %[W], 3*8*4*2              \n\t"
        "bgtz                 t3, START%=                      \n\t"
        "POST_PROCESS%=:                                       \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vwadd.vx             v0, v16, zero                    \n\t"
        "vwadd.vx             v8, v20, zero                    \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vmv.v.v              v16, v0                          \n\t"
        "vmv.v.v              v17, v4                          \n\t"
        "vmv.v.v              v18, v1                          \n\t"
        "vmv.v.v              v19, v5                          \n\t"
        "vmv.v.v              v20, v2                          \n\t"
        "vmv.v.v              v21, v6                          \n\t"
        "vmv.v.v              v22, v3                          \n\t"
        "vmv.v.v              v23, v7                          \n\t"
        "vmv.v.v              v0, v8                           \n\t"
        "vmv.v.v              v1, v12                          \n\t"
        "vmv.v.v              v2, v9                           \n\t"
        "vmv.v.v              v3, v13                          \n\t"
        "vmv.v.v              v4, v10                          \n\t"
        "vmv.v.v              v5, v14                          \n\t"
        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vnclip.wx            v16, v16, zero                   \n\t"
        "vnclip.wx            v20, v0, zero                    \n\t"
        "vwadd.vx             v0, v24, zero                    \n\t"
        "vwadd.vx             v8, v28, zero                    \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vmv.v.v              v24, v0                          \n\t"
        "vmv.v.v              v25, v4                          \n\t"
        "vmv.v.v              v26, v1                          \n\t"
        "vmv.v.v              v27, v5                          \n\t"
        "vmv.v.v              v28, v2                          \n\t"
        "vmv.v.v              v29, v6                          \n\t"
        "vmv.v.v              v30, v3                          \n\t"
        "vmv.v.v              v31, v7                          \n\t"

        "vmv.v.v              v0, v8                           \n\t"
        "vmv.v.v              v1, v12                          \n\t"
        "vmv.v.v              v2, v9                           \n\t"
        "vmv.v.v              v3, v13                          \n\t"
        "vmv.v.v              v4, v10                          \n\t"
        "vmv.v.v              v5, v14                          \n\t"
        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vnclip.wx            v24, v24, zero                   \n\t"
        "vnclip.wx            v28, v0, zero                    \n\t"
        // set scale-ptr
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vle32.v              v8, (%[SCALE])                   \n\t"
        "vmv.v.v              v9, v8                           \n\t"
        "vmv.v.v              v10, v8                          \n\t"
        "vmv.v.v              v11, v8                          \n\t"
        "vmv.v.v              v12, v8                          \n\t"
        "vmv.v.v              v13, v8                          \n\t"
        "vmv.v.v              v14, v8                          \n\t"
        "vmv.v.v              v15, v8                          \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfcvt.f.x.v          v16, v16                         \n\t"
        "vfcvt.f.x.v          v24, v24                         \n\t"
        "vfmul.vv             v16, v16, v8                     \n\t"
        "vfmul.vv             v24, v24, v8                     \n\t"
        // bias
        "blez                 %[BIAS], CLIP%=                  \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        // set BIAS ptr
        "vle32.v              v0, (%[BIAS])                    \n\t"
        "vmv.v.v              v1, v0                           \n\t"
        "vmv.v.v              v2, v0                           \n\t"
        "vmv.v.v              v3, v0                           \n\t"
        "vmv.v.v              v4, v0                           \n\t"
        "vmv.v.v              v4, v0                           \n\t"
        "vmv.v.v              v5, v0                           \n\t"
        "vmv.v.v              v6, v0                           \n\t"
        "vmv.v.v              v7, v0                           \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vfadd.vv             v16, v16, v0                     \n\t"
        "vfadd.vv             v24, v24, v0                     \n\t"
        "CLIP%=:                                               \n\t"
        "vfcvt.x.f.v          v0, v16                          \n\t"
        "vfcvt.x.f.v          v8, v24                          \n\t"
        "srai                 a1, %[ZP], 16                    \n\t"
        "srai                 a2, %[ZP], 8                     \n\t"
        "andi                 a3, %[ZP], 0xff                  \n\t"
        "andi                 a2, a2, 0xff                     \n\t"
        "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"
        "vnclip.wx            v0, v0, zero                     \n\t"
        "vnclip.wx            v1, v1, zero                     \n\t"
        "vnclip.wx            v2, v2, zero                     \n\t"
        "vnclip.wx            v3, v3, zero                     \n\t"
        "vnclip.wx            v4, v4, zero                     \n\t"
        "vnclip.wx            v5, v5, zero                     \n\t"
        "vnclip.wx            v6, v6, zero                     \n\t"
        "vnclip.wx            v7, v7, zero                     \n\t"
        "vnclip.wx            v8, v8, zero                     \n\t"
        "vnclip.wx            v9, v9, zero                     \n\t"
        "vnclip.wx            v10, v10, zero                   \n\t"
        "vnclip.wx            v11, v11, zero                   \n\t"
        "vnclip.wx            v12, v12, zero                   \n\t"
        "vnclip.wx            v13, v13, zero                   \n\t"
        "vnclip.wx            v14, v14, zero                   \n\t"
        "vnclip.wx            v15, v15, zero                   \n\t"

        "vsadd.vx             v0, v0, a1                       \n\t"
        "vsadd.vx             v1, v1, a1                       \n\t"
        "vsadd.vx             v2, v2, a1                       \n\t"
        "vsadd.vx             v3, v3, a1                       \n\t"
        "vsadd.vx             v4, v4, a1                       \n\t"
        "vsadd.vx             v5, v5, a1                       \n\t"
        "vsadd.vx             v6, v6, a1                       \n\t"
        "vsadd.vx             v7, v7, a1                       \n\t"
        "vsadd.vx             v8, v8, a1                       \n\t"
        "vsadd.vx             v9, v9, a1                       \n\t"
        "vsadd.vx             v10, v10, a1                     \n\t"
        "vsadd.vx             v11, v11, a1                     \n\t"
        "vsadd.vx             v12, v12, a1                     \n\t"
        "vsadd.vx             v13, v13, a1                     \n\t"
        "vsadd.vx             v14, v14, a1                     \n\t"
        "vsadd.vx             v15, v15, a1                     \n\t"

        "SAVE_RESULT%=:                                        \n\t"
        "vsetvli              t0, zero, e8, mf4, tu, mu        \n\t"
        "vnclip.wx            v0, v0, zero                     \n\t"
        "vnclip.wx            v1, v1, zero                     \n\t"
        "vnclip.wx            v2, v2, zero                     \n\t"
        "vnclip.wx            v3, v3, zero                     \n\t"
        "vnclip.wx            v4, v4, zero                     \n\t"
        "vnclip.wx            v5, v5, zero                     \n\t"
        "vnclip.wx            v6, v6, zero                     \n\t"
        "vnclip.wx            v7, v7, zero                     \n\t"
        "vnclip.wx            v8, v8, zero                     \n\t"
        "vnclip.wx            v9, v9, zero                     \n\t"
        "vnclip.wx            v10, v10, zero                   \n\t"
        "vnclip.wx            v11, v11, zero                   \n\t"
        "vnclip.wx            v12, v12, zero                   \n\t"
        "vnclip.wx            v13, v13, zero                   \n\t"
        "vnclip.wx            v14, v14, zero                   \n\t"
        "vnclip.wx            v15, v15, zero                   \n\t"

        "vmax.vx              v0, v0, a3                       \n\t"
        "vmax.vx              v1, v1, a3                       \n\t"
        "vmax.vx              v2, v2, a3                       \n\t"
        "vmax.vx              v3, v3, a3                       \n\t"
        "vmax.vx              v4, v4, a3                       \n\t"
        "vmax.vx              v5, v5, a3                       \n\t"
        "vmax.vx              v6, v6, a3                       \n\t"
        "vmax.vx              v7, v7, a3                       \n\t"
        "vmax.vx              v8, v8, a3                       \n\t"
        "vmax.vx              v9, v9, a3                       \n\t"
        "vmax.vx              v10, v10, a3                     \n\t"
        "vmax.vx              v11, v11, a3                     \n\t"
        "vmax.vx              v12, v12, a3                     \n\t"
        "vmax.vx              v13, v13, a3                     \n\t"
        "vmax.vx              v14, v14, a3                     \n\t"
        "vmax.vx              v15, v15, a3                     \n\t"

        "vmin.vx              v16, v0, a2                      \n\t"
        "vmin.vx              v17, v1, a2                      \n\t"
        "vmin.vx              v18, v2, a2                      \n\t"
        "vmin.vx              v19, v3, a2                      \n\t"
        "vmin.vx              v20, v4, a2                      \n\t"
        "vmin.vx              v21, v5, a2                      \n\t"
        "vmin.vx              v22, v6, a2                      \n\t"
        "vmin.vx              v23, v7, a2                      \n\t"
        "vmin.vx              v24, v8, a2                      \n\t"
        "vmin.vx              v25, v9, a2                      \n\t"
        "vmin.vx              v26, v10, a2                     \n\t"
        "vmin.vx              v27, v11, a2                     \n\t"
        "vmin.vx              v28, v12, a2                     \n\t"
        "vmin.vx              v29, v13, a2                     \n\t"
        "vmin.vx              v30, v14, a2                     \n\t"
        "vmin.vx              v31, v15, a2                     \n\t"

        "vsetvli              t0, %[N], e8, mf4, tu, mu        \n\t"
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
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v24, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v25, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v26, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v27, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v28, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v29, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v30, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"
        "vse8.v               v31, (%[C])                      \n\t"

        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride), [CS] "r"(c_stride),
          [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale), [N] "r"(n)
        : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "s1", "s2", "s3", "s4", "s5", "s6", "v0",
          "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
          "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

    return;
}

// clang-format off
#define IME1_16X8_CONV3X3_S1_BODY \
        "li                   t2, 0XF0                         \n\t" \
        "li                   t3, 3                            \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu       \n\t" \
        "vmv.s.x              v0, t2                           \n\t" \
        "addi                 a1, %[COLS_SUM], -4*4            \n\t" \
        "addi                 a2, %[COLS_SUM], 0               \n\t" \
        "addi                 a3, %[COLS_SUM], 4*4             \n\t" \
        "vle32.v              v16, (a2)                        \n\t" \
        "vle32.v              v18, (a3)                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v16, (a1), v0.t                  \n\t" \
        "vle32.v              v18, (a2), v0.t                  \n\t" \
        "vmv.v.v              v17, v16                         \n\t" \
        "vmv.v.v              v20, v16                         \n\t" \
        "vmv.v.v              v21, v16                         \n\t" \
        "vmv.v.v              v24, v16                         \n\t" \
        "vmv.v.v              v25, v16                         \n\t" \
        "vmv.v.v              v28, v16                         \n\t" \
        "vmv.v.v              v29, v16                         \n\t" \
        "vmv.v.v              v19, v18                         \n\t" \
        "vmv.v.v              v22, v18                         \n\t" \
        "vmv.v.v              v23, v18                         \n\t" \
        "vmv.v.v              v26, v18                         \n\t" \
        "vmv.v.v              v27, v18                         \n\t" \
        "vmv.v.v              v30, v18                         \n\t" \
        "vmv.v.v              v31, v18                         \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t" \
        "START%=:                                              \n\t" \
        "addi                 s1, %[W], 0                      \n\t" \
        "addi                 s2, %[W], 4*8                    \n\t" \
        "addi                 s3, %[W], 4*8*2                  \n\t" \
        "addi                 s4, %[W], 4*8*3                  \n\t" \
        "addi                 s5, %[W], 4*8*4                  \n\t" \
        "addi                 s6, %[W], 4*8*5                  \n\t" \
        "addi                 a1, %[A], 0                      \n\t" \
        "addi                 a2, %[A], 4*8                    \n\t" \
        "addi                 a3, %[A], 4*8*2                  \n\t" \
        "addi                 a4, %[A], 4*8*3                  \n\t" \
        "add                  a5, %[A], %[ATS]                 \n\t" \
        "add                  %[A], %[A], %[ARS]               \n\t" \
        "srli                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, TAIL_16x8c8s3_KC1%=          \n\t" \
        CONV3x3_16x8c8s3_PRELOAD \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_16x8c8s3_KC4%=          \n\t" \
        "MAINLOOP_16x8c8s3_KC4%=:                              \n\t" \
        CONV3x3_16x8c8s3_M1 CONV3x3_16x8c8s3_M1 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_16x8c8s3_KC4%=      \n\t" \
        "TAIL_16x8c8s3_KC4%=:                                  \n\t" \
        CONV3x3_16x8c8s3_M1 CONV3x3_16x8c8s3_E2 \
        "TAIL_16x8c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 1                     \n\t" \
        "blez                 t2, SLIDEDOWN%=                  \n\t" \
        CONV3x3_16x8c8s3_PRELOAD_T CONV3x3_16x8c8s3_T \
        "SLIDEDOWN%=:                                          \n\t" \
        "addi                 t3, t3, -1                       \n\t" \
        "addi                 %[W], %[W], 3*8*4*2              \n\t" \
        "bgtz                 t3, START%=                      \n\t" \
        "POST_PROCESS%=:                                       \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v0, v16, zero                    \n\t" \
        "vwadd.vx             v8, v20, zero                    \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vmv.v.v              v16, v0                          \n\t" \
        "vmv.v.v              v17, v4                          \n\t" \
        "vmv.v.v              v18, v1                          \n\t" \
        "vmv.v.v              v19, v5                          \n\t" \
        "vmv.v.v              v20, v2                          \n\t" \
        "vmv.v.v              v21, v6                          \n\t" \
        "vmv.v.v              v22, v3                          \n\t" \
        "vmv.v.v              v23, v7                          \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v9                           \n\t" \
        "vmv.v.v              v3, v13                          \n\t" \
        "vmv.v.v              v4, v10                          \n\t" \
        "vmv.v.v              v5, v14                          \n\t" \
        "vmv.v.v              v6, v11                          \n\t" \
        "vmv.v.v              v7, v15                          \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v16, v16, zero                   \n\t" \
        "vnclip.wx            v20, v0, zero                    \n\t" \
        "vwadd.vx             v0, v24, zero                    \n\t" \
        "vwadd.vx             v8, v28, zero                    \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vmv.v.v              v24, v0                          \n\t" \
        "vmv.v.v              v25, v4                          \n\t" \
        "vmv.v.v              v26, v1                          \n\t" \
        "vmv.v.v              v27, v5                          \n\t" \
        "vmv.v.v              v28, v2                          \n\t" \
        "vmv.v.v              v29, v6                          \n\t" \
        "vmv.v.v              v30, v3                          \n\t" \
        "vmv.v.v              v31, v7                          \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v9                           \n\t" \
        "vmv.v.v              v3, v13                          \n\t" \
        "vmv.v.v              v4, v10                          \n\t" \
        "vmv.v.v              v5, v14                          \n\t" \
        "vmv.v.v              v6, v11                          \n\t" \
        "vmv.v.v              v7, v15                          \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v24, v24, zero                   \n\t" \
        "vnclip.wx            v28, v0, zero                    \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v8, (%[SCALE])                   \n\t" \
        "vmv.v.v              v9, v8                           \n\t" \
        "vmv.v.v              v10, v8                          \n\t" \
        "vmv.v.v              v11, v8                          \n\t" \
        "vmv.v.v              v12, v8                          \n\t" \
        "vmv.v.v              v13, v8                          \n\t" \
        "vmv.v.v              v14, v8                          \n\t" \
        "vmv.v.v              v15, v8                          \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfcvt.f.x.v          v16, v16                         \n\t" \
        "vfcvt.f.x.v          v24, v24                         \n\t" \
        "vfmul.vv             v16, v16, v8                     \n\t" \
        "vfmul.vv             v24, v24, v8                     \n\t" \
        "blez                 %[BIAS], CLIP%=                  \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v0, (%[BIAS])                    \n\t" \
        "vmv.v.v              v1, v0                           \n\t" \
        "vmv.v.v              v2, v0                           \n\t" \
        "vmv.v.v              v3, v0                           \n\t" \
        "vmv.v.v              v4, v0                           \n\t" \
        "vmv.v.v              v4, v0                           \n\t" \
        "vmv.v.v              v5, v0                           \n\t" \
        "vmv.v.v              v6, v0                           \n\t" \
        "vmv.v.v              v7, v0                           \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfadd.vv             v16, v16, v0                     \n\t" \
        "vfadd.vv             v24, v24, v0                     \n\t" \
        "CLIP%=:                                               \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_16x8c8s3_conv3x3_stride1(size_t          m,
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
        __asm__ volatile(IME1_16X8_CONV3X3_S1_BODY
                         "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
                         "vfmax.vf             v16, v16, %[MIN]                 \n\t"
                         "vfmax.vf             v24, v24, %[MIN]                 \n\t"
                         "vfmin.vf             v16, v16, %[MAX]                 \n\t"
                         "vfmin.vf             v24, v24, %[MAX]                 \n\t" IME1_DEQUANT_STORE_16X8_ROWS(
                             "vse32.v", "e32, m1")
                         : [M] "+r"(m), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale), [N] "r"(n)
                         : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "s1", "s2", "s3", "s4", "s5",
                           "s6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
                           "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
                           "v27", "v28", "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_16X8_CONV3X3_S1_BODY
                         "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
                         "vfmax.vf             v16, v16, %[MIN]                 \n\t"
                         "vfmax.vf             v24, v24, %[MIN]                 \n\t"
                         "vfmin.vf             v16, v16, %[MAX]                 \n\t"
                         "vfmin.vf             v24, v24, %[MAX]                 \n\t" IME1_NARROW_V16_V31_F16
                             IME1_DEQUANT_STORE_16X8_ROWS("vse16.v", "e16, mf2")
                         : [M] "+r"(m), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale), [N] "r"(n)
                         : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "a4", "a5", "s1", "s2", "s3", "s4", "s5",
                           "s6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
                           "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
                           "v27", "v28", "v29", "v30", "v31");
    }
}

#undef IME1_16X8_CONV3X3_S1_BODY

static inline void _spe_sliding_gemm_hp_requant_impl_8x16c8s3_conv3x3_stride1(size_t             m,
                                                                              size_t             n,
                                                                              size_t             kc,
                                                                              const int8_t *     a,
                                                                              const void *       w,
                                                                              const void *       bias,
                                                                              const int32_t *    cols_sum,
                                                                              const _spe_fp16_ * scale,
                                                                              int8_t *           c,
                                                                              size_t             a_row_stride,
                                                                              size_t             a_tile_stride,
                                                                              size_t             c_stride,
                                                                              _spe_fp16_         min_value,
                                                                              _spe_fp16_         max_value) {
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    __asm__ volatile(
        // set kh
        "li                   t3, 3                            \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"
        "vxor.vv              v16, v16, v16                    \n\t"
        "vxor.vv              v24, v24, v24                    \n\t"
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

        CONV2D3x3_PRELOAD_8x16c8

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2

            CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2

            CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        CONV2D3x3_PRELOAD_8x16c8

        CONV2D3x3_8x16c8s3_T1

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, TAILLOOP_8x16c8s3_KC1%=      \n\t"

        "SLIDEDOWN%=:                                          \n\t"
        "addi                 %[W], %[W], 3*8*16               \n\t"
        "addi                 t3, t3, -1                       \n\t"
        "bgtz                 t3, START%=                      \n\t"

        "POST_PROCESS%=:                                       \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vwadd.vx             v0, v16, zero                    \n\t"
        "vwadd.vx             v8, v20, zero                    \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vmv.v.v              v16, v0                          \n\t"
        "vmv.v.v              v17, v4                          \n\t"
        "vmv.v.v              v18, v8                          \n\t"
        "vmv.v.v              v19, v12                         \n\t"
        "vmv.v.v              v20, v1                          \n\t"
        "vmv.v.v              v21, v5                          \n\t"
        "vmv.v.v              v22, v9                          \n\t"
        "vmv.v.v              v23, v13                         \n\t"
        "vmv.v.v              v0, v2                           \n\t"
        "vmv.v.v              v1, v6                           \n\t"
        "vmv.v.v              v2, v10                          \n\t"
        "vmv.v.v              v4, v3                           \n\t"
        "vmv.v.v              v5, v7                           \n\t"
        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v3, v14                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vfncvt.f.x.w         v16, v16                         \n\t"
        "vfncvt.f.x.w         v20, v0                          \n\t"
        "vwadd.vx             v0, v24, zero                    \n\t"
        "vwadd.vx             v8, v28, zero                    \n\t"
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"
        "vmv.v.v              v24, v0                          \n\t"
        "vmv.v.v              v25, v4                          \n\t"
        "vmv.v.v              v26, v8                          \n\t"
        "vmv.v.v              v27, v12                         \n\t"
        "vmv.v.v              v28, v1                          \n\t"
        "vmv.v.v              v29, v5                          \n\t"
        "vmv.v.v              v30, v9                          \n\t"
        "vmv.v.v              v31, v13                         \n\t"
        "vmv.v.v              v0, v2                           \n\t"
        "vmv.v.v              v1, v6                           \n\t"
        "vmv.v.v              v2, v10                          \n\t"
        "vmv.v.v              v4, v3                           \n\t"
        "vmv.v.v              v5, v7                           \n\t"
        "vmv.v.v              v6, v11                          \n\t"
        "vmv.v.v              v3, v14                          \n\t"
        "vmv.v.v              v7, v15                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t"
        "vfncvt.f.x.w         v24, v24                         \n\t"
        "vfncvt.f.x.w         v28, v0                          \n\t"

        "vsetvli              t0, zero, e16, m1, tu, mu        \n\t"
        "vle16.v              v15, (%[SCALE])                  \n\t"
        "vfwcvt.f.f.v         v14, v15                         \n\t"
        "vsetvli              t0, zero, e32, m2, tu, mu        \n\t"

        "vfmul.vv             v0, v16, v14                     \n\t"
        "vfmul.vv             v2, v18, v14                     \n\t"
        "vfmul.vv             v4, v20, v14                     \n\t"
        "vfmul.vv             v6, v22, v14                     \n\t"
        "vfmul.vv             v8, v24, v14                     \n\t"
        "vfmul.vv             v10, v26, v14                    \n\t"
        "vfmul.vv             v12, v28, v14                    \n\t"
        "vfmul.vv             v14, v30, v14                    \n\t"
        "vsetvli              t0, zero, e16, m1, tu, mu        \n\t"

        // bias
        "blez                 %[BIAS], SAVING%=                \n\t"

        "vle16.v              v31, (%[BIAS])                   \n\t"

        "vfwadd.wv             v0, v0, v31                     \n\t"
        "vfwadd.wv             v2, v2, v31                     \n\t"
        "vfwadd.wv             v4, v4, v31                     \n\t"
        "vfwadd.wv             v6, v6, v31                     \n\t"
        "vfwadd.wv             v8, v8, v31                     \n\t"
        "vfwadd.wv             v10, v10, v31                   \n\t"
        "vfwadd.wv             v12, v12, v31                   \n\t"
        "vfwadd.wv             v14, v14, v31                   \n\t"

        "SAVING%=:                                             \n\t"

        "vsetvli              t0, zero, e16, m4, tu, mu        \n\t"
        "vfncvt.f.f.w         v16, v0                          \n\t"
        "vfncvt.f.f.w         v20, v8                          \n\t"
        "vfmin.vf             v16, v16, %[MAX]                 \n\t"
        "vfmin.vf             v20, v20, %[MAX]                 \n\t"
        "vfmax.vf             v16, v16, %[MIN]                 \n\t"
        "vfmax.vf             v20, v20, %[MIN]                 \n\t"
        "vsetvli              t0, %[N], e16, m1, tu, mu        \n\t"

        "vse16.v              v16, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse16.v              v17, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse16.v              v18, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse16.v              v19, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse16.v              v20, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse16.v              v21, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse16.v              v22, (%[C])                      \n\t"
        "add                  %[C], %[C], %[CS]                \n\t"
        "addi                 %[M], %[M], -1                   \n\t"
        "blez                 %[M], QUIT%=                     \n\t"

        "vse16.v              v23, (%[C])                      \n\t"

        "QUIT%=:                                               \n\t"

        : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
        : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
          [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale)
        : "memory", "cc", "t0", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2", "v3",
          "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return;
}

static inline void _spe_sliding_gemm_requant_impl_8x16c8s3_conv3x3_stride1(size_t          m,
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
        "addi                 a2, %[A], 4*8                    \n\t"
        "add                  a3, %[A], %[ATS]                 \n\t"

        "add                  %[A], %[A], %[ARS]               \n\t"

        "srli                 t2, %[KC], 2                     \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC1%=          \n\t"

        CONV2D3x3_PRELOAD_8x16c8

        "addi                 t2, t2, -1                       \n\t"
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t"

        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t"

        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2

            CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2

        "addi                 t2, t2, -1                       \n\t"
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t"

        "TAIL_8x16c8s3_KC4%=:                                  \n\t"

        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2

            CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_E2

        "TAIL_8x16c8s3_KC1%=:                                  \n\t"
        "andi                 t2, %[KC], 3                     \n\t"
        "blez                 t2, SLIDEDOWN%=                  \n\t"

        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t"

        CONV2D3x3_PRELOAD_8x16c8

        CONV2D3x3_8x16c8s3_T1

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

// clang-format off
#define IME1_DQ_BODY_CONV3X3_STRIDE1 \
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
        CONV2D3x3_PRELOAD_8x16c8 \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x16c8s3_KC4%=          \n\t" \
        "MAINLOOP_8x16c8s3_KC4%=:                              \n\t" \
        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2 \
            CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x16c8s3_KC4%=      \n\t" \
        "TAIL_8x16c8s3_KC4%=:                                  \n\t" \
        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2 \
            CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_E2 \
        "TAIL_8x16c8s3_KC1%=:                                  \n\t" \
        "andi                 t2, %[KC], 3                     \n\t" \
        "blez                 t2, SLIDEDOWN%=                  \n\t" \
        "TAILLOOP_8x16c8s3_KC1%=:                              \n\t" \
        CONV2D3x3_PRELOAD_8x16c8 \
            CONV2D3x3_8x16c8s3_T1 \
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
        "vwadd.vx             v8, v16, zero                    \n\t" \
        "vwadd.vx             v16, v20, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v0, v8                           \n\t" \
        "vmv.v.v              v1, v12                          \n\t" \
        "vmv.v.v              v2, v16                          \n\t" \
        "vmv.v.v              v3, v20                          \n\t" \
        "vmv.v.v              v4, v9                           \n\t" \
        "vmv.v.v              v5, v13                          \n\t" \
        "vmv.v.v              v6, v17                          \n\t" \
        "vmv.v.v              v7, v21                          \n\t" \
        "vmv.v.v              v8, v10                          \n\t" \
        "vmv.v.v              v9, v14                          \n\t" \
        "vmv.v.v              v10, v18                         \n\t" \
        "vmv.v.v              v12, v11                         \n\t" \
        "vmv.v.v              v11, v22                         \n\t" \
        "vmv.v.v              v13, v15                         \n\t" \
        "vmv.v.v              v14, v19                         \n\t" \
        "vmv.v.v              v15, v23                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v0, v0, zero                     \n\t" \
        "vnclip.wx            v4, v8, zero                     \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vwadd.vx             v16, v24, zero                   \n\t" \
        "vwadd.vx             v24, v28, zero                   \n\t" \
        "vsetvli              t0, zero, e64, m1, tu, mu        \n\t" \
        "vmv.v.v              v8, v16                          \n\t" \
        "vmv.v.v              v9, v20                          \n\t" \
        "vmv.v.v              v10, v24                         \n\t" \
        "vmv.v.v              v11, v28                         \n\t" \
        "vmv.v.v              v12, v17                         \n\t" \
        "vmv.v.v              v13, v21                         \n\t" \
        "vmv.v.v              v14, v25                         \n\t" \
        "vmv.v.v              v15, v29                         \n\t" \
        "vmv.v.v              v16, v18                         \n\t" \
        "vmv.v.v              v17, v22                         \n\t" \
        "vmv.v.v              v18, v26                         \n\t" \
        "vmv.v.v              v20, v19                         \n\t" \
        "vmv.v.v              v19, v30                         \n\t" \
        "vmv.v.v              v21, v23                         \n\t" \
        "vmv.v.v              v22, v27                         \n\t" \
        "vmv.v.v              v23, v31                         \n\t" \
        "vsetvli              t0, zero, e32, m4, tu, mu        \n\t" \
        "vnclip.wx            v8, v8, zero                     \n\t" \
        "vnclip.wx            v12, v16, zero                   \n\t"
// clang-format on

template <typename OutType = float>
static inline void _spe_sliding_gemm_dequant_impl_8x16c8s3_conv3x3_stride1(size_t          m,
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
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 16);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, float>) {
        __asm__ volatile(IME1_DQ_BODY_CONV3X3_STRIDE1 IME1_DEQUANT_STORE_8X16_F32
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "f"(min_value), [MAX] "f"(max_value), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias),
                           [SCALE] "r"(scale)
                         : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "s5", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    } else {
        __asm__ volatile(IME1_DQ_BODY_CONV3X3_STRIDE1 IME1_DEQUANT_STORE_8X16_F16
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

#undef IME1_DQ_BODY_CONV3X3_STRIDE1

#undef IME1_DEQUANT_STORE_16X8_ROWS
#undef IME1_DEQUANT_STORE_16X4_ROWS
#undef IME1_NARROW_V16_V31_F16
#undef IME1_DEQUANT_STORE_H2_8X8
#undef IME1_DEQUANT_STORE_8X16_F16
#undef IME1_DEQUANT_STORE_8X16_F32

}  // namespace mlir::speir::spekernel::ime1
