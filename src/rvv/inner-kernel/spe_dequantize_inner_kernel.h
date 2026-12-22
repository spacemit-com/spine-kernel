// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_dequantize_s8_to_f32(int64_t &      vl,
                                                  int64_t        cblock,
                                                  const int8_t * in,
                                                  float *        out,
                                                  float          scale,
                                                  int8_t         zero_point) {
    vl                   = __riscv_vsetvl_e8m1(cblock);
    vint8m1_t  vec_s8    = __riscv_vle8_v_i8m1(in, vl);
    vint16m2_t vec_s16   = __riscv_vwsub_vx_i16m2(vec_s8, zero_point, vl);
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_f32 = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_x_v_f32m4(vec_s16, vl), scale, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_u8_to_f32(int64_t &       vl,
                                                  int64_t         cblock,
                                                  const uint8_t * in,
                                                  float *         out,
                                                  float           scale,
                                                  uint8_t         zero_point) {
    vl                   = __riscv_vsetvl_e8m1(cblock);
    vuint8m1_t  vec_s8   = __riscv_vle8_v_u8m1(in, vl);
    vuint16m2_t vec_s16  = __riscv_vwcvtu_x_x_v_u16m2(vec_s8, vl);
    vl                   = __riscv_vsetvl_e16m2(cblock);
    vfloat32m4_t vec_f32 = __riscv_vfwcvt_f_xu_v_f32m4(vec_s16, vl);
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vec_f32              = __riscv_vfsub_vf_f32m4(vec_f32, zero_point, vl);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_s16_to_f32(int64_t &       vl,
                                                   int64_t         cblock,
                                                   const int16_t * in,
                                                   float *         out,
                                                   float           scale,
                                                   float           zero_point) {
    vl                   = __riscv_vsetvl_e16m2(cblock);
    vint16m2_t   vec_s16 = __riscv_vle16_v_i16m2(in, vl);
    vfloat32m4_t vec_f32 = __riscv_vfwcvt_f_x_v_f32m4(vec_s16, vl);
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    vec_f32              = __riscv_vfsub_vf_f32m4(vec_f32, zero_point, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_s32_to_f32(int64_t &       vl,
                                                   int64_t         cblock,
                                                   const int32_t * in,
                                                   float *         out,
                                                   float           scale,
                                                   float           zero_point) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vint32m4_t   vec_s32 = __riscv_vle32_v_i32m4(in, vl);
    vfloat32m4_t vec_f32 = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(vec_s32, vl), scale, vl);
    vec_f32              = __riscv_vfsub_vf_f32m4(vec_f32, zero_point, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_s8_to_f16(int64_t        n,
                                                  int64_t        c,
                                                  const int8_t * in,
                                                  _spe_fp16_ *   out,
                                                  const int8_t * scale,
                                                  const int8_t * zero_point) {
    __asm__ volatile(
        ".align               4                               \n\t"
        "LOOPN%=:                                             \n\t"
        "mv                   t3, %[len]                      \n\t"
        "flh                  fa5, 0(%[scale_ptr])            \n\t"
        "fcvt.s.h             fa4,fa5                         \n\t"
        "addi                 %[scale_ptr], %[scale_ptr], 2   \n\t"
        "mv                   t4, zero                        \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "beqz                 %[zp_ptr], mark1%=              \n\t"
        "lb                   t4, 0(%[zp_ptr])                \n\t"
        "addi                 %[zp_ptr], %[zp_ptr], 1         \n\t"
        "sext.b               t4,t4                           \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "mark1%=:                                             \n\t"
        "vsetvli              t1, x0, e32, m8, tu, mu         \n\t"
        "vfmv.v.f             v24, fa5                        \n\t"
        "LOOPC%=:                                             \n\t"
        "vsetvli              t0, t3, e8, m2, tu, mu          \n\t"
        "sub                  t3, t3, t0                      \n\t"
        "vle8.v               v0, (%[in])                     \n\t"
        "add                  %[in], %[in], t0                \n\t"
        "vwcvt.x.x.v          v8, v0                          \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfwcvt.f.x.v         v0, v8                          \n\t"
        "vsetvli              t1, t0, e32, m8, tu, mu         \n\t"
        "vfsub.vv             v0, v0, v24                     \n\t"
        "vfmul.vf             v0, v0, fa4                     \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w         v8, v0                          \n\t"
        "vse16.v              v8, (%[out])                    \n\t"
        "slli                 t2, t1, 1                       \n\t"
        "add                  %[out], %[out], t2              \n\t"
        "bnez                 t3, LOOPC%=                     \n\t"
        "addi                 %[nn], %[nn], -1                \n\t"
        "bnez                 %[nn], LOOPN%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [scale_ptr] "+r"(scale), [zp_ptr] "+r"(zero_point), [nn] "+r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4");
}

SPINE_FORCE_INLINE void _spe_dequantize_u8_to_f16(int64_t         n,
                                                  int64_t         c,
                                                  const uint8_t * in,
                                                  _spe_fp16_ *    out,
                                                  const int8_t *  scale,
                                                  const int8_t *  zero_point) {
    __asm__ volatile(
        ".align               4                               \n\t"
        "LOOPN%=:                                             \n\t"
        "mv                   t3, %[len]                      \n\t"
        "flh                  fa5, 0(%[scale_ptr])            \n\t"
        "fcvt.s.h             fa4,fa5                         \n\t"
        "addi                 %[scale_ptr], %[scale_ptr], 2   \n\t"
        "mv                   t4, zero                        \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "beqz                 %[zp_ptr], mark1%=              \n\t"
        "lb                   t4, 0(%[zp_ptr])                \n\t"
        "addi                 %[zp_ptr], %[zp_ptr], 1         \n\t"
        "zext.b               t4,t4                           \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "mark1%=:                                             \n\t"
        "vsetvli              t1, x0, e32, m8, tu, mu         \n\t"
        "vfmv.v.f             v24, fa5                        \n\t"
        "LOOPC%=:                                             \n\t"
        "vsetvli              t0, t3, e8, m2, tu, mu          \n\t"
        "sub                  t3, t3, t0                      \n\t"
        "vle8.v               v0, (%[in])                     \n\t"
        "add                  %[in], %[in], t0                \n\t"
        "vwcvtu.x.x.v         v8, v0                          \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfwcvt.f.xu.v        v0, v8                          \n\t"
        "vsetvli              t1, t0, e32, m8, tu, mu         \n\t"
        "vfsub.vv             v0, v0, v24                     \n\t"
        "vfmul.vf             v0, v0, fa4                     \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w         v8, v0                          \n\t"
        "vse16.v              v8, (%[out])                    \n\t"
        "slli                 t2, t1, 1                       \n\t"
        "add                  %[out], %[out], t2              \n\t"
        "bnez                 t3, LOOPC%=                     \n\t"
        "addi                 %[nn], %[nn], -1                \n\t"
        "bnez                 %[nn], LOOPN%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [scale_ptr] "+r"(scale), [zp_ptr] "+r"(zero_point), [nn] "+r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4");
}
}  // namespace mlir::speir::spekernel::rvv
