// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_quantize_f32_to_s8(int64_t &     vl,
                                                int64_t       cblock,
                                                const float * in,
                                                int8_t *      out,
                                                float         scale,
                                                int8_t        zero_point) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_f32 = __riscv_vle32_v_f32m4(in, vl);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    vec_f32              = __riscv_vfadd_vf_f32m4(vec_f32, zero_point, vl);
#if (__riscv_v_intrinsic > 11000)
    vint8m1_t vec_out = __riscv_vnclip_wx_i8m1(__riscv_vfncvt_x_f_w_i16m2(vec_f32, vl), 0, __RISCV_VXRM_RNU, vl);
#else
    vint8m1_t  vec_out = __riscv_vnclip_wx_i8m1(__riscv_vfncvt_x_f_w_i16m2(vec_f32, vl), 0, vl);
#endif
    __riscv_vse8_v_i8m1(out, vec_out, vl);
}

SPINE_FORCE_INLINE void _spe_quantize_f32_to_u8(int64_t &     vl,
                                                int64_t       cblock,
                                                const float * in,
                                                uint8_t *     out,
                                                float         scale,
                                                uint8_t       zero_point) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_f32 = __riscv_vle32_v_f32m4(in, vl);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    vec_f32              = __riscv_vfadd_vf_f32m4(vec_f32, zero_point, vl);
#if (__riscv_v_intrinsic > 11000)
    vuint8m1_t vec_out = __riscv_vnclipu_wx_u8m1(__riscv_vfncvt_xu_f_w_u16m2(vec_f32, vl), 0, __RISCV_VXRM_RNU, vl);
#else
    vuint8m1_t vec_out = __riscv_vnclipu_wx_u8m1(__riscv_vfncvt_xu_f_w_u16m2(vec_f32, vl), 0, vl);
#endif
    __riscv_vse8_v_u8m1(out, vec_out, vl);
}

SPINE_FORCE_INLINE void _spe_quantize_f32_to_s16(int64_t &     vl,
                                                 int64_t       cblock,
                                                 const float * in,
                                                 int16_t *     out,
                                                 float         scale,
                                                 int16_t       zero_point) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_f32 = __riscv_vle32_v_f32m4(in, vl);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    vec_f32              = __riscv_vfadd_vf_f32m4(vec_f32, zero_point, vl);
    vl                   = __riscv_vsetvl_e16m2(cblock);
    vint16m2_t vec_out   = __riscv_vfncvt_x_f_w_i16m2(vec_f32, vl);
    __riscv_vse16_v_i16m2(out, vec_out, vl);
}

SPINE_FORCE_INLINE void _spe_quantize_f32_to_s32(int64_t &     vl,
                                                 int64_t       cblock,
                                                 const float * in,
                                                 int32_t *     out,
                                                 float         scale,
                                                 int32_t       zero_point) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_f32 = __riscv_vle32_v_f32m4(in, vl);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    vec_f32              = __riscv_vfadd_vf_f32m4(vec_f32, zero_point, vl);
    vint32m4_t vec_out   = __riscv_vfcvt_x_f_v_i32m4(vec_f32, vl);
    __riscv_vse32_v_i32m4(out, vec_out, vl);
}

SPINE_FORCE_INLINE void _spe_quantize_f16_to_u8(int64_t            n,
                                                int64_t            c,
                                                const _spe_fp16_ * in,
                                                uint8_t *          out,
                                                const int8_t *     scale,
                                                const int8_t *     zero_point) {
    __asm__ volatile(
        ".align              4                               \n\t"
        "LOOPN%=:                                            \n\t"
        "mv                  t3, %[len]                      \n\t"
        "flh                 fa5, 0(%[scale_ptr])            \n\t"
        "fcvt.s.h            fa4,fa5                         \n\t"
        "li                  t4, 1                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "fdiv.s              fa4, fa5, fa4                   \n\t"
        "addi                %[scale_ptr], %[scale_ptr], 2   \n\t"
        "mv                  t4, zero                        \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "beqz                %[zp_ptr], mark1%=              \n\t"
        "lb                  t4, 0(%[zp_ptr])                \n\t"
        "addi                %[zp_ptr], %[zp_ptr], 1         \n\t"
        "zext.b              t4,t4                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "mark1%=:                                            \n\t"
        "vsetvli             t0, t3, e32, m8, tu, mu         \n\t"
        "vfmv.v.f            v16, fa4                        \n\t"
        "vfmv.v.f            v24, fa5                        \n\t"
        "LOOPC%=:                                            \n\t"
        "vsetvli             t0, t3, e16, m4, tu, mu         \n\t"
        "vle16.v             v8, (%[in])                     \n\t"
        "slli                t2, t0, 1                       \n\t"
        "add                 %[in], %[in], t2                \n\t"
        "sub                 t3, t3, t0                      \n\t"
        "vfwcvt.f.f.v        v0, v8                          \n\t"
        "vsetvli             t1, t0, e32, m8, tu, mu         \n\t"
        "vfmadd.vv           v0, v16, v24                    \n\t"
        "vsetvli             t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.xu.f.w       v0, v0                          \n\t"
        "vsetvli             t1, t0, e8, m2, tu, mu          \n\t"
        "vnclipu.wx          v0, v0, zero                    \n\t"
        "vse8.v              v0, (%[out])                    \n\t"
        "add                 %[out], %[out], t1              \n\t"
        "bnez                t3, LOOPC%=                     \n\t"
        "addi                %[nn], %[nn], -1                \n\t"
        "bnez                %[nn], LOOPN%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [scale_ptr] "+r"(scale), [zp_ptr] "+r"(zero_point), [nn] "+r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4");
}

SPINE_FORCE_INLINE void _spe_quantize_f16_f32scale_to_u8(int64_t            n,
                                                         int64_t            c,
                                                         const _spe_fp16_ * in,
                                                         uint8_t *          out,
                                                         const float *      scale,
                                                         const int8_t *     zero_point) {
    __asm__ volatile(
        ".align              4                               \n\t"
        "LOOPN%=:                                            \n\t"
        "mv                  t3, %[len]                      \n\t"
        "flw                 fa4, 0(%[scale_ptr])            \n\t"
        "li                  t4, 1                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "fdiv.s              fa4, fa5, fa4                   \n\t"
        "addi                %[scale_ptr], %[scale_ptr], 4   \n\t"
        "mv                  t4, zero                        \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "beqz                %[zp_ptr], mark1%=              \n\t"
        "lb                  t4, 0(%[zp_ptr])                \n\t"
        "addi                %[zp_ptr], %[zp_ptr], 1         \n\t"
        "zext.b              t4,t4                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "mark1%=:                                            \n\t"
        "vsetvli             t0, t3, e32, m8, tu, mu         \n\t"
        "vfmv.v.f            v16, fa4                        \n\t"
        "vfmv.v.f            v24, fa5                        \n\t"
        "LOOPC%=:                                            \n\t"
        "vsetvli             t0, t3, e16, m4, tu, mu         \n\t"
        "vle16.v             v8, (%[in])                     \n\t"
        "slli                t2, t0, 1                       \n\t"
        "add                 %[in], %[in], t2                \n\t"
        "sub                 t3, t3, t0                      \n\t"
        "vfwcvt.f.f.v        v0, v8                          \n\t"
        "vsetvli             t1, t0, e32, m8, tu, mu         \n\t"
        "vfmadd.vv           v0, v16, v24                    \n\t"
        "vsetvli             t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.xu.f.w       v0, v0                          \n\t"
        "vsetvli             t1, t0, e8, m2, tu, mu          \n\t"
        "vnclipu.wx          v0, v0, zero                    \n\t"
        "vse8.v              v0, (%[out])                    \n\t"
        "add                 %[out], %[out], t1              \n\t"
        "bnez                t3, LOOPC%=                     \n\t"
        "addi                %[nn], %[nn], -1                \n\t"
        "bnez                %[nn], LOOPN%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [scale_ptr] "+r"(scale), [zp_ptr] "+r"(zero_point), [nn] "+r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4");
}

SPINE_FORCE_INLINE void _spe_quantize_f16_to_s8(int64_t            n,
                                                int64_t            c,
                                                const _spe_fp16_ * in,
                                                int8_t *           out,
                                                const int8_t *     scale,
                                                const int8_t *     zero_point) {
    __asm__ volatile(
        ".align              4                               \n\t"
        "LOOPN%=:                                            \n\t"
        "mv                  t3, %[len]                      \n\t"
        "flh                 fa5, 0(%[scale_ptr])            \n\t"
        "fcvt.s.h            fa4,fa5                         \n\t"
        "li                  t4, 1                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "fdiv.s              fa4, fa5, fa4                   \n\t"
        "addi                %[scale_ptr], %[scale_ptr], 2   \n\t"
        "mv                  t4, zero                        \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "beqz                %[zp_ptr], mark1%=              \n\t"
        "lb                  t4, 0(%[zp_ptr])                \n\t"
        "addi                %[zp_ptr], %[zp_ptr], 1         \n\t"
        "sext.b              t4,t4                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "mark1%=:                                            \n\t"
        "vsetvli             t0, t3, e32, m8, tu, mu         \n\t"
        "vfmv.v.f            v16, fa4                        \n\t"
        "vfmv.v.f            v24, fa5                        \n\t"
        "LOOPC%=:                                            \n\t"
        "vsetvli             t0, t3, e16, m4, tu, mu         \n\t"
        "vle16.v             v8, (%[in])                     \n\t"
        "slli                t2, t0, 1                       \n\t"
        "add                 %[in], %[in], t2                \n\t"
        "sub                 t3, t3, t0                      \n\t"
        "vfwcvt.f.f.v        v0, v8                          \n\t"
        "vsetvli             t1, t0, e32, m8, tu, mu         \n\t"
        "vfmadd.vv           v0, v16, v24                    \n\t"
        "vsetvli             t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.x.f.w        v0, v0                          \n\t"
        "vsetvli             t1, t0, e8, m2, tu, mu          \n\t"
        "vnclip.wx           v0, v0, zero                    \n\t"
        "vse8.v              v0, (%[out])                    \n\t"
        "add                 %[out], %[out], t1              \n\t"
        "bnez                t3, LOOPC%=                     \n\t"
        "addi                %[nn], %[nn], -1                \n\t"
        "bnez                %[nn], LOOPN%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [scale_ptr] "+r"(scale), [zp_ptr] "+r"(zero_point), [nn] "+r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4");
}

SPINE_FORCE_INLINE void _spe_quantize_f16_f32scale_to_s8(int64_t            n,
                                                         int64_t            c,
                                                         const _spe_fp16_ * in,
                                                         int8_t *           out,
                                                         const float *      scale,
                                                         const int8_t *     zero_point) {
    __asm__ volatile(
        ".align              4                               \n\t"
        "LOOPN%=:                                            \n\t"
        "mv                  t3, %[len]                      \n\t"
        "flw                 fa4, 0(%[scale_ptr])            \n\t"
        "li                  t4, 1                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "fdiv.s              fa4, fa5, fa4                   \n\t"
        "addi                %[scale_ptr], %[scale_ptr], 4   \n\t"
        "mv                  t4, zero                        \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "beqz                %[zp_ptr], mark1%=              \n\t"
        "lb                  t4, 0(%[zp_ptr])                \n\t"
        "addi                %[zp_ptr], %[zp_ptr], 1         \n\t"
        "sext.b              t4,t4                           \n\t"
        "fcvt.s.w            fa5, t4                         \n\t"
        "mark1%=:                                            \n\t"
        "vsetvli             t0, t3, e32, m8, tu, mu         \n\t"
        "vfmv.v.f            v16, fa4                        \n\t"
        "vfmv.v.f            v24, fa5                        \n\t"
        "LOOPC%=:                                            \n\t"
        "vsetvli             t0, t3, e16, m4, tu, mu         \n\t"
        "vle16.v             v8, (%[in])                     \n\t"
        "slli                t2, t0, 1                       \n\t"
        "add                 %[in], %[in], t2                \n\t"
        "sub                 t3, t3, t0                      \n\t"
        "vfwcvt.f.f.v        v0, v8                          \n\t"
        "vsetvli             t1, t0, e32, m8, tu, mu         \n\t"
        "vfmadd.vv           v0, v16, v24                    \n\t"
        "vsetvli             t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.x.f.w        v0, v0                          \n\t"
        "vsetvli             t1, t0, e8, m2, tu, mu          \n\t"
        "vnclip.wx           v0, v0, zero                    \n\t"
        "vse8.v              v0, (%[out])                    \n\t"
        "add                 %[out], %[out], t1              \n\t"
        "bnez                t3, LOOPC%=                     \n\t"
        "addi                %[nn], %[nn], -1                \n\t"
        "bnez                %[nn], LOOPN%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [scale_ptr] "+r"(scale), [zp_ptr] "+r"(zero_point), [nn] "+r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4");
}
}  // namespace mlir::speir::spekernel::rvv
