// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_layernorm_nc_skip_f32_simplified_1row(const void * in,
                                                                   const void * skipin,
                                                                   const void * bias,
                                                                   const void * buffer,
                                                                   const void * gamma,
                                                                   void *       out,
                                                                   void *       skipout,
                                                                   float *      inv_mean_square_out,
                                                                   int64_t      normalized_size,
                                                                   double       epsilon) {
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   d1size                       = 1.0 / normalized_size;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vmv.v.x              v4, zero                        \n\t"  // bias_data
        "beqz                 %[bias] ,Loop_SUM_NOBIAS%=      \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[in])                    \n\t"
        "vle32.v              v24, (%[skipin])                \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vle32.v              v4, (%[bias])                   \n\t"
        "vfadd.vv             v16, v16, v4                    \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "vse32.v              v16, (%[skipout])               \n\t"
        "sh2add               %[in], t0, %[in]                \n\t"
        "sh2add               %[skipin], t0, %[skipin]        \n\t"
        "sh2add               %[bias], t0, %[bias]            \n\t"
        "sh2add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"
        "jal                  zero, Finish_Sum%=              \n\t"

        "Loop_SUM_NOBIAS%=:                                   \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[in])                    \n\t"
        "vle32.v              v24, (%[skipin])                \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "vse32.v              v16, (%[skipout])               \n\t"
        "sh2add               %[in], t0, %[in]                \n\t"
        "sh2add               %[skipin], t0, %[skipin]        \n\t"
        "sh2add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM_NOBIAS%=           \n\t"

        "Finish_Sum%=:                                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vfredosum.vs         v8, v8, v0                      \n\t"
        "vfmv.f.s             ft1, v8                         \n\t"
        "fmul.s               ft1, ft1, %[d1size]             \n\t"

        "fcvt.d.s             ft5, ft1                        \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft3, t2                         \n\t"
        "fdiv.d               ft4, ft3, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq_out])                \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v8, ft1                         \n\t"
        "mv                   t1, %[len]                      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[temp_out])              \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vle32.v              v24, (%[gamma])                 \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vse32.v              v16, (%[out])                   \n\t"
        "sh2add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh2add               %[gamma], t0, %[gamma]          \n\t"
        "sh2add               %[out], t0, %[out]              \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [skipin] "+r"(skipin), [bias] "+r"(bias), [skipout] "+r"(skipout),
          [temp_out] "+r"(buffer), [gamma] "+r"(gamma)

        : [len] "r"(normalized_size), [epsilon] "f"((double) epsilon), [d1size] "f"(d1size),
          [sq_out] "r"(inv_mean_square_out_temp_ptr)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_skip_f32_1row(const void * in,
                                                        const void * skipin,
                                                        const void * bias,
                                                        const void * buffer,
                                                        const void * gamma,
                                                        const void * beta,
                                                        void *       out,
                                                        void *       skipout,
                                                        float *      inv_mean_square_out,
                                                        float *      mean_out,
                                                        int64_t      normalized_size,
                                                        double       epsilon) {
    volatile float   inv_mean_square_out_temp     = 88;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   mean_out_temp;
    volatile float * mean_out_temp_ptr = &mean_out_temp;
    float            d1size            = 1.0 / normalized_size;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v4, zero                        \n\t"
        "vmv.v.x              v12, zero                       \n\t"  // bias_data
        "beqz                 %[bias] ,Loop_SUM_NOBIAS%=      \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[in])                    \n\t"
        "vle32.v              v24, (%[skipin])                \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vle32.v              v12, (%[bias])                  \n\t"
        "vfadd.vv             v16, v16, v12                   \n\t"
        "vfadd.vv             v4, v16, v4                     \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "vse32.v              v16, (%[skipout])               \n\t"
        "sh2add               %[in], t0 , %[in]               \n\t"
        "sh2add               %[skipin], t0, %[skipin]        \n\t"
        "sh2add               %[bias], t0, %[bias]            \n\t"
        "sh2add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"
        "jal                  zero, Finish_Sum%=              \n\t"

        "Loop_SUM_NOBIAS%=:                                   \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[in])                    \n\t"
        "vle32.v              v24, (%[skipin])                \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vfadd.vv             v4, v16, v4                     \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "vse32.v              v16, (%[skipout])               \n\t"
        "sh2add               %[in], t0 , %[in]               \n\t"
        "sh2add               %[skipin], t0, %[skipin]        \n\t"
        "sh2add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM_NOBIAS%=           \n\t"

        "Finish_Sum%=:                                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.v              v16, v4                         \n\t"
        "vmv.v.x              v4, zero                        \n\t"
        "vfredosum.vs         v16, v16, v4                    \n\t"
        "vfmv.f.s             ft2, v16                        \n\t"
        "fmul.s               ft2, ft2, %[d1size]             \n\t"
        "fsw                  ft2, (%[mean_out])              \n\t"
        "vfredosum.vs         v8, v8, v4                      \n\t"
        "vfmv.f.s             ft1, v8                         \n\t"
        "fmul.s               ft1, ft1, %[d1size]             \n\t"

        "fcvt.d.s             ft4, ft2                        \n\t"
        "fmul.d               ft4, ft4, ft4                   \n\t"
        "fcvt.d.s             ft5, ft1                        \n\t"
        "fsub.d               ft5, ft5, ft4                   \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft3, t2                         \n\t"
        "fdiv.d               ft4, ft3, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq_out])                \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v8, ft1                         \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v12, zero                       \n\t"  // beta_data
        "beqz                 %[beta] ,Loop_OUT_NOBETA%=      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[temp_out])              \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vle32.v              v24, (%[gamma])                 \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vle32.v              v12, (%[beta])                  \n\t"
        "vfadd.vv             v16, v16, v12                   \n\t"
        "vse32.v              v16, (%[out])                   \n\t"
        "sh2add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh2add               %[gamma], t0, %[gamma]          \n\t"
        "sh2add               %[beta], t0, %[beta]            \n\t"
        "sh2add               %[out], t0, %[out]              \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        "jal                  zero, Finish_Out%=              \n\t"

        "Loop_OUT_NOBETA%=:                                   \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[temp_out])              \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vle32.v              v24, (%[gamma])                 \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vse32.v              v16, (%[out])                   \n\t"
        "sh2add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh2add               %[gamma], t0, %[gamma]          \n\t"
        "sh2add               %[out], t0, %[out]              \n\t"
        "bgtz                 t1, Loop_OUT_NOBETA%=           \n\t"
        "Finish_Out%=:                                        \n\t"

        : [in] "+r"(in), [out] "+r"(out), [skipin] "+r"(skipin), [bias] "+r"(bias), [skipout] "+r"(skipout),
          [temp_out] "+r"(buffer), [beta] "+r"(beta), [sq_out] "+r"(inv_mean_square_out_temp_ptr), [gamma] "+r"(gamma)

        : [mean_out] "r"(mean_out_temp_ptr), [len] "r"(normalized_size), [epsilon] "f"((double) epsilon),
          [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = *mean_out_temp_ptr;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = *inv_mean_square_out_temp_ptr;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f32_simplified_1row(const void * in,
                                                              const void * buffer,
                                                              const void * gamma,
                                                              void *       out,
                                                              float *      mean_out,
                                                              float *      inv_mean_square_out,
                                                              int64_t      normalized_size,
                                                              double       epsilon) {
    float            d1size = 1.0 / normalized_size;
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   mean_out_temp                = 0.0;
    volatile float * mean_out_temp_ptr            = &mean_out_temp;
    __asm__ volatile(
        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "mv                      t1, %[len]                      \n\t"
        "vmv.v.x                 v8, zero                        \n\t"
        "vmv.v.x                 v0, zero                        \n\t"
        "vmv.v.x                 v24, zero                       \n\t"
        "vmv.v.x                 v16, zero                       \n\t"
        "Loop_SUM%=:                                             \n\t"
        "vsetvli                 t0, t1, e32, m8, tu, mu         \n\t"
        "sub                     t1, t1, t0                      \n\t"
        "vle32.v                 v16, (%[in])                    \n\t"
        "vfmacc.vv               v8, v16, v16                    \n\t"
        "vfadd.vv                v24, v24, v16                   \n\t"
        "sh2add                  %[in], t0, %[in]                \n\t"
        "vmv.v.x                 v16, zero                       \n\t"
        "bgtz                    t1, Loop_SUM%=                  \n\t"
        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "vfredosum.vs            v24, v24, v0                    \n\t"
        "vfmv.f.s                ft1, v24                        \n\t"
        "fmul.s                  ft1, ft1, %[d1size]             \n\t"
        "fsw                     ft1, (%[mean_out])              \n\t"
        "vfredosum.vs            v8, v8, v0                      \n\t"
        "vfmv.f.s                ft1, v8                         \n\t"
        "fmul.s                  ft1, ft1, %[d1size]             \n\t"

        "fcvt.d.s                ft3, ft1                        \n\t"
        "fadd.d                  ft3, ft3, %[epsilon]            \n\t"
        "fsqrt.d                 ft4, ft3                        \n\t"
        "li                      t2, 1                           \n\t"
        "fcvt.d.w                ft3, t2                         \n\t"
        "fdiv.d                  ft4, ft3, ft4                   \n\t"
        "fcvt.s.d                ft1, ft4                        \n\t"

        "fsw                     ft1, (%[sq_out])                \n\t"

        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f                v8, ft1                         \n\t"
        "mv                      t1, %[len]                      \n\t"
        "Loop_OUT%=:                                             \n\t"
        "vsetvli                 t0, t1, e32, m8, tu, mu         \n\t"
        "sub                     t1, t1, t0                      \n\t"
        "vle32.v                 v16, (%[temp_out])              \n\t"
        "vfmul.vf                v16, v16, ft1                   \n\t"
        "vle32.v                 v24, (%[gamma])                 \n\t"
        "vfmul.vv                v16, v16, v24                   \n\t"
        "vse32.v                 v16, (%[out])                   \n\t"
        "sh2add                  %[temp_out], t0, %[temp_out]    \n\t"
        "sh2add                  %[gamma], t0, %[gamma]          \n\t"
        "sh2add                  %[out], t0, %[out]              \n\t"
        "bgtz                    t1, Loop_OUT%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [temp_out] "+r"(buffer), [gamma] "+r"(gamma)
        : [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr), [len] "r"(normalized_size),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = *mean_out_temp_ptr;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f32_1row(const void * in,
                                                   const void * buffer,
                                                   const void * gamma,
                                                   const void * beta,
                                                   void *       out,
                                                   float *      mean_out,
                                                   float *      inv_mean_square_out,
                                                   int64_t      normalized_size,
                                                   double       epsilon) {
    volatile float   d1size = 1.0 / normalized_size;
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   mean_out_temp                = 0.0;
    volatile float * mean_out_temp_ptr            = &mean_out_temp;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, t1, e32, m8, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[in])                    \n\t"
        "vfadd.vv             v24, v16, v24                   \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "sh2add               %[in], t0, %[in]                \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vfredosum.vs         v24, v24, v0                    \n\t"
        "vfmv.f.s             ft1, v24                        \n\t"
        "fmul.s               ft2, ft1, %[d1size]             \n\t"
        "fsw                  ft2, (%[mean_out])              \n\t"
        "vfredosum.vs         v8, v8, v0                      \n\t"

        "vfmv.f.s             ft1, v8                         \n\t"
        "fmul.s               ft1, ft1, %[d1size]             \n\t"

        "fcvt.d.s             ft4, ft2                        \n\t"
        "fmul.d               ft4, ft4, ft4                   \n\t"
        "fcvt.d.s             ft5, ft1                        \n\t"
        "fsub.d               ft5, ft5, ft4                   \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft3, t2                         \n\t"
        "fdiv.d               ft4, ft3, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq_out])                \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v8, ft1                         \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v8, zero                        \n\t"  // bias_data
        "beqz                 %[beta] ,Loop_OUT_NOBETA%=      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, t1, e32, m8, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[temp_out])              \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vle32.v              v24, (%[gamma])                 \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vle32.v              v8, (%[beta])                   \n\t"
        "vfadd.vv             v16, v16, v8                    \n\t"
        "vse32.v              v16, (%[out])                   \n\t"
        "sh2add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh2add               %[gamma], t0, %[gamma]          \n\t"
        "sh2add               %[beta], t0, %[beta]            \n\t"
        "sh2add               %[out], t0, %[out]              \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        "jal                  zero, Finish%=                  \n\t"

        "Loop_OUT_NOBETA%=:                                   \n\t"
        "vsetvli              t0, t1, e32, m8, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[temp_out])              \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vle32.v              v24, (%[gamma])                 \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vse32.v              v16, (%[out])                   \n\t"
        "sh2add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh2add               %[gamma], t0, %[gamma]          \n\t"
        "sh2add               %[out], t0, %[out]              \n\t"
        "bgtz                 t1, Loop_OUT_NOBETA%=           \n\t"

        "Finish%=:                                            \n\t"
        : [in] "+r"(in), [out] "+r"(out), [temp_out] "+r"(buffer), [gamma] "+r"(gamma), [beta] "+r"(beta)
        : [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr), [len] "r"(normalized_size),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");

    if (nullptr != mean_out) {
        *mean_out = mean_out_temp;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_skip_f16_simplified_1row(const void * in,
                                                                   const void * skipin,
                                                                   const void * bias,
                                                                   const void * buffer,
                                                                   const void * gamma,
                                                                   void *       out,
                                                                   void *       skipout,
                                                                   float *      inv_mean_square_out,
                                                                   int64_t      normalized_size,
                                                                   double       epsilon) {
    float            d1size = 1.0 / normalized_size;
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vmv.v.x              v20, zero                       \n\t"  // bias_data
        "beqz                 %[bias] ,Loop_SUM_NOBIAS%=      \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v28, zero                       \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[in])                    \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v28, (%[skipin])                \n\t"
        "vfwcvt.f.f.v         v24, v28                        \n\t"
        "vle16.v              v20, (%[bias])                  \n\t"
        "vfwcvt.f.f.v         v28, v20                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vfadd.vv             v16, v16, v28                   \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "sh1add               %[in], t0, %[in]                \n\t"
        "sh1add               %[skipin], t0, %[skipin]        \n\t"
        "sh1add               %[bias], t0, %[bias]            \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[skipout])               \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "sh1add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"
        "jal                  zero, Loop_SUM_Finish%=         \n\t"

        "Loop_SUM_NOBIAS%=:                                   \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v28, zero                       \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[in])                    \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v28, (%[skipin])                \n\t"
        "vfwcvt.f.f.v         v24, v28                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "sh1add               %[in], t0, %[in]                \n\t"
        "sh1add               %[skipin], t0, %[skipin]        \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[skipout])               \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "sh1add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM_NOBIAS%=           \n\t"

        "Loop_SUM_Finish%=:                                   \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vfredosum.vs         v8, v8, v0                      \n\t"
        "vfmv.f.s             ft1, v8                         \n\t"
        "fmul.s               ft1, ft1, %[d1size]             \n\t"

        "fcvt.d.s             ft5, ft1                        \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft3, t2                         \n\t"
        "fdiv.d               ft4, ft3, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq_out])                \n\t"

        "fsw                  ft1, (%[sq_out])                \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v8, ft1                         \n\t"
        "mv                   t1, %[len]                      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v28, zero                       \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[temp_out])              \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v28, (%[gamma])                 \n\t"
        "vfwcvt.f.f.v         v24, v28                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[out])                   \n\t"
        "sh1add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh1add               %[gamma], t0, %[gamma]          \n\t"
        "sh1add               %[out], t0, %[out]              \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [skipin] "+r"(skipin), [bias] "+r"(bias), [skipout] "+r"(skipout),
          [temp_out] "+r"(buffer), [gamma] "+r"(gamma)
        : [len] "r"(normalized_size), [sq_out] "r"(inv_mean_square_out_temp_ptr), [epsilon] "f"((double) epsilon),
          [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft3", "ft4", "ft5");
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_skip_f16_1row(const void * in,
                                                        const void * skipin,
                                                        const void * bias,
                                                        const void * buffer,
                                                        const void * gamma,
                                                        const void * beta,
                                                        void *       out,
                                                        void *       skipout,
                                                        float *      inv_mean_square_out,
                                                        float *      mean_out,
                                                        int64_t      normalized_size,
                                                        double       epsilon) {
    float            d1size = 1.0 / normalized_size;
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   mean_out_temp;
    volatile float * mean_out_temp_ptr = &mean_out_temp;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v4, zero                        \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vmv.v.x              v20, zero                       \n\t"  // bias_data
        "beqz                 %[bias],Loop_SUM_NOBIAS%=       \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v28, zero                       \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[in])                    \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v28, (%[skipin])                \n\t"
        "vfwcvt.f.f.v         v24, v28                        \n\t"
        "vle16.v              v20, (%[bias])                  \n\t"
        "vfwcvt.f.f.v         v28, v20                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vfadd.vv             v16, v16, v28                   \n\t"
        "vfadd.vv             v4, v16, v4                     \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "sh1add               %[in], t0, %[in]                \n\t"
        "sh1add               %[skipin], t0, %[skipin]        \n\t"
        "sh1add               %[bias], t0, %[bias]            \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[skipout])               \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "sh1add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"
        "jal                  zero, Loop_SUM_Finish%=         \n\t"

        "Loop_SUM_NOBIAS%=:                                   \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v28, zero                       \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[in])                    \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v28, (%[skipin])                \n\t"
        "vfwcvt.f.f.v         v24, v28                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfadd.vv             v16, v16, v24                   \n\t"
        "vfadd.vv             v4, v16, v4                     \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "sh1add               %[in], t0, %[in]                \n\t"
        "sh1add               %[skipin], t0, %[skipin]        \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[skipout])               \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "sh1add               %[skipout], t0, %[skipout]      \n\t"
        "bgtz                 t1, Loop_SUM_NOBIAS%=           \n\t"

        "Loop_SUM_Finish%=:                                   \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.v              v16, v4                         \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vfredosum.vs         v16, v16, v0                    \n\t"
        "vfmv.f.s             ft2, v16                        \n\t"
        "fmul.s               ft2, ft2, %[d1size]             \n\t"
        "fsw                  ft2, (%[mean_out])              \n\t"
        "vfredosum.vs         v8, v8, v0                      \n\t"
        "vfmv.f.s             ft1, v8                         \n\t"
        "fmul.s               ft1, ft1, %[d1size]             \n\t"
        "fmul.s               ft3, ft2, ft2                   \n\t"
        "fsub.s               ft1, ft1, ft3                   \n\t"

        "fcvt.d.s             ft5, ft1                        \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft3, t2                         \n\t"
        "fdiv.d               ft4, ft3, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq_out])                \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v8, ft1                         \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v8, zero                        \n\t"  // beta_data
        "beqz                 %[beta], Loop_OUT_NOBETA%=      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v28, zero                       \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[temp_out])              \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v28, (%[gamma])                 \n\t"
        "vfwcvt.f.f.v         v24, v28                        \n\t"
        "vle16.v              v8, (%[beta])                   \n\t"
        "vfwcvt.f.f.v         v28, v8                         \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vfadd.vv             v16, v16, v28                   \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[out])                   \n\t"
        "sh1add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh1add               %[gamma], t0, %[gamma]          \n\t"
        "sh1add               %[beta], t0, %[beta]            \n\t"
        "sh1add               %[out], t0, %[out]              \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        "jal                  zero, Loop_OUT_Finish%=         \n\t"

        "Loop_OUT_NOBETA%=:                                   \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v28, zero                       \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[temp_out])              \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v28, (%[gamma])                 \n\t"
        "vfwcvt.f.f.v         v24, v28                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[out])                   \n\t"
        "sh1add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh1add               %[gamma], t0, %[gamma]          \n\t"
        "sh1add               %[out], t0, %[out]              \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "bgtz                 t1, Loop_OUT_NOBETA%=           \n\t"

        "Loop_OUT_Finish%=:                                   \n\t"

        : [in] "+r"(in), [out] "+r"(out), [skipin] "+r"(skipin), [bias] "+r"(bias), [skipout] "+r"(skipout),
          [temp_out] "+r"(buffer), [gamma] "+r"(gamma), [beta] "+r"(beta), [mean_out] "+r"(mean_out_temp_ptr)
        : [len] "r"(normalized_size), [sq_out] "r"(inv_mean_square_out_temp_ptr), [epsilon] "f"((double) epsilon),
          [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = *mean_out_temp_ptr;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f16_1row(const void * in,
                                                   const void * buffer,
                                                   const void * gamma,
                                                   const void * beta,
                                                   void *       out,
                                                   float *      mean_out,
                                                   float *      inv_mean_square_out,
                                                   int64_t      normalized_size,
                                                   double       epsilon) {
    float            d1size = 1.0 / normalized_size;
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   mean_out_temp                = 0.0;
    volatile float * mean_out_temp_ptr            = &mean_out_temp;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, t1, e16, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle16.v              v24, (%[in])                    \n\t"
        "sh1add               %[in], t0, %[in]                \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfadd.vv             v0, v16, v0                     \n\t"
        "vfmacc.vv            v8, v16, v16                    \n\t"
        "vmv.v.x              v24, zero                       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vmv.v.v              v16, v0                         \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vfredosum.vs         v16, v16, v0                    \n\t"
        "vfmv.f.s             ft2, v16                        \n\t"
        "fmul.s               ft2, ft2, %[d1size]             \n\t"
        "fcvt.h.s             ft1, ft2                        \n\t"
        "fsw                  ft2, (%[mean_out])              \n\t"
        "vfredosum.vs         v8, v8, v0                      \n\t"
        "vfmv.f.s             ft1, v8                         \n\t"
        "fmul.s               ft1, ft1, %[d1size]             \n\t"

        "fcvt.d.s             ft4, ft2                        \n\t"
        "fmul.d               ft4, ft4, ft4                   \n\t"
        "fcvt.d.s             ft5, ft1                        \n\t"
        "fsub.d               ft5, ft5, ft4                   \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft3, t2                         \n\t"
        "fdiv.d               ft4, ft3, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq_out])                \n\t"

        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v8, ft1                         \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vsetvli              t0, t1, e16, m4, tu, mu         \n\t"

        "beqz                 %[beta], Loop_OUT_NOBETA%=      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, t1, e16, m4, tu, mu         \n\t"
        "vle16.v              v24, (%[temp_out])              \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v8, (%[gamma])                  \n\t"
        "vfwcvt.f.f.v         v24, v8                         \n\t"
        "vmv.v.x              v4, zero                        \n\t"  // bias_data
        "vle16.v              v4, (%[beta])                   \n\t"
        "vfwcvt.f.f.v         v8, v4                          \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vfadd.vv             v16, v16, v8                    \n\t"
        "vsetvli              t0, t1, e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[out])                   \n\t"
        "sh1add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh1add               %[gamma], t0, %[gamma]          \n\t"
        "sh1add               %[beta], t0 , %[beta]           \n\t"
        "sh1add               %[out], t0, %[out]              \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        "jal                  zero, Loop_OUT_Finish%=         \n\t"

        "Loop_OUT_NOBETA%=:                                   \n\t"
        "vsetvli              t0, t1, e16, m4, tu, mu         \n\t"
        "vle16.v              v24, (%[temp_out])              \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vle16.v              v8, (%[gamma])                  \n\t"
        "vfwcvt.f.f.v         v24, v8                         \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vsetvli              t0, t1, e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w         v24, v16                        \n\t"
        "vse16.v              v24, (%[out])                   \n\t"
        "sh1add               %[temp_out], t0, %[temp_out]    \n\t"
        "sh1add               %[gamma], t0, %[gamma]          \n\t"
        "sh1add               %[out], t0, %[out]              \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "bgtz                 t1, Loop_OUT_NOBETA%=           \n\t"

        "Loop_OUT_Finish%=:                                   \n\t"

        : [in] "+r"(in), [out] "+r"(out), [temp_out] "+r"(buffer), [gamma] "+r"(gamma), [beta] "+r"(beta)
        : [len] "r"(normalized_size), [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "t3", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = mean_out_temp;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f16_simplified_1row(const void * in,
                                                              const void * buffer,
                                                              const void * gamma,
                                                              void *       out,
                                                              float *      mean_out,
                                                              float *      inv_mean_square_out,
                                                              int64_t      normalized_size,
                                                              double       epsilon) {
    float            d1size = 1.0 / normalized_size;
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   mean_out_temp                = 0.0;
    volatile float * mean_out_temp_ptr            = &mean_out_temp;
    __asm__ volatile(
        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "mv                      t1, %[len]                      \n\t"
        "vmv.v.x                 v8, zero                        \n\t"
        "vmv.v.x                 v0, zero                        \n\t"
        "vmv.v.x                 v16, zero                       \n\t"
        "Loop_SUM%=:                                             \n\t"
        "vsetvli                 t0, t1, e16, m4, tu, mu         \n\t"
        "sub                     t1, t1, t0                      \n\t"
        "vle16.v                 v24, (%[in])                    \n\t"
        "sh1add                  %[in], t0, %[in]                \n\t"
        "vfwcvt.f.f.v            v16, v24                        \n\t"
        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "vfmacc.vv               v8, v16, v16                    \n\t"
        "vfadd.vv                v0, v0, v16                     \n\t"
        "vmv.v.x                 v24, zero                       \n\t"
        "vmv.v.x                 v16, zero                       \n\t"
        "bgtz                    t1, Loop_SUM%=                  \n\t"
        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "vmv.v.v                 v24, v0                         \n\t"
        "vmv.v.x                 v0, zero                        \n\t"
        "vfredosum.vs            v24, v24, v0                    \n\t"
        "vfmv.f.s                ft1, v24                        \n\t"
        "fmul.s                  ft1, ft1, %[d1size]             \n\t"
        "fsw                     ft1, (%[mean_out])              \n\t"
        "vfredosum.vs            v8, v8, v0                      \n\t"
        "vfmv.f.s                ft1, v8                         \n\t"
        "fmul.s                  ft1, ft1, %[d1size]             \n\t"

        "fcvt.d.s                ft5, ft1                        \n\t"
        "fadd.d                  ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d                 ft4, ft5                        \n\t"
        "li                      t2, 1                           \n\t"
        "fcvt.d.w                ft3, t2                         \n\t"
        "fdiv.d                  ft4, ft3, ft4                   \n\t"
        "fcvt.s.d                ft1, ft4                        \n\t"
        "fsw                     ft1, (%[sq_out])                \n\t"

        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f                v8, ft1                         \n\t"
        "mv                      t1, %[len]                      \n\t"
        "Loop_OUT%=:                                             \n\t"
        "vsetvli                 t0, t1, e16, m4, tu, mu         \n\t"
        "vle16.v                 v24, (%[temp_out])              \n\t"
        "vfwcvt.f.f.v            v16, v24                        \n\t"
        "vle16.v                 v0, (%[gamma])                  \n\t"
        "vfwcvt.f.f.v            v24, v0                         \n\t"
        "vsetvli                 t0, zero, e32, m8, tu, mu       \n\t"
        "vfmul.vf                v16, v16, ft1                   \n\t"
        "vfmul.vv                v16, v16, v24                   \n\t"
        "vsetvli                 t0, t1, e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w            v24, v16                        \n\t"
        "vse16.v                 v24, (%[out])                   \n\t"
        "sh1add                  %[temp_out], t0, %[temp_out]    \n\t"
        "sh1add                  %[gamma], t0, %[gamma]          \n\t"
        "sh1add                  %[out], t0, %[out]              \n\t"
        "sub                     t1, t1, t0                      \n\t"
        "bgtz                    t1, Loop_OUT%=                  \n\t"
        : [in] "+r"(in), [out] "+r"(out), [temp_out] "+r"(buffer), [gamma] "+r"(gamma)
        : [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr), [len] "r"(normalized_size),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = mean_out_temp;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f32_2row(const void * in0,
                                                   const void * in1,
                                                   const void * gamma,
                                                   const void * beta,
                                                   void *       out0,
                                                   void *       out1,
                                                   float *      mean0_out,
                                                   float *      mean1_out,
                                                   float *      inv_mean_square0_out,
                                                   float *      inv_mean_square1_out,
                                                   int64_t      normalized_size,
                                                   double       epsilon) {
    volatile float   mean0_temp;
    volatile float   mean1_temp;
    volatile float   inv_mean_square0_temp;
    volatile float   inv_mean_square1_temp;
    volatile float * mean0_temp_ptr            = &mean0_temp;
    volatile float * mean1_temp_ptr            = &mean1_temp;
    volatile float * inv_mean_square0_temp_ptr = &inv_mean_square0_temp;
    volatile float * inv_mean_square1_temp_ptr = &inv_mean_square1_temp;
    float            d1size                    = 1.0f / normalized_size;

    const void * sum_in0   = in0;
    const void * sum_in1   = in1;
    const void * temp_in0  = in0;
    const void * temp_in1  = in1;
    const void * gamma_ptr = gamma;
    const void * beta_ptr  = beta;
    void *       out0_ptr  = out0;
    void *       out1_ptr  = out1;

    __asm__ volatile(
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vmv.v.x              v4, zero                        \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v12, zero                       \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[in0])                   \n\t"
        "vle32.v              v20, (%[in1])                   \n\t"
        "vfadd.vv             v0, v0, v16                     \n\t"
        "vfmacc.vv            v4, v16, v16                    \n\t"
        "vfadd.vv             v8, v8, v20                     \n\t"
        "vfmacc.vv            v12, v20, v20                   \n\t"
        "sh2add               %[in0], t0, %[in0]              \n\t"
        "sh2add               %[in1], t0, %[in1]              \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vfredosum.vs         v0, v0, v16                     \n\t"
        "vfmv.f.s             ft2, v0                         \n\t"
        "fmul.s               ft2, ft2, %[d1size]             \n\t"
        "fsw                  ft2, (%[mean0_out])             \n\t"
        "vfredosum.vs         v4, v4, v16                     \n\t"
        "vfmv.f.s             ft3, v4                         \n\t"
        "fmul.s               ft3, ft3, %[d1size]             \n\t"
        "fcvt.d.s             ft4, ft2                        \n\t"
        "fmul.d               ft4, ft4, ft4                   \n\t"
        "fcvt.d.s             ft5, ft3                        \n\t"
        "fsub.d               ft5, ft5, ft4                   \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft5, t2                         \n\t"
        "fdiv.d               ft4, ft5, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq0_out])               \n\t"

        "vfredosum.vs         v8, v8, v16                     \n\t"
        "vfmv.f.s             ft6, v8                         \n\t"
        "fmul.s               ft6, ft6, %[d1size]             \n\t"
        "fsw                  ft6, (%[mean1_out])             \n\t"
        "vfredosum.vs         v12, v12, v16                   \n\t"
        "vfmv.f.s             ft7, v12                        \n\t"
        "fmul.s               ft7, ft7, %[d1size]             \n\t"
        "fcvt.d.s             ft9, ft6                        \n\t"
        "fmul.d               ft9, ft9, ft9                   \n\t"
        "fcvt.d.s             ft10, ft7                       \n\t"
        "fsub.d               ft10, ft10, ft9                 \n\t"
        "fadd.d               ft10, ft10, %[epsilon]          \n\t"
        "fsqrt.d              ft9, ft10                       \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft10, t2                        \n\t"
        "fdiv.d               ft9, ft10, ft9                  \n\t"
        "fcvt.s.d             ft8, ft9                        \n\t"
        "fsw                  ft8, (%[sq1_out])               \n\t"

        "mv                   t1, %[len]                      \n\t"
        "beqz                 %[beta], Loop_OUT_NOBETA%=      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[temp0])                 \n\t"
        "vle32.v              v20, (%[temp1])                 \n\t"
        "vle32.v              v24, (%[gamma])                 \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vfsub.vf             v20, v20, ft6                   \n\t"
        "vfmul.vf             v20, v20, ft8                   \n\t"
        "vfmul.vv             v20, v20, v24                   \n\t"
        "vle32.v              v28, (%[beta])                  \n\t"
        "vfadd.vv             v16, v16, v28                   \n\t"
        "vfadd.vv             v20, v20, v28                   \n\t"
        "vse32.v              v16, (%[out0])                  \n\t"
        "vse32.v              v20, (%[out1])                  \n\t"
        "sh2add               %[temp0], t0, %[temp0]          \n\t"
        "sh2add               %[temp1], t0, %[temp1]          \n\t"
        "sh2add               %[gamma], t0, %[gamma]          \n\t"
        "sh2add               %[beta], t0, %[beta]            \n\t"
        "sh2add               %[out0], t0, %[out0]            \n\t"
        "sh2add               %[out1], t0, %[out1]            \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        "jal                  zero, Finish%=                  \n\t"

        "Loop_OUT_NOBETA%=:                                   \n\t"
        "vsetvli              t0, t1, e32, m4, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle32.v              v16, (%[temp0])                 \n\t"
        "vle32.v              v20, (%[temp1])                 \n\t"
        "vle32.v              v24, (%[gamma])                 \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vfsub.vf             v20, v20, ft6                   \n\t"
        "vfmul.vf             v20, v20, ft8                   \n\t"
        "vfmul.vv             v20, v20, v24                   \n\t"
        "vse32.v              v16, (%[out0])                  \n\t"
        "vse32.v              v20, (%[out1])                  \n\t"
        "sh2add               %[temp0], t0, %[temp0]          \n\t"
        "sh2add               %[temp1], t0, %[temp1]          \n\t"
        "sh2add               %[gamma], t0, %[gamma]          \n\t"
        "sh2add               %[out0], t0, %[out0]            \n\t"
        "sh2add               %[out1], t0, %[out1]            \n\t"
        "bgtz                 t1, Loop_OUT_NOBETA%=           \n\t"
        "Finish%=:                                            \n\t"
        : [in0] "+r"(sum_in0), [in1] "+r"(sum_in1), [temp0] "+r"(temp_in0), [temp1] "+r"(temp_in1),
          [gamma] "+r"(gamma_ptr), [beta] "+r"(beta_ptr), [out0] "+r"(out0_ptr), [out1] "+r"(out1_ptr)
        : [len] "r"(normalized_size), [epsilon] "f"((double) epsilon), [d1size] "f"(d1size),
          [mean0_out] "r"(mean0_temp_ptr), [mean1_out] "r"(mean1_temp_ptr), [sq0_out] "r"(inv_mean_square0_temp_ptr),
          [sq1_out] "r"(inv_mean_square1_temp_ptr)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10");

    if (mean0_out != nullptr) {
        *mean0_out = mean0_temp;
    }
    if (mean1_out != nullptr) {
        *mean1_out = mean1_temp;
    }
    if (inv_mean_square0_out != nullptr) {
        *inv_mean_square0_out = inv_mean_square0_temp;
    }
    if (inv_mean_square1_out != nullptr) {
        *inv_mean_square1_out = inv_mean_square1_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f16_2row(const void * in0,
                                                   const void * in1,
                                                   const void * gamma,
                                                   const void * beta,
                                                   void *       out0,
                                                   void *       out1,
                                                   float *      mean0_out,
                                                   float *      mean1_out,
                                                   float *      inv_mean_square0_out,
                                                   float *      inv_mean_square1_out,
                                                   int64_t      normalized_size,
                                                   double       epsilon) {
    volatile float   mean0_temp;
    volatile float   mean1_temp;
    volatile float   inv_mean_square0_temp;
    volatile float   inv_mean_square1_temp;
    volatile float * mean0_temp_ptr            = &mean0_temp;
    volatile float * mean1_temp_ptr            = &mean1_temp;
    volatile float * inv_mean_square0_temp_ptr = &inv_mean_square0_temp;
    volatile float * inv_mean_square1_temp_ptr = &inv_mean_square1_temp;
    float            d1size                    = 1.0f / normalized_size;

    const void * sum_in0   = in0;
    const void * sum_in1   = in1;
    const void * temp_in0  = in0;
    const void * temp_in1  = in1;
    const void * gamma_ptr = gamma;
    const void * beta_ptr  = beta;
    void *       out0_ptr  = out0;
    void *       out1_ptr  = out1;

    __asm__ volatile(
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "mv                   t1, %[len]                      \n\t"
        "vmv.v.x              v0, zero                        \n\t"
        "vmv.v.x              v4, zero                        \n\t"
        "vmv.v.x              v8, zero                        \n\t"
        "vmv.v.x              v12, zero                       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v20, zero                       \n\t"
        "Loop_SUM%=:                                          \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "vle16.v              v24, (%[in0])                   \n\t"
        "vle16.v              v28, (%[in1])                   \n\t"
        "sh1add               %[in0], t0, %[in0]              \n\t"
        "sh1add               %[in1], t0, %[in1]              \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vfwcvt.f.f.v         v20, v28                        \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfadd.vv             v0, v0, v16                     \n\t"
        "vfmacc.vv            v4, v16, v16                    \n\t"
        "vfadd.vv             v8, v8, v20                     \n\t"
        "vfmacc.vv            v12, v20, v20                   \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vmv.v.x              v20, zero                       \n\t"
        "bgtz                 t1, Loop_SUM%=                  \n\t"

        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vmv.v.x              v16, zero                       \n\t"
        "vfredosum.vs         v0, v0, v16                     \n\t"
        "vfmv.f.s             ft2, v0                         \n\t"
        "fmul.s               ft2, ft2, %[d1size]             \n\t"
        "fsw                  ft2, (%[mean0_out])             \n\t"
        "vfredosum.vs         v4, v4, v16                     \n\t"
        "vfmv.f.s             ft3, v4                         \n\t"
        "fmul.s               ft3, ft3, %[d1size]             \n\t"
        "fcvt.d.s             ft4, ft2                        \n\t"
        "fmul.d               ft4, ft4, ft4                   \n\t"
        "fcvt.d.s             ft5, ft3                        \n\t"
        "fsub.d               ft5, ft5, ft4                   \n\t"
        "fadd.d               ft5, ft5, %[epsilon]            \n\t"
        "fsqrt.d              ft4, ft5                        \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft5, t2                         \n\t"
        "fdiv.d               ft4, ft5, ft4                   \n\t"
        "fcvt.s.d             ft1, ft4                        \n\t"
        "fsw                  ft1, (%[sq0_out])               \n\t"

        "vfredosum.vs         v8, v8, v16                     \n\t"
        "vfmv.f.s             ft6, v8                         \n\t"
        "fmul.s               ft6, ft6, %[d1size]             \n\t"
        "fsw                  ft6, (%[mean1_out])             \n\t"
        "vfredosum.vs         v12, v12, v16                   \n\t"
        "vfmv.f.s             ft7, v12                        \n\t"
        "fmul.s               ft7, ft7, %[d1size]             \n\t"
        "fcvt.d.s             ft9, ft6                        \n\t"
        "fmul.d               ft9, ft9, ft9                   \n\t"
        "fcvt.d.s             ft10, ft7                       \n\t"
        "fsub.d               ft10, ft10, ft9                 \n\t"
        "fadd.d               ft10, ft10, %[epsilon]          \n\t"
        "fsqrt.d              ft9, ft10                       \n\t"
        "li                   t2, 1                           \n\t"
        "fcvt.d.w             ft10, t2                        \n\t"
        "fdiv.d               ft9, ft10, ft9                  \n\t"
        "fcvt.s.d             ft8, ft9                        \n\t"
        "fsw                  ft8, (%[sq1_out])               \n\t"

        "mv                   t1, %[len]                      \n\t"
        "beqz                 %[beta], Loop_OUT_NOBETA%=      \n\t"
        "Loop_OUT%=:                                          \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[temp0])                 \n\t"
        "vle16.v              v28, (%[temp1])                 \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vfwcvt.f.f.v         v20, v28                        \n\t"
        "vle16.v              v4, (%[gamma])                  \n\t"
        "vfwcvt.f.f.v         v24, v4                         \n\t"
        "vle16.v              v4, (%[beta])                   \n\t"
        "vfwcvt.f.f.v         v28, v4                         \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vfadd.vv             v16, v16, v28                   \n\t"
        "vfsub.vf             v20, v20, ft6                   \n\t"
        "vfmul.vf             v20, v20, ft8                   \n\t"
        "vfmul.vv             v20, v20, v24                   \n\t"
        "vfadd.vv             v20, v20, v28                   \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v4, v16                         \n\t"
        "vfncvt.f.f.w         v6, v20                         \n\t"
        "vse16.v              v4, (%[out0])                   \n\t"
        "vse16.v              v6, (%[out1])                   \n\t"
        "sh1add               %[temp0], t0, %[temp0]          \n\t"
        "sh1add               %[temp1], t0, %[temp1]          \n\t"
        "sh1add               %[gamma], t0, %[gamma]          \n\t"
        "sh1add               %[beta], t0, %[beta]            \n\t"
        "sh1add               %[out0], t0, %[out0]            \n\t"
        "sh1add               %[out1], t0, %[out1]            \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "bgtz                 t1, Loop_OUT%=                  \n\t"
        "jal                  zero, Finish%=                  \n\t"

        "Loop_OUT_NOBETA%=:                                   \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vle16.v              v24, (%[temp0])                 \n\t"
        "vle16.v              v28, (%[temp1])                 \n\t"
        "vfwcvt.f.f.v         v16, v24                        \n\t"
        "vfwcvt.f.f.v         v20, v28                        \n\t"
        "vle16.v              v4, (%[gamma])                  \n\t"
        "vfwcvt.f.f.v         v24, v4                         \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfsub.vf             v16, v16, ft2                   \n\t"
        "vfmul.vf             v16, v16, ft1                   \n\t"
        "vfmul.vv             v16, v16, v24                   \n\t"
        "vfsub.vf             v20, v20, ft6                   \n\t"
        "vfmul.vf             v20, v20, ft8                   \n\t"
        "vfmul.vv             v20, v20, v24                   \n\t"
        "vsetvli              t0, t1, e16, m2, tu, mu         \n\t"
        "vfncvt.f.f.w         v4, v16                         \n\t"
        "vfncvt.f.f.w         v6, v20                         \n\t"
        "vse16.v              v4, (%[out0])                   \n\t"
        "vse16.v              v6, (%[out1])                   \n\t"
        "sh1add               %[temp0], t0, %[temp0]          \n\t"
        "sh1add               %[temp1], t0, %[temp1]          \n\t"
        "sh1add               %[gamma], t0, %[gamma]          \n\t"
        "sh1add               %[out0], t0, %[out0]            \n\t"
        "sh1add               %[out1], t0, %[out1]            \n\t"
        "sub                  t1, t1, t0                      \n\t"
        "bgtz                 t1, Loop_OUT_NOBETA%=           \n\t"
        "Finish%=:                                            \n\t"
        : [in0] "+r"(sum_in0), [in1] "+r"(sum_in1), [temp0] "+r"(temp_in0), [temp1] "+r"(temp_in1),
          [gamma] "+r"(gamma_ptr), [beta] "+r"(beta_ptr), [out0] "+r"(out0_ptr), [out1] "+r"(out1_ptr)
        : [len] "r"(normalized_size), [epsilon] "f"((double) epsilon), [d1size] "f"(d1size),
          [mean0_out] "r"(mean0_temp_ptr), [mean1_out] "r"(mean1_temp_ptr), [sq0_out] "r"(inv_mean_square0_temp_ptr),
          [sq1_out] "r"(inv_mean_square1_temp_ptr)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10");

    if (mean0_out != nullptr) {
        *mean0_out = mean0_temp;
    }
    if (mean1_out != nullptr) {
        *mean1_out = mean1_temp;
    }
    if (inv_mean_square0_out != nullptr) {
        *inv_mean_square0_out = inv_mean_square0_temp;
    }
    if (inv_mean_square1_out != nullptr) {
        *inv_mean_square1_out = inv_mean_square1_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f32_simplified(const void * in,
                                                         const void * gamma,
                                                         void *       out,
                                                         float *      mean_out,
                                                         float *      inv_mean_square_out,
                                                         int64_t      n,
                                                         int64_t      c,
                                                         double       epsilon) {
    const auto * input_ptr  = reinterpret_cast<const int8_t *>(in);
    auto *       output_ptr = reinterpret_cast<int8_t *>(out);

    for (int64_t ni = 0; ni < n; ++ni) {
        float * row_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_f32_simplified_1row(input_ptr, input_ptr, gamma, output_ptr, row_mean_out,
                                              row_inv_mean_square_out, c, epsilon);
        input_ptr += c * static_cast<int64_t>(sizeof(float));
        output_ptr += c * static_cast<int64_t>(sizeof(float));
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f32(const void * in,
                                              const void * gamma,
                                              const void * beta,
                                              void *       out,
                                              float *      mean_out,
                                              float *      inv_mean_square_out,
                                              int64_t      n,
                                              int64_t      c,
                                              double       epsilon) {
    const auto *  input_ptr  = reinterpret_cast<const int8_t *>(in);
    auto *        output_ptr = reinterpret_cast<int8_t *>(out);
    const int64_t row_bytes  = c * static_cast<int64_t>(sizeof(float));

    int64_t ni = 0;
    for (; ni + 1 < n; ni += 2) {
        float * row0_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row1_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni + 1;
        float * row0_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        float * row1_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni + 1;
        _spe_layernorm_nc_f32_2row(input_ptr, input_ptr + row_bytes, gamma, beta, output_ptr, output_ptr + row_bytes,
                                   row0_mean_out, row1_mean_out, row0_inv_mean_square_out, row1_inv_mean_square_out, c,
                                   epsilon);
        input_ptr += 2 * row_bytes;
        output_ptr += 2 * row_bytes;
    }

    if (ni < n) {
        float * row_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_f32_1row(input_ptr, input_ptr, gamma, beta, output_ptr, row_mean_out, row_inv_mean_square_out,
                                   c, epsilon);
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f16_simplified(const void * in,
                                                         const void * gamma,
                                                         void *       out,
                                                         float *      mean_out,
                                                         float *      inv_mean_square_out,
                                                         int64_t      n,
                                                         int64_t      c,
                                                         double       epsilon) {
    const auto * input_ptr  = reinterpret_cast<const int8_t *>(in);
    auto *       output_ptr = reinterpret_cast<int8_t *>(out);

    for (int64_t ni = 0; ni < n; ++ni) {
        float * row_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_f16_simplified_1row(input_ptr, input_ptr, gamma, output_ptr, row_mean_out,
                                              row_inv_mean_square_out, c, epsilon);
        input_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
        output_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_nc_f16(const void * in,
                                              const void * gamma,
                                              const void * beta,
                                              void *       out,
                                              float *      mean_out,
                                              float *      inv_mean_square_out,
                                              int64_t      n,
                                              int64_t      c,
                                              double       epsilon) {
    const auto *  input_ptr  = reinterpret_cast<const int8_t *>(in);
    auto *        output_ptr = reinterpret_cast<int8_t *>(out);
    const int64_t row_bytes  = c * static_cast<int64_t>(sizeof(_spe_fp16_));

    int64_t ni = 0;
    for (; ni + 1 < n; ni += 2) {
        float * row0_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row1_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni + 1;
        float * row0_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        float * row1_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni + 1;
        _spe_layernorm_nc_f16_2row(input_ptr, input_ptr + row_bytes, gamma, beta, output_ptr, output_ptr + row_bytes,
                                   row0_mean_out, row1_mean_out, row0_inv_mean_square_out, row1_inv_mean_square_out, c,
                                   epsilon);
        input_ptr += 2 * row_bytes;
        output_ptr += 2 * row_bytes;
    }

    if (ni < n) {
        float * row_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_f16_1row(input_ptr, input_ptr, gamma, beta, output_ptr, row_mean_out, row_inv_mean_square_out,
                                   c, epsilon);
    }
}

SPINE_FORCE_INLINE void _spe_skip_layernorm_nc_f32_simplified(const void * in,
                                                              const void * skip_in,
                                                              const void * gamma,
                                                              const void * bias,
                                                              void *       out,
                                                              void *       skip_out,
                                                              float *      mean_out,
                                                              float *      inv_mean_square_out,
                                                              int64_t      n,
                                                              int64_t      c,
                                                              double       epsilon) {
    const auto * input_ptr      = reinterpret_cast<const int8_t *>(in);
    const auto * skip_input_ptr = reinterpret_cast<const int8_t *>(skip_in);
    auto *       output_ptr     = reinterpret_cast<int8_t *>(out);
    auto *       skip_out_ptr   = skip_out == nullptr ? output_ptr : reinterpret_cast<int8_t *>(skip_out);

    for (int64_t ni = 0; ni < n; ++ni) {
        if (mean_out != nullptr) {
            mean_out[ni] = 0.0f;
        }
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_skip_f32_simplified_1row(input_ptr, skip_input_ptr, bias, skip_out_ptr, gamma, output_ptr,
                                                   skip_out_ptr, row_inv_mean_square_out, c, epsilon);
        input_ptr += c * static_cast<int64_t>(sizeof(float));
        skip_input_ptr += c * static_cast<int64_t>(sizeof(float));
        output_ptr += c * static_cast<int64_t>(sizeof(float));
        skip_out_ptr += c * static_cast<int64_t>(sizeof(float));
    }
}

SPINE_FORCE_INLINE void _spe_skip_layernorm_nc_f32(const void * in,
                                                   const void * skip_in,
                                                   const void * gamma,
                                                   const void * beta,
                                                   const void * bias,
                                                   void *       out,
                                                   void *       skip_out,
                                                   float *      mean_out,
                                                   float *      inv_mean_square_out,
                                                   int64_t      n,
                                                   int64_t      c,
                                                   double       epsilon) {
    const auto * input_ptr      = reinterpret_cast<const int8_t *>(in);
    const auto * skip_input_ptr = reinterpret_cast<const int8_t *>(skip_in);
    auto *       output_ptr     = reinterpret_cast<int8_t *>(out);
    auto *       skip_out_ptr   = skip_out == nullptr ? output_ptr : reinterpret_cast<int8_t *>(skip_out);

    for (int64_t ni = 0; ni < n; ++ni) {
        float * row_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_skip_f32_1row(input_ptr, skip_input_ptr, bias, skip_out_ptr, gamma, beta, output_ptr,
                                        skip_out_ptr, row_inv_mean_square_out, row_mean_out, c, epsilon);
        input_ptr += c * static_cast<int64_t>(sizeof(float));
        skip_input_ptr += c * static_cast<int64_t>(sizeof(float));
        output_ptr += c * static_cast<int64_t>(sizeof(float));
        skip_out_ptr += c * static_cast<int64_t>(sizeof(float));
    }
}

SPINE_FORCE_INLINE void _spe_skip_layernorm_nc_f16_simplified(const void * in,
                                                              const void * skip_in,
                                                              const void * gamma,
                                                              const void * bias,
                                                              void *       out,
                                                              void *       skip_out,
                                                              float *      mean_out,
                                                              float *      inv_mean_square_out,
                                                              int64_t      n,
                                                              int64_t      c,
                                                              double       epsilon) {
    const auto * input_ptr      = reinterpret_cast<const int8_t *>(in);
    const auto * skip_input_ptr = reinterpret_cast<const int8_t *>(skip_in);
    auto *       output_ptr     = reinterpret_cast<int8_t *>(out);
    auto *       skip_out_ptr   = skip_out == nullptr ? output_ptr : reinterpret_cast<int8_t *>(skip_out);

    for (int64_t ni = 0; ni < n; ++ni) {
        if (mean_out != nullptr) {
            mean_out[ni] = 0.0f;
        }
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_skip_f16_simplified_1row(input_ptr, skip_input_ptr, bias, skip_out_ptr, gamma, output_ptr,
                                                   skip_out_ptr, row_inv_mean_square_out, c, epsilon);
        input_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
        skip_input_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
        output_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
        skip_out_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
    }
}

SPINE_FORCE_INLINE void _spe_skip_layernorm_nc_f16(const void * in,
                                                   const void * skip_in,
                                                   const void * gamma,
                                                   const void * beta,
                                                   const void * bias,
                                                   void *       out,
                                                   void *       skip_out,
                                                   float *      mean_out,
                                                   float *      inv_mean_square_out,
                                                   int64_t      n,
                                                   int64_t      c,
                                                   double       epsilon) {
    const auto * input_ptr      = reinterpret_cast<const int8_t *>(in);
    const auto * skip_input_ptr = reinterpret_cast<const int8_t *>(skip_in);
    auto *       output_ptr     = reinterpret_cast<int8_t *>(out);
    auto *       skip_out_ptr   = skip_out == nullptr ? output_ptr : reinterpret_cast<int8_t *>(skip_out);

    for (int64_t ni = 0; ni < n; ++ni) {
        float * row_mean_out            = mean_out == nullptr ? nullptr : mean_out + ni;
        float * row_inv_mean_square_out = inv_mean_square_out == nullptr ? nullptr : inv_mean_square_out + ni;
        _spe_layernorm_nc_skip_f16_1row(input_ptr, skip_input_ptr, bias, skip_out_ptr, gamma, beta, output_ptr,
                                        skip_out_ptr, row_inv_mean_square_out, row_mean_out, c, epsilon);
        input_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
        skip_input_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
        output_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
        skip_out_ptr += c * static_cast<int64_t>(sizeof(_spe_fp16_));
    }
}

}  // namespace mlir::speir::spekernel::rvv
