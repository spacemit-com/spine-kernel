// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_skip_layernorm_f32_simplified(const void * in,
                                                           const void * skipin,
                                                           const void * bias,
                                                           const void * buffer,
                                                           const void * gamma,
                                                           void *       out,
                                                           void *       skipout,
                                                           float *      inv_mean_square_out,
                                                           int64_t      size,
                                                           double       epsilon) {
    volatile float   inv_mean_square_out_temp;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   d1size                       = 1.0 / size;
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

        : [len] "r"(size), [epsilon] "f"((double) epsilon), [d1size] "f"(d1size),
          [sq_out] "r"(inv_mean_square_out_temp_ptr)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_skip_layernorm_f32(const void * in,
                                                const void * skipin,
                                                const void * bias,
                                                const void * buffer,
                                                const void * gamma,
                                                const void * beta,
                                                void *       out,
                                                void *       skipout,
                                                float *      inv_mean_square_out,
                                                float *      mean_out,
                                                int64_t      size,
                                                double       epsilon) {
    volatile float   inv_mean_square_out_temp     = 88;
    volatile float * inv_mean_square_out_temp_ptr = &inv_mean_square_out_temp;
    volatile float   mean_out_temp;
    volatile float * mean_out_temp_ptr = &mean_out_temp;
    float            d1size            = 1.0 / size;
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

        : [mean_out] "r"(mean_out_temp_ptr), [len] "r"(size), [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = *mean_out_temp_ptr;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = *inv_mean_square_out_temp_ptr;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_f32_simplified(const void * in,
                                                      const void * buffer,
                                                      const void * gamma,
                                                      void *       out,
                                                      float *      mean_out,
                                                      float *      inv_mean_square_out,
                                                      int64_t      size,
                                                      double       epsilon) {
    float            d1size = 1.0 / size;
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
        : [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr), [len] "r"(size),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = *mean_out_temp_ptr;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_f32(const void * in,
                                           const void * buffer,
                                           const void * gamma,
                                           const void * beta,
                                           void *       out,
                                           float *      mean_out,
                                           float *      inv_mean_square_out,
                                           int64_t      size,
                                           double       epsilon) {
    volatile float   d1size = 1.0 / size;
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
        : [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr), [len] "r"(size),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");

    if (nullptr != mean_out) {
        *mean_out = mean_out_temp;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_skip_layernorm_f16_simplified(const void * in,
                                                           const void * skipin,
                                                           const void * bias,
                                                           const void * buffer,
                                                           const void * gamma,
                                                           void *       out,
                                                           void *       skipout,
                                                           float *      inv_mean_square_out,
                                                           int64_t      size,
                                                           double       epsilon) {
    float            d1size = 1.0 / size;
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
        : [len] "r"(size), [sq_out] "r"(inv_mean_square_out_temp_ptr), [epsilon] "f"((double) epsilon),
          [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft3", "ft4", "ft5");
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_skip_layernorm_f16(const void * in,
                                                const void * skipin,
                                                const void * bias,
                                                const void * buffer,
                                                const void * gamma,
                                                const void * beta,
                                                void *       out,
                                                void *       skipout,
                                                float *      inv_mean_square_out,
                                                float *      mean_out,
                                                int64_t      size,
                                                double       epsilon) {
    float            d1size = 1.0 / size;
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
        : [len] "r"(size), [sq_out] "r"(inv_mean_square_out_temp_ptr), [epsilon] "f"((double) epsilon),
          [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = *mean_out_temp_ptr;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_f16(const void * in,
                                           const void * buffer,
                                           const void * gamma,
                                           const void * beta,
                                           void *       out,
                                           float *      mean_out,
                                           float *      inv_mean_square_out,
                                           int64_t      size,
                                           double       epsilon) {
    float            d1size = 1.0 / size;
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
        : [len] "r"(size), [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "t3", "ft1", "ft2", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = mean_out_temp;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_f16_simplified(const void * in,
                                                      const void * buffer,
                                                      const void * gamma,
                                                      void *       out,
                                                      float *      mean_out,
                                                      float *      inv_mean_square_out,
                                                      int64_t      size,
                                                      double       epsilon) {
    float            d1size = 1.0 / size;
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
        : [sq_out] "r"(inv_mean_square_out_temp_ptr), [mean_out] "r"(mean_out_temp_ptr), [len] "r"(size),
          [epsilon] "f"((double) epsilon), [d1size] "f"(d1size)
        : "cc", "t0", "t1", "t2", "ft1", "ft3", "ft4", "ft5");
    if (nullptr != mean_out) {
        *mean_out = mean_out_temp;
    }
    if (nullptr != inv_mean_square_out) {
        *inv_mean_square_out = inv_mean_square_out_temp;
    }
}
}  // namespace mlir::speir::spekernel::rvv
