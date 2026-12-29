// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_reduce_f32_f32_max(int64_t n, const void * in, void * out) {
    float out_val = -INFINITY;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfmax.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredmax.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f32_f32_min(int64_t n, const void * in, void * out) {
    float out_val = INFINITY;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfmin.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredmin.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f32_f32_minmax(int64_t n, const void * in, void * out) {
    constexpr float min_val = numeric_limits_min<float>();
    constexpr float max_val = numeric_limits_max<float>();
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v16, %[max_val]                 \n\t"
        "vfmv.v.f             v20, %[min_val]                 \n\t"
        "vfmv.v.f             v8, %[max_val]                  \n\t"
        "vfmv.v.f             v12, %[min_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfmin.vv             v8, v0, v8                      \n\t"
        "vfmax.vv             v12, v0, v12                    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfredmin.vs          v16, v8, v16                    \n\t"
        "vfredmax.vs          v20, v12, v20                   \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "vfmv.f.s             ft1, v20                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        "fsw                  ft1, 4(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [min_val] "f"(min_val), [max_val] "f"(max_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0", "ft1",
          "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f16_f16_minmax(int64_t n, const void * in, void * out) {
    using in_type            = _spe_fp16_;
    const _spe_fp16_ min_val = static_cast<_spe_fp16_>(numeric_limits_min<in_type>());
    const _spe_fp16_ max_val = static_cast<_spe_fp16_>(numeric_limits_max<in_type>());
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e16, m4, tu, mu       \n\t"
        "vfmv.v.f             v16, %[max_val]                 \n\t"
        "vfmv.v.f             v20, %[min_val]                 \n\t"
        "vfmv.v.f             v8, %[max_val]                  \n\t"
        "vfmv.v.f             v12, %[min_val]                 \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle16.v              v0, (%[SRC])                    \n\t"
        "sh1add               %[SRC], t0, %[SRC]              \n\t"
        "vfmin.vv             v8, v0, v8                      \n\t"
        "vfmax.vv             v12, v0, v12                    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e16, m4, tu, mu       \n\t"
        "vfredmin.vs          v16, v8, v16                    \n\t"
        "vfredmax.vs          v20, v12, v20                   \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "vfmv.f.s             ft1, v20                        \n\t"
        "fsh                  ft0, 0(%[DST])                  \n\t"
        "fsh                  ft1, 2(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [min_val] "f"(min_val), [max_val] "f"(max_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0", "ft1",
          "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f16_f16_max(int64_t n, const void * in, void * out) {
    using in_type            = _spe_fp16_;
    const _spe_fp16_ out_val = static_cast<_spe_fp16_>(numeric_limits_min<in_type>());
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e16, m8, tu, mu       \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e16, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle16.v              v0, (%[SRC])                    \n\t"
        "sh1add               %[SRC], t0, %[SRC]              \n\t"
        "vfmax.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e16, m8, tu, mu       \n\t"
        "vfredmax.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsh                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f16_f16_min(int64_t n, const void * in, void * out) {
    using in_type            = _spe_fp16_;
    const _spe_fp16_ out_val = static_cast<_spe_fp16_>(numeric_limits_max<in_type>());
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e16, m8, tu, mu       \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e16, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle16.v              v0, (%[SRC])                    \n\t"
        "sh1add               %[SRC], t0, %[SRC]              \n\t"
        "vfmin.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e16, m8, tu, mu       \n\t"
        "vfredmin.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsh                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f16_f16_sum(int64_t n, const void * in, void * out) {
    const float out_val = static_cast<float>(0.0f);
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle16.v              v0, (%[SRC])                    \n\t"
        "sh1add               %[SRC], t0, %[SRC]              \n\t"
        "vfwadd.wv            v8, v8, v0                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredosum.vs         v16, v8, v16                    \n\t"
        "vsetvli              t0, zero, e16, m4, tu, mu       \n\t"
        "vfncvt.f.f.w         v0, v16                         \n\t"
        "vfmv.f.s             ft0, v0                         \n\t"
        "fsh                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f32_f32_sum(int64_t n, const void * in, void * out) {
    float out_val = 0.0;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfadd.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredosum.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f32_f32_mean(int64_t n, const void * in, void * out) {
    float out_val = 0.0;
    float d_len   = 1.0 / n;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfadd.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredsum.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fmul.s               ft0, ft0, %[d_len]              \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out), [d_len] "f"(d_len)
        : "memory", "cc", "t0", "ft0",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_f32_i64_argmax(int64_t n, const void * in, void * out) {
    float    init_val = -INFINITY;
    uint64_t base_idx = 0;
    uint64_t zero_idx = 0;
    uint64_t max_idx  = UINT64_MAX;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v8, %[init_val]                 \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v16, %[zero_idx]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu       \n\t"
        "sub                  %[n], %[n], t0                  \n\t"
        "vle32.v              v24, (%[SRC])                   \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vmflt.vv             v0, v8, v24                     \n\t"
        "vmerge.vvm           v8, v8, v24, v0                 \n\t"
        "vsetvli              zero, t0, e64, m8, tu, mu       \n\t"
        "vid.v                v24                             \n\t"
        "vadd.vx              v24, v24, %[base_idx]           \n\t"
        "vmerge.vvm           v16, v16, v24, v0               \n\t"
        "add                  %[base_idx], %[base_idx], t0    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v24, %[init_val]                \n\t"
        "vfredmax.vs          v24, v8, v24                    \n\t"
        "vfmv.f.s             ft0, v24                        \n\t"
        "vmfeq.vf             v0, v8, ft0                     \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v24, %[max_idx]                 \n\t"
        "vmerge.vvm           v24, v24, v16, v0               \n\t"
        "vmv.v.x              v8, %[max_idx]                  \n\t"
        "vredminu.vs          v8, v24, v8                     \n\t"
        "vmv.x.s              t0, v8                          \n\t"
        "sd                   t0, 0(%[DST])                   \n\t"
        : [n] "+r"(n), [SRC] "+r"(in), [base_idx] "+r"(base_idx)
        : [init_val] "f"(init_val), [zero_idx] "r"(zero_idx), [max_idx] "r"(max_idx), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_reduce_f32_i64_argmin(int64_t n, const void * in, void * out) {
    float    init_val = INFINITY;
    uint64_t base_idx = 0;
    uint64_t zero_idx = 0;
    uint64_t max_idx  = UINT64_MAX;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v8, %[init_val]                 \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v16, %[zero_idx]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu       \n\t"
        "sub                  %[n], %[n], t0                  \n\t"
        "vle32.v              v24, (%[SRC])                   \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vmflt.vv             v0, v24, v8                     \n\t"
        "vmerge.vvm           v8, v8, v24, v0                 \n\t"
        "vsetvli              zero, t0, e64, m8, tu, mu       \n\t"
        "vid.v                v24                             \n\t"
        "vadd.vx              v24, v24, %[base_idx]           \n\t"
        "vmerge.vvm           v16, v16, v24, v0               \n\t"
        "add                  %[base_idx], %[base_idx], t0    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v24, %[init_val]                \n\t"
        "vfredmin.vs          v24, v8, v24                    \n\t"
        "vfmv.f.s             ft0, v24                        \n\t"
        "vmfeq.vf             v0, v8, ft0                     \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v24, %[max_idx]                 \n\t"
        "vmerge.vvm           v24, v24, v16, v0               \n\t"
        "vmv.v.x              v8, %[max_idx]                  \n\t"
        "vredminu.vs          v8, v24, v8                     \n\t"
        "vmv.x.s              t0, v8                          \n\t"
        "sd                   t0, 0(%[DST])                   \n\t"
        : [n] "+r"(n), [SRC] "+r"(in), [base_idx] "+r"(base_idx)
        : [init_val] "f"(init_val), [zero_idx] "r"(zero_idx), [max_idx] "r"(max_idx), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_reduce_f16_i64_argmax(int64_t n, const void * in, void * out) {
    using in_type             = _spe_fp16_;
    const _spe_fp16_ init_val = static_cast<_spe_fp16_>(numeric_limits_min<in_type>());
    uint64_t         base_idx = 0;
    uint64_t         zero_idx = 0;
    uint64_t         max_idx  = UINT64_MAX;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e16, m2, tu, mu       \n\t"
        "vfmv.v.f             v8, %[init_val]                 \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v16, %[zero_idx]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e16, m2, tu, mu       \n\t"
        "sub                  %[n], %[n], t0                  \n\t"
        "vle16.v              v24, (%[SRC])                   \n\t"
        "sh1add               %[SRC], t0, %[SRC]              \n\t"
        "vmflt.vv             v0, v8, v24                     \n\t"
        "vmerge.vvm           v8, v8, v24, v0                 \n\t"
        "vsetvli              zero, t0, e64, m8, tu, mu       \n\t"
        "vid.v                v24                             \n\t"
        "vadd.vx              v24, v24, %[base_idx]           \n\t"
        "vmerge.vvm           v16, v16, v24, v0               \n\t"
        "add                  %[base_idx], %[base_idx], t0    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e16, m2, tu, mu       \n\t"
        "vfmv.v.f             v24, %[init_val]                \n\t"
        "vfredmax.vs          v24, v8, v24                    \n\t"
        "vfmv.f.s             ft0, v24                        \n\t"
        "vmfeq.vf             v0, v8, ft0                     \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v24, %[max_idx]                 \n\t"
        "vmerge.vvm           v24, v24, v16, v0               \n\t"
        "vmv.v.x              v8, %[max_idx]                  \n\t"
        "vredminu.vs          v8, v24, v8                     \n\t"
        "vmv.x.s              t0, v8                          \n\t"
        "sd                   t0, 0(%[DST])                   \n\t"
        : [n] "+r"(n), [SRC] "+r"(in), [base_idx] "+r"(base_idx)
        : [init_val] "f"(init_val), [zero_idx] "r"(zero_idx), [max_idx] "r"(max_idx), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_reduce_f16_i64_argmin(int64_t n, const void * in, void * out) {
    using in_type             = _spe_fp16_;
    const _spe_fp16_ init_val = static_cast<_spe_fp16_>(numeric_limits_max<in_type>());
    uint64_t         base_idx = 0;
    uint64_t         zero_idx = 0;
    uint64_t         max_idx  = UINT64_MAX;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e16, m2, tu, mu       \n\t"
        "vfmv.v.f             v8, %[init_val]                 \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v16, %[zero_idx]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e16, m2, tu, mu       \n\t"
        "sub                  %[n], %[n], t0                  \n\t"
        "vle16.v              v24, (%[SRC])                   \n\t"
        "sh1add               %[SRC], t0, %[SRC]              \n\t"
        "vmflt.vv             v0, v24, v8                     \n\t"
        "vmerge.vvm           v8, v8, v24, v0                 \n\t"
        "vsetvli              zero, t0, e64, m8, tu, mu       \n\t"
        "vid.v                v24                             \n\t"
        "vadd.vx              v24, v24, %[base_idx]           \n\t"
        "vmerge.vvm           v16, v16, v24, v0               \n\t"
        "add                  %[base_idx], %[base_idx], t0    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e16, m2, tu, mu       \n\t"
        "vfmv.v.f             v24, %[init_val]                \n\t"
        "vfredmin.vs          v24, v8, v24                    \n\t"
        "vfmv.f.s             ft0, v24                        \n\t"
        "vmfeq.vf             v0, v8, ft0                     \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v24, %[max_idx]                 \n\t"
        "vmerge.vvm           v24, v24, v16, v0               \n\t"
        "vmv.v.x              v8, %[max_idx]                  \n\t"
        "vredminu.vs          v8, v24, v8                     \n\t"
        "vmv.x.s              t0, v8                          \n\t"
        "sd                   t0, 0(%[DST])                   \n\t"
        : [n] "+r"(n), [SRC] "+r"(in), [base_idx] "+r"(base_idx)
        : [init_val] "f"(init_val), [zero_idx] "r"(zero_idx), [max_idx] "r"(max_idx), [DST] "r"(out)
        : "memory", "cc", "t0", "ft0",
          "v0", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_reduce_i8_i8_max(int64_t n, const void * in, void * out) {
    int64_t init_val = static_cast<int64_t>(numeric_limits_min<int8_t>());
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x              v8, %[init_val]                 \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e8, m8, tu, mu        \n\t"
        "sub                  %[n], %[n], t0                  \n\t"
        "vle8.v               v0, (%[SRC])                    \n\t"
        "add                  %[SRC], %[SRC], t0              \n\t"
        "vmax.vv              v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x              v16, %[init_val]                \n\t"
        "vredmax.vs           v16, v8, v16                    \n\t"
        "vmv.x.s              t0, v16                         \n\t"
        "sb                   t0, 0(%[DST])                   \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [init_val] "r"(init_val), [DST] "r"(out)
        : "memory", "cc", "t0",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

SPINE_FORCE_INLINE void _spe_reduce_i8_i64_argmax(int64_t n, const void * in, void * out) {
    int64_t  init_val = static_cast<int64_t>(numeric_limits_min<int8_t>());
    uint64_t base_idx = 0;
    uint64_t zero_idx = 0;
    uint64_t max_idx  = UINT64_MAX;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "vmv.v.x              v8, %[init_val]                 \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v16, %[zero_idx]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e8, m1, tu, mu        \n\t"
        "sub                  %[n], %[n], t0                  \n\t"
        "vle8.v               v24, (%[SRC])                   \n\t"
        "add                  %[SRC], %[SRC], t0              \n\t"
        "vmslt.vv             v0, v8, v24                     \n\t"
        "vmerge.vvm           v8, v8, v24, v0                 \n\t"
        "vsetvli              zero, t0, e64, m8, tu, mu       \n\t"
        "vid.v                v24                             \n\t"
        "vadd.vx              v24, v24, %[base_idx]           \n\t"
        "vmerge.vvm           v16, v16, v24, v0               \n\t"
        "add                  %[base_idx], %[base_idx], t0    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "vmv.v.x              v24, %[init_val]                \n\t"
        "vredmax.vs           v24, v8, v24                    \n\t"
        "vmv.x.s              t0, v24                         \n\t"
        "vmseq.vx             v0, v8, t0                      \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v24, %[max_idx]                 \n\t"
        "vmerge.vvm           v24, v24, v16, v0               \n\t"
        "vmv.v.x              v8, %[max_idx]                  \n\t"
        "vredminu.vs          v8, v24, v8                     \n\t"
        "vmv.x.s              t0, v8                          \n\t"
        "sd                   t0, 0(%[DST])                   \n\t"
        : [n] "+r"(n), [SRC] "+r"(in), [base_idx] "+r"(base_idx)
        : [init_val] "r"(init_val), [zero_idx] "r"(zero_idx), [max_idx] "r"(max_idx), [DST] "r"(out)
        : "memory", "cc", "t0",
          "v0", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_reduce_i8_i64_argmin(int64_t n, const void * in, void * out) {
    int64_t  init_val = static_cast<int64_t>(numeric_limits_max<int8_t>());
    uint64_t base_idx = 0;
    uint64_t zero_idx = 0;
    uint64_t max_idx  = UINT64_MAX;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "vmv.v.x              v8, %[init_val]                 \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v16, %[zero_idx]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e8, m1, tu, mu        \n\t"
        "sub                  %[n], %[n], t0                  \n\t"
        "vle8.v               v24, (%[SRC])                   \n\t"
        "add                  %[SRC], %[SRC], t0              \n\t"
        "vmslt.vv             v0, v24, v8                     \n\t"
        "vmerge.vvm           v8, v8, v24, v0                 \n\t"
        "vsetvli              zero, t0, e64, m8, tu, mu       \n\t"
        "vid.v                v24                             \n\t"
        "vadd.vx              v24, v24, %[base_idx]           \n\t"
        "vmerge.vvm           v16, v16, v24, v0               \n\t"
        "add                  %[base_idx], %[base_idx], t0    \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
        "vmv.v.x              v24, %[init_val]                \n\t"
        "vredmin.vs           v24, v8, v24                    \n\t"
        "vmv.x.s              t0, v24                         \n\t"
        "vmseq.vx             v0, v8, t0                      \n\t"
        "vsetvli              t0, zero, e64, m8, tu, mu       \n\t"
        "vmv.v.x              v24, %[max_idx]                 \n\t"
        "vmerge.vvm           v24, v24, v16, v0               \n\t"
        "vmv.v.x              v8, %[max_idx]                  \n\t"
        "vredminu.vs          v8, v24, v8                     \n\t"
        "vmv.x.s              t0, v8                          \n\t"
        "sd                   t0, 0(%[DST])                   \n\t"
        : [n] "+r"(n), [SRC] "+r"(in), [base_idx] "+r"(base_idx)
        : [init_val] "r"(init_val), [zero_idx] "r"(zero_idx), [max_idx] "r"(max_idx), [DST] "r"(out)
        : "memory", "cc", "t0",
          "v0", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

}  // namespace mlir::speir::spekernel::rvv
