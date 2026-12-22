// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

#include <cstring>
#include <vector>

// input [C, N] (channel-major, N contiguous): full LayerNorm reducing over C for each column,
// vectorized over N. To keep the input read sequential (row by row) instead of strided-by-column
// (which on DDR is bandwidth-bound by the per-row burst width), the reduction is restructured as:
// outer loop over C rows (each row is N contiguous elements), accumulating sum / sum_sq into a
// per-column scratch buffer of length N; then per-column mean/inv; then a second sequential pass
// normalizing each row with per-channel scalar gamma[c]/beta[c] and per-column vector mean/inv.
// gamma/beta are length C; beta may be null (caller passes a zero array). scratch holds 4*N floats:
// [sum | sum_sq | mean | inv].
namespace mlir::speir::spekernel::rvv {

// sum[j] += row[j]; sum_sq[j] += row[j]^2   (row is f32, n elements)
SPINE_FORCE_INLINE void _spe_ln_cn_accum_f32(const void * row, void * sum, void * sumsq, int64_t n) {
    __asm__ volatile(
        "LN_CN_AC%=:                                 \n\t"
        "vsetvli   t0, %[n], e32, m8, tu, mu         \n\t"
        "vle32.v   v0, (%[row])                      \n\t"
        "vle32.v   v8, (%[sum])                      \n\t"
        "vfadd.vv  v8, v8, v0                        \n\t"
        "vse32.v   v8, (%[sum])                      \n\t"
        "vle32.v   v16, (%[sumsq])                   \n\t"
        "vfmacc.vv v16, v0, v0                       \n\t"
        "vse32.v   v16, (%[sumsq])                   \n\t"
        "sh2add    %[row], t0, %[row]                \n\t"
        "sh2add    %[sum], t0, %[sum]                \n\t"
        "sh2add    %[sumsq], t0, %[sumsq]            \n\t"
        "sub       %[n], %[n], t0                    \n\t"
        "bnez      %[n], LN_CN_AC%=                  \n\t"
        : [row] "+&r"(row), [sum] "+&r"(sum), [sumsq] "+&r"(sumsq), [n] "+&r"(n)
        :
        : "cc", "memory", "t0");
}

// f16 row, accumulate into f32 sum / sum_sq
SPINE_FORCE_INLINE void _spe_ln_cn_accum_f16(const void * row, void * sum, void * sumsq, int64_t n) {
    __asm__ volatile(
        "LN_CN_AC16%=:                               \n\t"
        "vsetvli   t0, %[n], e16, m4, tu, mu         \n\t"
        "vle16.v   v0, (%[row])                      \n\t"
        "vfwcvt.f.f.v v8, v0                         \n\t"
        "vsetvli   t0, %[n], e32, m8, tu, mu         \n\t"
        "vle32.v   v16, (%[sum])                     \n\t"
        "vfadd.vv  v16, v16, v8                      \n\t"
        "vse32.v   v16, (%[sum])                     \n\t"
        "vle32.v   v24, (%[sumsq])                   \n\t"
        "vfmacc.vv v24, v8, v8                       \n\t"
        "vse32.v   v24, (%[sumsq])                   \n\t"
        "sh1add    %[row], t0, %[row]                \n\t"
        "sh2add    %[sum], t0, %[sum]                \n\t"
        "sh2add    %[sumsq], t0, %[sumsq]            \n\t"
        "sub       %[n], %[n], t0                    \n\t"
        "bnez      %[n], LN_CN_AC16%=                \n\t"
        : [row] "+&r"(row), [sum] "+&r"(sum), [sumsq] "+&r"(sumsq), [n] "+&r"(n)
        :
        : "cc", "memory", "t0");
}

// mean[j] = sum[j]*invC ; inv[j] = 1/sqrt(sum_sq[j]*invC - mean[j]^2 + eps)   (all f32)
SPINE_FORCE_INLINE void _spe_ln_cn_finalize_f32(
    void * sum, void * sumsq, void * mean, void * inv, int64_t n, float invC, float eps) {
    const float One = 1.0f;
    __asm__ volatile(
        "LN_CN_FIN%=:                                \n\t"
        "vsetvli   t0, %[n], e32, m8, tu, mu         \n\t"
        "vle32.v   v0, (%[sum])                      \n\t"
        "vle32.v   v8, (%[sumsq])                    \n\t"
        "vfmul.vf  v16, v0, %[invC]                  \n\t"  // mean
        "vfmul.vf  v8, v8, %[invC]                   \n\t"  // sumsq*invC
        "vfnmsac.vv v8, v16, v16                     \n\t"  // var = sumsq*invC - mean*mean
        "vfadd.vf  v8, v8, %[eps]                    \n\t"
        "vfsqrt.v  v8, v8                            \n\t"
        "vfrdiv.vf v24, v8, %[one]                   \n\t"  // inv = 1/sqrt
        "vse32.v   v16, (%[mean])                    \n\t"
        "vse32.v   v24, (%[inv])                     \n\t"
        "sh2add    %[sum], t0, %[sum]                \n\t"
        "sh2add    %[sumsq], t0, %[sumsq]            \n\t"
        "sh2add    %[mean], t0, %[mean]              \n\t"
        "sh2add    %[inv], t0, %[inv]                \n\t"
        "sub       %[n], %[n], t0                    \n\t"
        "bnez      %[n], LN_CN_FIN%=                 \n\t"
        : [sum] "+&r"(sum), [sumsq] "+&r"(sumsq), [mean] "+&r"(mean), [inv] "+&r"(inv), [n] "+&r"(n)
        : [invC] "f"(invC), [eps] "f"(eps), [one] "f"(One)
        : "cc", "memory", "t0");
}

// out[j] = (row[j] - mean[j]) * inv[j] * g + b   (row/out f32, mean/inv f32, g/b scalars)
SPINE_FORCE_INLINE void _spe_ln_cn_norm_f32(
    const void * row, void * orow, const void * mean, const void * inv, float g, float b, int64_t n) {
    __asm__ volatile(
        "LN_CN_NM%=:                                 \n\t"
        "vsetvli   t0, %[n], e32, m8, tu, mu         \n\t"
        "vle32.v   v0, (%[row])                      \n\t"
        "vle32.v   v8, (%[mean])                     \n\t"
        "vle32.v   v16, (%[inv])                     \n\t"
        "vfsub.vv  v0, v0, v8                        \n\t"
        "vfmul.vv  v0, v0, v16                       \n\t"
        "vfmul.vf  v0, v0, %[g]                      \n\t"
        "vfadd.vf  v0, v0, %[b]                      \n\t"
        "vse32.v   v0, (%[orow])                     \n\t"
        "sh2add    %[row], t0, %[row]                \n\t"
        "sh2add    %[orow], t0, %[orow]              \n\t"
        "sh2add    %[mean], t0, %[mean]              \n\t"
        "sh2add    %[inv], t0, %[inv]                \n\t"
        "sub       %[n], %[n], t0                    \n\t"
        "bnez      %[n], LN_CN_NM%=                  \n\t"
        : [row] "+&r"(row), [orow] "+&r"(orow), [mean] "+&r"(mean), [inv] "+&r"(inv), [n] "+&r"(n)
        : [g] "f"(g), [b] "f"(b)
        : "cc", "memory", "t0");
}

// f16 row/out, f32 mean/inv, f32 scalars g/b
SPINE_FORCE_INLINE void _spe_ln_cn_norm_f16(
    const void * row, void * orow, const void * mean, const void * inv, float g, float b, int64_t n) {
    __asm__ volatile(
        "LN_CN_NM16%=:                               \n\t"
        "vsetvli   t0, %[n], e16, m4, tu, mu         \n\t"
        "vle16.v   v0, (%[row])                      \n\t"
        "vfwcvt.f.f.v v8, v0                         \n\t"
        "vsetvli   t0, %[n], e32, m8, tu, mu         \n\t"
        "vle32.v   v16, (%[mean])                    \n\t"
        "vle32.v   v24, (%[inv])                     \n\t"
        "vfsub.vv  v8, v8, v16                       \n\t"
        "vfmul.vv  v8, v8, v24                       \n\t"
        "vfmul.vf  v8, v8, %[g]                      \n\t"
        "vfadd.vf  v8, v8, %[b]                      \n\t"
        "vsetvli   t0, %[n], e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w v0, v8                         \n\t"
        "vse16.v   v0, (%[orow])                     \n\t"
        "sh1add    %[row], t0, %[row]                \n\t"
        "sh1add    %[orow], t0, %[orow]              \n\t"
        "sh2add    %[mean], t0, %[mean]              \n\t"
        "sh2add    %[inv], t0, %[inv]                \n\t"
        "sub       %[n], %[n], t0                    \n\t"
        "bnez      %[n], LN_CN_NM16%=                \n\t"
        : [row] "+&r"(row), [orow] "+&r"(orow), [mean] "+&r"(mean), [inv] "+&r"(inv), [n] "+&r"(n)
        : [g] "f"(g), [b] "f"(b)
        : "cc", "memory", "t0");
}

// ---- sequential block kernel (outer loop over C rows, per-column scratch): best for DDR-resident
//      tensors where the strided per-column read would be bandwidth-bound. ----
SPINE_FORCE_INLINE void _spe_layernorm_cn_f32_seq(const void *  input,
                                                  int64_t       input_stride,
                                                  void *        output,
                                                  int64_t       output_stride,
                                                  const float * gamma,
                                                  const float * beta,
                                                  int64_t       n,
                                                  int64_t       c,
                                                  float         epsilon,
                                                  float *       scratch) {
    float * sum   = scratch;
    float * sumsq = scratch + n;
    float * mean  = scratch + 2 * n;
    float * inv   = scratch + 3 * n;
    std::memset(sum, 0, sizeof(float) * 2 * n);  // sum and sum_sq are contiguous

    auto * in_base  = reinterpret_cast<const int8_t *>(input);
    auto * out_base = reinterpret_cast<int8_t *>(output);
    for (int64_t ci = 0; ci < c; ++ci) {
        _spe_ln_cn_accum_f32(in_base + ci * input_stride, sum, sumsq, n);
    }
    _spe_ln_cn_finalize_f32(sum, sumsq, mean, inv, n, 1.0f / static_cast<float>(c), epsilon);
    for (int64_t ci = 0; ci < c; ++ci) {
        _spe_ln_cn_norm_f32(in_base + ci * input_stride, out_base + ci * output_stride, mean, inv, gamma[ci], beta[ci],
                            n);
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_cn_f16_seq(const void *  input,
                                                  int64_t       input_stride,
                                                  void *        output,
                                                  int64_t       output_stride,
                                                  const float * gamma,
                                                  const float * beta,
                                                  int64_t       n,
                                                  int64_t       c,
                                                  float         epsilon,
                                                  float *       scratch) {
    float * sum   = scratch;
    float * sumsq = scratch + n;
    float * mean  = scratch + 2 * n;
    float * inv   = scratch + 3 * n;
    std::memset(sum, 0, sizeof(float) * 2 * n);

    auto * in_base  = reinterpret_cast<const int8_t *>(input);
    auto * out_base = reinterpret_cast<int8_t *>(output);
    for (int64_t ci = 0; ci < c; ++ci) {
        _spe_ln_cn_accum_f16(in_base + ci * input_stride, sum, sumsq, n);
    }
    _spe_ln_cn_finalize_f32(sum, sumsq, mean, inv, n, 1.0f / static_cast<float>(c), epsilon);
    for (int64_t ci = 0; ci < c; ++ci) {
        _spe_ln_cn_norm_f16(in_base + ci * input_stride, out_base + ci * output_stride, mean, inv, gamma[ci], beta[ci],
                            n);
    }
}

// ---- strided block kernel (vectorize over N, in-register reduce along strided C): best for small
//      / cache-resident tensors where the strided read does not hit DDR. ----
SPINE_FORCE_INLINE void _spe_layernorm_cn_f32_strided(const void *  input,
                                                      int64_t       input_stride,
                                                      void *        output,
                                                      int64_t       output_stride,
                                                      const float * gamma,
                                                      const float * beta,
                                                      int64_t       n,
                                                      int64_t       c,
                                                      float         epsilon) {
    const float Zero = 0.0f;
    const float One  = 1.0f;
    const float InvC = 1.0f / static_cast<float>(c);
    const float Eps  = epsilon;
    asm volatile(
        "beqz       %[N], LN_CN_S_DONE%=             \n\t"
        "LN_CN_S_N_LOOP%=:                           \n\t"
        "vsetvli    t0, %[N], e32, m4, tu, mu        \n\t"
        "vfmv.v.f   v4, %[ZERO]                      \n\t"
        "vfmv.v.f   v8, %[ZERO]                      \n\t"
        "mv         a1, %[IN]                        \n\t"
        "mv         t2, %[C]                         \n\t"
        "LN_CN_S_SUM%=:                              \n\t"
        "vle32.v    v0, (a1)                         \n\t"
        "vfadd.vv   v4, v4, v0                       \n\t"
        "vfmacc.vv  v8, v0, v0                       \n\t"
        "add        a1, a1, %[IN_STRIDE]             \n\t"
        "addi       t2, t2, -1                       \n\t"
        "bnez       t2, LN_CN_S_SUM%=                \n\t"
        "vfmul.vf   v12, v4, %[INV_C]                \n\t"
        "vfmul.vf   v20, v8, %[INV_C]                \n\t"
        "vfnmsac.vv v20, v12, v12                    \n\t"
        "vfadd.vf   v20, v20, %[EPS]                 \n\t"
        "vfsqrt.v   v20, v20                         \n\t"
        "vfrdiv.vf  v16, v20, %[ONE]                 \n\t"
        "mv         a1, %[IN]                        \n\t"
        "mv         a2, %[OUT]                       \n\t"
        "mv         a3, %[GAMMA]                     \n\t"
        "mv         a4, %[BETA]                      \n\t"
        "mv         t2, %[C]                         \n\t"
        "LN_CN_S_NORM%=:                             \n\t"
        "flw        ft0, (a3)                        \n\t"
        "flw        ft1, (a4)                        \n\t"
        "vle32.v    v0, (a1)                         \n\t"
        "vfsub.vv   v0, v0, v12                      \n\t"
        "vfmul.vv   v0, v0, v16                      \n\t"
        "vfmul.vf   v0, v0, ft0                      \n\t"
        "vfadd.vf   v0, v0, ft1                      \n\t"
        "vse32.v    v0, (a2)                         \n\t"
        "add        a1, a1, %[IN_STRIDE]             \n\t"
        "add        a2, a2, %[OUT_STRIDE]            \n\t"
        "addi       a3, a3, 4                        \n\t"
        "addi       a4, a4, 4                        \n\t"
        "addi       t2, t2, -1                       \n\t"
        "bnez       t2, LN_CN_S_NORM%=               \n\t"
        "sh2add     %[IN], t0, %[IN]                 \n\t"
        "sh2add     %[OUT], t0, %[OUT]               \n\t"
        "sub        %[N], %[N], t0                   \n\t"
        "bnez       %[N], LN_CN_S_N_LOOP%=           \n\t"
        "LN_CN_S_DONE%=:                             \n\t"
        : [IN] "+&r"(input), [OUT] "+&r"(output), [N] "+&r"(n)
        : [C] "r"(c), [IN_STRIDE] "r"(input_stride), [OUT_STRIDE] "r"(output_stride), [GAMMA] "r"(gamma),
          [BETA] "r"(beta), [ZERO] "f"(Zero), [ONE] "f"(One), [INV_C] "f"(InvC), [EPS] "f"(Eps)
        : "cc", "memory", "t0", "t2", "a1", "a2", "a3", "a4", "ft0", "ft1");
}

SPINE_FORCE_INLINE void _spe_layernorm_cn_f16_strided(const void *  input,
                                                      int64_t       input_stride,
                                                      void *        output,
                                                      int64_t       output_stride,
                                                      const float * gamma,
                                                      const float * beta,
                                                      int64_t       n,
                                                      int64_t       c,
                                                      float         epsilon) {
    const float Zero = 0.0f;
    const float One  = 1.0f;
    const float InvC = 1.0f / static_cast<float>(c);
    const float Eps  = epsilon;
    asm volatile(
        "beqz       %[N], LN_CN_SF16_DONE%=          \n\t"
        "LN_CN_SF16_N_LOOP%=:                        \n\t"
        "vsetvli    t0, %[N], e32, m4, tu, mu        \n\t"
        "vfmv.v.f   v8, %[ZERO]                      \n\t"
        "vfmv.v.f   v12, %[ZERO]                     \n\t"
        "mv         a1, %[IN]                        \n\t"
        "mv         t2, %[C]                         \n\t"
        "LN_CN_SF16_SUM%=:                           \n\t"
        "vsetvli    t0, %[N], e16, m2, tu, mu        \n\t"
        "vle16.v    v0, (a1)                         \n\t"
        "vfwcvt.f.f.v v4, v0                         \n\t"
        "vsetvli    t0, %[N], e32, m4, tu, mu        \n\t"
        "vfadd.vv   v8, v8, v4                       \n\t"
        "vfmacc.vv  v12, v4, v4                      \n\t"
        "add        a1, a1, %[IN_STRIDE]             \n\t"
        "addi       t2, t2, -1                       \n\t"
        "bnez       t2, LN_CN_SF16_SUM%=             \n\t"
        "vfmul.vf   v16, v8, %[INV_C]                \n\t"
        "vfmul.vf   v24, v12, %[INV_C]               \n\t"
        "vfnmsac.vv v24, v16, v16                    \n\t"
        "vfadd.vf   v24, v24, %[EPS]                 \n\t"
        "vfsqrt.v   v24, v24                         \n\t"
        "vfrdiv.vf  v20, v24, %[ONE]                 \n\t"
        "mv         a1, %[IN]                        \n\t"
        "mv         a2, %[OUT]                       \n\t"
        "mv         a3, %[GAMMA]                     \n\t"
        "mv         a4, %[BETA]                      \n\t"
        "mv         t2, %[C]                         \n\t"
        "LN_CN_SF16_NORM%=:                          \n\t"
        "flw        ft0, (a3)                        \n\t"
        "flw        ft1, (a4)                        \n\t"
        "vsetvli    t0, %[N], e16, m2, tu, mu        \n\t"
        "vle16.v    v0, (a1)                         \n\t"
        "vfwcvt.f.f.v v4, v0                         \n\t"
        "vsetvli    t0, %[N], e32, m4, tu, mu        \n\t"
        "vfsub.vv   v4, v4, v16                      \n\t"
        "vfmul.vv   v4, v4, v20                      \n\t"
        "vfmul.vf   v4, v4, ft0                      \n\t"
        "vfadd.vf   v4, v4, ft1                      \n\t"
        "vsetvli    t0, %[N], e16, m2, tu, mu        \n\t"
        "vfncvt.f.f.w v0, v4                         \n\t"
        "vse16.v    v0, (a2)                         \n\t"
        "add        a1, a1, %[IN_STRIDE]             \n\t"
        "add        a2, a2, %[OUT_STRIDE]            \n\t"
        "addi       a3, a3, 4                        \n\t"
        "addi       a4, a4, 4                        \n\t"
        "addi       t2, t2, -1                       \n\t"
        "bnez       t2, LN_CN_SF16_NORM%=            \n\t"
        "sh1add     %[IN], t0, %[IN]                 \n\t"
        "sh1add     %[OUT], t0, %[OUT]               \n\t"
        "sub        %[N], %[N], t0                   \n\t"
        "bnez       %[N], LN_CN_SF16_N_LOOP%=        \n\t"
        "LN_CN_SF16_DONE%=:                          \n\t"
        : [IN] "+&r"(input), [OUT] "+&r"(output), [N] "+&r"(n)
        : [C] "r"(c), [IN_STRIDE] "r"(input_stride), [OUT_STRIDE] "r"(output_stride), [GAMMA] "r"(gamma),
          [BETA] "r"(beta), [ZERO] "f"(Zero), [ONE] "f"(One), [INV_C] "f"(InvC), [EPS] "f"(Eps)
        : "cc", "memory", "t0", "t2", "a1", "a2", "a3", "a4", "ft0", "ft1");
}

// Dispatch: pick the sequential (scratch) path once the tensor is large enough that the strided
// per-column read becomes DDR bandwidth-bound; below the threshold the in-register strided path is
// faster (no scratch traffic, read stays cache-resident). Thresholds are dtype-specific and
// empirically calibrated across the X100 / a100 board profiles: f32 crosses over early (~1-2 MB,
// strided degrades fast once it leaves cache), while f16 stays on strided longer (~4 MB) because it
// moves half the bytes and its sequential path carries extra widen/narrow conversion overhead.
static constexpr int64_t kLayernormCnSeqBytesF32 = 3 << 19;       // 1.5 MB
static constexpr int64_t kLayernormCnSeqBytesF16 = 4 << 20;       // 4 MB

SPINE_FORCE_INLINE void _spe_layernorm_cn_f32(const void *  input,
                                              int64_t       input_stride,
                                              void *        output,
                                              int64_t       output_stride,
                                              const float * gamma,
                                              const float * beta,
                                              int64_t       n,
                                              int64_t       c,
                                              float         epsilon) {
    if (n * c * static_cast<int64_t>(sizeof(float)) >= kLayernormCnSeqBytesF32) {
        std::vector<float> scratch(static_cast<size_t>(4 * n));  // [sum | sum_sq | mean | inv]
        _spe_layernorm_cn_f32_seq(input, input_stride, output, output_stride, gamma, beta, n, c, epsilon,
                                  scratch.data());
    } else {
        _spe_layernorm_cn_f32_strided(input, input_stride, output, output_stride, gamma, beta, n, c, epsilon);
    }
}

SPINE_FORCE_INLINE void _spe_layernorm_cn_f16(const void *  input,
                                              int64_t       input_stride,
                                              void *        output,
                                              int64_t       output_stride,
                                              const float * gamma,
                                              const float * beta,
                                              int64_t       n,
                                              int64_t       c,
                                              float         epsilon) {
    if (n * c * static_cast<int64_t>(sizeof(_spe_fp16_)) >= kLayernormCnSeqBytesF16) {
        std::vector<float> scratch(static_cast<size_t>(4 * n));
        _spe_layernorm_cn_f16_seq(input, input_stride, output, output_stride, gamma, beta, n, c, epsilon,
                                  scratch.data());
    } else {
        _spe_layernorm_cn_f16_strided(input, input_stride, output, output_stride, gamma, beta, n, c, epsilon);
    }
}

}  // namespace mlir::speir::spekernel::rvv
