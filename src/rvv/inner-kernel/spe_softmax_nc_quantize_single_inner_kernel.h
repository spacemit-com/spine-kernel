// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void _spe_softmax_nc_quantize_single_s8(const void * in,
                                                           void *       out,
                                                           int64_t      c,
                                                           float        scale,
                                                           int32_t      out_zp) {
    __asm__ volatile(
        "addi         t2, %[c], 0             \n\t"
        "addi         a1, %[src], 0           \n\t"
        "addi         s1, %[dst], 0           \n\t"
        "loop%=:                              \n\t"
        "vsetvli      t0, t2, e32, m8, tu, mu \n\t"
        "sub          t2, t2, t0              \n\t"
        "vle32.v      v0, (a1)                \n\t"
        "sh2add       a1, t0, a1              \n\t"
        "vfmul.vf     v8, v0, %[scale]        \n\t"
        "vsetvli      t0, t0, e16, m4, tu, mu \n\t"
        "vfncvt.x.f.w v16, v8                 \n\t"
        "vadd.vx      v16, v16, %[zp]         \n\t"
        "vsetvli      t0, t0, e8, m2, tu, mu  \n\t"
        "vnclip.wx    v24, v16, zero          \n\t"
        "vse8.v       v24, (s1)               \n\t"
        "add          s1, s1, t0              \n\t"
        "bnez         t2, loop%=              \n\t"

        :
        : [src] "r"(in), [dst] "r"(out), [scale] "f"(scale), [c] "r"(c), [zp] "r"(out_zp)
        : "cc", "t0", "t2", "a1", "s1");
}

SPINE_FORCE_INLINE void _spe_softmax_nc_quantize_single_s8_lut(const int8_t * in,
                                                               int64_t        input_stride,
                                                               int8_t *       out,
                                                               int64_t        output_stride,
                                                               int64_t        n,
                                                               int64_t        c,
                                                               float *        softmax_buffer,
                                                               float          input_scale,
                                                               int32_t        input_zero_point,
                                                               float          output_scale,
                                                               int32_t        output_zero_point) {
    // Split-LUT 16×16: exp((x-zp)*scale) = LUT_hi[x>>4] * LUT_lo[x&15]
    // LUT_hi[16] in v30(mf2), LUT_lo[16] in v31(mf2) — built in asm
    // vrgatherei16 at mf2 for lower latency than m1

    const float   zp_float        = static_cast<float>(input_zero_point);
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);

    // Register allocation:
    //   v30 (mf2): LUT_hi (16 entries) — built in Phase 1a
    //   v31 (mf2): LUT_lo (16 entries) — built in Phase 1b
    //   v0, v8, v16: scratch for exp polynomial & hot loop
    //   v1-v7: scratch for hot loop

    __asm__ volatile(
        // ====== Phase 1a: Build LUT_hi[16] in v30 (mf2) ======
        // LUT_hi[i] = exp((signed(i<<4) - zp) * scale), i=0..15
        // vid→vsll at e8 gives 0,16,..,112,-128,-112,..,-16 (signed wrap)
        "li                     t1, 16                      \n\t"
        "vsetvli                zero, t1, e8, mf8, ta, ma   \n\t"
        "vid.v                  v0                          \n\t"
        "vsll.vi                v0, v0, 4                   \n\t"
        "vsetvli                zero, t1, e16, mf4, ta, ma  \n\t"
        "vsext.vf2              v8, v0                      \n\t"
        "vfwcvt.f.x.v           v0, v8                      \n\t"
        "vsetvli                zero, t1, e32, mf2, ta, ma  \n\t"
        "vfsub.vf               v0, v0, %[zp_float]         \n\t"
        "vfmul.vf               v0, v0, %[input_scale]      \n\t"
        // Exp polynomial → v30 (mf2)
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v30, %[poly_3]              \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v30, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v30, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaxExp]          \n\t"
        "vmax.vx                v16, v16, %[MinExp]         \n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaxExp]           \n\t"
        "vadd.vx                v16, v16, %[MaxExp]         \n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v30, v0, v8                 \n\t"
        "vfmul.vv               v30, v30, v16               \n\t"

        // ====== Phase 1b: Build LUT_lo[16] in v31 (mf2) ======
        // LUT_lo[j] = exp(j * scale), j=0..15
        "li                     t1, 16                      \n\t"
        "vsetvli                zero, t1, e8, mf8, ta, ma   \n\t"
        "vid.v                  v0                          \n\t"
        "vsetvli                zero, t1, e16, mf4, ta, ma  \n\t"
        "vzext.vf2              v8, v0                      \n\t"
        "vfwcvt.f.x.v           v0, v8                      \n\t"
        "vsetvli                zero, t1, e32, mf2, ta, ma  \n\t"
        "vfmul.vf               v0, v0, %[input_scale]      \n\t"
        // Exp polynomial → v31 (mf2)
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v31, %[poly_3]              \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v31, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v31, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaxExp]          \n\t"
        "vmax.vx                v16, v16, %[MinExp]         \n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaxExp]           \n\t"
        "vadd.vx                v16, v16, %[MaxExp]         \n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v31, v0, v8                 \n\t"
        "vfmul.vv               v31, v31, v16               \n\t"

        // ====== Phase 2: Row loop ======
        "mv                     t3, %[n]                    \n\t"
        "beqz                   t3, END_ROW%=               \n\t"

        "ROW_LOOP%=:                                        \n\t"
        // Init per-position sum accumulator v7 = 0.0
        "fmv.w.x                ft0, zero                   \n\t"
        "li                     t1, 16                      \n\t"
        "vsetvli                zero, t1, e32, mf2, ta, ma  \n\t"
        "vfmv.v.f               v7, ft0                     \n\t"
        "mv                     t2, %[c]                    \n\t"
        "mv                     t4, %[in]                   \n\t"
        "mv                     t5, %[buf]                  \n\t"

        // ---- Split-LUT 16×16 lookup + sum (mf2, SW-pipelined) ----
        // Prologue: load + prep + start gather for first chunk
        "vsetvli                t0, t2, e8, mf8, tu, mu     \n\t"
        "vle8.v                 v0, (t4)                    \n\t"
        "add                    t4, t4, t0                  \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vsrl.vi                v1, v0, 4                   \n\t"
        "vand.vi                v2, v0, 15                  \n\t"
        "vsetvli                zero, t0, e16, mf4, tu, mu  \n\t"
        "vzext.vf2              v3, v1                      \n\t"
        "vzext.vf2              v4, v2                      \n\t"
        "vsetvli                zero, t0, e32, mf2, tu, mu  \n\t"
        "vrgatherei16.vv        v5, v30, v3                 \n\t"
        "vrgatherei16.vv        v6, v31, v4                 \n\t"
        "beqz                   t2, LAST_CHUNK%=            \n\t"

        // Steady state: overlap next load+prep with current gather
        "LOOKUP%=:                                          \n\t"
        "mv                     t1, t0                      \n\t"
        "vsetvli                t0, t2, e8, mf8, tu, mu     \n\t"
        "vle8.v                 v8, (t4)                    \n\t"
        "add                    t4, t4, t0                  \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vsrl.vi                v9, v8, 4                   \n\t"
        "vand.vi                v10, v8, 15                 \n\t"
        "vsetvli                zero, t0, e16, mf4, tu, mu  \n\t"
        "vzext.vf2              v11, v9                     \n\t"
        "vzext.vf2              v12, v10                    \n\t"
        "vsetvli                zero, t0, e32, mf2, tu, mu  \n\t"
        // Consume current chunk (gather should be complete by now)
        "vsetvli                zero, t1, e32, mf2, tu, mu  \n\t"
        "vfmul.vv               v5, v5, v6                  \n\t"
        "vfadd.vv               v7, v7, v5                  \n\t"
        "vse32.v                v5, (t5)                    \n\t"
        "sh2add                 t5, t1, t5                  \n\t"
        // Start next chunk's gather
        "vsetvli                zero, t0, e32, mf2, tu, mu  \n\t"
        "vrgatherei16.vv        v5, v30, v11                \n\t"
        "vrgatherei16.vv        v6, v31, v12                \n\t"
        "bnez                   t2, LOOKUP%=                \n\t"

        // Epilogue: consume last chunk
        "LAST_CHUNK%=:                                      \n\t"
        "vsetvli                zero, t0, e32, mf2, tu, mu  \n\t"
        "vfmul.vv               v5, v5, v6                  \n\t"
        "vfadd.vv               v7, v7, v5                  \n\t"
        "vse32.v                v5, (t5)                    \n\t"
        "sh2add                 t5, t0, t5                  \n\t"

        // ---- Final reduction + scale = output_scale / sum ----
        "li                     t1, 16                      \n\t"
        "vsetvli                zero, t1, e32, mf2, ta, ma  \n\t"
        "vfmv.v.f               v5, ft0                     \n\t"
        "vfredosum.vs           v5, v7, v5                  \n\t"
        "vfmv.f.s               ft1, v5                     \n\t"
        "fdiv.s                 ft1, %[out_scale], ft1      \n\t"

        // ---- Quantize: f32 buffer -> int8 output (m8) ----
        "mv                     t2, %[c]                    \n\t"
        "mv                     t5, %[buf]                  \n\t"
        "mv                     t4, %[out]                  \n\t"
        "QUANTIZE%=:                                        \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vle32.v                v0, (t5)                    \n\t"
        "sh2add                 t5, t0, t5                  \n\t"
        "vfmul.vf               v8, v0, ft1                 \n\t"
        "vsetvli                t0, t0, e16, m4, tu, mu     \n\t"
        "vfncvt.x.f.w           v0, v8                      \n\t"
        "vadd.vx                v0, v0, %[out_zp]           \n\t"
        "vsetvli                t0, t0, e8, m2, tu, mu      \n\t"
        "vnclip.wx              v8, v0, zero                \n\t"
        "vse8.v                 v8, (t4)                    \n\t"
        "add                    t4, t4, t0                  \n\t"
        "bnez                   t2, QUANTIZE%=              \n\t"

        // Advance to next row
        "add                    %[in], %[in], %[in_stride]  \n\t"
        "add                    %[out], %[out], %[out_stride]\n\t"
        "addi                   t3, t3, -1                  \n\t"
        "bnez                   t3, ROW_LOOP%=              \n\t"
        "END_ROW%=:                                         \n\t"

        : [in] "+r"(in), [out] "+r"(out)
        : [in_stride] "r"(input_stride), [out_stride] "r"(output_stride), [n] "r"(n), [c] "r"(c),
          [buf] "r"(softmax_buffer), [zp_float] "f"(zp_float), [input_scale] "f"(input_scale),
          [out_scale] "f"(output_scale), [out_zp] "r"(output_zero_point), [LowerRange] "f"(LowerRange),
          [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias), [Log2Reciprocal] "f"(Log2Reciprocal),
          [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4),
          [poly_56] "f"(poly_56), [MinExp] "r"(MinimumExponent), [MaxExp] "r"(MaximumExponent)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1");
}

SPINE_FORCE_INLINE void _spe_softmax_nc_quantize_single_s8_lut64(const int8_t * in,
                                                                  int64_t        input_stride,
                                                                  int8_t *       out,
                                                                  int64_t        output_stride,
                                                                  int64_t        n,
                                                                  int64_t        c,
                                                                  float *        softmax_buffer,
                                                                  float          input_scale,
                                                                  int32_t        input_zero_point,
                                                                  float          output_scale,
                                                                  int32_t        output_zero_point) {
    // LUT64: LUT[i] = round(255 * exp(-6.6 * i / 63)), i=0..63
    static constexpr uint8_t lut[64] = {
        255, 230, 207, 186, 168, 151, 136, 122,
        110,  99,  89,  81,  73,  65,  59,  53,
         48,  43,  39,  35,  31,  28,  25,  23,
         21,  19,  17,  15,  14,  12,  11,  10,
          9,   8,   7,   7,   6,   5,   5,   4,
          4,   3,   3,   3,   3,   2,   2,   2,
          2,   2,   1,   1,   1,   1,   1,   1,
          1,   1,   1,   1,   0,   0,   0,   0,
    };
    static constexpr int32_t lut_n = 63;

    const float   c_f       = 6.6f;
    const float   cint_f    = c_f / input_scale;
    const int32_t cint_u8   = std::min((int32_t)(cint_f + 0.5f), 255);
    const int32_t idx_scale = (int32_t)((float)lut_n * 8192.0f / cint_f + 0.5f);
    const int32_t idx_rnd   = 4096;
    const int32_t idx_max   = lut_n;
    uint8_t *     u8buf     = reinterpret_cast<uint8_t *>(softmax_buffer);

    __asm__ volatile(
        // ====== PREPROCESS: Load LUT into v24 ======
        "li             t0, 64                              \n\t"
        "vsetvli        zero, t0, e8, mf2, ta, ma           \n\t"
        "vle8.v         v24, (%[lut])                       \n\t"

        // ====== ROW LOOP ======
        "beqz           %[n], END_ROW%=                     \n\t"
        "ROW_LOOP%=:                                        \n\t"

        // ---- Pass 1: Find max (signed int8) via vredmax ----
        "mv             t2, %[c]                            \n\t"
        "mv             t4, %[in]                           \n\t"
        "li             t1, 0x80                            \n\t"
        "vsetvli        zero, t2, e8, m1, ta, ma            \n\t"
        "vmv.v.x        v0, t1                              \n\t"
        "PASS1%=:                                           \n\t"
        "vsetvli        t0, t2, e8, m1, ta, ma              \n\t"
        "vle8.v         v8, (t4)                            \n\t"
        "add            t4, t4, t0                          \n\t"
        "sub            t2, t2, t0                          \n\t"
        "vmax.vv        v0, v0, v8                          \n\t"
        "bnez           t2, PASS1%=                         \n\t"
        "vsetvli        zero, %[c], e8, m1, ta, ma          \n\t"
        "vmv.v.x        v1, t1                              \n\t"
        "vredmax.vs     v1, v0, v1                          \n\t"
        "vmv.x.s        t3, v1                              \n\t"

        // ---- Pass 2: diff -> idx -> LUT gather -> u8 buf (prologue/body/epilogue) ----
        "mv             t2, %[c]                            \n\t"
        "mv             t4, %[in]                           \n\t"
        "mv             t5, %[buf]                          \n\t"

        // Init u16 sum accumulator
        "vsetvli        zero, %[c], e16, m1, ta, ma         \n\t"
        "vmv.v.x        v20, zero                           \n\t"

        // Prologue: load first chunk -> v8
        "vsetvli        t0, t2, e8, mf2, ta, ma             \n\t"
        "vle8.v         v8, (t4)                            \n\t"
        "add            t4, t4, t0                          \n\t"
        "sub            t2, t2, t0                          \n\t"
        "beqz           t2, PASS2_LAST%=                    \n\t"

        // Body: compute current chunk + prefetch next
        "PASS2_BODY%=:                                      \n\t"
        "vrsub.vx       v8, v8, t3                          \n\t"
        "vminu.vx       v8, v8, %[cint_u8]                  \n\t"
        "vsetvli        zero, t0, e16, m1, ta, ma           \n\t"
        "vzext.vf2      v10, v8                             \n\t"
        "mv             t6, t0                              \n\t"
        "vsetvli        t0, t2, e8, mf2, ta, ma             \n\t"
        "vle8.v         v8, (t4)                            \n\t"
        "add            t4, t4, t0                          \n\t"
        "sub            t2, t2, t0                          \n\t"
        "vsetvli        zero, t6, e16, m1, ta, ma           \n\t"
        "vwmulu.vx      v16, v10, %[idx_scale]              \n\t"
        "vsetvli        zero, t6, e32, m2, ta, ma           \n\t"
        "vadd.vx        v16, v16, %[idx_rnd]                \n\t"
        "vsrl.vi        v16, v16, 13                        \n\t"
        "vminu.vx       v16, v16, %[idx_max]                \n\t"
        "vsetvli        zero, t6, e16, m1, ta, ma           \n\t"
        "vnsrl.wi       v12, v16, 0                         \n\t"
        "vsetvli        zero, t6, e8, mf2, ta, ma           \n\t"
        "vnsrl.wi       v10, v12, 0                         \n\t"
        "vrgather.vv    v0, v24, v10                        \n\t"
        "vse8.v         v0, (t5)                            \n\t"
        "vwaddu.wv      v20, v20, v0                        \n\t"
        "add            t5, t5, t6                          \n\t"
        "bnez           t2, PASS2_BODY%=                    \n\t"

        // Epilogue: process last chunk
        "PASS2_LAST%=:                                      \n\t"
        "vrsub.vx       v8, v8, t3                          \n\t"
        "vminu.vx       v8, v8, %[cint_u8]                  \n\t"
        "vsetvli        zero, t0, e16, m1, ta, ma           \n\t"
        "vzext.vf2      v10, v8                             \n\t"
        "vwmulu.vx      v16, v10, %[idx_scale]              \n\t"
        "vsetvli        zero, t0, e32, m2, ta, ma           \n\t"
        "vadd.vx        v16, v16, %[idx_rnd]                \n\t"
        "vsrl.vi        v16, v16, 13                        \n\t"
        "vminu.vx       v16, v16, %[idx_max]                \n\t"
        "vsetvli        zero, t0, e16, m1, ta, ma           \n\t"
        "vnsrl.wi       v12, v16, 0                         \n\t"
        "vsetvli        zero, t0, e8, mf2, ta, ma           \n\t"
        "vnsrl.wi       v10, v12, 0                         \n\t"
        "vrgather.vv    v0, v24, v10                        \n\t"
        "vse8.v         v0, (t5)                            \n\t"
        "vwaddu.wv      v20, v20, v0                        \n\t"
        "add            t5, t5, t0                          \n\t"

        // ---- Single reduction: sum(v20) -> scalar ----
        "vsetvli        zero, %[c], e16, m1, ta, ma         \n\t"
        "vmv.s.x        v8, zero                            \n\t"
        "vredsum.vs     v8, v20, v8                         \n\t"
        "vmv.x.s        t1, v8                              \n\t"
        "slli           t1, t1, 48                          \n\t"
        "srli           t1, t1, 48                          \n\t"
        "fcvt.s.wu      ft0, t1                             \n\t"
        "fdiv.s         ft1, %[out_scale], ft0              \n\t"

        // ---- Pass 3: Normalize u8 buf -> s8 output ----
        "mv             t2, %[c]                            \n\t"
        "mv             t5, %[buf]                          \n\t"
        "mv             t4, %[out]                          \n\t"

        "PASS3%=:                                           \n\t"
        "vsetvli        t0, t2, e8, m2, ta, ma              \n\t"
        "vle8.v         v0, (t5)                            \n\t"
        "add            t5, t5, t0                          \n\t"
        "sub            t2, t2, t0                          \n\t"
        "vsetvli        zero, t0, e32, m8, ta, ma           \n\t"
        "vzext.vf4      v16, v0                             \n\t"
        "vfcvt.f.xu.v   v16, v16                            \n\t"
        "vfmul.vf       v16, v16, ft1                       \n\t"
        "vsetvli        zero, t0, e16, m4, ta, ma           \n\t"
        "vfncvt.x.f.w   v0, v16                             \n\t"
        "vadd.vx        v0, v0, %[out_zp]                   \n\t"
        "vsetvli        zero, t0, e8, m2, ta, ma            \n\t"
        "vnclip.wx      v8, v0, zero                        \n\t"
        "vse8.v         v8, (t4)                            \n\t"
        "add            t4, t4, t0                          \n\t"
        "bnez           t2, PASS3%=                         \n\t"

        // Advance to next row
        "add            %[in], %[in], %[in_stride]          \n\t"
        "add            %[out], %[out], %[out_stride]       \n\t"
        "addi           %[n], %[n], -1                      \n\t"
        "bnez           %[n], ROW_LOOP%=                    \n\t"
        "END_ROW%=:                                         \n\t"

        : [in] "+&r"(in), [out] "+&r"(out), [n] "+&r"(n)
        : [in_stride] "r"(input_stride), [out_stride] "r"(output_stride),
          [c] "r"(c), [buf] "r"(u8buf), [lut] "r"(lut), [cint_u8] "r"(cint_u8),
          [idx_scale] "r"(idx_scale), [idx_rnd] "r"(idx_rnd), [idx_max] "r"(idx_max),
          [out_scale] "f"(output_scale), [out_zp] "r"(output_zero_point)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "ft0", "ft1",
          "v0", "v1", "v4", "v5", "v8", "v9", "v10", "v11", "v12", "v13",
          "v16", "v17", "v18", "v19", "v20", "v24");
}


}  // namespace mlir::speir::spekernel::rvv
