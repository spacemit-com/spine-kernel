// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

// binary_quantize int8_t
SPINE_FORCE_INLINE void _spe_binary_quantize_s8s8s8_prelu_vv(int64_t      n,
                                                             const void * lhs,
                                                             const void * rhs,
                                                             void *       out,
                                                             float        lhs_to_out_scale,
                                                             int32_t      lhs_zero_point,
                                                             float        rhs_scale,
                                                             int32_t      rhs_zero_point,
                                                             int32_t      out_zero_point) {
    if (n <= 0) {
        return;
    }
    __asm__ volatile(
        ".align 4                                       \n\t"
        "INIT%=:                                        \n\t"
        "vsetvli          t0, %[n], e8, m2, ta, ma      \n\t"
        "vle8.v           v4, (%[lhs])                  \n\t"
        "vle8.v           v6, (%[rhs])                  \n\t"
        "add              %[lhs], %[lhs], t0            \n\t"
        "add              %[rhs], %[rhs], t0            \n\t"

        "PROCESS%=:                                     \n\t"
        "sub              %[n], %[n], t0                \n\t"
        "vwsub.vx         v8, v4, %[lhs_zp]             \n\t"
        "vwsub.vx         v12, v6, %[rhs_zp]            \n\t"
        "vmslt.vx         v0, v4, %[lhs_zp]             \n\t"
        "vsetvli          zero, t0, e16, m4, ta, ma     \n\t"
        "vfwcvt.f.x.v     v16, v8                       \n\t"
        "vfwcvt.f.x.v     v24, v12                      \n\t"
        "vsetvli          zero, t0, e32, m8, ta, mu     \n\t"
        "vfmul.vf         v16, v16, %[lhs_to_out]       \n\t"
        "vfmul.vf         v24, v24, %[rhs_scale]        \n\t"
        "vfmul.vv         v16, v16, v24, v0.t           \n\t"
        "vsetvli          zero, t0, e16, m4, ta, ma     \n\t"
        "vfncvt.x.f.w     v16, v16                      \n\t"
        "bltu             %[n], t0, DRAIN%=             \n\t"
        "vle8.v           v4, (%[lhs])                  \n\t"
        "vle8.v           v6, (%[rhs])                  \n\t"
        "add              %[lhs], %[lhs], t0            \n\t"
        "add              %[rhs], %[rhs], t0            \n\t"
        "vsadd.vx         v16, v16, %[out_zp]           \n\t"
        "vsetvli          zero, t0, e8, m2, ta, ma      \n\t"
        "vnclip.wx        v16, v16, zero                \n\t"
        "vse8.v           v16, (%[out])                 \n\t"
        "add              %[out], %[out], t0            \n\t"
        "j                PROCESS%=                     \n\t"

        "DRAIN%=:                                       \n\t"
        "vsadd.vx         v16, v16, %[out_zp]           \n\t"
        "vsetvli          zero, t0, e8, m2, ta, ma      \n\t"
        "vnclip.wx        v16, v16, zero                \n\t"
        "vse8.v           v16, (%[out])                 \n\t"
        "add              %[out], %[out], t0            \n\t"
        "bnez             %[n], INIT%=                  \n\t"
        : [n] "+r"(n), [lhs] "+r"(lhs), [rhs] "+r"(rhs), [out] "+r"(out)
        : [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [out_zp] "r"(out_zero_point),
          [lhs_to_out] "f"(lhs_to_out_scale), [rhs_scale] "f"(rhs_scale)
        : "cc", "memory", "t0");
}

SPINE_FORCE_INLINE void _spe_binary_quantize_s8s8s8_add_vv(int64_t      n,
                                                           const void * lhs,
                                                           const void * rhs,
                                                           void *       out,
                                                           float        lhs_scale,
                                                           int32_t      lhs_zero_point,
                                                           float        rhs_scale,
                                                           int32_t      rhs_zero_point,
                                                           float        out_scale,
                                                           int32_t      out_zero_point) {
    int32_t i32_lhs_zp = static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp = static_cast<int32_t>(rhs_zero_point);
    int32_t i32_out_zp = static_cast<int32_t>(out_zero_point);
    float   min_value_ = static_cast<float>(numeric_limits_min<int8_t>());
    float   max_value_ = static_cast<float>(numeric_limits_max<int8_t>());

    const int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>()) - out_zero_point;
    const int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>()) - out_zero_point;

    int32_t     Shift, MultiplierA, MultiplierB;
    const float ScaleRatio_AC = lhs_scale / out_scale;
    const float ScaleRatio_BC = rhs_scale / out_scale;

    const float   GreaterScaleRatio  = std::max(ScaleRatio_AC, ScaleRatio_BC);
    const int32_t GreaterExponent    = (int32_t) (spe_bits_of_fp32(GreaterScaleRatio) >> 23) - 127;
    Shift                            = 21 - GreaterExponent;
    const float MultiplierFloatValue = spe_fp32_from_bits((uint32_t) (Shift + 127) << 23);
    MultiplierA                      = (int32_t) lrintf(ScaleRatio_AC * MultiplierFloatValue);
    MultiplierB                      = (int32_t) lrintf(ScaleRatio_BC * MultiplierFloatValue);
    if (Shift >= 0 && Shift < 32) {
        __asm__ volatile(

            "LOOP%=:                                      \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vle8.v           v0, (%[lhs])                \n\t"
            "add              %[lhs], %[lhs], t0          \n\t"
            "vle8.v           v2, (%[rhs])                \n\t"
            "add              %[rhs],  %[rhs], t0         \n\t"
            "vwsub.vx         v4, v0,  %[lhs_zp]          \n\t"
            "vwsub.vx         v8, v2, %[rhs_zp]           \n\t"
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vsext.vf2        v16, v4                     \n\t"
            "vsext.vf2        v24, v8                     \n\t"
            "vmul.vx          v8, v16, %[ma]              \n\t"
            "vmacc.vx         v8, %[mb], v24              \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vnclip.wx        v16, v8, %[rs]              \n\t"
            "vmax.vx          v16, v16, %[min]            \n\t"
            "vmin.vx          v16, v16, %[max]            \n\t"
            "vsadd.vx         v0, v16, %[out_zp]          \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wx        v8, v0, zero                \n\t"
            "vse8.v           v8, (%[c])                  \n\t"
            "add              %[c], %[c], t0              \n\t"
            "sub              %[n], %[n], t0              \n\t"
            "bnez             %[n], LOOP%=                \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [rhs] "+r"(rhs), [c] "+r"(out)
            : [lhs_zp] "r"((int8_t) lhs_zero_point), [rhs_zp] "r"((int8_t) rhs_zero_point), [ma] "r"(MultiplierA),
              [mb] "r"(MultiplierB), [rs] "r"(Shift), [out_zp] "r"((int16_t) out_zero_point), [min] "r"(MinimumValue),
              [max] "r"(MaximumValue)
            : "cc", "t0");
    } else {
        const float d_out_scale = 1.0 / out_scale;
        __asm__ volatile(

            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "LOOP%=:                                      \n\t"
            "vle8.v           v0, (%[lhs])                \n\t"
            "add              %[lhs], %[lhs], t0          \n\t"
            "vle8.v           v2, (%[rhs])                \n\t"
            "add              %[rhs], %[rhs], t0          \n\t"
            "vwsub.vx         v4, v0, zero                \n\t"
            "vwsub.vx         v8, v2, zero                \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vwsub.vx         v16, v4, zero               \n\t"
            "vwsub.vx         v24, v8, zero               \n\t"
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
            "vsub.vx          v8, v24, %[rhs_zp]          \n\t"
            "vfcvt.f.x.v      v16, v0                     \n\t"
            "vfcvt.f.x.v      v24, v8                     \n\t"
            "vfmul.vf         v16, v16, %[ma]             \n\t"
            "vfmul.vf         v24, v24, %[mb]             \n\t"
            "vfadd.vv         v24, v16, v24               \n\t"
            "vfmul.vf         v24, v24, %[dmc]            \n\t"
            "vfadd.vf         v24, v24, %[out_zp]         \n\t"
            "vfmax.vf         v24, v24, %[min]            \n\t"
            "vfmin.vf         v24, v24, %[max]            \n\t"
            "vfcvt.x.f.v      v16, v24                    \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vnclip.wi        v24, v16, 0                 \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wi        v16, v24, 0                 \n\t"
            "vse8.v           v16, (%[y])                 \n\t"
            "add              %[y], %[y], t0              \n\t"
            "sub              %[n], %[n], t0              \n\t"
            "bnez             %[n], LOOP%=                \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [rhs] "+r"(rhs), [y] "+r"(out)
            : [lhs_zp] "r"(i32_lhs_zp), [rhs_zp] "r"(i32_rhs_zp), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
              [dmc] "f"(d_out_scale), [out_zp] "f"((float) i32_out_zp), [min] "f"(min_value_), [max] "f"(max_value_)
            : "cc", "t0"
            //
        );
    }
}

SPINE_FORCE_INLINE void _spe_binary_quantize_s8s8s8_add_vx(int64_t      n,
                                                           const void * lhs,
                                                           const int8_t rhs_val,
                                                           void *       out,
                                                           float        lhs_scale,
                                                           int32_t      lhs_zero_point,
                                                           float        rhs_scale,
                                                           int32_t      rhs_zero_point,
                                                           float        out_scale,
                                                           int32_t      out_zero_point) {
    int32_t     Shift, MultiplierA, MultiplierB;
    const float ScaleRatio_AC = lhs_scale / out_scale;
    const float ScaleRatio_BC = rhs_scale / out_scale;

    const float   GreaterScaleRatio  = std::max(ScaleRatio_AC, ScaleRatio_BC);
    const int32_t GreaterExponent    = (int32_t) (spe_bits_of_fp32(GreaterScaleRatio) >> 23) - 127;
    Shift                            = 21 - GreaterExponent;
    const float MultiplierFloatValue = spe_fp32_from_bits((uint32_t) (Shift + 127) << 23);
    MultiplierA                      = (int32_t) lrintf(ScaleRatio_AC * MultiplierFloatValue);
    MultiplierB                      = (int32_t) lrintf(ScaleRatio_BC * MultiplierFloatValue);
    if (Shift >= 0 && Shift < 32) {
        const int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>()) - out_zero_point;
        const int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>()) - out_zero_point;
        const int8_t  b            = rhs_val;
        const int16_t b_zero_point = rhs_zero_point;
        const int16_t add          = (int16_t) b - b_zero_point;
        __asm__ volatile(

            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vmv.v.x          v8, %[rhs]                  \n\t"
            "LOOP%=:                                      \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vle8.v           v0, (%[lhs])                \n\t"
            "add              %[lhs], %[lhs], t0          \n\t"
            "vwsub.vx         v4, v0, %[lhs_zp]           \n\t"
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vsext.vf2        v16, v4                     \n\t"
            "vsext.vf2        v24, v8                     \n\t"
            "vmul.vx          v16, v16, %[ma]             \n\t"
            "vmacc.vx         v16, %[mb], v24             \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vnclip.wx        v16, v16, %[rs]             \n\t"
            "vmax.vx          v16, v16, %[min]            \n\t"
            "vmin.vx          v16, v16, %[max]            \n\t"
            "vsadd.vx         v16, v16, %[out_zp]         \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wx        v16, v16, zero              \n\t"
            "vse8.v           v16, (%[c])                 \n\t"
            "add              %[c], %[c], t0              \n\t"
            "sub              %[n], %[n], t0              \n\t"
            "bnez             %[n], LOOP%=                \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [c] "+r"(out)
            : [rhs] "r"(add), [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [ma] "r"(MultiplierA),
              [mb] "r"(MultiplierB), [rs] "r"(Shift), [out_zp] "r"((int16_t) out_zero_point), [min] "r"(MinimumValue),
              [max] "r"(MaximumValue)
            : "cc", "t0");
    } else {
        auto  rhs_val_f32 = (static_cast<int32_t>(rhs_val) - static_cast<int32_t>(rhs_zero_point)) * rhs_scale;
        float min_value_  = static_cast<float>(numeric_limits_min<int8_t>());
        float max_value_  = static_cast<float>(numeric_limits_max<int8_t>());

        const float d_out_scale = 1.0 / out_scale;
        __asm__ volatile(

            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "LOOP%=:                                      \n\t"
            "vle8.v           v0, (%[lhs])                \n\t"
            "add              %[lhs], %[lhs], t0          \n\t"
            "vwsub.vx         v4, v0, zero                \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vwsub.vx         v16, v4, zero               \n\t"
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
            "vfcvt.f.x.v      v16, v0                     \n\t"
            "vfmul.vf         v16, v16, %[ma]             \n\t"
            "vfadd.vf         v24, v16, %[rhs]            \n\t"
            "vfmul.vf         v24, v24, %[dmc]            \n\t"
            "vfadd.vf         v24, v24, %[out_zp]         \n\t"
            "vfmax.vf         v24, v24, %[min]            \n\t"
            "vfmin.vf         v24, v24, %[max]            \n\t"
            "vfcvt.x.f.v      v16, v24                    \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vnclip.wi        v24, v16, 0                 \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wi        v16, v24, 0                 \n\t"
            "vse8.v           v16, (%[y])                 \n\t"
            "add              %[y], %[y], t0              \n\t"
            "sub              %[n], %[n], t0              \n\t"
            "bnez             %[n], LOOP%=                \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [y] "+r"(out)
            : [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
              [dmc] "f"(d_out_scale), [out_zp] "f"((float) out_zero_point), [min] "f"(min_value_),
              [max] "f"(max_value_), [rhs] "f"(rhs_val_f32)
            : "cc", "t0"
            //
        );
    }
}

SPINE_FORCE_INLINE void _spe_binary_quantize_s8s8s8_mul_vv(int64_t      n,
                                                           const void * lhs,
                                                           const void * rhs,
                                                           void *       out,
                                                           float        lhs_scale,
                                                           int32_t      lhs_zero_point,
                                                           float        rhs_scale,
                                                           int32_t      rhs_zero_point,
                                                           float        out_scale,
                                                           int32_t      out_zero_point) {
    float min_value_ = static_cast<float>(numeric_limits_min<int8_t>());
    float max_value_ = static_cast<float>(numeric_limits_max<int8_t>());

    const int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>()) - out_zero_point;
    const int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>()) - out_zero_point;

    const float   ScaleRatioC     = lhs_scale * rhs_scale / out_scale;
    const int32_t GreaterExponent = (int32_t) (spe_bits_of_fp32(ScaleRatioC) >> 23) - 127;
    int32_t       Shift           = 14 - GreaterExponent;
    bool          flag            = Shift >= 0 && Shift < 32;
    if (flag) {
        const int8_t va_zero_point = lhs_zero_point;
        const int8_t vb_zero_point = rhs_zero_point;
        const int8_t vc_zero_point = out_zero_point;
        int32_t      ScaleRatio    = ScaleRatioC * (1 << Shift);
        __asm__ volatile(

            "LOOP%=:                                      \n\t"
            "vsetvli           t0, %[n], e8, m1, tu, mu   \n\t"
            "vle8.v            v0, (%[lhs])               \n\t"
            "add               %[lhs], %[lhs], t0         \n\t"
            "vle8.v            v2, (%[rhs])               \n\t"
            "add               %[rhs], %[rhs], t0         \n\t"
            "vwsub.vx          v4, v0, %[azp]             \n\t"
            "vwsub.vx          v8, v2, %[bzp]             \n\t"
            "vsetvli           t0, %[n],  e16, m2, tu, mu \n\t"
            "vwmul.vv          v16, v4, v8                \n\t"
            "vsetvli           t0, %[n], e32, m4, tu, mu  \n\t"
            "vmul.vx           v24, v16, %[m]             \n\t"
            "vsetvli           t0, %[n], e16, m2, tu, mu  \n\t"
            "vnclip.wx         v16, v24, %[shift]         \n\t"
            "vmax.vx           v16, v16, %[min]           \n\t"
            "vmin.vx           v16, v16, %[max]           \n\t"
            "vsadd.vx          v16, v16, %[ozp]           \n\t"
            "vsetvli           t0, %[n], e8, m1, tu, mu   \n\t"
            "vnclip.wx         v16, v16, zero             \n\t"
            "vse8.v            v16, (%[y])                \n\t"
            "add               %[y], %[y], t0             \n\t"
            "sub               %[n], %[n], t0             \n\t"
            "bnez              %[n], LOOP%=               \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [rhs] "+r"(rhs), [y] "+r"(out)
            : [azp] "r"(va_zero_point), [bzp] "r"(vb_zero_point), [m] "r"(ScaleRatio),
              [ozp] "r"((int16_t) vc_zero_point), [min] "r"(MinimumValue), [max] "r"(MaximumValue), [shift] "r"(Shift)
            : "cc", "t0");

    } else {
        const float d_out_scale = 1.0 / out_scale;
        __asm__ volatile(

            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "LOOP%=:                                      \n\t"
            "vle8.v           v0, (%[lhs])                \n\t"
            "add              %[lhs], %[lhs], t0          \n\t"
            "vle8.v           v2, (%[rhs])                \n\t"
            "add              %[rhs], %[rhs], t0          \n\t"
            "vwsub.vx         v4, v0, zero                \n\t"
            "vwsub.vx         v8, v2, zero                \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vwsub.vx         v16, v4, zero               \n\t"
            "vwsub.vx         v24, v8, zero               \n\t"
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
            "vsub.vx          v8, v24, %[rhs_zp]          \n\t"
            "vfcvt.f.x.v      v16, v0                     \n\t"
            "vfcvt.f.x.v      v24, v8                     \n\t"
            "vfmul.vf         v16, v16, %[ma]             \n\t"
            "vfmul.vf         v24, v24, %[mb]             \n\t"
            "vfmul.vv         v24, v16, v24               \n\t"
            "vfmul.vf         v24, v24, %[dmc]            \n\t"
            "vfadd.vf         v24, v24, %[out_zp]         \n\t"
            "vfmax.vf         v24, v24, %[min]            \n\t"
            "vfmin.vf         v24, v24, %[max]            \n\t"
            "vfcvt.x.f.v      v16, v24                    \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vnclip.wi        v24, v16, 0                 \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wi        v16, v24, 0                 \n\t"
            "vse8.v           v16, (%[y])                 \n\t"
            "add              %[y], %[y], t0              \n\t"
            "sub              %[n], %[n], t0              \n\t"
            "bnez             %[n], LOOP%=                \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [rhs] "+r"(rhs), [y] "+r"(out)
            : [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
              [dmc] "f"(d_out_scale), [out_zp] "f"((float) out_zero_point), [min] "f"(min_value_), [max] "f"(max_value_)
            : "cc", "t0"
            //
        );
    }
}

SPINE_FORCE_INLINE void _spe_binary_quantize_s8s8s8_mul_vx(int64_t      n,
                                                           const void * lhs,
                                                           const int8_t rhs_val,
                                                           void *       out,
                                                           float        lhs_scale,
                                                           int32_t      lhs_zero_point,
                                                           float        rhs_scale,
                                                           int32_t      rhs_zero_point,
                                                           float        out_scale,
                                                           int32_t      out_zero_point) {
    float min_value_ = static_cast<float>(numeric_limits_min<int8_t>());
    float max_value_ = static_cast<float>(numeric_limits_max<int8_t>());

    const int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>()) - out_zero_point;
    const int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>()) - out_zero_point;

    const float   ScaleRatioC     = lhs_scale * rhs_scale / out_scale;
    const int32_t GreaterExponent = (int32_t) (spe_bits_of_fp32(ScaleRatioC) >> 23) - 127;
    int32_t       Shift           = 14 - GreaterExponent;
    bool          flag            = Shift >= 0 && Shift < 32;
    auto          rhs_val_f32     = (static_cast<int32_t>(rhs_val) - static_cast<int32_t>(rhs_zero_point)) * rhs_scale;

    if (flag) {
        int16_t      rhs_val_i16   = (static_cast<int16_t>(rhs_val) - static_cast<int16_t>(rhs_zero_point));
        const int8_t va_zero_point = lhs_zero_point;
        const int8_t vb_zero_point = rhs_zero_point;
        const int8_t vc_zero_point = out_zero_point;
        int32_t      ScaleRatio    = ScaleRatioC * (1 << Shift);
        __asm__ volatile(
            "LOOP%=:                                      \n\t"
            "vsetvli           t0, %[n], e8, m1, tu, mu   \n\t"
            "vle8.v            v0, (%[lhs])               \n\t"
            "add               %[lhs], %[lhs], t0         \n\t"
            "vwsub.vx          v4, v0, %[azp]             \n\t"
            "vsetvli           t0, %[n],  e16, m2, tu, mu \n\t"
            "vwmul.vx          v16, v4, %[rhs]            \n\t"
            "vsetvli           t0, %[n], e32, m4, tu, mu  \n\t"
            "vmul.vx           v24, v16, %[m]             \n\t"
            "vsetvli           t0, %[n], e16, m2, tu, mu  \n\t"
            "vnclip.wx         v16, v24, %[shift]         \n\t"
            "vmax.vx           v16, v16, %[min]           \n\t"
            "vmin.vx           v16, v16, %[max]           \n\t"
            "vsadd.vx          v16, v16, %[ozp]           \n\t"
            "vsetvli           t0, %[n], e8, m1, tu, mu   \n\t"
            "vnclip.wx         v16, v16, zero             \n\t"
            "vse8.v            v16, (%[y])                \n\t"
            "add               %[y], %[y], t0             \n\t"
            "sub               %[n], %[n], t0             \n\t"
            "bnez              %[n], LOOP%=               \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [y] "+r"(out)
            : [azp] "r"(va_zero_point), [bzp] "r"(vb_zero_point), [m] "r"(ScaleRatio),
              [ozp] "r"((int16_t) vc_zero_point), [min] "r"(MinimumValue), [max] "r"(MaximumValue),
              [rhs] "r"((int16_t) rhs_val_i16), [shift] "r"(Shift)
            : "cc", "t0");
    } else {
        const float d_out_scale = 1.0 / out_scale;
        __asm__ volatile(

            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "LOOP%=:                                      \n\t"
            "vle8.v           v0, (%[lhs])                \n\t"
            "add              %[lhs], %[lhs], t0          \n\t"
            "vwsub.vx         v4, v0, zero                \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vwsub.vx         v16, v4, zero               \n\t"
            "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
            "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
            "vfcvt.f.x.v      v16, v0                     \n\t"
            "vfmul.vf         v16, v16, %[ma]             \n\t"
            "vfmul.vf         v24, v16, %[rhs]            \n\t"
            "vfmul.vf         v24, v24, %[dmc]            \n\t"
            "vfadd.vf         v24, v24, %[out_zp]         \n\t"
            "vfmax.vf         v24, v24, %[min]            \n\t"
            "vfmin.vf         v24, v24, %[max]            \n\t"
            "vfcvt.x.f.v      v16, v24                    \n\t"
            "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
            "vnclip.wi        v24, v16, 0                 \n\t"
            "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wi        v16, v24, 0                 \n\t"
            "vse8.v           v16, (%[y])                 \n\t"
            "add              %[y], %[y], t0              \n\t"
            "sub              %[n], %[n], t0              \n\t"
            "bnez             %[n], LOOP%=                \n\t"
            : [n] "+r"(n), [lhs] "+r"(lhs), [y] "+r"(out)
            : [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
              [dmc] "f"(d_out_scale), [out_zp] "f"((float) out_zero_point), [min] "f"(min_value_),
              [max] "f"(max_value_), [rhs] "f"(rhs_val_f32)
            : "cc", "t0"
            //
        );
    }
}

// binary_quantize uint8_t
SPINE_FORCE_INLINE void _spe_binary_quantize_u8u8u8_add_vv(int64_t      n,
                                                           const void * lhs,
                                                           const void * rhs,
                                                           void *       out,
                                                           float        lhs_scale,
                                                           int32_t      lhs_zero_point,
                                                           float        rhs_scale,
                                                           int32_t      rhs_zero_point,
                                                           float        out_scale,
                                                           int32_t      out_zero_point) {
    int32_t i32_lhs_zp = static_cast<int32_t>(lhs_zero_point);
    int32_t i32_rhs_zp = static_cast<int32_t>(rhs_zero_point);
    int32_t i32_out_zp = static_cast<int32_t>(out_zero_point);
    float   min_value_ = static_cast<float>(numeric_limits_min<uint8_t>());
    float   max_value_ = static_cast<float>(numeric_limits_max<uint8_t>());

    const float d_out_scale = 1.0 / out_scale;
    __asm__ volatile(

        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "LOOP%=:                                      \n\t"
        "vle8.v           v0, (%[lhs])                \n\t"
        "add              %[lhs], %[lhs], t0          \n\t"
        "vle8.v           v2, (%[rhs])                \n\t"
        "add              %[rhs], %[rhs], t0          \n\t"
        "vwsubu.vx        v4, v0, zero                \n\t"
        "vwsubu.vx        v8, v2, zero                \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vwsub.vx         v16, v4, zero               \n\t"
        "vwsub.vx         v24, v8, zero               \n\t"
        "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
        "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
        "vsub.vx          v8, v24, %[rhs_zp]          \n\t"
        "vfcvt.f.x.v      v16, v0                     \n\t"
        "vfcvt.f.x.v      v24, v8                     \n\t"
        "vfmul.vf         v16, v16, %[ma]             \n\t"
        "vfmul.vf         v24, v24, %[mb]             \n\t"
        "vfadd.vv         v24, v16, v24               \n\t"
        "vfmul.vf         v24, v24, %[dmc]            \n\t"
        "vfadd.vf         v24, v24, %[out_zp]         \n\t"
        "vfmax.vf         v24, v24, %[min]            \n\t"
        "vfmin.vf         v24, v24, %[max]            \n\t"
        "vfcvt.xu.f.v     v16, v24                    \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vnclipu.wi       v24, v16, 0                 \n\t"
        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "vnclipu.wi       v16, v24, 0                 \n\t"
        "vse8.v           v16, (%[y])                 \n\t"
        "add              %[y], %[y], t0              \n\t"
        "sub              %[n], %[n], t0              \n\t"
        "bnez             %[n], LOOP%=                \n\t"
        : [n] "+r"(n), [lhs] "+r"(lhs), [rhs] "+r"(rhs), [y] "+r"(out)
        : [lhs_zp] "r"(i32_lhs_zp), [rhs_zp] "r"(i32_rhs_zp), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
          [dmc] "f"(d_out_scale), [out_zp] "f"((float) i32_out_zp), [min] "f"(min_value_), [max] "f"(max_value_)
        : "cc", "t0"
        //
    );
}

SPINE_FORCE_INLINE void _spe_binary_quantize_u8u8u8_add_vx(int64_t       n,
                                                           const void *  lhs,
                                                           const uint8_t rhs_val,
                                                           void *        out,
                                                           float         lhs_scale,
                                                           int32_t       lhs_zero_point,
                                                           float         rhs_scale,
                                                           int32_t       rhs_zero_point,
                                                           float         out_scale,
                                                           int32_t       out_zero_point) {
    float min_value_ = static_cast<float>(numeric_limits_min<uint8_t>());
    float max_value_ = static_cast<float>(numeric_limits_max<uint8_t>());

    auto        rhs_val_f32 = (static_cast<int32_t>(rhs_val) - static_cast<int32_t>(rhs_zero_point)) * rhs_scale;
    const float d_out_scale = 1.0 / out_scale;
    __asm__ volatile(

        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "LOOP%=:                                      \n\t"
        "vle8.v           v0, (%[lhs])                \n\t"
        "add              %[lhs], %[lhs], t0          \n\t"
        "vwsubu.vx        v4, v0, zero                \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vwsubu.vx        v16, v4, zero               \n\t"
        "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
        "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
        "vfcvt.f.x.v      v16, v0                     \n\t"
        "vfmul.vf         v16, v16, %[ma]             \n\t"
        "vfadd.vf         v24, v16, %[rhs]            \n\t"
        "vfmul.vf         v24, v24, %[dmc]            \n\t"
        "vfadd.vf         v24, v24, %[out_zp]         \n\t"
        "vfmax.vf         v24, v24, %[min]            \n\t"
        "vfmin.vf         v24, v24, %[max]            \n\t"
        "vfcvt.xu.f.v     v16, v24                    \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vnclipu.wx       v24, v16, zero              \n\t"
        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "vnclipu.wx       v16, v24, zero              \n\t"
        "vse8.v           v16, (%[y])                 \n\t"
        "add              %[y], %[y], t0              \n\t"
        "sub              %[n], %[n], t0              \n\t"
        "bnez             %[n], LOOP%=                \n\t"
        : [n] "+r"(n), [lhs] "+r"(lhs), [y] "+r"(out)
        : [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
          [dmc] "f"(d_out_scale), [out_zp] "f"((float) out_zero_point), [min] "f"(min_value_), [max] "f"(max_value_),
          [rhs] "f"(rhs_val_f32)
        : "cc", "t0"
        //
    );
}

SPINE_FORCE_INLINE void _spe_binary_quantize_u8u8u8_mul_vv(int64_t      n,
                                                           const void * lhs,
                                                           const void * rhs,
                                                           void *       out,
                                                           float        lhs_scale,
                                                           int32_t      lhs_zero_point,
                                                           float        rhs_scale,
                                                           int32_t      rhs_zero_point,
                                                           float        out_scale,
                                                           int32_t      out_zero_point) {
    float min_value_ = static_cast<float>(numeric_limits_min<uint8_t>());
    float max_value_ = static_cast<float>(numeric_limits_max<uint8_t>());

    const float d_out_scale = 1.0 / out_scale;
    __asm__ volatile(

        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "LOOP%=:                                      \n\t"
        "vle8.v           v0, (%[lhs])                \n\t"
        "add              %[lhs], %[lhs], t0          \n\t"
        "vle8.v           v2, (%[rhs])                \n\t"
        "add              %[rhs], %[rhs], t0          \n\t"
        "vwsubu.vx        v4, v0, zero                \n\t"
        "vwsubu.vx        v8, v2, zero                \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vwsub.vx         v16, v4, zero               \n\t"
        "vwsub.vx         v24, v8, zero               \n\t"
        "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
        "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
        "vsub.vx          v8, v24, %[rhs_zp]          \n\t"
        "vfcvt.f.x.v      v16, v0                     \n\t"
        "vfcvt.f.x.v      v24, v8                     \n\t"
        "vfmul.vf         v16, v16, %[ma]             \n\t"
        "vfmul.vf         v24, v24, %[mb]             \n\t"
        "vfmul.vv         v24, v16, v24               \n\t"
        "vfmul.vf         v24, v24, %[dmc]            \n\t"
        "vfadd.vf         v24, v24, %[out_zp]         \n\t"
        "vfmax.vf         v24, v24, %[min]            \n\t"
        "vfmin.vf         v24, v24, %[max]            \n\t"
        "vfcvt.xu.f.v     v16, v24                    \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vnclipu.wi       v24, v16, 0                 \n\t"
        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "vnclipu.wi       v16, v24, 0                 \n\t"
        "vse8.v           v16, (%[y])                 \n\t"
        "add              %[y], %[y], t0              \n\t"
        "sub              %[n], %[n], t0              \n\t"
        "bnez             %[n], LOOP%=                \n\t"
        : [n] "+r"(n), [lhs] "+r"(lhs), [rhs] "+r"(rhs), [y] "+r"(out)
        : [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
          [dmc] "f"(d_out_scale), [out_zp] "f"((float) out_zero_point), [min] "f"(min_value_), [max] "f"(max_value_)
        : "cc", "t0"
        //
    );
}

SPINE_FORCE_INLINE void _spe_binary_quantize_u8u8u8_mul_vx(int64_t       n,
                                                           const void *  lhs,
                                                           const uint8_t rhs_val,
                                                           void *        out,
                                                           float         lhs_scale,
                                                           int32_t       lhs_zero_point,
                                                           float         rhs_scale,
                                                           int32_t       rhs_zero_point,
                                                           float         out_scale,
                                                           int32_t       out_zero_point) {
    auto  rhs_val_f32 = (static_cast<int32_t>(rhs_val) - static_cast<int32_t>(rhs_zero_point)) * rhs_scale;
    float min_value_  = static_cast<float>(numeric_limits_min<uint8_t>());
    float max_value_  = static_cast<float>(numeric_limits_max<uint8_t>());

    const float d_out_scale = 1.0 / out_scale;
    __asm__ volatile(

        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "LOOP%=:                                      \n\t"
        "vle8.v           v0, (%[lhs])                \n\t"
        "add              %[lhs], %[lhs], t0          \n\t"
        "vwsubu.vx        v4, v0, zero                \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vwsubu.vx        v16, v4, zero               \n\t"
        "vsetvli          t0, %[n], e32, m8, tu, mu   \n\t"
        "vsub.vx          v0, v16, %[lhs_zp]          \n\t"
        "vfcvt.f.x.v      v16, v0                     \n\t"
        "vfmul.vf         v16, v16, %[ma]             \n\t"
        "vfmul.vf         v24, v16, %[rhs]            \n\t"
        "vfmul.vf         v24, v24, %[dmc]            \n\t"
        "vfadd.vf         v24, v24, %[out_zp]         \n\t"
        "vfmax.vf         v24, v24, %[min]            \n\t"
        "vfmin.vf         v24, v24, %[max]            \n\t"
        "vfcvt.xu.f.v     v16, v24                    \n\t"
        "vsetvli          t0, %[n], e16, m4, tu, mu   \n\t"
        "vnclipu.wx       v24, v16, zero              \n\t"
        "vsetvli          t0, %[n], e8, m2, tu, mu    \n\t"
        "vnclipu.wx       v16, v24, zero              \n\t"
        "vse8.v           v16, (%[y])                 \n\t"
        "add              %[y], %[y], t0              \n\t"
        "sub              %[n], %[n], t0              \n\t"
        "bnez             %[n], LOOP%=                \n\t"
        : [n] "+r"(n), [lhs] "+r"(lhs), [y] "+r"(out)
        : [lhs_zp] "r"(lhs_zero_point), [rhs_zp] "r"(rhs_zero_point), [ma] "f"(lhs_scale), [mb] "f"(rhs_scale),
          [dmc] "f"(d_out_scale), [out_zp] "f"((float) out_zero_point), [min] "f"(min_value_), [max] "f"(max_value_),
          [rhs] "f"(rhs_val_f32)
        : "cc", "t0"
        //
    );
}

}  // namespace mlir::speir::spekernel::rvv
