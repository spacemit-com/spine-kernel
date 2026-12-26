// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_asm.h"

namespace mlir::speir::spekernel::ime2 {

// The HP dot instruction rounds each K block. DEQUANT narrows only the
// completed, scaled dot. Process two 16-row halves of the packed M32 tile
// with integer IME2 accumulators, keeping the physical K pitch of 32 rows.
template <bool Add = false, typename Out>
SPINE_FORCE_INLINE void mmt4d_hp_dequant(const void * lhs,
                                         const void * rhs,
                                         const void * bias,
                                         const void * scale,
                                         Out *        out,
                                         int64_t      stride,
                                         int64_t      kc,
                                         int64_t      mr,
                                         int64_t      nr,
                                         _spe_fp16_   lo,
                                         _spe_fp16_   hi,
                                         const Out *  residual   = nullptr,
                                         int64_t      res_stride = 0) {
    for (int64_t row = 0; row < mr; row += 16) {
        auto *       a     = static_cast<const int8_t *>(lhs) + row * 16;
        auto *       b     = static_cast<const int8_t *>(rhs);
        auto *       dst   = byte_offset(out, row * stride);
        const auto * res   = Add ? byte_offset(residual, row * res_stride) : nullptr;
        int64_t      count = std::min<int64_t>(16, mr - row), blocks = kc;
        // clang-format off
#define SPE_HP_DQ_ASM(STORE) \
        __asm__ volatile( \
            "vsetvli t0, zero, e32, m8, ta, ma\n\t" \
            "vmv.v.i v16, 0\n\t" \
            "vmv.v.i v24, 0\n\t" \
            "vsetvli t0, zero, e8, m1, ta, ma\n\t" \
            "beqz %[blocks], 2f\n\t" \
            "1:\n\t" \
            "vl2re8.v v6, (%[a])\n\t" \
            "vl4re8.v v12, (%[b])\n\t" \
            "addi %[a], %[a], 512\n\t" \
            "addi %[b], %[b], 512\n\t" \
            MMT4D_QUANTIZE_X8X8_S16x32x16_E4 \
            "addi %[blocks], %[blocks], -1\n\t" \
            "bnez %[blocks], 1b\n\t" \
            "2:\n\t" \
            MMT4D_QUANTIZE_X8X8_POSTPACK_I32_LAYOUT_M16N32 \
            "vsetvli t0, %[nr], e16, mf2, ta, ma\n\t" \
            "vle16.v v0, (%[scale])\n\t" \
            "vfwcvt.f.f.v v1, v0\n\t" \
            "vmv.v.i v2, 0\n\t" \
            "beqz %[bias], 3f\n\t" \
            "vle16.v v2, (%[bias])\n\t" \
            "3:\n\t" \
            ".irp reg, v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31\n\t" \
            "vsetvli t0, %[nr], e32, m1, ta, ma\n\t" \
            "vfcvt.f.x.v v3, \\reg\n\t" \
            "vfmul.vv v3, v3, v1\n\t" \
            "vsetvli t0, %[nr], e16, mf2, ta, ma\n\t" \
            "vfncvt.f.f.w v4, v3\n\t" \
            "vfadd.vv v4, v4, v2\n\t" \
            "vfmax.vf v4, v4, %[lo]\n\t" \
            "vfmin.vf v4, v4, %[hi]\n\t" \
            STORE \
            "addi %[count], %[count], -1\n\t" \
            "add %[dst], %[dst], %[stride]\n\t" \
            "beqz %[count], 4f\n\t" \
            ".endr\n\t4:\n\t" \
            : [res] "+&r"(res),[a] "+&r"(a),[b] "+&r"(b),[blocks] "+&r"(blocks),[dst] "+&r"(dst),[count] "+&r"(count) \
            : [res_stride] "r"(res_stride), [scale] "r"(scale),[bias] "r"(bias),[stride] "r"(stride),[nr] "r"(nr),[lo] "f"(lo),[hi] "f"(hi) \
            : "memory","t0","v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
              "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31")
        // clang-format on
        if constexpr (Add && std::is_same_v<Out, float>) {
            SPE_HP_DQ_ASM(
                "vfwcvt.f.f.v v5, v4\n\t"
                "vsetvli t0, %[nr], e32, m1, ta, ma\n\t"
                "vle32.v v6, (%[res])\n\t"
                "add %[res], %[res], %[res_stride]\n\t"
                "vfadd.vv v5, v5, v6\n\t"
                "vse32.v v5, (%[dst])\n\t");
        } else if constexpr (Add) {
            SPE_HP_DQ_ASM(
                "vle16.v v5, (%[res])\n\t"
                "add %[res], %[res], %[res_stride]\n\t"
                "vfadd.vv v4, v4, v5\n\t"
                "vse16.v v4, (%[dst])\n\t");
        } else if constexpr (std::is_same_v<Out, float>) {
            SPE_HP_DQ_ASM("vfwcvt.f.f.v v5, v4\n\tvse32.v v5, (%[dst])\n\t");
        } else {
            SPE_HP_DQ_ASM("vse16.v v4, (%[dst])\n\t");
        }
#undef SPE_HP_DQ_ASM
    }
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip(const void * lhs,
                                                                      const void * rhs,
                                                                      const void * bias,
                                                                      const void * scale,
                                                                      void *       out,
                                                                      int64_t      out_stride,
                                                                      int64_t      kc,
                                                                      int64_t      mr,
                                                                      int64_t      nr,
                                                                      _spe_fp16_   min,
                                                                      _spe_fp16_   max) {
    __asm__ volatile(MMT4D_QUANTIZE_X8X8_HP_STAGE_PREPROCESS MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE
                         MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_RQ MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_RQ

                     : [out] "+r"(out)
                     : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [scale] "r"(scale),
                       [crs] "r"(out_stride), [bias] "r"(bias), [min] "f"(min), [max] "f"(max), [nr] "r"(nr)
                     : "memory", "cc", "t0", "t2", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip_add(const void * lhs,
                                                                          const void * rhs,
                                                                          const void * bias,
                                                                          const void * scale,
                                                                          const void * out_rhs,
                                                                          int64_t      out_rhs_stride,
                                                                          void *       out,
                                                                          int64_t      out_stride,
                                                                          int64_t      kc,
                                                                          int64_t      mr,
                                                                          int64_t      nr,
                                                                          _spe_fp16_   in_zp,
                                                                          _spe_fp16_   in_scale,
                                                                          _spe_fp16_   out_zp,
                                                                          _spe_fp16_   out_scale,
                                                                          _spe_fp16_   min,
                                                                          _spe_fp16_   max) {
    const _spe_fp16_ sat_min = (_spe_fp16_) -128.f;
    const _spe_fp16_ sat_max = (_spe_fp16_) 127.f;

    __asm__ volatile(MMT4D_QUANTIZE_X8X8_HP_STAGE_PREPROCESS MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE
                         MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_ADD MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_ADD
                     : [out] "+r"(out)
                     : [mr] "r"(mr), [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [out_zp] "f"(out_zp), [in_zp] "f"(in_zp),
                       [out_scale] "f"(out_scale), [in_scale] "f"(in_scale), [scale] "r"(scale), [out_rhs] "m"(out_rhs),
                       [out_rhs_stride] "m"(out_rhs_stride), [crs] "r"(out_stride), [bias] "r"(bias), [min] "f"(min),
                       [max] "f"(max), [nr] "r"(nr), [sat_min] "f"(sat_min), [sat_max] "f"(sat_max)
                     : "memory", "cc", "t0", "t2", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_m32n32k16_hp(const void * lhs,
                                                         const void * rhs,
                                                         const void * scale,
                                                         void *       out,
                                                         int64_t      out_stride,
                                                         int64_t      kc,
                                                         int64_t      mr,
                                                         int64_t      nr) {
    __asm__ volatile(MMT4D_QUANTIZE_X8X8_HP_STAGE_PREPROCESS MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE_HP
                         MMT4D_QUANTIZE_X8X8_HP_STAGE_POSTPROCESS_HP MMT4D_QUANTIZE_X8X8_HP_STAGE_STORE_HP

                     : [out] "+r"(out), [mr] "+r"(mr)
                     : [a] "r"(lhs), [b] "r"(rhs), [kc] "r"(kc), [scale] "r"(scale), [ldc] "r"(out_stride), [nr] "r"(nr)
                     : "memory", "cc", "t0", "t2", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_m32n16k32_hp_rq_bias_clip_mloop(const void * lhs,
                                                                            const void * rhs0_k0,
                                                                            const void * rhs0_k1,
                                                                            const void * rhs1_k0,
                                                                            const void * rhs1_k1,
                                                                            const void * bias0,
                                                                            const void * bias1,
                                                                            const void * scale0,
                                                                            const void * scale1,
                                                                            void *       out,
                                                                            int64_t      lhs_stride0,
                                                                            int64_t      out_stride0,
                                                                            int64_t      out_stride1,
                                                                            int64_t      m,
                                                                            _spe_fp16_   min,
                                                                            _spe_fp16_   max) {
    __asm__ volatile(
        "vsetvli          t0, zero, e8, m1, tu, mu                \n\t"
        "vle8.v           v28, (%[b0k0])                          \n\t"
        "vle8.v           v29, (%[b0k1])                          \n\t"
        "vle8.v           v30, (%[b1k0])                          \n\t"
        "vle8.v           v31, (%[b1k1])                          \n\t"
        "mv               t1, %[a]                                \n\t"
        "mv               t2, %[out]                              \n\t"
        "mv               t3, %[m]                                \n\t"
        "beqz             t3, 9f                                  \n\t"
        "1:                                                       \n\t"
        "li               t4, 32                                  \n\t"
        "bge              t3, t4, 2f                              \n\t"
        "mv               t4, t3                                  \n\t"
        "2:                                                       \n\t"

        "vsetvli          t0, zero, e16, m4, tu, mu               \n\t"
        "vmv.v.i          v16, 0                                  \n\t"
        "vsetvli          t0, zero, e16, mf2, tu, mu              \n\t"
        "vle16.v          v0, (%[scale0])                         \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu                \n\t"
        "vle8.v           v5, (t1)                                \n\t"
        "addi             t5, t1, 128                             \n\t"
        "vle8.v           v2, (t5)                                \n\t"
        "addi             t5, t1, 256                             \n\t"
        "vle8.v           v3, (t5)                                \n\t"
        "addi             t5, t1, 384                             \n\t"
        "vle8.v           v4, (t5)                                \n\t"
        "smt.vmadot.hp    v16, v5, v28, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v17, v2, v28, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v18, v3, v28, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v19, v4, v28, v0, 0, i8                 \n\t"
        "addi             t5, t1, 512                             \n\t"
        "vle8.v           v5, (t5)                                \n\t"
        "addi             t5, t1, 640                             \n\t"
        "vle8.v           v2, (t5)                                \n\t"
        "addi             t5, t1, 768                             \n\t"
        "vle8.v           v3, (t5)                                \n\t"
        "addi             t5, t1, 896                             \n\t"
        "vle8.v           v4, (t5)                                \n\t"
        "smt.vmadot.hp    v16, v5, v29, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v17, v2, v29, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v18, v3, v29, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v19, v4, v29, v0, 0, i8                 \n\t"
        "beqz             %[bias0], 3f                            \n\t"
        "vsetvli          t0, zero, e16, mf2, tu, mu              \n\t"
        "vle16.v          v4, (%[bias0])                          \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu                \n\t"
        "smt.vpack.vv     v6, v4, v4, 1                           \n\t"
        "smt.vpack.vv     v8, v6, v6, 2                           \n\t"
        "smt.vpack.vv     v10, v8, v8, 3                          \n\t"
        "vsetvli          t0, zero, e16, m1, tu, mu               \n\t"
        "vfadd.vv         v16, v16, v10                           \n\t"
        "vfadd.vv         v17, v17, v10                           \n\t"
        "vfadd.vv         v18, v18, v10                           \n\t"
        "vfadd.vv         v19, v19, v10                           \n\t"
        "3:                                                       \n\t"
        "vsetvli          t0, zero, e16, m4, tu, mu               \n\t"
        "vfmin.vf         v16, v16, %[max]                        \n\t"
        "vfmax.vf         v16, v16, %[min]                        \n\t"
        "vsetvli          t0, zero, e8, m2, tu, mu                \n\t"
        "vfncvt.x.f.w     v16, v16                                \n\t"
        "vsetvli          t0, t4, e64, m2, tu, mu                 \n\t"
        "vsse64.v         v16, (t2), %[crs]                       \n\t"

        "vsetvli          t0, zero, e16, m4, tu, mu               \n\t"
        "vmv.v.i          v16, 0                                  \n\t"
        "vsetvli          t0, zero, e16, mf2, tu, mu              \n\t"
        "vle16.v          v0, (%[scale1])                         \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu                \n\t"
        "vle8.v           v5, (t1)                                \n\t"
        "addi             t5, t1, 128                             \n\t"
        "vle8.v           v2, (t5)                                \n\t"
        "addi             t5, t1, 256                             \n\t"
        "vle8.v           v3, (t5)                                \n\t"
        "addi             t5, t1, 384                             \n\t"
        "vle8.v           v4, (t5)                                \n\t"
        "smt.vmadot.hp    v16, v5, v30, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v17, v2, v30, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v18, v3, v30, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v19, v4, v30, v0, 0, i8                 \n\t"
        "addi             t5, t1, 512                             \n\t"
        "vle8.v           v5, (t5)                                \n\t"
        "addi             t5, t1, 640                             \n\t"
        "vle8.v           v2, (t5)                                \n\t"
        "addi             t5, t1, 768                             \n\t"
        "vle8.v           v3, (t5)                                \n\t"
        "addi             t5, t1, 896                             \n\t"
        "vle8.v           v4, (t5)                                \n\t"
        "smt.vmadot.hp    v16, v5, v31, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v17, v2, v31, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v18, v3, v31, v0, 0, i8                 \n\t"
        "smt.vmadot.hp    v19, v4, v31, v0, 0, i8                 \n\t"
        "beqz             %[bias1], 4f                            \n\t"
        "vsetvli          t0, zero, e16, mf2, tu, mu              \n\t"
        "vle16.v          v4, (%[bias1])                          \n\t"
        "vsetvli          t0, zero, e8, m1, tu, mu                \n\t"
        "smt.vpack.vv     v6, v4, v4, 1                           \n\t"
        "smt.vpack.vv     v8, v6, v6, 2                           \n\t"
        "smt.vpack.vv     v10, v8, v8, 3                          \n\t"
        "vsetvli          t0, zero, e16, m1, tu, mu               \n\t"
        "vfadd.vv         v16, v16, v10                           \n\t"
        "vfadd.vv         v17, v17, v10                           \n\t"
        "vfadd.vv         v18, v18, v10                           \n\t"
        "vfadd.vv         v19, v19, v10                           \n\t"
        "4:                                                       \n\t"
        "vsetvli          t0, zero, e16, m4, tu, mu               \n\t"
        "vfmin.vf         v16, v16, %[max]                        \n\t"
        "vfmax.vf         v16, v16, %[min]                        \n\t"
        "vsetvli          t0, zero, e8, m2, tu, mu                \n\t"
        "vfncvt.x.f.w     v16, v16                                \n\t"
        "addi             t6, t2, 8                               \n\t"
        "vsetvli          t0, t4, e64, m2, tu, mu                 \n\t"
        "vsse64.v         v16, (t6), %[crs]                       \n\t"

        "add              t1, t1, %[as0]                          \n\t"
        "add              t2, t2, %[os_block]                     \n\t"
        "sub              t3, t3, t4                              \n\t"
        "bgtz             t3, 1b                                  \n\t"
        "9:                                                       \n\t"
        :
        : [a] "r"(lhs), [b0k0] "r"(rhs0_k0), [b0k1] "r"(rhs0_k1), [b1k0] "r"(rhs1_k0), [b1k1] "r"(rhs1_k1),
          [bias0] "r"(bias0), [bias1] "r"(bias1), [scale0] "r"(scale0), [scale1] "r"(scale1), [out] "r"(out),
          [as0] "r"(lhs_stride0), [os_block] "r"(out_stride0), [crs] "r"(out_stride1), [m] "r"(m), [min] "f"(min),
          [max] "f"(max)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6");
}

SPINE_FORCE_INLINE void _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip_k32_mloop(const void * lhs,
                                                                                const void * rhs,
                                                                                const void * bias,
                                                                                const void * scale,
                                                                                void *       out,
                                                                                int64_t      lhs_stride0,
                                                                                int64_t      out_stride0,
                                                                                int64_t      out_stride1,
                                                                                int64_t      m,
                                                                                int64_t      nr,
                                                                                _spe_fp16_   min,
                                                                                _spe_fp16_   max) {
    constexpr int64_t nb          = 32;
    constexpr int64_t kb          = 16;
    constexpr int64_t n8          = 8;
    constexpr int64_t n16         = 16;
    constexpr int64_t rhs_kc_size = nb * kb;

    if (nr != nb) {
        return;
    }

    for (int64_t n = 0; n < nb; n += n16) {
        const auto * rhs_base  = reinterpret_cast<const int8_t *>(rhs);
        const auto * rhs0_k0   = rhs_base + (n / n8) * n8 * kb;
        const auto * rhs1_k0   = rhs0_k0 + n8 * kb;
        const auto * rhs0_k1   = rhs0_k0 + rhs_kc_size;
        const auto * rhs1_k1   = rhs1_k0 + rhs_kc_size;
        const auto * bias_base = reinterpret_cast<const int8_t *>(bias);
        const auto * bias0     = bias_base ? bias_base + n * sizeof(_spe_fp16_) : nullptr;
        const auto * bias1     = bias_base ? bias0 + n8 * sizeof(_spe_fp16_) : nullptr;
        const auto * scale0    = reinterpret_cast<const int8_t *>(scale) + n * sizeof(_spe_fp16_);
        const auto * scale1    = scale0 + n8 * sizeof(_spe_fp16_);
        auto *       out_n     = reinterpret_cast<int8_t *>(out) + n;

        _spe_mmt4d_quantize_m32n16k32_hp_rq_bias_clip_mloop(lhs, rhs0_k0, rhs0_k1, rhs1_k0, rhs1_k1, bias0, bias1,
                                                            scale0, scale1, out_n, lhs_stride0, out_stride0,
                                                            out_stride1, m, min, max);
    }
}
}  // namespace mlir::speir::spekernel::ime2
