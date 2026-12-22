// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_pack_asm.h"

namespace mlir::speir::spekernel::ime2 {
// x8
SPINE_FORCE_INLINE void _spe_pack_x8_inner1_outer1_row(const void *  src,
                                                       void *        dst,
                                                       const int64_t src_stride,
                                                       const int64_t dst_stride,
                                                       const int64_t nb,
                                                       const int64_t valid_n,
                                                       const int8_t  pad_val,
                                                       const bool    load_src) {
    if (load_src && valid_n > 0) {
        __asm__ volatile(
            "vsetvli                t0, %[nb], e8, m1, tu, mu         \n\t"
            "vmv.v.x                v0, %[pad]                        \n\t"
            "vsetvli                t0, %[valid], e8, m1, tu, mu      \n\t"
            "vlse8.v                v0, (%[SRC]), %[ss]               \n\t"
            "vsetvli                t0, %[nb], e8, m1, tu, mu         \n\t"
            "vsse8.v                v0, (%[DST]), %[ds]               \n\t"
            :
            : [SRC] "r"(src), [DST] "r"(dst), [ss] "r"(src_stride), [ds] "r"(dst_stride), [nb] "r"(nb),
              [valid] "r"(valid_n), [pad] "r"((int16_t) pad_val)
            : "cc", "memory", "t0");
        return;
    }

    __asm__ volatile(
        "vsetvli                t0, %[nb], e8, m1, tu, mu             \n\t"
        "vmv.v.x                v0, %[pad]                            \n\t"
        "vsse8.v                v0, (%[DST]), %[ds]                   \n\t"
        :
        : [DST] "r"(dst), [ds] "r"(dst_stride), [nb] "r"(nb), [pad] "r"((int16_t) pad_val)
        : "cc", "memory", "t0");
}

SPINE_FORCE_INLINE void _spe_pack_x16_inner1_outer1_row(const void *  src,
                                                        void *        dst,
                                                        const int64_t src_stride,
                                                        const int64_t dst_stride,
                                                        const int64_t nb,
                                                        const int64_t valid_n,
                                                        const int16_t pad_val,
                                                        const bool    load_src) {
    if (load_src && valid_n > 0) {
        __asm__ volatile(
            "vsetvli                t0, %[nb], e16, m1, tu, mu        \n\t"
            "vmv.v.x                v0, %[pad]                        \n\t"
            "vsetvli                t0, %[valid], e16, m1, tu, mu     \n\t"
            "vlse16.v               v0, (%[SRC]), %[ss]               \n\t"
            "vsetvli                t0, %[nb], e16, m1, tu, mu        \n\t"
            "vsse16.v               v0, (%[DST]), %[ds]               \n\t"
            :
            : [SRC] "r"(src), [DST] "r"(dst), [ss] "r"(src_stride), [ds] "r"(dst_stride), [nb] "r"(nb),
              [valid] "r"(valid_n), [pad] "r"(pad_val)
            : "cc", "memory", "t0");
        return;
    }

    __asm__ volatile(
        "vsetvli                t0, %[nb], e16, m1, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                        \n\t"
        "vsse16.v               v0, (%[DST]), %[ds]               \n\t"
        :
        : [DST] "r"(dst), [ds] "r"(dst_stride), [nb] "r"(nb), [pad] "r"(pad_val)
        : "cc", "memory", "t0");
}

SPINE_FORCE_INLINE void _spe_pack_x8_inner1_outer1(const void *  in,
                                                   const int64_t in_size0_raw,
                                                   const int64_t in_size1_raw,
                                                   const int64_t in_stride_0,
                                                   const int64_t in_stride_1,
                                                   void *        out,
                                                   const int64_t out_stride_0,
                                                   const int64_t out_stride_1,
                                                   const int64_t mb,
                                                   const int64_t nb,
                                                   const int8_t  pad_val) {
    auto * src_base = reinterpret_cast<const int8_t *>(in);
    auto * dst_base = reinterpret_cast<int8_t *>(out);

    // po1/pi1 derives [nc, mc, nb, mb] from [M, N].
    const int64_t out_size0  = (in_size1_raw + nb - 1) / nb;
    const int64_t out_size1  = (in_size0_raw + mb - 1) / mb;
    const int64_t in_size0   = in_size0_raw;
    const int64_t in_size1   = in_size1_raw;
    const int64_t dst_stride = mb * static_cast<int64_t>(sizeof(int8_t));

    for (int64_t nc = 0; nc < out_size0; ++nc) {
        const int64_t n_base  = nc * nb;
        int64_t       valid_n = in_size1 - n_base;
        valid_n               = valid_n > nb ? nb : valid_n;
        valid_n               = valid_n > 0 ? valid_n : 0;
        auto * dst_n          = dst_base + nc * out_stride_0;
        auto * src_n          = src_base + n_base * in_stride_1;

        for (int64_t mc = 0; mc < out_size1; ++mc) {
            auto * dst_m = dst_n + mc * out_stride_1;
            for (int64_t mi = 0; mi < mb; ++mi) {
                const int64_t m_idx    = mc * mb + mi;
                const bool    load_row = m_idx < in_size0 && valid_n > 0;
                const auto *  src_row  = load_row ? src_n + m_idx * in_stride_0 : src_base;
                _spe_pack_x8_inner1_outer1_row(src_row, dst_m + mi * sizeof(int8_t), in_stride_1, dst_stride, nb,
                                               valid_n, pad_val, load_row);
            }
        }
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16_inner1_outer1(const void *  in,
                                                    const int64_t in_size0_raw,
                                                    const int64_t in_size1_raw,
                                                    const int64_t in_stride_0,
                                                    const int64_t in_stride_1,
                                                    void *        out,
                                                    const int64_t out_stride_0,
                                                    const int64_t out_stride_1,
                                                    const int64_t mb,
                                                    const int64_t nb,
                                                    const int16_t pad_val) {
    auto * src_base = reinterpret_cast<const int8_t *>(in);
    auto * dst_base = reinterpret_cast<int8_t *>(out);

    // po1/pi1 derives [nc, mc, nb, mb] from [M, N].
    const int64_t out_size0  = (in_size1_raw + nb - 1) / nb;
    const int64_t out_size1  = (in_size0_raw + mb - 1) / mb;
    const int64_t in_size0   = in_size0_raw;
    const int64_t in_size1   = in_size1_raw;
    const int64_t dst_stride = mb * static_cast<int64_t>(sizeof(int16_t));

    for (int64_t nc = 0; nc < out_size0; ++nc) {
        const int64_t n_base  = nc * nb;
        int64_t       valid_n = in_size1 - n_base;
        valid_n               = valid_n > nb ? nb : valid_n;
        valid_n               = valid_n > 0 ? valid_n : 0;
        auto * dst_n          = dst_base + nc * out_stride_0;
        auto * src_n          = src_base + n_base * in_stride_1;

        for (int64_t mc = 0; mc < out_size1; ++mc) {
            auto * dst_m = dst_n + mc * out_stride_1;
            for (int64_t mi = 0; mi < mb; ++mi) {
                const int64_t m_idx    = mc * mb + mi;
                const bool    load_row = m_idx < in_size0 && valid_n > 0;
                const auto *  src_row  = load_row ? src_n + m_idx * in_stride_0 : src_base;
                _spe_pack_x16_inner1_outer1_row(src_row, dst_m + mi * sizeof(int16_t), in_stride_1, dst_stride, nb,
                                                valid_n, pad_val, load_row);
            }
        }
    }
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner1_outer1_full(const void *  in,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc,
                                                               const int64_t nc8) {
    // Full tiles: load m16n128, transpose in registers, store eight [16,16] tiles.
    __asm__ volatile(
        "beqz                   %[nc8], END%=                      \n\t"
        "li                     t5, 0                              \n\t"

        "LOOP_NC8%=:                                               \n\t"
        "slli                   t3, t5, 7                          \n\t"
        "mul                    t3, t3, %[is1]                     \n\t"
        "add                    s9, %[SRC], t3                     \n\t"
        "slli                   t4, t5, 3                          \n\t"
        "mul                    t4, t4, %[os0]                     \n\t"
        "add                    s10, %[DST], t4                    \n\t"
        "li                     t6, 0                              \n\t"

        "LOOP_MC%=:                                                \n\t"
        "slli                   t3, t6, 4                          \n\t"
        "mul                    t3, t3, %[is0]                     \n\t"
        "add                    s1, s9, t3                         \n\t"
        "add                    s2, s1, %[is0]                     \n\t"
        "add                    s3, s2, %[is0]                     \n\t"
        "add                    s4, s3, %[is0]                     \n\t"
        "add                    s5, s4, %[is0]                     \n\t"
        "add                    s6, s5, %[is0]                     \n\t"
        "add                    s7, s6, %[is0]                     \n\t"
        "add                    s8, s7, %[is0]                     \n\t"

        "vsetvli                a0, zero, e8, m1, tu, mu           \n\t"
        "vle8.v                 v0, (s1)                           \n\t"
        "sh3add                 s1, %[is0], s1                     \n\t"
        "vle8.v                 v1, (s2)                           \n\t"
        "sh3add                 s2, %[is0], s2                     \n\t"
        "vle8.v                 v2, (s3)                           \n\t"
        "sh3add                 s3, %[is0], s3                     \n\t"
        "vle8.v                 v3, (s4)                           \n\t"
        "sh3add                 s4, %[is0], s4                     \n\t"
        "vle8.v                 v4, (s5)                           \n\t"
        "sh3add                 s5, %[is0], s5                     \n\t"
        "vle8.v                 v5, (s6)                           \n\t"
        "sh3add                 s6, %[is0], s6                     \n\t"
        "vle8.v                 v6, (s7)                           \n\t"
        "sh3add                 s7, %[is0], s7                     \n\t"
        "vle8.v                 v7, (s8)                           \n\t"
        "sh3add                 s8, %[is0], s8                     \n\t"
        "vle8.v                 v8, (s1)                           \n\t"
        "vle8.v                 v9, (s2)                           \n\t"
        "vle8.v                 v10, (s3)                          \n\t"
        "vle8.v                 v11, (s4)                          \n\t"
        "vle8.v                 v12, (s5)                          \n\t"
        "vle8.v                 v13, (s6)                          \n\t"
        "vle8.v                 v14, (s7)                          \n\t"
        "vle8.v                 v15, (s8)                          \n\t"

        "smt.vpack.vv           v16, v0, v1, 0                     \n\t"
        "smt.vpack.vv           v18, v2, v3, 0                     \n\t"
        "smt.vpack.vv           v20, v4, v5, 0                     \n\t"
        "smt.vpack.vv           v22, v6, v7, 0                     \n\t"
        "smt.vpack.vv           v24, v8, v9, 0                     \n\t"
        "smt.vpack.vv           v26, v10, v11, 0                   \n\t"
        "smt.vpack.vv           v28, v12, v13, 0                   \n\t"
        "smt.vpack.vv           v30, v14, v15, 0                   \n\t"
        "vsetvli                a0, zero, e16, m1, tu, mu          \n\t"
        "smt.vpack.vv           v0, v16, v18, 0                    \n\t"
        "smt.vpack.vv           v2, v17, v19, 0                    \n\t"
        "smt.vpack.vv           v4, v20, v22, 0                    \n\t"
        "smt.vpack.vv           v6, v21, v23, 0                    \n\t"
        "smt.vpack.vv           v8, v24, v26, 0                    \n\t"
        "smt.vpack.vv           v10, v25, v27, 0                   \n\t"
        "smt.vpack.vv           v12, v28, v30, 0                   \n\t"
        "smt.vpack.vv           v14, v29, v31, 0                   \n\t"
        "vsetvli                a0, zero, e32, m1, tu, mu          \n\t"
        "smt.vpack.vv           v16, v0, v4, 0                     \n\t"
        "smt.vpack.vv           v18, v1, v5, 0                     \n\t"
        "smt.vpack.vv           v20, v2, v6, 0                     \n\t"
        "smt.vpack.vv           v22, v3, v7, 0                     \n\t"
        "smt.vpack.vv           v24, v8, v12, 0                    \n\t"
        "smt.vpack.vv           v26, v9, v13, 0                    \n\t"
        "smt.vpack.vv           v28, v10, v14, 0                   \n\t"
        "smt.vpack.vv           v30, v11, v15, 0                   \n\t"
        "vsetvli                a0, zero, e64, m1, tu, mu          \n\t"
        "smt.vpack.vv           v0, v16, v24, 0                    \n\t"
        "smt.vpack.vv           v2, v17, v25, 0                    \n\t"
        "smt.vpack.vv           v4, v18, v26, 0                    \n\t"
        "smt.vpack.vv           v6, v19, v27, 0                    \n\t"
        "smt.vpack.vv           v8, v20, v28, 0                    \n\t"
        "smt.vpack.vv           v10, v21, v29, 0                   \n\t"
        "smt.vpack.vv           v12, v22, v30, 0                   \n\t"
        "smt.vpack.vv           v14, v23, v31, 0                   \n\t"

        "mul                    t4, t6, %[os1]                     \n\t"
        "add                    a1, s10, t4                        \n\t"
        "vsetvli                a0, zero, e8, m2, tu, mu           \n\t"
        "vse8.v                 v0, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v2, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v4, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v6, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v8, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v10, (a1)                          \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v12, (a1)                          \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v14, (a1)                          \n\t"

        "addi                   t6, t6, 1                          \n\t"
        "blt                    t6, %[mc], LOOP_MC%=               \n\t"
        "addi                   t5, t5, 1                          \n\t"
        "blt                    t5, %[nc8], LOOP_NC8%=             \n\t"

        "END%=:                                                    \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [is0] "r"(in_stride_0), [is1] "r"(in_stride_1), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [mc] "r"(mc), [nc8] "r"(nc8)
        : "cc", "memory", "t3", "t4", "t5", "t6", "a0", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
          "s10");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner1_outer1_tail(const void *  in,
                                                               const int64_t in_size0,
                                                               const int64_t in_size1,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc_begin,
                                                               const int64_t mc_end,
                                                               const int64_t nc_begin,
                                                               const int64_t nc_end,
                                                               const int8_t  pad_val) {
    auto * src_base = reinterpret_cast<const int8_t *>(in);
    auto * dst_base = reinterpret_cast<int8_t *>(out);
    // Tail tiles: handle remaining columns/rows with masking.
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const int64_t n_base  = nc * 16;
        int64_t       valid_n = in_size1 - n_base;
        valid_n               = valid_n > 16 ? 16 : valid_n;
        valid_n               = valid_n > 0 ? valid_n : 0;

        auto * dst_n = dst_base + nc * out_stride_0;

        for (int64_t mc = mc_begin; mc < mc_end; ++mc) {
            auto * dst_m = dst_n + mc * out_stride_1;
            for (int64_t mi = 0; mi < 16; ++mi) {
                const int64_t m_idx    = mc * 16 + mi;
                const bool    load_row = m_idx < in_size0 && valid_n > 0;
                const auto *  src_row  = load_row ? src_base + m_idx * in_stride_0 + n_base * in_stride_1 : src_base;
                _spe_pack_x8_inner1_outer1_row(src_row, dst_m + mi, in_stride_1, 16, 16, valid_n, pad_val, load_row);
            }
        }
    }
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner1_outer1(const void *  in,
                                                          const int64_t in_size0,
                                                          const int64_t in_size1,
                                                          const int64_t in_stride_0,
                                                          const int64_t in_stride_1,
                                                          void *        out,
                                                          const int64_t out_stride_0,
                                                          const int64_t out_stride_1,
                                                          const int64_t nc,
                                                          const int64_t mc,
                                                          const int8_t  pad_val) {
    const int64_t mc_full  = in_size0 / 16;
    const int64_t nc8_full = in_size1 / 128;
    const int64_t nc_fast  = nc8_full * 8;

    if (mc_full > 0 && nc8_full > 0) {
        _spe_pack_x8_m16n16_inner1_outer1_full(in, in_stride_0, in_stride_1, out, out_stride_0, out_stride_1, mc_full,
                                               nc8_full);
    }
    if (nc_fast < nc) {
        _spe_pack_x8_m16n16_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, 0, mc, nc_fast, nc, pad_val);
    }
    if (mc_full < mc && nc_fast > 0) {
        _spe_pack_x8_m16n16_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, mc_full, mc, 0, nc_fast, pad_val);
    }
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n32_inner1_outer1_full(const void *  in,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc,
                                                               const int64_t nc4) {
    __asm__ volatile(
        "beqz                   %[nc4], END%=                      \n\t"
        "li                     t5, 0                              \n\t"

        "LOOP_NC4%=:                                               \n\t"
        "slli                   t3, t5, 7                          \n\t"
        "mul                    t3, t3, %[is1]                     \n\t"
        "add                    s9, %[SRC], t3                     \n\t"
        "slli                   t4, t5, 2                          \n\t"
        "mul                    t4, t4, %[os0]                     \n\t"
        "add                    s10, %[DST], t4                    \n\t"
        "li                     t6, 0                              \n\t"

        "LOOP_MC%=:                                                \n\t"
        "slli                   t3, t6, 4                          \n\t"
        "mul                    t3, t3, %[is0]                     \n\t"
        "add                    s1, s9, t3                         \n\t"
        "add                    s2, s1, %[is0]                     \n\t"
        "add                    s3, s2, %[is0]                     \n\t"
        "add                    s4, s3, %[is0]                     \n\t"
        "add                    s5, s4, %[is0]                     \n\t"
        "add                    s6, s5, %[is0]                     \n\t"
        "add                    s7, s6, %[is0]                     \n\t"
        "add                    s8, s7, %[is0]                     \n\t"

        "vsetvli                a0, zero, e8, m1, tu, mu           \n\t"
        "vle8.v                 v0, (s1)                           \n\t"
        "sh3add                 s1, %[is0], s1                     \n\t"
        "vle8.v                 v1, (s2)                           \n\t"
        "sh3add                 s2, %[is0], s2                     \n\t"
        "vle8.v                 v2, (s3)                           \n\t"
        "sh3add                 s3, %[is0], s3                     \n\t"
        "vle8.v                 v3, (s4)                           \n\t"
        "sh3add                 s4, %[is0], s4                     \n\t"
        "vle8.v                 v4, (s5)                           \n\t"
        "sh3add                 s5, %[is0], s5                     \n\t"
        "vle8.v                 v5, (s6)                           \n\t"
        "sh3add                 s6, %[is0], s6                     \n\t"
        "vle8.v                 v6, (s7)                           \n\t"
        "sh3add                 s7, %[is0], s7                     \n\t"
        "vle8.v                 v7, (s8)                           \n\t"
        "sh3add                 s8, %[is0], s8                     \n\t"
        "vle8.v                 v8, (s1)                           \n\t"
        "vle8.v                 v9, (s2)                           \n\t"
        "vle8.v                 v10, (s3)                          \n\t"
        "vle8.v                 v11, (s4)                          \n\t"
        "vle8.v                 v12, (s5)                          \n\t"
        "vle8.v                 v13, (s6)                          \n\t"
        "vle8.v                 v14, (s7)                          \n\t"
        "vle8.v                 v15, (s8)                          \n\t"

        "smt.vpack.vv           v16, v0, v1, 0                     \n\t"
        "smt.vpack.vv           v18, v2, v3, 0                     \n\t"
        "smt.vpack.vv           v20, v4, v5, 0                     \n\t"
        "smt.vpack.vv           v22, v6, v7, 0                     \n\t"
        "smt.vpack.vv           v24, v8, v9, 0                     \n\t"
        "smt.vpack.vv           v26, v10, v11, 0                   \n\t"
        "smt.vpack.vv           v28, v12, v13, 0                   \n\t"
        "smt.vpack.vv           v30, v14, v15, 0                   \n\t"
        "vsetvli                a0, zero, e16, m1, tu, mu          \n\t"
        "smt.vpack.vv           v0, v16, v18, 0                    \n\t"
        "smt.vpack.vv           v2, v17, v19, 0                    \n\t"
        "smt.vpack.vv           v4, v20, v22, 0                    \n\t"
        "smt.vpack.vv           v6, v21, v23, 0                    \n\t"
        "smt.vpack.vv           v8, v24, v26, 0                    \n\t"
        "smt.vpack.vv           v10, v25, v27, 0                   \n\t"
        "smt.vpack.vv           v12, v28, v30, 0                   \n\t"
        "smt.vpack.vv           v14, v29, v31, 0                   \n\t"
        "vsetvli                a0, zero, e32, m1, tu, mu          \n\t"
        "smt.vpack.vv           v16, v0, v4, 0                     \n\t"
        "smt.vpack.vv           v18, v1, v5, 0                     \n\t"
        "smt.vpack.vv           v20, v2, v6, 0                     \n\t"
        "smt.vpack.vv           v22, v3, v7, 0                     \n\t"
        "smt.vpack.vv           v24, v8, v12, 0                    \n\t"
        "smt.vpack.vv           v26, v9, v13, 0                    \n\t"
        "smt.vpack.vv           v28, v10, v14, 0                   \n\t"
        "smt.vpack.vv           v30, v11, v15, 0                   \n\t"
        "vsetvli                a0, zero, e64, m1, tu, mu          \n\t"
        "smt.vpack.vv           v0, v16, v24, 0                    \n\t"
        "smt.vpack.vv           v2, v17, v25, 0                    \n\t"
        "smt.vpack.vv           v4, v18, v26, 0                    \n\t"
        "smt.vpack.vv           v6, v19, v27, 0                    \n\t"
        "smt.vpack.vv           v8, v20, v28, 0                    \n\t"
        "smt.vpack.vv           v10, v21, v29, 0                   \n\t"
        "smt.vpack.vv           v12, v22, v30, 0                   \n\t"
        "smt.vpack.vv           v14, v23, v31, 0                   \n\t"

        "mul                    t4, t6, %[os1]                     \n\t"
        "add                    a1, s10, t4                        \n\t"
        "vsetvli                a0, zero, e8, m4, tu, mu           \n\t"
        "vse8.v                 v0, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v4, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v8, (a1)                           \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v12, (a1)                          \n\t"

        "addi                   t6, t6, 1                          \n\t"
        "blt                    t6, %[mc], LOOP_MC%=               \n\t"
        "addi                   t5, t5, 1                          \n\t"
        "blt                    t5, %[nc4], LOOP_NC4%=             \n\t"

        "END%=:                                                    \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [is0] "r"(in_stride_0), [is1] "r"(in_stride_1), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [mc] "r"(mc), [nc4] "r"(nc4)
        : "cc", "memory", "t3", "t4", "t5", "t6", "a0", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
          "s10");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n32_inner1_outer1_tail(const void *  in,
                                                               const int64_t in_size0,
                                                               const int64_t in_size1,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc_begin,
                                                               const int64_t mc_end,
                                                               const int64_t nc_begin,
                                                               const int64_t nc_end,
                                                               const int8_t  pad_val) {
    auto * src_base = reinterpret_cast<const int8_t *>(in);
    auto * dst_base = reinterpret_cast<int8_t *>(out);

    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const int64_t n_base  = nc * 32;
        int64_t       valid_n = in_size1 - n_base;
        valid_n               = valid_n > 32 ? 32 : valid_n;
        valid_n               = valid_n > 0 ? valid_n : 0;

        auto * dst_n = dst_base + nc * out_stride_0;

        for (int64_t mc = mc_begin; mc < mc_end; ++mc) {
            auto * dst_m = dst_n + mc * out_stride_1;
            for (int64_t mi = 0; mi < 16; ++mi) {
                const int64_t m_idx    = mc * 16 + mi;
                const bool    load_row = m_idx < in_size0 && valid_n > 0;
                const auto *  src_row  = load_row ? src_base + m_idx * in_stride_0 + n_base * in_stride_1 : src_base;
                _spe_pack_x8_inner1_outer1_row(src_row, dst_m + mi, in_stride_1, 16, 32, valid_n, pad_val, load_row);
            }
        }
    }
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n32_inner1_outer1(const void *  in,
                                                          const int64_t in_size0,
                                                          const int64_t in_size1,
                                                          const int64_t in_stride_0,
                                                          const int64_t in_stride_1,
                                                          void *        out,
                                                          const int64_t out_stride_0,
                                                          const int64_t out_stride_1,
                                                          const int64_t nc,
                                                          const int64_t mc,
                                                          const int8_t  pad_val) {
    const int64_t mc_full  = in_size0 / 16;
    const int64_t nc4_full = in_size1 / 128;
    const int64_t nc_fast  = nc4_full * 4;

    if (mc_full > 0 && nc4_full > 0) {
        _spe_pack_x8_m16n32_inner1_outer1_full(in, in_stride_0, in_stride_1, out, out_stride_0, out_stride_1, mc_full,
                                               nc4_full);
    }
    if (nc_fast < nc) {
        _spe_pack_x8_m16n32_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, 0, mc, nc_fast, nc, pad_val);
    }
    if (mc_full < mc && nc_fast > 0) {
        _spe_pack_x8_m16n32_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, mc_full, mc, 0, nc_fast, pad_val);
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16_m8n16_inner1_outer1_full(const void *  in,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc,
                                                               const int64_t nc4) {
    // Full tiles: load m8n64 as bytes, transpose in registers, store four [16,8] tiles.
    __asm__ volatile(
        "beqz                   %[nc4], END%=                      \n\t"
        "beqz                   %[mc], END%=                       \n\t"
        "li                     t5, 0                              \n\t"

        "LOOP_NC4%=:                                               \n\t"
        "slli                   t3, t5, 6                          \n\t"
        "mul                    t3, t3, %[is1]                     \n\t"
        "add                    s9, %[SRC], t3                     \n\t"
        "slli                   t4, t5, 2                          \n\t"
        "mul                    t4, t4, %[os0]                     \n\t"
        "add                    s10, %[DST], t4                    \n\t"
        "li                     t6, 0                              \n\t"

        "LOOP_MC%=:                                                \n\t"
        "slli                   t3, t6, 3                          \n\t"
        "mul                    t3, t3, %[is0]                     \n\t"
        "add                    s1, s9, t3                         \n\t"
        "add                    s2, s1, %[is0]                     \n\t"
        "add                    s3, s2, %[is0]                     \n\t"
        "add                    s4, s3, %[is0]                     \n\t"
        "add                    s5, s4, %[is0]                     \n\t"
        "add                    s6, s5, %[is0]                     \n\t"
        "add                    s7, s6, %[is0]                     \n\t"
        "add                    s8, s7, %[is0]                     \n\t"

        "vsetvli                a0, zero, e16, m1, tu, mu          \n\t"
        "vle16.v                v0, (s1)                           \n\t"
        "vle16.v                v1, (s2)                           \n\t"
        "vle16.v                v2, (s3)                           \n\t"
        "vle16.v                v3, (s4)                           \n\t"
        "vle16.v                v4, (s5)                           \n\t"
        "vle16.v                v5, (s6)                           \n\t"
        "vle16.v                v6, (s7)                           \n\t"
        "vle16.v                v7, (s8)                           \n\t"

        "smt.vpack.vv           v16, v0, v1, 0                     \n\t"
        "smt.vpack.vv           v18, v2, v3, 0                     \n\t"
        "smt.vpack.vv           v20, v4, v5, 0                     \n\t"
        "smt.vpack.vv           v22, v6, v7, 0                     \n\t"
        "vsetvli                a0, zero, e32, m1, tu, mu          \n\t"
        "smt.vpack.vv           v0, v16, v18, 0                    \n\t"
        "smt.vpack.vv           v2, v17, v19, 0                    \n\t"
        "smt.vpack.vv           v4, v20, v22, 0                    \n\t"
        "smt.vpack.vv           v6, v21, v23, 0                    \n\t"
        "vsetvli                a0, zero, e64, m1, tu, mu          \n\t"
        "smt.vpack.vv           v16, v0, v4, 0                     \n\t"
        "smt.vpack.vv           v18, v1, v5, 0                     \n\t"
        "smt.vpack.vv           v20, v2, v6, 0                     \n\t"
        "smt.vpack.vv           v22, v3, v7, 0                     \n\t"

        "mul                    t4, t6, %[os1]                     \n\t"
        "add                    a1, s10, t4                        \n\t"
        "vsetvli                a0, zero, e8, m1, tu, mu           \n\t"
        "vse8.v                 v16, (a1)                          \n\t"
        "addi                   a2, a1, 128                        \n\t"
        "vse8.v                 v17, (a2)                          \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v18, (a1)                          \n\t"
        "addi                   a2, a1, 128                        \n\t"
        "vse8.v                 v19, (a2)                          \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v20, (a1)                          \n\t"
        "addi                   a2, a1, 128                        \n\t"
        "vse8.v                 v21, (a2)                          \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v22, (a1)                          \n\t"
        "addi                   a2, a1, 128                        \n\t"
        "vse8.v                 v23, (a2)                          \n\t"

        "addi                   t6, t6, 1                          \n\t"
        "blt                    t6, %[mc], LOOP_MC%=               \n\t"
        "addi                   t5, t5, 1                          \n\t"
        "blt                    t5, %[nc4], LOOP_NC4%=             \n\t"

        "END%=:                                                    \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [is0] "r"(in_stride_0), [is1] "r"(in_stride_1), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [mc] "r"(mc), [nc4] "r"(nc4)
        : "cc", "memory", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          "s9", "s10");
}

SPINE_FORCE_INLINE void _spe_pack_x16_m8n16_inner1_outer1_tail(const void *  in,
                                                               const int64_t in_size0,
                                                               const int64_t in_size1,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc_begin,
                                                               const int64_t mc_end,
                                                               const int64_t nc_begin,
                                                               const int64_t nc_end,
                                                               const int16_t pad_val) {
    auto * src_base = reinterpret_cast<const int8_t *>(in);
    auto * dst_base = reinterpret_cast<int8_t *>(out);

    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const int64_t n_base  = nc * 16;
        int64_t       valid_n = in_size1 - n_base;
        valid_n               = valid_n > 16 ? 16 : valid_n;
        valid_n               = valid_n > 0 ? valid_n : 0;

        auto * dst_n = dst_base + nc * out_stride_0;

        for (int64_t mc = mc_begin; mc < mc_end; ++mc) {
            auto * dst_m = dst_n + mc * out_stride_1;
            for (int64_t mi = 0; mi < 8; ++mi) {
                const int64_t m_idx    = mc * 8 + mi;
                const bool    load_row = m_idx < in_size0 && valid_n > 0;
                const auto *  src_row  = load_row ? src_base + m_idx * in_stride_0 + n_base * in_stride_1 : src_base;
                _spe_pack_x16_inner1_outer1_row(src_row, dst_m + mi * sizeof(int16_t), in_stride_1,
                                                8 * static_cast<int64_t>(sizeof(int16_t)), 16, valid_n, pad_val,
                                                load_row);
            }
        }
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16_m8n16_inner1_outer1(const void *  in,
                                                          const int64_t in_size0,
                                                          const int64_t in_size1,
                                                          const int64_t in_stride_0,
                                                          const int64_t in_stride_1,
                                                          void *        out,
                                                          const int64_t out_stride_0,
                                                          const int64_t out_stride_1,
                                                          const int64_t nc,
                                                          const int64_t mc,
                                                          const int16_t pad_val) {
    const int64_t mc_full  = in_size0 / 8;
    const int64_t nc4_full = in_size1 / 64;
    const int64_t nc_fast  = nc4_full * 4;

    if (mc_full > 0 && nc4_full > 0) {
        _spe_pack_x16_m8n16_inner1_outer1_full(in, in_stride_0, in_stride_1, out, out_stride_0, out_stride_1, mc_full,
                                               nc4_full);
    }
    if (nc_fast < nc) {
        _spe_pack_x16_m8n16_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, 0, mc, nc_fast, nc, pad_val);
    }
    if (mc_full < mc && nc_fast > 0) {
        _spe_pack_x16_m8n16_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, mc_full, mc, 0, nc_fast, pad_val);
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16_m8n32_inner1_outer1_full(const void *  in,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc,
                                                               const int64_t nc2) {
    // Full tiles: load m8n64 as bytes, transpose in registers, store two [32,8] tiles.
    __asm__ volatile(
        "beqz                   %[nc2], END%=                      \n\t"
        "beqz                   %[mc], END%=                       \n\t"
        "li                     t5, 0                              \n\t"

        "LOOP_NC2%=:                                               \n\t"
        "slli                   t3, t5, 6                          \n\t"
        "mul                    t3, t3, %[is1]                     \n\t"
        "add                    s9, %[SRC], t3                     \n\t"
        "slli                   t4, t5, 1                          \n\t"
        "mul                    t4, t4, %[os0]                     \n\t"
        "add                    s10, %[DST], t4                    \n\t"
        "li                     t6, 0                              \n\t"

        "LOOP_MC%=:                                                \n\t"
        "slli                   t3, t6, 3                          \n\t"
        "mul                    t3, t3, %[is0]                     \n\t"
        "add                    s1, s9, t3                         \n\t"
        "add                    s2, s1, %[is0]                     \n\t"
        "add                    s3, s2, %[is0]                     \n\t"
        "add                    s4, s3, %[is0]                     \n\t"
        "add                    s5, s4, %[is0]                     \n\t"
        "add                    s6, s5, %[is0]                     \n\t"
        "add                    s7, s6, %[is0]                     \n\t"
        "add                    s8, s7, %[is0]                     \n\t"

        "vsetvli                a0, zero, e16, m1, tu, mu          \n\t"
        "vle16.v                v0, (s1)                           \n\t"
        "vle16.v                v1, (s2)                           \n\t"
        "vle16.v                v2, (s3)                           \n\t"
        "vle16.v                v3, (s4)                           \n\t"
        "vle16.v                v4, (s5)                           \n\t"
        "vle16.v                v5, (s6)                           \n\t"
        "vle16.v                v6, (s7)                           \n\t"
        "vle16.v                v7, (s8)                           \n\t"

        "smt.vpack.vv           v16, v0, v1, 0                     \n\t"
        "smt.vpack.vv           v18, v2, v3, 0                     \n\t"
        "smt.vpack.vv           v20, v4, v5, 0                     \n\t"
        "smt.vpack.vv           v22, v6, v7, 0                     \n\t"
        "vsetvli                a0, zero, e32, m1, tu, mu          \n\t"
        "smt.vpack.vv           v0, v16, v18, 0                    \n\t"
        "smt.vpack.vv           v2, v17, v19, 0                    \n\t"
        "smt.vpack.vv           v4, v20, v22, 0                    \n\t"
        "smt.vpack.vv           v6, v21, v23, 0                    \n\t"
        "vsetvli                a0, zero, e64, m1, tu, mu          \n\t"
        "smt.vpack.vv           v16, v0, v4, 0                     \n\t"
        "smt.vpack.vv           v18, v1, v5, 0                     \n\t"
        "smt.vpack.vv           v20, v2, v6, 0                     \n\t"
        "smt.vpack.vv           v22, v3, v7, 0                     \n\t"

        "mul                    t4, t6, %[os1]                     \n\t"
        "add                    a1, s10, t4                        \n\t"
        "vsetvli                a0, zero, e8, m1, tu, mu           \n\t"
        "vse8.v                 v16, (a1)                          \n\t"
        "addi                   a2, a1, 128                        \n\t"
        "vse8.v                 v17, (a2)                          \n\t"
        "addi                   a2, a2, 128                        \n\t"
        "vse8.v                 v18, (a2)                          \n\t"
        "addi                   a2, a2, 128                        \n\t"
        "vse8.v                 v19, (a2)                          \n\t"
        "add                    a1, a1, %[os0]                     \n\t"
        "vse8.v                 v20, (a1)                          \n\t"
        "addi                   a2, a1, 128                        \n\t"
        "vse8.v                 v21, (a2)                          \n\t"
        "addi                   a2, a2, 128                        \n\t"
        "vse8.v                 v22, (a2)                          \n\t"
        "addi                   a2, a2, 128                        \n\t"
        "vse8.v                 v23, (a2)                          \n\t"

        "addi                   t6, t6, 1                          \n\t"
        "blt                    t6, %[mc], LOOP_MC%=               \n\t"
        "addi                   t5, t5, 1                          \n\t"
        "blt                    t5, %[nc2], LOOP_NC2%=             \n\t"

        "END%=:                                                    \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [is0] "r"(in_stride_0), [is1] "r"(in_stride_1), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [mc] "r"(mc), [nc2] "r"(nc2)
        : "cc", "memory", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          "s9", "s10");
}

SPINE_FORCE_INLINE void _spe_pack_x16_m8n32_inner1_outer1_tail(const void *  in,
                                                               const int64_t in_size0,
                                                               const int64_t in_size1,
                                                               const int64_t in_stride_0,
                                                               const int64_t in_stride_1,
                                                               void *        out,
                                                               const int64_t out_stride_0,
                                                               const int64_t out_stride_1,
                                                               const int64_t mc_begin,
                                                               const int64_t mc_end,
                                                               const int64_t nc_begin,
                                                               const int64_t nc_end,
                                                               const int16_t pad_val) {
    auto * src_base = reinterpret_cast<const int8_t *>(in);
    auto * dst_base = reinterpret_cast<int8_t *>(out);

    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const int64_t n_base  = nc * 32;
        int64_t       valid_n = in_size1 - n_base;
        valid_n               = valid_n > 32 ? 32 : valid_n;
        valid_n               = valid_n > 0 ? valid_n : 0;

        auto * dst_n = dst_base + nc * out_stride_0;

        for (int64_t mc = mc_begin; mc < mc_end; ++mc) {
            auto * dst_m = dst_n + mc * out_stride_1;
            for (int64_t mi = 0; mi < 8; ++mi) {
                const int64_t m_idx    = mc * 8 + mi;
                const bool    load_row = m_idx < in_size0 && valid_n > 0;
                const auto *  src_row  = load_row ? src_base + m_idx * in_stride_0 + n_base * in_stride_1 : src_base;
                _spe_pack_x16_inner1_outer1_row(src_row, dst_m + mi * sizeof(int16_t), in_stride_1,
                                                8 * static_cast<int64_t>(sizeof(int16_t)), 32, valid_n, pad_val,
                                                load_row);
            }
        }
    }
}

SPINE_FORCE_INLINE void _spe_pack_x16_m8n32_inner1_outer1(const void *  in,
                                                          const int64_t in_size0,
                                                          const int64_t in_size1,
                                                          const int64_t in_stride_0,
                                                          const int64_t in_stride_1,
                                                          void *        out,
                                                          const int64_t out_stride_0,
                                                          const int64_t out_stride_1,
                                                          const int64_t nc,
                                                          const int64_t mc,
                                                          const int16_t pad_val) {
    const int64_t mc_full  = in_size0 / 8;
    const int64_t nc2_full = in_size1 / 64;
    const int64_t nc_fast  = nc2_full * 2;

    if (mc_full > 0 && nc2_full > 0) {
        _spe_pack_x16_m8n32_inner1_outer1_full(in, in_stride_0, in_stride_1, out, out_stride_0, out_stride_1, mc_full,
                                               nc2_full);
    }
    if (nc_fast < nc) {
        _spe_pack_x16_m8n32_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, 0, mc, nc_fast, nc, pad_val);
    }
    if (mc_full < mc && nc_fast > 0) {
        _spe_pack_x16_m8n32_inner1_outer1_tail(in, in_size0, in_size1, in_stride_0, in_stride_1, out, out_stride_0,
                                               out_stride_1, mc_full, mc, 0, nc_fast, pad_val);
    }
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_fastpath(const int8_t * src,
                                                                   int8_t *       dst,
                                                                   int64_t        in_size0,
                                                                   int8_t         pad_val) {
    __asm__ volatile(
        "addi                   s1, %[dst], 0                   \n\t"
        "addi                   s2, %[dst], 128                 \n\t"
        "addi                   s3, %[dst], 128*2               \n\t"
        "addi                   s4, %[dst], 128*3               \n\t"
        "addi                   a1, %[src], 0                   \n\t"
        "srli                   t2, %[is0], 4                   \n\t"
        "beqz                   t2, TAIL%=                      \n\t"

        "LOOP%=:                                                \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vle8.v                 v0, (a1)                        \n\t"
        "add                    a1, a1, t0                      \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "smt.vupack.vv          v4, v0, v1, 1                   \n\t"
        "smt.vupack.vv          v6, v2, v3, 1                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "vse8.v                 v4, (s1)                        \n\t"
        "sh2add                 s1, t0, s1                      \n\t"
        "vse8.v                 v6, (s2)                        \n\t"
        "sh2add                 s2, t0, s2                      \n\t"
        "vse8.v                 v5, (s3)                        \n\t"
        "sh2add                 s3, t0, s3                      \n\t"
        "vse8.v                 v7, (s4)                        \n\t"
        "sh2add                 s4, t0, s4                      \n\t"
        "bnez                   t2, LOOP%=                      \n\t"

        "TAIL%=:                                                \n\t"
        "andi                   t2, %[is0], 15                  \n\t"
        "beqz                   t2, END%=                       \n\t"
        "slli                   t2, t2, 5                       \n\t"
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m4, tu, mu          \n\t"
        "vle8.v                 v0, (a1)                        \n\t"
        "add                    a1, a1, t0                      \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "smt.vupack.vv          v4, v0, v1, 1                   \n\t"
        "smt.vupack.vv          v6, v2, v3, 1                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "vse8.v                 v4, (s1)                        \n\t"
        "vse8.v                 v6, (s2)                        \n\t"
        "vse8.v                 v5, (s3)                        \n\t"
        "vse8.v                 v7, (s4)                        \n\t"

        "END%=:                                                 \n\t"

        : [src] "+r"(src), [dst] "+r"(dst)
        : [is0] "r"(in_size0), [pad] "r"(pad_val)
        : "cc", "t2", "s1", "s2", "s3", "s4", "a1");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p0(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int8_t  pad_val,
                                                             const int64_t mcount) {
    int64_t mc   = mcount;
    int64_t osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   s1, %[SRC], 0                   \n\t"
        "add                    s2, s1, %[is0]                  \n\t"
        "add                    s3, s2, %[is0]                  \n\t"
        "add                    s4, s3, %[is0]                  \n\t"
        "add                    s5, s4, %[is0]                  \n\t"
        "add                    s6, s5, %[is0]                  \n\t"
        "add                    s7, s6, %[is0]                  \n\t"
        "add                    s8, s7, %[is0]                  \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 8*16                \n\t"
        "srli                   t2, %[isz1], 7                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "slli                   t0, %[is0], 3                   \n\t"
        "addi                   t0, t0, -128                    \n\t"

        "LOOP_NC%=:                                             \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 127                \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 15                      \n\t"
        "srli                   t2, t2, 4                       \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vsetvli                t0, zero, e8, m2, tu, mu        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1),
          [pad] "r"((int16_t) pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

// Pack 16-row partial block (0 <= mb_valid <= 16) into [nc, 16, 16] (or half of
// [nc, 32, 16]) using full 128B VLEN (8 N-blocks per iteration). Padding rows
// are initialized from scalar pad_val and never read memory beyond mb_valid.
SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p1(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size,
                                                             const int64_t out_stride_1,
                                                             const int8_t  pad_val,
                                                             const int64_t mb_valid) {
    __asm__ volatile(
        "mv                     a1, %[DST]                      \n\t"
        "mv                     t1, %[osz1]                     \n\t"
        "beqz                   %[rows], PADDING_NC%=           \n\t"
        "addi                   a2, %[DST], 8*16                \n\t"
        "srli                   t2, %[isz1], 7                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"

        "LOOP_NC%=:                                             \n\t"
        // A full 16-row half overwrites every lane; partial halves retain scalar padding.
        "li                     t0, 16                          \n\t"
        "beq                    %[rows], t0, LOAD_NC%=          \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "LOAD_NC%=:                                             \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[rows]                     \n\t"
        "vle8.v                 v0, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v1, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v2, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v3, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v4, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v5, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v6, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v7, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v8, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v9, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v10, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v11, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v12, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v13, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v14, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v15, (t3)                       \n\t"
        "PACK_NC%=:                                             \n\t"
        "addi                   %[SRC], %[SRC], 128             \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 127                \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 15                      \n\t"
        "srli                   t2, t2, 4                       \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[rows]                     \n\t"
        "vle8.v                 v0, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v1, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v2, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v3, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v4, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v5, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v6, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v7, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v8, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v9, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v10, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v11, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v12, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v13, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v14, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle8.v                 v15, (t3)                       \n\t"
        "PACK_TAIL_NC%=:                                        \n\t"

        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m2, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        : [SRC] "+&r"(in)
        : [DST] "r"(out), [isz1] "r"(in_size), [is0] "r"(in_stride), [osz1] "r"(out_size), [os1] "r"(out_stride_1),
          [pad] "r"((int16_t) pad_val), [rows] "r"(mb_valid)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m16n16_inner0_outer0_p2(const void *  in,
                                                             const int64_t in_size0,
                                                             const int64_t in_size1,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int8_t  pad_val,
                                                             const int64_t mcount) {
    int64_t mc   = mcount;
    auto    osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e8, m2, tu, mu        \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   t2, %[osz1],  0                 \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "LOOP_NC%=:                                             \n\t"
        "vse8.v                 v24, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m32n16_inner0_outer0_p0(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int8_t  pad_val,
                                                             const int64_t mcount) {
    int64_t osz0 = out_size0;
    int64_t mc   = mcount;
    __asm__ volatile(
        "LOOP_MC%=:                                             \n\t"
        "addi                   s1, %[SRC], 0                   \n\t"
        "add                    s2, s1, %[is0]                  \n\t"
        "add                    s3, s2, %[is0]                  \n\t"
        "add                    s4, s3, %[is0]                  \n\t"
        "add                    s5, s4, %[is0]                  \n\t"
        "add                    s6, s5, %[is0]                  \n\t"
        "add                    s7, s6, %[is0]                  \n\t"
        "add                    s8, s7, %[is0]                  \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 8*16                \n\t"
        "addi                   a3, %[DST], 8*16*2              \n\t"
        "addi                   a4, %[DST], 8*16*3              \n\t"
        "srli                   t2, %[isz1], 7                  \n\t"
        "addi                   t1, %[isz1], 15                 \n\t"
        "srli                   t1, t1, 4                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"
        "slli                   t0, %[is0], 4                   \n\t"
        "sh3add                 t0, %[is0], t0                  \n\t"
        "addi                   t0, t0, -128                    \n\t"

        "LOOP_NC%=:                                             \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v24, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse8.v                 v17, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v25, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse8.v                 v18, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v26, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse8.v                 v19, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v27, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse8.v                 v20, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v28, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse8.v                 v21, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v29, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse8.v                 v22, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v30, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse8.v                 v23, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v31, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 127                \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 15                      \n\t"
        "srli                   t2, t2, 4                       \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse8.v                 v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse8.v                 v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse8.v                 v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse8.v                 v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse8.v                 v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse8.v                 v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse8.v                 v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse8.v                 v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"

        "TAIL_NC_P2%=:                                          \n\t"
        "vsetvli                t0, zero, e8, m8, tu, mu        \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "andi                   t2, %[isz1], 127                \n\t"
        "vsetvli                t0, t2, e8, m1, tu, mu          \n\t"
        "addi                   t2, t2, 15                      \n\t"
        "srli                   t2, t2, 4                       \n\t"
        "vle8.v                 v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle8.v                 v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle8.v                 v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle8.v                 v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle8.v                 v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle8.v                 v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle8.v                 v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle8.v                 v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle8.v                 v8, (s1)                        \n\t"
        "vle8.v                 v9, (s2)                        \n\t"
        "vle8.v                 v10, (s3)                       \n\t"
        "vle8.v                 v11, (s4)                       \n\t"
        "vle8.v                 v12, (s5)                       \n\t"
        "vle8.v                 v13, (s6)                       \n\t"
        "vle8.v                 v14, (s7)                       \n\t"
        "vle8.v                 v15, (s8)                       \n\t"
        "vsetvli                t0, zero, e8, m1, tu, mu        \n\t"

        PACK_X16_M16N8

        "vse8.v                 v16, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v24, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v17, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v25, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v18, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v26, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v19, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v27, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v20, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v28, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v21, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v29, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v22, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v30, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse8.v                 v23, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse8.v                 v31, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse8.v                 v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1),
          [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
          "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x8_m32n16_inner0_outer0_p2(const void *  in,
                                                             const int64_t in_size0,
                                                             const int64_t in_size1,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int8_t  pad_val,
                                                             const int64_t mcount) {
    int64_t mc   = mcount;
    auto    osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e8, m4, tu, mu        \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   t2, %[osz1],  0                 \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "LOOP_NC%=:                                             \n\t"
        "vse8.v                 v24, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

// x16
SPINE_FORCE_INLINE void _spe_pack_x16_m16n8_inner0_outer0_p0(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int16_t pad_val,
                                                             const int64_t mcount) {
    int64_t mc   = mcount;
    int64_t osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"

        "LOOP_MC%=:                                             \n\t"
        "addi                   s1, %[SRC], 0                   \n\t"
        "add                    s2, s1, %[is0]                  \n\t"
        "add                    s3, s2, %[is0]                  \n\t"
        "add                    s4, s3, %[is0]                  \n\t"
        "add                    s5, s4, %[is0]                  \n\t"
        "add                    s6, s5, %[is0]                  \n\t"
        "add                    s7, s6, %[is0]                  \n\t"
        "add                    s8, s7, %[is0]                  \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 8*8*2               \n\t"
        "srli                   t2, %[isz1], 6                  \n\t"
        "addi                   t1, %[isz1], 7                  \n\t"
        "srli                   t1, t1, 3                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"
        "slli                   t0, %[is0], 3                   \n\t"
        "addi                   t0, t0, -128                    \n\t"

        "LOOP_NC%=:                                             \n\t"
        "vle16.v                v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle16.v                v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle16.v                v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle16.v                v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle16.v                v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle16.v                v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle16.v                v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle16.v                v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle16.v                v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 63                 \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu         \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"
        "vle16.v                v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle16.v                v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle16.v                v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle16.v                v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle16.v                v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle16.v                v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle16.v                v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle16.v                v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle16.v                v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vsetvli                t0, zero, e16, m2, tu, mu       \n\t"
        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1),
          [pad] "r"((int16_t) pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

// Requires 0 < mb_valid < 16; output N tiles are contiguous.
SPINE_FORCE_INLINE void _spe_pack_x16_m16n8_inner0_outer0_p1(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size,
                                                             const int16_t pad_val,
                                                             const int64_t mb_valid) {
    __asm__ volatile(
        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 8*8*2               \n\t"
        "srli                   t2, %[isz1], 6                  \n\t"
        "addi                   t1, %[isz1], 7                  \n\t"
        "srli                   t1, t1, 3                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"

        "LOOP_NC%=:                                             \n\t"
        // PACK overwrites the row registers, so refill them for every N block.
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[rows]                     \n\t"
        "vle16.v                v0, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v1, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v2, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v3, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v4, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v5, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v6, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v7, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v8, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v9, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v10, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v11, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v12, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v13, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v14, (t3)                       \n\t"
        "PACK_NC%=:                                             \n\t"
        "addi                   %[SRC], %[SRC], 128             \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 63                 \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu         \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[rows]                     \n\t"
        "vle16.v                v0, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v1, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v2, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v3, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v4, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v5, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v6, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v7, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v8, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v9, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v10, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v11, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v12, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v13, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v14, (t3)                       \n\t"
        "PACK_TAIL_NC%=:                                        \n\t"

        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "addi                   a1, a1, 256                     \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "addi                   a2, a2, 256                     \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e16, m2, tu, mu       \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse16.v                v16, (a1)                       \n\t"
        "addi                    a1, a1, 256                    \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        : [SRC] "+&r"(in)
        : [DST] "r"(out), [isz1] "r"(in_size), [is0] "r"(in_stride), [osz1] "r"(out_size), [pad] "r"(pad_val),
          [rows] "r"(mb_valid)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_pack_x16_m16n8_inner0_outer0_p2(const void *  in,
                                                             const int64_t in_size0,
                                                             const int64_t in_size1,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int16_t pad_val,
                                                             const int64_t mcount) {
    int64_t mc   = mcount;
    auto    osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m2, tu, mu       \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   t2, %[osz1],  0                 \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "LOOP_NC%=:                                             \n\t"
        "vse16.v                v24, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

SPINE_FORCE_INLINE void _spe_pack_x16_m32n8_inner0_outer0_p0(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int16_t pad_val,
                                                             const int64_t mcount) {
    int64_t mc = mcount;
    __asm__ volatile(
        "LOOP_MC%=:                                             \n\t"
        "addi                   s1, %[SRC], 0                   \n\t"
        "add                    s2, s1, %[is0]                  \n\t"
        "add                    s3, s2, %[is0]                  \n\t"
        "add                    s4, s3, %[is0]                  \n\t"
        "add                    s5, s4, %[is0]                  \n\t"
        "add                    s6, s5, %[is0]                  \n\t"
        "add                    s7, s6, %[is0]                  \n\t"
        "add                    s8, s7, %[is0]                  \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "addi                   a2, %[DST], 8*8*2               \n\t"
        "addi                   a3, %[DST], 8*8*4               \n\t"
        "addi                   a4, %[DST], 8*8*6               \n\t"
        "srli                   t2, %[isz1], 6                  \n\t"
        "addi                   t1, %[isz1], 7                  \n\t"
        "srli                   t1, t1, 3                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"
        "slli                   t0, %[is0], 4                   \n\t"
        "sh3add                 t0, %[is0], t0                  \n\t"
        "addi                   t0, t0, -128                    \n\t"

        "LOOP_NC%=:                                             \n\t"
        "vle16.v                v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle16.v                v8, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v9, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v10, (s3)                       \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v11, (s4)                       \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v12, (s5)                       \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v13, (s6)                       \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v14, (s7)                       \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v15, (s8)                       \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "vle16.v                v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle16.v                v8, (s1)                        \n\t"
        "sub                    s1, s1, t0                      \n\t"
        "vle16.v                v9, (s2)                        \n\t"
        "sub                    s2, s2, t0                      \n\t"
        "vle16.v                v10, (s3)                       \n\t"
        "sub                    s3, s3, t0                      \n\t"
        "vle16.v                v11, (s4)                       \n\t"
        "sub                    s4, s4, t0                      \n\t"
        "vle16.v                v12, (s5)                       \n\t"
        "sub                    s5, s5, t0                      \n\t"
        "vle16.v                v13, (s6)                       \n\t"
        "sub                    s6, s6, t0                      \n\t"
        "vle16.v                v14, (s7)                       \n\t"
        "sub                    s7, s7, t0                      \n\t"
        "vle16.v                v15, (s8)                       \n\t"
        "sub                    s8, s8, t0                      \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v24, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse16.v                v17, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v25, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse16.v                v18, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v26, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse16.v                v19, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v27, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse16.v                v20, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v28, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse16.v                v21, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v29, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse16.v                v22, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v30, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "vse16.v                v23, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v31, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 63                 \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu         \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"
        "vle16.v                v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle16.v                v8, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v9, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v10, (s3)                       \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v11, (s4)                       \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v12, (s5)                       \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v13, (s6)                       \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v14, (s7)                       \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v15, (s8)                       \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, TAIL_NC_P2%=                \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "add                    a2, a2, %[os1]                  \n\t"

        "TAIL_NC_P2%=:                                          \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "andi                   t2, %[isz1], 63                 \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu         \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"
        "vle16.v                v0, (s1)                        \n\t"
        "sh3add                 s1, %[is0], s1                  \n\t"
        "vle16.v                v1, (s2)                        \n\t"
        "sh3add                 s2, %[is0], s2                  \n\t"
        "vle16.v                v2, (s3)                        \n\t"
        "sh3add                 s3, %[is0], s3                  \n\t"
        "vle16.v                v3, (s4)                        \n\t"
        "sh3add                 s4, %[is0], s4                  \n\t"
        "vle16.v                v4, (s5)                        \n\t"
        "sh3add                 s5, %[is0], s5                  \n\t"
        "vle16.v                v5, (s6)                        \n\t"
        "sh3add                 s6, %[is0], s6                  \n\t"
        "vle16.v                v6, (s7)                        \n\t"
        "sh3add                 s7, %[is0], s7                  \n\t"
        "vle16.v                v7, (s8)                        \n\t"
        "sh3add                 s8, %[is0], s8                  \n\t"
        "vle16.v                v8, (s1)                        \n\t"
        "vle16.v                v9, (s2)                        \n\t"
        "vle16.v                v10, (s3)                       \n\t"
        "vle16.v                v11, (s4)                       \n\t"
        "vle16.v                v12, (s5)                       \n\t"
        "vle16.v                v13, (s6)                       \n\t"
        "vle16.v                v14, (s7)                       \n\t"
        "vle16.v                v15, (s8)                       \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v24, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v17, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v25, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v18, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v26, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v19, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v27, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v20, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v28, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v21, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v29, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v22, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v30, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v23, (a3)                       \n\t"
        "add                    a3, a3, %[os1]                  \n\t"
        "vse16.v                v31, (a4)                       \n\t"
        "add                    a4, a4, %[os1]                  \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e16, m4, tu, mu       \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse16.v                v16, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "sh3add                 %[SRC], %[is0], %[SRC]          \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [mc] "+r"(mc)
        : [isz1] "r"(in_size), [is0] "r"(in_stride), [os0] "r"(out_stride_0), [os1] "r"(out_stride_1),
          [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
          "s8");
}

// Pack one 16-row half of an mb32 block; 0 <= mb_valid <= 16.
// Each half occupies 256 bytes per N tile, with a 512-byte tile stride.
SPINE_FORCE_INLINE void _spe_pack_x16_m32n8_inner0_outer0_p1(const void *  in,
                                                             const int64_t in_size,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size,
                                                             const int16_t pad_val,
                                                             const int64_t mb_valid) {
    __asm__ volatile(
        "mv                     a1, %[DST]                      \n\t"
        "mv                     t1, %[osz1]                     \n\t"
        "beqz                   %[rows], PADDING_NC%=           \n\t"
        "addi                   a2, %[DST], 8*8*2               \n\t"
        "srli                   t2, %[isz1], 6                  \n\t"
        "addi                   t1, %[isz1], 7                  \n\t"
        "srli                   t1, t1, 3                       \n\t"
        "sub                    t1, %[osz1], t1                 \n\t"
        "blez                   t2, TAIL_NC%=                   \n\t"

        "LOOP_NC%=:                                             \n\t"
        // A full half overwrites every lane; partial halves retain scalar padding.
        "li                     t0, 16                          \n\t"
        "beq                    %[rows], t0, LOAD_NC%=          \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "LOAD_NC%=:                                             \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[rows]                     \n\t"
        "vle16.v                v0, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v1, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v2, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v3, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v4, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v5, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v6, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v7, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v8, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v9, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v10, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v11, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v12, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v13, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v14, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_NC%=                   \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v15, (t3)                       \n\t"
        "PACK_NC%=:                                             \n\t"
        "addi                   %[SRC], %[SRC], 128             \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"

        "TAIL_NC%=:                                             \n\t"
        "andi                   t2, %[isz1], 63                 \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu       \n\t"
        "vmv.v.x                v0, %[pad]                      \n\t"
        "vmv.v.x                v8, %[pad]                      \n\t"
        "vsetvli                t0, t2, e16, m1, tu, mu         \n\t"
        "addi                   t2, t2, 7                       \n\t"
        "srli                   t2, t2, 3                       \n\t"

        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[rows]                     \n\t"
        "vle16.v                v0, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v1, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v2, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v3, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v4, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v5, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v6, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v7, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v8, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v9, (t3)                        \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v10, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v11, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v12, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v13, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v14, (t3)                       \n\t"
        "addi                   t4, t4, -1                      \n\t"
        "beqz                   t4, PACK_TAIL_NC%=              \n\t"
        "add                    t3, t3, %[is0]                  \n\t"
        "vle16.v                v15, (t3)                       \n\t"
        "PACK_TAIL_NC%=:                                        \n\t"

        "vsetvli                t0, zero, e16, m1, tu, mu       \n\t"

        PACK_X16_M16N8

        "vse16.v                v16, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v24, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v17, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v25, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v18, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v26, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v19, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v27, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v20, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v28, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v21, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v29, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v22, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v30, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "blez                   t2, PADDING_NC%=                \n\t"
        "vse16.v                v23, (a1)                       \n\t"
        "addi                   a1, a1, 512                     \n\t"
        "vse16.v                v31, (a2)                       \n\t"
        "addi                   a2, a2, 512                     \n\t"

        "PADDING_NC%=:                                          \n\t"
        "blez                   t1, END_NC%=                    \n\t"
        "vsetvli                t0, zero, e16, m2, tu, mu       \n\t"
        "vmv.v.x                v16, %[pad]                     \n\t"

        "LOOP_PADDING%=:                                        \n\t"
        "vse16.v                v16, (a1)                       \n\t"
        "addi                    a1, a1, 512                    \n\t"
        "addi                   t1, t1, -1                      \n\t"
        "bnez                   t1, LOOP_PADDING%=              \n\t"

        "END_NC%=:                                              \n\t"
        : [SRC] "+&r"(in)
        : [DST] "r"(out), [isz1] "r"(in_size), [is0] "r"(in_stride), [osz1] "r"(out_size), [pad] "r"(pad_val),
          [rows] "r"(mb_valid)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "a1", "a2");
}

SPINE_FORCE_INLINE void _spe_pack_x16_m32n8_inner0_outer0_p2(const void *  in,
                                                             const int64_t in_size0,
                                                             const int64_t in_size1,
                                                             const int64_t in_stride,
                                                             void *        out,
                                                             const int64_t out_size0,
                                                             const int64_t out_size1,
                                                             const int64_t out_stride_0,
                                                             const int64_t out_stride_1,
                                                             const int16_t pad_val,
                                                             const int64_t mcount) {
    int64_t mc   = mcount;
    auto    osz0 = out_size0;
    __asm__ volatile(
        "vsetvli                t0, zero, e16, m4, tu, mu       \n\t"
        "vmv.v.x                v24, %[pad]                     \n\t"
        "LOOP_MC%=:                                             \n\t"
        "addi                   t2, %[osz1],  0                 \n\t"
        "addi                   a1, %[DST], 0                   \n\t"
        "LOOP_NC%=:                                             \n\t"
        "vse16.v                v24, (a1)                       \n\t"
        "add                    a1, a1, %[os1]                  \n\t"
        "addi                   t2, t2, -1                      \n\t"
        "bnez                   t2, LOOP_NC%=                   \n\t"
        "addi                   %[mc], %[mc], -1                \n\t"
        "add                    %[DST], %[DST], %[os0]          \n\t"
        "bnez                   %[mc], LOOP_MC%=                \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out), [osz0] "+r"(osz0), [mc] "+r"(mc)
        : [isz0] "r"(in_size0), [isz1] "r"(in_size1), [is0] "r"(in_stride), [os0] "r"(out_stride_0),
          [os1] "r"(out_stride_1), [pad] "r"(pad_val), [osz1] "r"(out_size1)
        : "cc", "memory", "t0", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

}  // namespace mlir::speir::spekernel::ime2
