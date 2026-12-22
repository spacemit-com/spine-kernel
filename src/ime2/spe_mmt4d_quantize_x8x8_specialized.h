// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel::ime2 {

template <bool WithRowSum>
SPINE_FORCE_INLINE void SinglePanelRequant(const void * lhs,
                                           const void * rhs,
                                           const void * col_sum,
                                           const void * bias,
                                           const void * row_sum,
                                           const void * scale,
                                           void *       out,
                                           int64_t      out_stride,
                                           int64_t      m,
                                           int64_t      lhs_stride0,
                                           int64_t      rows_sum_stride,
                                           int64_t      nr) {
    __asm__ volatile(

        "vsetvli        t0, zero, e32, m1, tu, mu        \n\t"
        // prepare the scale
        "vle32.v        v16, (%[scale])                  \n\t"  // abcd
        "smt.vpack.vv   v18, v16, v16, 2                 \n\t"  // aabbccdd
        "smt.vpack.vv   v4, v18, v18, 3                  \n\t"  // aaaabbbb
        "smt.vpack.vv   v6, v19, v19, 3                  \n\t"  // ccccdddd

        // prepare the bias
        "vle32.v        v24, (%[bias])                   \n\t"  // abcd

        "smt.vpack.vv   v26, v24, v24, 2                 \n\t"  // aabbccdd
        "smt.vpack.vv   v8, v26, v26, 3                  \n\t"  // aaaabbbb
        "smt.vpack.vv   v10, v27, v27, 3                 \n\t"  // ccccdddd

        "vle32.v        v30, (%[col_sum])                \n\t"  // abcd
        "smt.vpack.vv   v12, v30, v30, 2                 \n\t"  // aabbccdd

        "vsetvli        t0, zero, e8, m4, tu, mu         \n\t"
        // Keep the RHS panel in v0-v3 throughout the M loop.
        "vle8.v         v0, (%[b])                       \n\t"

        "M_LOOP%=:                                       \n\t"
        "vsetvli        t0, zero, e8, m1, tu, mu         \n\t"
        ".if            !%c[with_rows]                   \n\t"
        "addi           s1, %[a], 128                    \n\t"
        "vle8.v         v14, (%[a])                      \n\t"
        "vle8.v         v15, (s1)                        \n\t"
        ".endif                                          \n\t"
        // Duplicate each group of eight column corrections for one 8x8 dot tile.
        "smt.vpack.vv   v16, v12, v12, 2                 \n\t"
        "smt.vpack.vv   v20, v13, v13, 3                 \n\t"
        "vmv.v.v        v18, v17                         \n\t"
        "vmv.v.v        v22, v21                         \n\t"
        ".if            %c[with_rows]                    \n\t"
        "vmv.v.v        v17, v16                         \n\t"
        "vmv.v.v        v19, v18                         \n\t"
        "vmv.v.v        v21, v20                         \n\t"
        "vmv.v.v        v23, v22                         \n\t"

        // Load only the remaining M rows on the last tile.
        "vsetivli       t0, 16, e32, m1, tu, mu          \n\t"
        "bge            %[m], t0, 1f                     \n\t"
        "vsetvli        t0, %[m], e32, m1, tu, mu        \n\t"
        "1:                                              \n\t"
        "vle32.v        v24, (%[rows])                   \n\t"
        "add            %[rows], %[rows], %[rs0]         \n\t"
        // Each 8x8 dot tile needs eight adjacent copies of each row sum.
        // Three e32 interleaves expand 16 rows into v14:v15 and v30:v31.
        "vsetvli        t0, zero, e32, m1, tu, mu        \n\t"
        "smt.vpack.vv   v26, v24, v24, 0                 \n\t"
        "smt.vpack.vv   v28, v26, v26, 0                 \n\t"
        "smt.vpack.vv   v14, v28, v28, 0                 \n\t"
        "smt.vpack.vv   v30, v29, v29, 0                 \n\t"
        "vsetvli        t0, zero, e32, m2, tu, mu        \n\t"
        // Form rows 8..15 before overwriting the column seeds for rows 0..7.
        "vadd.vv        v24, v16, v30                    \n\t"
        "vadd.vv        v26, v18, v30                    \n\t"
        "vadd.vv        v28, v20, v30                    \n\t"
        "vadd.vv        v30, v22, v30                    \n\t"
        "vadd.vv        v16, v16, v14                    \n\t"
        "vadd.vv        v18, v18, v14                    \n\t"
        "vadd.vv        v20, v20, v14                    \n\t"
        "vadd.vv        v22, v22, v14                    \n\t"
        "vsetvli        t0, zero, e8, m1, tu, mu         \n\t"
        "addi           s1, %[a], 128                    \n\t"
        "vle8.v         v14, (%[a])                      \n\t"
        "vle8.v         v15, (s1)                        \n\t"
        ".else                                           \n\t"
        "vmv.v.v        v17, v16                         \n\t"
        "vmv.v.v        v24, v16                         \n\t"
        "vmv.v.v        v25, v16                         \n\t"

        "vmv.v.v        v19, v18                         \n\t"
        "vmv.v.v        v26, v18                         \n\t"
        "vmv.v.v        v27, v18                         \n\t"

        "vmv.v.v        v21, v20                         \n\t"
        "vmv.v.v        v28, v20                         \n\t"
        "vmv.v.v        v29, v20                         \n\t"

        "vmv.v.v        v23, v22                         \n\t"
        "vmv.v.v        v30, v22                         \n\t"
        "vmv.v.v        v31, v22                         \n\t"
        ".endif                                          \n\t"

        "smt.vmadot     v16, v14, v0, i8                 \n\t"
        "smt.vmadot     v18, v14, v1, i8                 \n\t"
        "smt.vmadot     v20, v14, v2, i8                 \n\t"
        "smt.vmadot     v22, v14, v3, i8                 \n\t"

        "smt.vmadot     v24, v15, v0, i8                 \n\t"
        "smt.vmadot     v26, v15, v1, i8                 \n\t"
        "smt.vmadot     v28, v15, v2, i8                 \n\t"
        "smt.vmadot     v30, v15, v3, i8                 \n\t"

        "M16x32_SAVERESULT%=:                            \n\t"
        "vsetvli        t0, zero, e32, m1, tu, mu        \n\t"
        // Convert the corrected dot products before applying scale and bias.
        "vfcvt.f.x.v    v16, v16                         \n\t"
        "vfcvt.f.x.v    v17, v17                         \n\t"
        "vfcvt.f.x.v    v18, v18                         \n\t"
        "vfcvt.f.x.v    v19, v19                         \n\t"
        "vfcvt.f.x.v    v20, v20                         \n\t"
        "vfcvt.f.x.v    v21, v21                         \n\t"
        "vfcvt.f.x.v    v22, v22                         \n\t"
        "vfcvt.f.x.v    v23, v23                         \n\t"
        "vfcvt.f.x.v    v24, v24                         \n\t"
        "vfcvt.f.x.v    v25, v25                         \n\t"
        "vfcvt.f.x.v    v26, v26                         \n\t"
        "vfcvt.f.x.v    v27, v27                         \n\t"
        "vfcvt.f.x.v    v28, v28                         \n\t"
        "vfcvt.f.x.v    v29, v29                         \n\t"
        "vfcvt.f.x.v    v30, v30                         \n\t"
        "vfcvt.f.x.v    v31, v31                         \n\t"
        // Apply per-column scale and bias.
        "vfmadd.vv      v16, v4, v8                      \n\t"
        "vfmadd.vv      v17, v4, v8                      \n\t"
        "vfmadd.vv      v18, v5, v9                      \n\t"
        "vfmadd.vv      v19, v5, v9                      \n\t"

        "vfmadd.vv      v20, v6, v10                     \n\t"
        "vfmadd.vv      v21, v6, v10                     \n\t"
        "vfmadd.vv      v22, v7, v11                     \n\t"
        "vfmadd.vv      v23, v7, v11                     \n\t"

        "vfmadd.vv      v24, v4, v8                      \n\t"
        "vfmadd.vv      v25, v4, v8                      \n\t"
        "vfmadd.vv      v26, v5, v9                      \n\t"
        "vfmadd.vv      v27, v5, v9                      \n\t"

        "vfmadd.vv      v28, v6, v10                     \n\t"
        "vfmadd.vv      v29, v6, v10                     \n\t"
        "vfmadd.vv      v30, v7, v11                     \n\t"
        "vfmadd.vv      v31, v7, v11                     \n\t"
        // Narrow to signed INT16 before saturating to INT8.
        "vsetvli        t0, zero, e16, m1, tu, mu        \n\t"
        "vfncvt.x.f.w    v16, v16                        \n\t"
        "vfncvt.x.f.w    v17, v18                        \n\t"
        "vfncvt.x.f.w    v18, v20                        \n\t"
        "vfncvt.x.f.w    v19, v22                        \n\t"
        "vfncvt.x.f.w    v20, v24                        \n\t"
        "vfncvt.x.f.w    v21, v26                        \n\t"
        "vfncvt.x.f.w    v22, v28                        \n\t"
        "vfncvt.x.f.w    v23, v30                        \n\t"
        "smt.vpack.vv   v24, v16, v17, 1                 \n\t"
        "smt.vpack.vv   v26, v18, v19, 1                 \n\t"
        "smt.vpack.vv   v28, v20, v21, 1                 \n\t"
        "smt.vpack.vv   v30, v22, v23, 1                 \n\t"

        "vsetvli        t0, zero, e8, m1, tu, mu         \n\t"
        "smt.vnspack.vv v16, v24, v26, 2                 \n\t"
        "smt.vnspack.vv v17, v25, v27, 2                 \n\t"
        "smt.vnspack.vv v18, v28, v30, 2                 \n\t"
        "smt.vnspack.vv v19, v29, v31, 2                 \n\t"

        "vsetvli        t0, zero, e64, m1, tu, mu        \n\t"
        "vslidedown.vi  v20, v16, 4                      \n\t"
        "vslidedown.vi  v21, v17, 4                      \n\t"
        "vslidedown.vi  v22, v18, 4                      \n\t"
        "vslidedown.vi  v23, v19, 4                      \n\t"

        "vslidedown.vi  v24, v16, 8                      \n\t"
        "vslidedown.vi  v25, v17, 8                      \n\t"
        "vslidedown.vi  v26, v18, 8                      \n\t"
        "vslidedown.vi  v27, v19, 8                      \n\t"

        "vslidedown.vi  v28, v16, 12                     \n\t"
        "vslidedown.vi  v29, v17, 12                     \n\t"
        "vslidedown.vi  v30, v18, 12                     \n\t"
        "vslidedown.vi  v31, v19, 12                     \n\t"

        "vsetvli        t0, %[nr], e8, mf4, tu, mu       \n\t"

        "vse8.v         v16, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v20, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v24, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v28, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v17, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v21, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v25, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v29, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v18, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v22, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v26, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v30, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v19, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v23, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v27, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "vse8.v         v31, (%[out])                    \n\t"
        "add            %[out], %[out], %[ldc]           \n\t"
        "addi           %[m], %[m], -1                   \n\t"
        "blez           %[m], M_LOOP_END%=               \n\t"

        "M_LOOP_END%=:                                   \n\t"
        "add            %[a], %[a], %[ls0]               \n\t"
        "bgtz           %[m], M_LOOP%=                   \n\t"

        "QUIT%=:                                         \n\t"

        : [a] "+&r"(lhs), [out] "+&r"(out), [m] "+&r"(m), [rows] "+&r"(row_sum)
        : [b] "r"(rhs), [scale] "r"(scale), [ldc] "r"(out_stride), [bias] "r"(bias), [col_sum] "r"(col_sum),
          [nr] "r"(nr), [ls0] "r"(lhs_stride0), [rs0] "r"(rows_sum_stride), [with_rows] "i"(WithRowSum)
        : "memory", "cc", "t0", "s1");
}

static void spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip_specialized(
    int8_t *                       lhs_ptr,
    int8_t *                       rhs_ptr,
    int8_t *                       out_ptr,
    int64_t                        m,
    int64_t                        n,
    int64_t                        lhs_stride0,
    int64_t                        rhs_stride0,
    int64_t                        out_stride1,
    int32_t *                      cols_sum,
    float *                        scale,
    float *                        bias,
    int8_t *                       rows_sum,
    spe_epilogue_params_t<float> * epilogue_params) {
    constexpr int64_t nb = 32;
    for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1) {
        auto     temp_rhs = rhs_ptr + nc * rhs_stride0;
        int8_t * temp_col_sum =
            reinterpret_cast<int8_t *>(cols_sum) + nc * epilogue_params->parameters.MMT4D.cols_sum_stride_0;
        int8_t * temp_scale =
            reinterpret_cast<int8_t *>(scale) + nc * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
        int8_t * temp_bias = reinterpret_cast<int8_t *>(bias) + nc * epilogue_params->parameters.AddBias.bias_stride_0;
        int64_t  SubCountN = std::min(n - ni, nb);
        auto     temp_out  = out_ptr + nc * nb;
        // Each N panel starts at the same M origin. The inner loop advances by the row block byte stride.
        if (rows_sum) {
            SinglePanelRequant<true>(lhs_ptr, temp_rhs, temp_col_sum, temp_bias, rows_sum, temp_scale, temp_out,
                                     out_stride1, m, lhs_stride0, epilogue_params->parameters.MMT4D.rows_sum_stride_0,
                                     SubCountN);
        } else {
            SinglePanelRequant<false>(lhs_ptr, temp_rhs, temp_col_sum, temp_bias, nullptr, temp_scale, temp_out,
                                      out_stride1, m, lhs_stride0, 0, SubCountN);
        }
    }
}

}  // namespace mlir::speir::spekernel::ime2
