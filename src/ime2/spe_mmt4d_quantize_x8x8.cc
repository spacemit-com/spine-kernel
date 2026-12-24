// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_quantize_x8x8_inner_kernel.h"
#include "spe_mmt4d_quantize_x8x8_specialized.h"

// #include "spe_mmt4d_quantize_hp_fusion_add_x8x8.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::ime2;

template <>
void ime2_mmt4d_quantize<int8_t,
                         int8_t,
                         int8_t,
                         spe_kernel_block_m16n32k16,
                         false,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
                                                                    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
                                                                    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                    int64_t m,
                                                                    int64_t n,
                                                                    int64_t k,
                                                                    int64_t m_start,
                                                                    int64_t n_start,
                                                                    void *  epilogue) {
    if (m <= 0 || n <= 0) {
        return;
    }
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 16;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    // Keep an absent bias null across every N block, including the K32 path.
    auto * bias     = epilogue_params->parameters.AddBias.bias ?
                          reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                    nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                          nullptr;
    auto * rows_sum = epilogue_params->parameters.MMT4D.rows_sum ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;

    auto    out_zp_i32 = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    int32_t min_i      = epilogue_params->parameters.MinMaxClip.min_value;
    int32_t max_i      = epilogue_params->parameters.MinMaxClip.max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    int8_t * temp_rows_sum = reinterpret_cast<int8_t *>(rows_sum);
    if (CountK == 1 && out_zp_i32 == 0 && min_i == -128 && max_i == 127 && bias != nullptr) {
        spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip_specialized(
            lhs_ptr, rhs_ptr, out_ptr, m, n, lhs_stride[0], rhs_stride[0], out_stride[1], cols_sum, scale, bias,
            rows_sum, epilogue_params);
        return;
    }
#ifndef SPE_MMT4D_DISABLE_K32_FASTPATH
    if (k == 32 && CountK == 2 && m % mb == 0 && m <= 16 * 16) {
        auto * temp_rhs     = rhs_ptr;
        auto * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        auto * temp_scale   = reinterpret_cast<int8_t *>(scale);
        auto * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias = temp_bias ? temp_bias + epilogue_params->parameters.AddBias.bias_stride_0 : nullptr) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (SubCountN == nb) {
                _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip_k32_n16x2_post_mloop(
                    lhs_ptr, temp_rhs, reinterpret_cast<int32_t *>(temp_col_sum), reinterpret_cast<float *>(temp_bias),
                    reinterpret_cast<float *>(temp_scale), temp_rows_sum, temp_out, lhs_stride[0], out_stride[0],
                    out_stride[1], epilogue_params->parameters.MMT4D.rows_sum_stride_0, m, SubCountN, out_zp_i32, min_i,
                    max_i);
                continue;
            }

            auto * loop_lhs      = lhs_ptr;
            auto * loop_out      = temp_out;
            auto * loop_rows_sum = temp_rows_sum;
            for (int64_t mi = 0; mi < m; mi += mb, loop_lhs += lhs_stride[0], loop_out += out_stride[0],
                         loop_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
                CountM               = std::min(m - mi, mb);
                int8_t * row_sum_ptr = rows_sum ? loop_rows_sum : nullptr;
                _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip(
                    loop_lhs, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, loop_out, out_stride[1],
                    CountK, CountM, SubCountN, out_zp_i32, min_i, max_i);
            }
        }
        return;
    }
#endif
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0],
                 temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias = temp_bias ? temp_bias + epilogue_params->parameters.AddBias.bias_stride_0 : nullptr) {
            CountM               = std::min(m - mi, mb);
            SubCountN            = std::min(n - ni, nb);
            auto     temp_out    = out_ptr + nc * nb;
            int8_t * row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;
            _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[1], CountK,
                CountM, SubCountN, out_zp_i32, min_i, max_i);
        }
    }
}

template <>
void ime2_mmt4d_quantize<int8_t,
                         int8_t,
                         int8_t,
                         spe_kernel_block_m16n32k16,
                         false,
                         EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
                                                                          MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
                                                                          MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                          int64_t m,
                                                                          int64_t n,
                                                                          int64_t k,
                                                                          int64_t m_start,
                                                                          int64_t n_start,
                                                                          void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 16;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    auto * bias     = epilogue_params->parameters.AddBias.bias ?
                          reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                    nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                          nullptr;
    auto * rows_sum = epilogue_params->parameters.MMT4D.rows_sum ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;

    float   alpha     = epilogue_params->parameters.PReLU.alpha;
    float   min_f     = epilogue_params->parameters.MinMaxClip.f_min_value;
    float   max_f     = epilogue_params->parameters.MinMaxClip.f_max_value;
    float   out_scale = epilogue_params->parameters.FuseActivationQuant.out_scale;
    int32_t out_zp    = epilogue_params->parameters.FuseActivationQuant.out_zero_point;

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int8_t * temp_rows_sum = reinterpret_cast<int8_t *>(rows_sum);
    for (int64_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        auto     temp_rhs     = rhs_ptr;
        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            int64_t CountM      = std::min(m - mi, mb);
            int64_t SubCountN   = std::min(n - ni, nb);
            auto    temp_out    = out_ptr + nc * nb;
            auto *  row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;

            _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_prelu_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[1], CountK,
                CountM, SubCountN, alpha, min_f, max_f, out_scale, out_zp);

            if (temp_bias) {
                temp_bias += epilogue_params->parameters.AddBias.bias_stride_0;
            }
        }

        if (temp_rows_sum) {
            temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0;
        }
    }
}

template <>
void ime2_mmt4d_quantize<int8_t,
                         int8_t,
                         int8_t,
                         spe_kernel_block_m16n32k16,
                         false,
                         EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
                                                                          MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
                                                                          MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                          int64_t m,
                                                                          int64_t n,
                                                                          int64_t k,
                                                                          int64_t m_start,
                                                                          int64_t n_start,
                                                                          void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 16;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    // bias may be nullptr
    auto * bias     = epilogue_params->parameters.AddBias.bias ?
                          reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                    nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                          nullptr;
    auto * rows_sum = epilogue_params->parameters.MMT4D.rows_sum ?
                          reinterpret_cast<int32_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;

    auto    out_scale = epilogue_params->parameters.InplaceAddOrMul.out_scale;
    auto    out_zp    = epilogue_params->parameters.InplaceAddOrMul.out_zero_point;
    int32_t min_i     = epilogue_params->parameters.MinMaxClip.min_value;
    int32_t max_i     = epilogue_params->parameters.MinMaxClip.max_value;

    const int64_t CountK = (k + kb - 1) / kb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            CountM        = std::min(m - mi, mb);
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;

            auto * col_sum_i32 = reinterpret_cast<int32_t *>(temp_col_sum);
            auto * scale_f32   = reinterpret_cast<float *>(temp_scale);
            auto * bias_f32    = reinterpret_cast<float *>(temp_bias);

            // Process each output element: compute dot product, then epilogue, then store
            for (int64_t m_iter = 0; m_iter < CountM; ++m_iter) {
                int32_t        row_sum_val  = rows_sum ? rows_sum[m_iter] : 0;
                const int8_t * lhs_row_base = lhs_ptr + m_iter * kb;

                for (int64_t n_iter = 0; n_iter < SubCountN; ++n_iter) {
                    // Compute dot product for this output element
                    int32_t acc = 0;

                    for (int64_t k_iter = 0; k_iter < CountK; ++k_iter) {
                        const int8_t * lhs_row = lhs_row_base + k_iter * mb * kb;
                        const int8_t * rhs_col = temp_rhs + k_iter * nb * kb + n_iter * kb;

                        for (int64_t k_inner = 0; k_inner < kb; ++k_inner) {
                            acc += lhs_row[k_inner] * rhs_col[k_inner];
                        }
                    }

                    // Epilogue with Swish activation (referencing scalar implementation)
                    float out_val = static_cast<float>(acc);

                    auto scale_val   = scale_f32[n_iter];
                    auto col_sum_val = col_sum_i32[n_iter];
                    auto bias_val    = bias_f32 ? bias_f32[n_iter] : 0.0f;

                    // (acc + col_sum + row_sum) * scale + bias
                    out_val = (out_val + col_sum_val + row_sum_val) * scale_val + bias_val;

                    // Swish activation: x * sigmoid(x) = x / (1 + exp(-x))
                    out_val = out_val * (1.0f / (1.0f + std::exp(-out_val)));

                    // Requantize: out_val * out_scale + out_zero_point
                    out_val = out_val * out_scale + static_cast<float>(out_zp);

                    // Round and convert to int32
                    out_val          = std::nearbyintf(out_val);
                    auto out_val_i32 = static_cast<int32_t>(out_val);

                    // Clip to [min, max]
                    out_val_i32 = std::max(out_val_i32, min_i);
                    out_val_i32 = std::min(out_val_i32, max_i);

                    // Store as int8
                    temp_out[m_iter * out_stride[1] + n_iter] = static_cast<int8_t>(out_val_i32);
                }
            }
        }
    }
}

}  // namespace mlir::speir::spekernel::detail
