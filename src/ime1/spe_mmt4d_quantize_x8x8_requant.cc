// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x8x8_requant_inner_kernel.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::ime1;

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m4n16k8,
    false,                                          //
    (0x01 << spe_epilogue_type::HP_REQUANT) |       //
        (0x01 << spe_epilogue_type::HP_ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)     //
    >(                                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),      //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb              = spe_kernel_block_m4n16k8::mb;
    constexpr int64_t nb              = spe_kernel_block_m4n16k8::nb;
    constexpr int64_t kb              = spe_kernel_block_m4n16k8::kb;
    auto *            epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    // bias may be nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                      nullptr;

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    bool    flag = false;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            _spe_mmt4d_quantize_s8s8s8_m4n16k8_exact_rq_hp_bias_clip(lhs_ptr, temp_rhs, temp_out, temp_scale, temp_bias,
                                                                     CountK, k, CountM, SubCountN, out_stride[1],
                                                                     (_spe_fp16_) max_i, (_spe_fp16_) min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m8n16k8,
    false,                                          //
    (0x01 << spe_epilogue_type::HP_REQUANT) |       //
        (0x01 << spe_epilogue_type::HP_ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)     //
    >(                                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),      //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb              = 8;
    constexpr int64_t nb              = 16;
    constexpr int64_t kb              = 8;
    auto *            epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    // bias may be nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                      nullptr;

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    bool    flag = false;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias = temp_bias ? temp_bias + epilogue_params->parameters.AddBias.bias_stride_0 : nullptr) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_hp_bias_clip(lhs_ptr, temp_rhs, temp_out, temp_scale, temp_bias,
                                                                     CountK, k, CountM, SubCountN, out_stride[1],
                                                                     (_spe_fp16_) max_i, (_spe_fp16_) min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m16n8k8,
    false,                                          //
    (0x01 << spe_epilogue_type::HP_REQUANT) |       //
        (0x01 << spe_epilogue_type::HP_ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)     //
    >(                                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),      //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb              = spe_kernel_block_m16n8k8::mb;
    constexpr int64_t nb              = spe_kernel_block_m16n8k8::nb;
    constexpr int64_t kb              = spe_kernel_block_m16n8k8::kb;
    auto *            epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    // bias may be nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                      nullptr;

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    bool    flag = false;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias = temp_bias ? temp_bias + epilogue_params->parameters.AddBias.bias_stride_0 : nullptr) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;

            _spe_mmt4d_quantize_s8s8s8_m16n8k8_exact_rq_hp_bias_clip(lhs_ptr, temp_rhs, temp_out, temp_scale, temp_bias,
                                                                     CountK, k, CountM, SubCountN, out_stride[1],
                                                                     (_spe_fp16_) max_i, (_spe_fp16_) min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m8n8k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),   //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 8;
    constexpr int64_t mb  = 8;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_s8s8s8_m8n8k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    uint8_t,
    uint8_t,
    uint8_t,
    spe_kernel_block_m8n8k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, lhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, rhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),  //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 8;
    constexpr int64_t mb  = 8;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<uint8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<uint8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        uint8_t * temp_col_sum = reinterpret_cast<uint8_t *>(cols_sum);
        uint8_t * temp_scale   = reinterpret_cast<uint8_t *>(scale);
        uint8_t * temp_bias    = reinterpret_cast<uint8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_u8u8u8_m8n8k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m8n8k8,
    false,                                          //
    (0x01 << spe_epilogue_type::HP_REQUANT) |       //
        (0x01 << spe_epilogue_type::HP_ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)     //
    >(                                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),      //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 8;
    constexpr int64_t mb  = 8;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_s8s8s8_m8n8k8_exact_rq_col_hp_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, (_spe_fp16_) max_i, (_spe_fp16_) min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m8n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),   //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb  = 8;
    constexpr int64_t nb  = 16;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int32_t,
    spe_kernel_block_m8n16k8,
    false,                                      //
    EPILOGUE_TYPE_NONE                          //
    >(                                          //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),  //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb  = 8;
    constexpr int64_t nb  = 16;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb * sizeof(int32_t);
            _spe_mmt4d_quantize_s8s8s32_m8n16k8_exact_rq_colrow_none(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, CountK, CountM, SubCountN, out_stride[1]);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    uint8_t,
    uint8_t,
    uint8_t,
    spe_kernel_block_m8n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, lhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, rhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),  //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb  = 8;
    constexpr int64_t nb  = 16;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    int32_t out_zp_i32 = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<uint8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<uint8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        uint8_t * temp_col_sum = reinterpret_cast<uint8_t *>(cols_sum);
        uint8_t * temp_scale   = reinterpret_cast<uint8_t *>(scale);
        uint8_t * temp_bias    = reinterpret_cast<uint8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_u8u8u8_m8n16k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m16n8k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),   //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 8;
    constexpr int64_t mb  = 16;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_s8s8s8_m16n8k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int32_t,
    spe_kernel_block_m16n8k8,
    false,                                      //
    EPILOGUE_TYPE_NONE                          //
    >(                                          //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),  //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 8;
    constexpr int64_t mb  = 16;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb * sizeof(int32_t);
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_s8s8s32_m16n8k8_exact_rq_colrow_none(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, CountK, CountM, SubCountN, out_stride[1]);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    uint8_t,
    uint8_t,
    uint8_t,
    spe_kernel_block_m16n8k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, lhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, rhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),  //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 8;
    constexpr int64_t mb  = 16;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_u8u8u8_m16n8k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m4n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),   //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 16;
    constexpr int64_t mb  = 4;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto          out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t       min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t       max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int32_t Accumulator[mb * nb];
    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_s8s8s8_m4n16k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

template <>
void ime1_mmt4d_quantize<  //
    uint8_t,
    uint8_t,
    uint8_t,
    spe_kernel_block_m4n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::REQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, lhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, rhs, 2),  //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),  //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t nb  = 16;
    constexpr int64_t mb  = 4;
    constexpr int64_t kb  = 8;
    int64_t           nci = n_start / nb;
    int64_t           mci = m_start / mb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);

    const int64_t rows_sum_stride_0 =
        epilogue_params->parameters.MMT4D.rows_sum ? epilogue_params->parameters.MMT4D.rows_sum_stride_0 : 0;

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;

    auto * rows_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0;
    // bias may be nullptr
    auto * bias     = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * bias_stride_0);

    auto    out_zp_i32 = static_cast<int32_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int32_t min_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
    int32_t max_i      = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<uint8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<uint8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int32_t Accumulator[mb * nb];
    int64_t CountM, SubCountN;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        uint8_t * temp_col_sum = reinterpret_cast<uint8_t *>(cols_sum);
        uint8_t * temp_scale   = reinterpret_cast<uint8_t *>(scale);
        uint8_t * temp_bias    = reinterpret_cast<uint8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;
            if (nullptr == bias) {
                temp_bias = nullptr;
            }
            _spe_mmt4d_quantize_u8u8u8_m4n16k8_exact_rq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, CountK, CountM, SubCountN,
                out_stride[1], out_zp_i32, max_i, min_i);
        }
    }
}

}  // namespace mlir::speir::spekernel::detail
