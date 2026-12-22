// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h"

namespace mlir::speir::spekernel::ime1 {

OP_DECL_MMT4D_QUANTIZE

template <>
void spe_mmt4d_quantize<  //
    int8_t,
    int8_t,
    float,
    spe_kernel_block_m8n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::DEQUANT) |       //
        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(                                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),    //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    using out_type        = float;
    using rhs_type        = int8_t;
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

    auto  out_zp_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float min_f      = static_cast<float>(epilogue_params->parameters.MinMaxClip.f_min_value);
    float max_f      = static_cast<float>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t kc         = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t valid_m, valid_n;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        valid_m       = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            valid_n         = std::min(n - ni, nb);
            auto * temp_out = out_ptr + nc * nb * sizeof(float);

            _spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, kc, k, valid_m, valid_n,
                acc_stride, out_stride[1], out_zp_f32, max_f, min_f);
        }
    }
}

template <>
void spe_mmt4d_quantize<  //
    int8_t,
    int8_t,
    _spe_fp16_,
    spe_kernel_block_m8n16k8,
    false,                                          //
    (0x01 << spe_epilogue_type::DEQUANT) |          //
        (0x01 << spe_epilogue_type::ADD_BIAS) |     //
        (0x01 << spe_epilogue_type::MinMaxClip)     //
    >(                                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    using out_type        = _spe_fp16_;
    using rhs_type        = int8_t;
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

    auto * rows_sum =
        epilogue_params->parameters.MMT4D.rows_sum ?
            reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) + mci * rows_sum_stride_0 :
            nullptr;
    // bias may be nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + nci * bias_stride_0 :
                      nullptr;

    auto  out_zp_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float min_f      = static_cast<float>(epilogue_params->parameters.MinMaxClip.f_min_value);
    float max_f      = static_cast<float>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t kc         = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t valid_m, valid_n;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0],
                 rows_sum = rows_sum ? rows_sum + rows_sum_stride_0 : nullptr) {
        valid_m       = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias = temp_bias ? temp_bias + bias_stride_0 : nullptr) {
            valid_n         = std::min(n - ni, nb);
            auto * temp_out = out_ptr + nc * nb * sizeof(out_type);

            _spe_mmt4d_quantize_s8s8f16_m8n16k8_exact_dq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, kc, k, valid_m, valid_n,
                acc_stride, out_stride[1], out_zp_f32, max_f, min_f);
        }
    }
}

template <>
void spe_mmt4d_quantize<  //
    uint8_t,
    uint8_t,
    float,
    spe_kernel_block_m8n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::DEQUANT) |       //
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
    using out_type        = float;
    using rhs_type        = uint8_t;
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

    auto  out_zp_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float min_f      = static_cast<float>(epilogue_params->parameters.MinMaxClip.f_min_value);
    float max_f      = static_cast<float>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t kc         = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<uint8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<uint8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int64_t valid_m, valid_n;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0], rows_sum += rows_sum_stride_0) {
        valid_m       = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        uint8_t * temp_col_sum = reinterpret_cast<uint8_t *>(cols_sum);
        uint8_t * temp_scale   = reinterpret_cast<uint8_t *>(scale);
        uint8_t * temp_bias    = reinterpret_cast<uint8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += bias_stride_0) {
            valid_n         = std::min(n - ni, nb);
            auto * temp_out = out_ptr + nc * nb * sizeof(float);

            _spe_mmt4d_quantize_u8u8f32_m8n16k8_exact_dq_colrow_bias_clip(
                lhs_ptr, temp_rhs, temp_out, temp_col_sum, rows_sum, temp_scale, temp_bias, kc, k, valid_m, valid_n,
                acc_stride, out_stride[1], out_zp_f32, max_f, min_f);
        }
    }
}

}  // namespace mlir::speir::spekernel::ime1
