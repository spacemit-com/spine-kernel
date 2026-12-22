// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_repack_quantize_x8x8_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_mmt4d_repack_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m16n32k16,                    //
    (0x01 << spe_epilogue_type::REQUANT) |         //
        (0x01 << spe_epilogue_type::ADD_BIAS) |    //
        (0x01 << spe_epilogue_type::MinMaxClip) |  //
        (0x01 << spe_epilogue_type::InplaceADD)>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),     //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),     //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),     //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb           = 16;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 16;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    // bias may be nullptr
    auto * bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                            nci * epilogue_params->parameters.AddBias.bias_stride_0);

    auto * rows_sum      = epilogue_params->parameters.MMT4D.rows_sum ?
                               reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                               nullptr;
    auto   out_zp_f32    = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_zero_point);
    auto   out_scale_f32 = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_scale);

    float rhs_zero_point = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.rhs_zero_point);
    float rhs_scale      = epilogue_params->parameters.InplaceAddOrMul.rhs_scale;

    float min_f = (float) epilogue_params->parameters.MinMaxClip.min_value;
    float max_f = (float) epilogue_params->parameters.MinMaxClip.max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;

    int8_t * temp_rows_sum           = reinterpret_cast<int8_t *>(rows_sum);
    /*
                        rhs_val          = (rhs_val - rhs_zero_point) * rhs_scale;
                        out_val          = out_val + rhs_val;
                        out_val          = out_val * out_scale + out_zero_point;
        out_val= rhs_val * rhs_scale * out_scale + out_val * out_scale
         + out_zero_point - rhs_zero_point * rhs_scale * out_scale


         out_val = rhs_val * rhs_scale_mul_out_scale + out_val * out_scale
          + f32_tail_zp
    */
    float    rhs_scale_mul_out_scale = rhs_scale * out_scale_f32;
    float    f32_tail_zp             = out_zp_f32 - rhs_zero_point * rhs_scale_mul_out_scale;
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0],
                 out_ptr += out_stride[0] * src_mb_count,
                 temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0) {
            SubCountN            = std::min(n - ni, nb);
            auto     temp_out    = out_ptr + nc * src_nb_count * out_stride[1];
            int8_t * row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;

            _spe_mmt4d_repack_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_inplaceadd_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[0], CountK,
                CountM, SubCountN, min_f, max_f, rhs_scale_mul_out_scale, f32_tail_zp, out_scale_f32);
        }
    }
}

template <>
void spe_mmt4d_repack_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m16n32k16,                  //
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(  //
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
    constexpr int64_t mb           = 16;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 16;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    // bias may be nullptr
    auto * bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                            nci * epilogue_params->parameters.AddBias.bias_stride_0);

    auto * rows_sum      = epilogue_params->parameters.MMT4D.rows_sum ?
                               reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                               nullptr;
    auto   out_zp_f32    = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_zero_point);
    auto   out_scale_f32 = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_scale);

    [[maybe_unused]] int16_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    float rhs_zero_point = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.rhs_zero_point);
    float rhs_scale      = epilogue_params->parameters.InplaceAddOrMul.rhs_scale;

    int32_t min_i = epilogue_params->parameters.MinMaxClip.min_value;
    int32_t max_i = epilogue_params->parameters.MinMaxClip.max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;

    int8_t * temp_rows_sum           = reinterpret_cast<int8_t *>(rows_sum);
    /*
        rhs_val          = (rhs_val - rhs_zero_point) * rhs_scale;
        out_val          = out_val + rhs_val;
        out_val          = out_val * out_scale + out_zero_point;
        out_val= rhs_val * rhs_scale * out_scale + out_val * out_scale
         + out_zero_point - rhs_zero_point * rhs_scale * out_scale


         out_val = rhs_val * rhs_scale_mul_out_scale + out_val * out_scale
          + f32_tail_zp
    */
    float    rhs_scale_mul_out_scale = rhs_scale * out_scale_f32;
    float    f32_tail_zp             = out_zp_f32 - rhs_zero_point * rhs_scale_mul_out_scale;
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0],
                 out_ptr += out_stride[0] * src_mb_count,
                 temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0) {
            SubCountN            = std::min(n - ni, nb);
            auto     temp_out    = out_ptr + nc * src_nb_count * out_stride[1];
            int8_t * row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;
            _spe_mmt4d_repack_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[0],
                out_stride[1], CountK, CountM, SubCountN, zero_point, min_i, max_i);
        }
    }
}

template <>
void spe_mmt4d_repack_quantize<  //
    int8_t,
    int8_t,
    float,
    spe_kernel_block_m16n32k16,                  //
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(  //  //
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
    constexpr int64_t mb           = 16;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 16;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;

    auto * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    // bias may be nullptr
    auto * bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                            nci * epilogue_params->parameters.AddBias.bias_stride_0);

    auto * rows_sum      = epilogue_params->parameters.MMT4D.rows_sum ?
                               reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                               nullptr;
    auto   out_zp_f32    = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_zero_point);
    auto   out_scale_f32 = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_scale);

    [[maybe_unused]] int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    float rhs_zero_point = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.rhs_zero_point);
    float rhs_scale      = epilogue_params->parameters.InplaceAddOrMul.rhs_scale;

    float min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;

    int8_t * temp_rows_sum           = reinterpret_cast<int8_t *>(rows_sum);
    /*
        rhs_val          = (rhs_val - rhs_zero_point) * rhs_scale;
        out_val          = out_val + rhs_val;
        out_val          = out_val * out_scale + out_zero_point;
        out_val= rhs_val * rhs_scale * out_scale + out_val * out_scale
         + out_zero_point - rhs_zero_point * rhs_scale * out_scale


         out_val = rhs_val * rhs_scale_mul_out_scale + out_val * out_scale
          + f32_tail_zp
    */
    float    rhs_scale_mul_out_scale = rhs_scale * out_scale_f32;
    float    f32_tail_zp             = out_zp_f32 - rhs_zero_point * rhs_scale_mul_out_scale;
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0],
                 out_ptr += out_stride[0] * src_mb_count,
                 temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0) {
            SubCountN            = std::min(n - ni, nb);
            auto     temp_out    = out_ptr + nc * src_nb_count * out_stride[1];
            int8_t * row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;
            _spe_mmt4d_repack_quantize_s8s8f32_m16n32k16_dq_col_row_sum_bias_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[0],
                out_stride[1], CountK, CountM, SubCountN, min_f, max_f);
        }
    }
}

}  // namespace mlir::speir::spekernel::ime2
