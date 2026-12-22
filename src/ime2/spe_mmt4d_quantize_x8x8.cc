// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_quantize_x8x8_inner_kernel.h"
#include "spe_mmt4d_quantize_x8x8_specialized.h"

// #include "spe_mmt4d_quantize_hp_fusion_add_x8x8.h"

namespace mlir::speir::spekernel::ime2 {

#if 0
template <>
void spe_mmt4d_quantize<
    uint8_t, uint8_t, uint8_t,
    spe_kernel_block_m16n32k16,
    false,
    (0x01 << spe_epilogue_type::REQUANT)  |
    (0x01 << spe_epilogue_type::ADD_BIAS) |
    (0x01 << spe_epilogue_type::MinMaxClip)> (
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_start,
    int64_t n_start,
    void *  epilogue
) {
    constexpr int64_t mb              = 16;
    constexpr int64_t nb              = 32;
    constexpr int64_t kb              = 16;
    auto *            epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;
    auto *  scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    auto * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    auto * rows_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                                    mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0);
    // bias may be nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ?
                      reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                nci * epilogue_params->parameters.AddBias.bias_stride_0) :
                      nullptr;

    auto    out_zp_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    int16_t min_i      = epilogue_params->parameters.MinMaxClip.min_value;
    int16_t max_i      = epilogue_params->parameters.MinMaxClip.max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<uint8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<uint8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int32_t Accumulator[mb * nb];
    int64_t CountM, SubCountN;

    int8_t * temp_row_sum = reinterpret_cast<int8_t *>(rows_sum);
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0],
                 temp_row_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t *  temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        uint8_t * temp_scale   = reinterpret_cast<uint8_t *>(scale);
        int8_t *  temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nb;

            _spe_mmt4d_quantize_u8u8u8_m16n32k16_rq(lhs_ptr, temp_rhs, Accumulator, acc_stride, CountK);

            for (int64_t mm = 0; mm < CountM; mm++, temp_out += out_stride[1]) {
#    if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
                // vlen 256 element32 max 8 * 2 >= SubCountN
                size_t     vl         = __riscv_vsetvl_e32m1(SubCountN);
                vint32m1_t v_acc      = __riscv_vle32_v_i32m1(Accumulator + mm * acc_stride, vl);
                vint32m1_t v_cols_sum = __riscv_vle32_v_i32m1(reinterpret_cast<int32_t *>(temp_col_sum), vl);
                v_acc                 = __riscv_vadd_vv_i32m1(v_acc, v_cols_sum, vl);
                // acc = acc + cols_sum
                if (rows_sum) {
                    int32_t row_sum_val = rows_sum ? temp_row_sum[mm] : 0;
                    v_acc               = __riscv_vadd_vx_i32m1(v_acc, row_sum_val, vl);
                }

                vfloat32m1_t v_scale_f32 = __riscv_vle32_v_f32m1(reinterpret_cast<float *>(temp_scale), vl);

                vfloat32m1_t v_acc_f32 = __riscv_vfmul_vv_f32m1(__riscv_vfcvt_f_x_v_f32m1(v_acc, vl), v_scale_f32, vl);

                // acc = acc * scale

                if (bias) {
                    vfloat32m1_t v_bias_f32 = __riscv_vle32_v_f32m1(reinterpret_cast<float *>(temp_bias), vl);
                    v_acc_f32               = __riscv_vfadd_vv_f32m1(v_acc_f32, v_bias_f32, vl);
                }

                // add zp
                v_acc_f32 = __riscv_vfadd_vf_f32m1(v_acc_f32, out_zp_f32, vl);

                // acc add bias or not

                vuint16mf2_t v_acc_i16 = __riscv_vfncvt_xu_f_w_u16mf2(v_acc_f32, vl);
                v_acc_i16              = __riscv_vmaxu_vx_u16mf2(v_acc_i16, min_i, vl);
                v_acc_i16              = __riscv_vminu_vx_u16mf2(v_acc_i16, max_i, vl);
#        if (__riscv_v_intrinsic > 11000)
                vuint8mf4_t vec_out = __riscv_vnclipu_wx_u8mf4(v_acc_i16, 0, __RISCV_VXRM_RNU, vl);
#        else
                vuint8mf4_t vec_out = __riscv_vnclipu_wx_u8mf4(v_acc_i16, 0, vl);
#        endif
                // acc requant to int8
                __riscv_vse8_v_u8mf4(temp_out, vec_out, vl);
#    endif
            }
        }
    }
}
#endif

template <>
void spe_mmt4d_quantize<int8_t,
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
void spe_mmt4d_quantize<int8_t,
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
void spe_mmt4d_quantize<int8_t,
                        int8_t,
                        int8_t,
                        spe_kernel_block_m16n32k16,
                        false,
                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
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
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;

    auto out_zp_f32    = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_zero_point);
    auto out_scale_f32 = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.out_scale);

    float rhs_zero_point = static_cast<float>(epilogue_params->parameters.InplaceAddOrMul.rhs_zero_point);
    float rhs_scale      = epilogue_params->parameters.InplaceAddOrMul.rhs_scale;

    float         min_f      = epilogue_params->parameters.MinMaxClip.f_min_value;
    float         max_f      = epilogue_params->parameters.MinMaxClip.f_max_value;
    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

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
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0],
                 temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            CountM               = std::min(m - mi, mb);
            SubCountN            = std::min(n - ni, nb);
            auto     temp_out    = out_ptr + nc * nb;
            int8_t * row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;
            _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_inplaceadd_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[1], CountK,
                CountM, SubCountN, min_f, max_f, rhs_scale_mul_out_scale, f32_tail_zp, out_scale_f32);
        }
    }
}

template <>
void spe_mmt4d_quantize<int8_t,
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

template <>
void spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_NONE>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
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

    auto *  epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci             = n_start / nb;
    int64_t mci             = m_start / mb;
    auto *  cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    auto * rows_sum = epilogue_params->parameters.MMT4D.rows_sum ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;
    int64_t       CountM, SubCountN;

    int8_t * temp_rows_sum = reinterpret_cast<int8_t *>(rows_sum);
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0],
                 temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        auto     temp_rhs     = rhs_ptr;
        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0) {
            CountM               = std::min(m - mi, mb);
            SubCountN            = std::min(n - ni, nb);
            auto     temp_out    = reinterpret_cast<int8_t *>(out_ptr) + ni * 4;
            int8_t * row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;
            _spe_mmt4d_quantize_s8s8s32_m16n32k16_row_sum(lhs_ptr, temp_rhs, temp_col_sum, row_sum_ptr, temp_out,
                                                          out_stride[1], CountK, CountM, SubCountN);
        }
    }
}

// dequant

template <>
void spe_mmt4d_quantize<int8_t,
                        int8_t,
                        float,
                        spe_kernel_block_m16n32k16,
                        false,
                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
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
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;

    auto  out_zp_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float min_f      = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_f      = epilogue_params->parameters.MinMaxClip.f_max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;
    auto *        lhs_ptr    = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr    = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;

    int8_t * temp_rows_sum = reinterpret_cast<int8_t *>(rows_sum);
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        auto temp_rhs = rhs_ptr;

        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            CountM               = std::min(m - mi, mb);
            SubCountN            = std::min(n - ni, nb);
            auto     temp_out    = out_ptr + nc * nb * sizeof(float);
            int8_t * row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;
            _spe_mmt4d_quantize_s8s8f32_m16n32k16_dq_col_row_sum_bias_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[1], CountK,
                CountM, SubCountN, min_f, max_f);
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
void spe_mmt4d_quantize<int8_t,
                        int8_t,
                        _spe_fp16_,
                        spe_kernel_block_m16n32k16,
                        false,
                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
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

    float min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    float max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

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
            auto    temp_out    = out_ptr + nc * nb * sizeof(_spe_fp16_);
            auto *  row_sum_ptr = rows_sum ? temp_rows_sum : nullptr;

            _spe_mmt4d_quantize_s8s8f16_m16n32k16_dq_col_row_sum_bias_clip(
                lhs_ptr, temp_rhs, temp_col_sum, temp_bias, row_sum_ptr, temp_scale, temp_out, out_stride[1], CountK,
                CountM, SubCountN, min_f, max_f);

            if (temp_bias) {
                temp_bias += epilogue_params->parameters.AddBias.bias_stride_0;
            }
        }

        if (temp_rows_sum) {
            temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0;
        }
    }
}

}  // namespace mlir::speir::spekernel::ime2
