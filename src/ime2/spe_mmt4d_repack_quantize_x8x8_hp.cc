// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_repack_quantize_x8x8_hp_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_mmt4d_repack_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m32n32k16,                     //
    (0x01 << spe_epilogue_type::HP_REQUANT) |       //
        (0x01 << spe_epilogue_type::HP_ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip)>(   //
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
    constexpr int64_t mb           = 32;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 16;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;

    auto * scale =
        reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                       nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    // bias may be nullptr
    auto * bias = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                 nci * epilogue_params->parameters.AddBias.bias_stride_0);

    int32_t min_i = epilogue_params->parameters.MinMaxClip.min_value;
    int32_t max_i = epilogue_params->parameters.MinMaxClip.max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;
    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0] * src_mb_count) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias  = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * src_nb_count * out_stride[1];

            _spe_mmt4d_repack_quantize_s8s8s8_m32n32k16_hp_rq_bias_clip(lhs_ptr, temp_rhs, temp_bias, temp_scale,
                                                                        temp_out, out_stride[0], out_stride[1], kc,
                                                                        CountM, SubCountN, min_i, max_i);
        }
    }
}

template <>
void spe_mmt4d_repack_quantize<  //
    int8_t,
    int8_t,
    int8_t,
    spe_kernel_block_m32n32k16,                     //
    (0x01 << spe_epilogue_type::HP_REQUANT) |       //
        (0x01 << spe_epilogue_type::HP_ADD_BIAS) |  //
        (0x01 << spe_epilogue_type::MinMaxClip) |   //
        (0x01 << spe_epilogue_type::InplaceADD)>(   //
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
    constexpr int64_t mb           = 32;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 16;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;

    auto * scale =
        reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                       nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    // bias may be nullptr
    auto * bias = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                                 nci * epilogue_params->parameters.AddBias.bias_stride_0);

    _spe_fp16_ in_scale = (_spe_fp16_) epilogue_params->parameters.InplaceAddOrMul.rhs_scale;
    _spe_fp16_ in_zp    = (_spe_fp16_) epilogue_params->parameters.InplaceAddOrMul.rhs_zero_point;

    _spe_fp16_ out_scale = (_spe_fp16_) epilogue_params->parameters.InplaceAddOrMul.out_scale;
    _spe_fp16_ out_zp    = (_spe_fp16_) epilogue_params->parameters.InplaceAddOrMul.out_zero_point;
    _spe_fp16_ min_f     = (_spe_fp16_) epilogue_params->parameters.MinMaxClip.f_min_value;
    _spe_fp16_ max_f     = (_spe_fp16_) epilogue_params->parameters.MinMaxClip.f_max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0] * src_mb_count) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias  = reinterpret_cast<int8_t *>(bias);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * src_nb_count * out_stride[1];

            _spe_mmt4d_repack_quantize_s8s8s8_m32n32k16_hp_rq_bias_clip_inplaceadd(
                lhs_ptr, temp_rhs, temp_bias, temp_scale, temp_out, out_stride[0], out_stride[1], kc, CountM, SubCountN,
                in_zp, in_scale, out_zp, out_scale, min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d_repack_quantize<                     //
    int8_t,                                         //
    int8_t,                                         //
    _spe_fp16_,                                     //
    spe_kernel_block_m32n32k16,                     //
    EPILOGUE_TYPE_INPLACE_ADD>(                     //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
    int64_t m,                                      //
    int64_t n,                                      //
    int64_t k,                                      //
    int64_t m_start,                                //
    int64_t n_start,                                // for epilogue
    void *  epilogue                                //
) {
    constexpr int64_t mb     = 32;
    constexpr int64_t nb     = 32;
    constexpr int64_t kb     = 16;
    constexpr int64_t nk_div = nb / kb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;

    auto * scale =
        reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                       nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale = reinterpret_cast<int8_t *>(scale);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * nk_div * out_stride[1];
            _spe_mmt4d_repack_s8s8f16_m32n32k16_hp_inplaceadd(lhs_ptr, temp_rhs, nullptr, temp_scale, temp_out, kc,
                                                              CountM, SubCountN);
        }
    }
}

template <>
void spe_mmt4d_repack_quantize<                     //
    int8_t,                                         //
    int8_t,                                         //
    _spe_fp16_,                                     //
    spe_kernel_block_m32n32k16,                     //
    EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),      //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
    int64_t m,                                      //
    int64_t n,                                      //
    int64_t k,                                      //
    int64_t m_start,                                //
    int64_t n_start,                                // for epilogue
    void *  epilogue                                //
) {
    constexpr int64_t mb           = 32;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 16;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;

    auto * scale =
        reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                       nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    auto * bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                            nci * epilogue_params->parameters.AddBias.bias_stride_0);
    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto *     lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *     rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *     out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_fp16_ min_f   = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.min_value);
    _spe_fp16_ max_f   = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.max_value);

    int64_t CountM, SubCountN;
    size_t  kc = CountK;
    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0] * src_mb_count) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias  = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * src_nb_count * out_stride[1];
            _spe_mmt4d_repack_s8s8f16_m32n32k16_hp_bias_clip(lhs_ptr, temp_rhs, temp_bias, temp_scale, temp_out,
                                                             out_stride[0], out_stride[1], kc, CountM, SubCountN, min_f,
                                                             max_f);
        }
    }
}
}  // namespace mlir::speir::spekernel::ime2
