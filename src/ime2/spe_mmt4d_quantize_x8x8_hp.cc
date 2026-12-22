// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_quantize_x8x8_hp_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_mmt4d_quantize<int8_t,
                        int8_t,
                        int8_t,
                        spe_kernel_block_m32n32k16,
                        false,
                        (0x01 << spe_epilogue_type::HP_REQUANT) | (0x01 << spe_epilogue_type::HP_ADD_BIAS) |
                            (0x01 << spe_epilogue_type::MinMaxClip)>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
                                                                     MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
                                                                     MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                     int64_t m,
                                                                     int64_t n,
                                                                     int64_t k,
                                                                     int64_t m_start,
                                                                     int64_t n_start,
                                                                     void *  epilogue) {
    constexpr int64_t mb = 32;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 16;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;

    auto * scale =
        reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                       nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    auto * bias =
        epilogue_params->parameters.AddBias.bias ?
            reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                           nci * epilogue_params->parameters.AddBias.bias_stride_0) :
            nullptr;

    const int64_t bias_stride0 = epilogue_params->parameters.AddBias.bias_stride_0;

    _spe_fp16_ min_f = (_spe_fp16_) epilogue_params->parameters.MinMaxClip.min_value;
    _spe_fp16_ max_f = (_spe_fp16_) epilogue_params->parameters.MinMaxClip.max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;

#ifndef SPE_MMT4D_DISABLE_K32_FASTPATH
    if (CountK == 2) {
        auto * temp_rhs   = rhs_ptr;
        auto * temp_scale = reinterpret_cast<int8_t *>(scale);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            auto * temp_bias = bias ? reinterpret_cast<int8_t *>(bias) + nc * bias_stride0 : nullptr;
            SubCountN        = std::min(n - ni, nb);
            auto temp_out    = out_ptr + nc * nb;

            if (SubCountN == nb) {
                _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip_k32_mloop(lhs_ptr, temp_rhs, temp_bias, temp_scale,
                                                                        temp_out, lhs_stride[0], out_stride[0],
                                                                        out_stride[1], m, SubCountN, min_f, max_f);
                continue;
            }

            auto * loop_lhs = lhs_ptr;
            auto * loop_out = temp_out;
            for (int64_t mi = 0; mi < m; mi += mb, loop_lhs += lhs_stride[0], loop_out += out_stride[0]) {
                CountM = std::min(m - mi, mb);
                _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip(loop_lhs, temp_rhs, temp_bias, temp_scale, loop_out,
                                                              out_stride[1], kc, CountM, SubCountN, min_f, max_f);
            }
        }
        return;
    }
#endif

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale = reinterpret_cast<int8_t *>(scale);
        CountM              = std::min(m - mi, mb);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            auto * temp_bias = bias ? reinterpret_cast<int8_t *>(bias) + nc * bias_stride0 : nullptr;
            SubCountN        = std::min(n - ni, nb);
            auto temp_out    = out_ptr + nc * nb;
            _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip(lhs_ptr, temp_rhs, temp_bias, temp_scale, temp_out,
                                                          out_stride[1], kc, CountM, SubCountN, min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d_quantize<int8_t,
                        int8_t,
                        int8_t,
                        spe_kernel_block_m32n32k16,
                        false,
                        (0x01 << spe_epilogue_type::HP_REQUANT) | (0x01 << spe_epilogue_type::HP_ADD_BIAS) |
                            (0x01 << spe_epilogue_type::MinMaxClip) | (0x01 << spe_epilogue_type::InplaceADD)>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_start,
    int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 32;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 16;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;

    auto * scale =
        reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                       nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    auto * bias =
        epilogue_params->parameters.AddBias.bias ?
            reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                           nci * epilogue_params->parameters.AddBias.bias_stride_0) :
            nullptr;
    const int64_t bias_stride0 = epilogue_params->parameters.AddBias.bias_stride_0;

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

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        CountM        = std::min(m - mi, mb);
        auto temp_rhs = rhs_ptr;

        int8_t * temp_scale = reinterpret_cast<int8_t *>(scale);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0) {
            auto * temp_bias = bias ? reinterpret_cast<int8_t *>(bias) + nc * bias_stride0 : nullptr;
            SubCountN        = std::min(n - ni, nb);
            auto   temp_out  = out_ptr + nc * nb;
            size_t kc        = CountK;

            _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip_inplaceadd(lhs_ptr, temp_rhs, temp_bias, temp_scale, temp_out,
                                                                     out_stride[1], kc, CountM, SubCountN, in_zp,
                                                                     in_scale, out_zp, out_scale,

                                                                     min_f, max_f);
        }
    }
}

}  // namespace mlir::speir::spekernel::ime2
