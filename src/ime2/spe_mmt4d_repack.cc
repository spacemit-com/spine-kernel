// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_repack_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_mmt4d_repack<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m16n32k8,                  //
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(         //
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
    constexpr int64_t mb           = 16;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 8;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;

    // bias may be nullptr
    auto * bias  = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                            nci * epilogue_params->parameters.AddBias.bias_stride_0);
    auto   min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    auto   max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0] * src_mb_count) {
        CountM             = std::min(m - mi, mb);
        auto     temp_rhs  = rhs_ptr;
        int8_t * temp_bias = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * src_nb_count * out_stride[1];
            _spe_mmt4d_repack_f16f16f16_m16n32k8_bias_clip(lhs_ptr, temp_rhs, temp_bias, temp_out, out_stride[0],
                                                           out_stride[1], CountK, CountM, SubCountN, min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d_repack<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m16n32k8,                       //
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),       //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),       //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),       //
    int64_t m,
    int64_t n,
    int64_t k,        //
    int64_t m_start,
    int64_t n_start,  // for epilogue
    void *  epilogue  //
) {
    constexpr int64_t mb           = 16;
    constexpr int64_t nb           = 32;
    constexpr int64_t kb           = 8;
    constexpr int64_t src_mb       = 8;
    constexpr int64_t src_nb       = 8;
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;

    // bias may be nullptr
    auto * bias  = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                                            nci * epilogue_params->parameters.AddBias.bias_stride_0);
    auto   min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    auto   max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    const int64_t CountK     = (k + kb - 1) / kb;
    const size_t  acc_stride = nb;

    auto * lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto * rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    int64_t CountM, SubCountN;
    size_t  kc = CountK;

    for (int64_t mi = 0, mc = 0; mi < m;
         mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0] * src_mb_count) {
        CountM             = std::min(m - mi, mb);
        auto     temp_rhs  = rhs_ptr;
        int8_t * temp_bias = reinterpret_cast<int8_t *>(bias);
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            SubCountN     = std::min(n - ni, nb);
            auto temp_out = out_ptr + nc * src_nb_count * out_stride[1];
            _spe_mmt4d_repack_f16f16f16_m16n32k8_bias_clip_inplaceadd(lhs_ptr, temp_rhs, temp_bias, temp_out,
                                                                       out_stride[0], out_stride[1], CountK, CountM,
                                                                       SubCountN, min_f, max_f);
        }
    }
}

spe_mmt4d_repack_function_def get_spe_mmt4d_repack_function(const uint64_t         march,
                                                            const std::type_info & lhs_type,
                                                            const std::type_info & rhs_type,
                                                            const std::type_info & out_type,
                                                            std::array<int, 3>     kernel_block,
                                                            size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>,
                                            size_t, spe_mmt4d_repack_function_def>>
            func_table = {
                {
                 { typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 16, 32, 8 },
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_repack<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 { typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 16, 32, 8 },
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD,
                      spe_mmt4d_repack<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD> },
                 }
        };
        for (const auto & [lhs_type_def, rhs_type_def, out_type_def, kernel_block_def, epilogue_type_def, func_def] :
             func_table) {
            if (lhs_type_def == std::type_index(lhs_type) && rhs_type_def == std::type_index(rhs_type) &&
                out_type_def == std::type_index(out_type) && kernel_block_def[0] == kernel_block[0] &&
                kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
                epilogue_type_def == epilogue_type) {
                return func_def;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
