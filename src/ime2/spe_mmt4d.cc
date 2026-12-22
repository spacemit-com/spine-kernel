// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_mmt4d<
    _spe_fp16_, _spe_fp16_, _spe_fp16_,
    spe_kernel_block_m16n32k8,
    false,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 8;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + (n_start / nb) * bias_stride_0;

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);

            _spe_hpgemm_impl_m16n32k8_bias_minmax(m_remain, n_remain, CountK, lhs_ptr,
                                                  rhs_ptr + (ni / nb) * rhs_stride[0], bias + (ni / nb) * bias_stride_0,
                                                  out_ptr + ni * 2, out_stride[1], min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d<
    _spe_fp16_, _spe_fp16_, _spe_fp16_,
    spe_kernel_block_m16n32k8,
    false,
    EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 8;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + (n_start / nb) * bias_stride_0;

    float prelu_alpha = epilogue_params->parameters.PReLU.alpha;
    auto  min_f       = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto  max_f       = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);

            _spe_hpgemm_impl_m16n32k8_bias_prelu_minmax(
                m_remain, n_remain, CountK, lhs_ptr, rhs_ptr + (ni / nb) * rhs_stride[0],
                bias + (ni / nb) * bias_stride_0, out_ptr + ni * 2, out_stride[1], prelu_alpha, min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d<
    _spe_fp16_, _spe_fp16_, _spe_fp16_,
    spe_kernel_block_m16n32k8,
    false,
    EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 8;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + (n_start / nb) * bias_stride_0;

    float leaky_alpha = epilogue_params->parameters.LeakyRelu.alpha;
    auto  min_f       = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto  max_f       = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);

            _spe_hpgemm_impl_m16n32k8_bias_leakyrelu_minmax(
                m_remain, n_remain, CountK, lhs_ptr, rhs_ptr + (ni / nb) * rhs_stride[0],
                bias + (ni / nb) * bias_stride_0, out_ptr + ni * 2, out_stride[1], leaky_alpha, min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d<
    _spe_fp16_, _spe_fp16_, _spe_fp16_,
    spe_kernel_block_m16n32k8,
    false,
    EPILOGUE_TYPE_NONE>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 8;

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);

            _spe_hpgemm_impl_m16n32k8_none(m_remain, n_remain, CountK, lhs_ptr, rhs_ptr + (ni / nb) * rhs_stride[0],
                                           out_ptr + ni * 2, out_stride[1]);
        }
    }
}

template <>
void spe_mmt4d<
    _spe_fp16_, _spe_fp16_, _spe_fp16_,
    spe_kernel_block_m16n32k8,
    false,
    EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 8;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<_spe_fp16_> *>(epilogue);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + (n_start / nb) * bias_stride_0;

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);

            _spe_hpgemm_impl_m16n32k8_hp_bias_minmax(
                m_remain, n_remain, CountK, lhs_ptr, rhs_ptr + (ni / nb) * rhs_stride[0],
                bias + (ni / nb) * bias_stride_0, out_ptr + ni * 2, out_stride[1], min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d<
    _spe_fp16_, _spe_fp16_, _spe_fp16_,
    spe_kernel_block_m16n32k8,
    false,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 8;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + (n_start / nb) * bias_stride_0;

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);

            _spe_hpgemm_impl_m16n32k8_bias_minmax_inplace_add(
                m_remain, n_remain, CountK, lhs_ptr, rhs_ptr + (ni / nb) * rhs_stride[0],
                bias + (ni / nb) * bias_stride_0, out_ptr + ni * 2, out_stride[1], min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d<
    _spe_fp16_, _spe_fp16_, _spe_fp16_,
    spe_kernel_block_m16n32k8,
    false,
    EPILOGUE_TYPE_MULSCALAR>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start,
    void *  epilogue) {
    constexpr int64_t mb = 16;
    constexpr int64_t nb = 32;
    constexpr int64_t kb = 8;

    auto * epilogue_params = reinterpret_cast<spe_epilogue_params_t<float> *>(epilogue);

    _spe_fp16_ mul_scalar = static_cast<_spe_fp16_>(epilogue_params->parameters.MulScalar.mul_scalar);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);

            _spe_hpgemm_impl_m16n32k8_mulscalar(m_remain, n_remain, CountK, lhs_ptr,
                                                rhs_ptr + (ni / nb) * rhs_stride[0], out_ptr + ni * 2, out_stride[1],
                                                mul_scalar);
        }
    }
}

spe_mmt4d_function_def get_spe_mmt4d_function(const uint64_t         march,
                                              const std::type_info & lhs_type,
                                              const std::type_info & rhs_type,
                                              const std::type_info & out_type,
                                              std::array<int, 3>     kernel_block,
                                              bool                   blockwise_output,
                                              size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        using mmt4d_dispatch_entry_t =
            std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, bool, size_t, spe_mmt4d_function_def>;

        static const std::vector<mmt4d_dispatch_entry_t> func_table = {
            mmt4d_dispatch_entry_t{
                typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>,
            },
            mmt4d_dispatch_entry_t{
                typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
                EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP,
                spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                          EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP>,
            },
            mmt4d_dispatch_entry_t{
                typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
                EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP,
                spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                          EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP>,
            },
            mmt4d_dispatch_entry_t{
                typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
                spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>,
            },
            mmt4d_dispatch_entry_t{
                typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
                EPILOGUE_TYPE_NONE,
                spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                          EPILOGUE_TYPE_NONE>,
            },
            mmt4d_dispatch_entry_t{
                typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD,
                spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD>,
            },
            mmt4d_dispatch_entry_t{
                typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { 16, 32, 8 }, false,
                EPILOGUE_TYPE_MULSCALAR,
                spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                          EPILOGUE_TYPE_MULSCALAR>,
            },
        };

        for (const auto & [lhs_type_def, rhs_type_def, out_type_def, kernel_block_def, blockwise_output_def,
                           epilogue_type_def, func_def] : func_table) {
            if (lhs_type_def == std::type_index(lhs_type) && rhs_type_def == std::type_index(rhs_type) &&
                out_type_def == std::type_index(out_type) && kernel_block_def[0] == kernel_block[0] &&
                kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
                blockwise_output_def == blockwise_output && epilogue_type_def == epilogue_type) {
                return func_def;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
