// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_transb_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_mmt4d_transb<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m8n16k8,
    true,                                             //
    (0x01 << spe_epilogue_type::ADD_BIAS) |           //
        (0x01 << spe_epilogue_type::MinMaxClip)       //
    >(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = _spe_fp16_;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m8n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m8n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m8n16k8::kb;
    auto *  epilogue_params      = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                  = n_start / Nr;
    // bias may be nullptr
    auto *  bias                 = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                       reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                       nullptr;
    [[maybe_unused]] float min_f = numeric_limits_min<float>();
    [[maybe_unused]] float max_f = numeric_limits_max<float>();

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t       aoffset = Kr << 1;
    volatile size_t       mblock;
    volatile size_t       dst_offset = out_stride[1];
    volatile size_t       bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile _spe_fp16_ * bbuffer    = reinterpret_cast<_spe_fp16_ *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                          = std::min((int64_t) (m - mm), Mr);
        volatile _spe_fp16_ * abuffer   = reinterpret_cast<_spe_fp16_ *>(lhs_ptr);
        volatile _spe_fp16_ * cbuffer   = reinterpret_cast<_spe_fp16_ *>(out_ptr);
        volatile _spe_fp16_ * temp_bias = reinterpret_cast<_spe_fp16_ *>(bias);

        _spe_mmt4d_transb_fp16_m8n16k8_aligned_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                         (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                         (void *) cbuffer, dst_offset, min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m8n16k8,
    true,                                             //
    EPILOGUE_TYPE_NONE                                //
    >(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = _spe_fp16_;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m8n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m8n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m8n16k8::kb;
    auto *  epilogue_params      = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                  = n_start / Nr;
    // bias may be nullptr
    auto *  bias                 = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                       reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                       nullptr;
    [[maybe_unused]] float min_f = numeric_limits_min<float>();
    [[maybe_unused]] float max_f = numeric_limits_max<float>();

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t       aoffset = Kr << 1;
    volatile size_t       mblock;
    volatile size_t       dst_offset = out_stride[1];
    volatile size_t       bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile _spe_fp16_ * bbuffer    = reinterpret_cast<_spe_fp16_ *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                          = std::min((int64_t) (m - mm), Mr);
        volatile _spe_fp16_ * abuffer   = reinterpret_cast<_spe_fp16_ *>(lhs_ptr);
        volatile _spe_fp16_ * cbuffer   = reinterpret_cast<_spe_fp16_ *>(out_ptr);
        volatile _spe_fp16_ * temp_bias = reinterpret_cast<_spe_fp16_ *>(bias);

        _spe_mmt4d_transb_fp16_m8n16k8_aligned_none(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                    (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                    (void *) cbuffer, dst_offset, min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m4n16k8,
    true,                                             //
    (0x01 << spe_epilogue_type::ADD_BIAS) |           //
        (0x01 << spe_epilogue_type::MinMaxClip)       //
    >(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = _spe_fp16_;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m4n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m4n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m4n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t         Kc      = (k + Kr - 1) / Kr;
    const int64_t         Mc      = (m + Mr - 1) / Mr;
    const int64_t         Nc      = (n + Nr - 1) / Nr;
    auto *                lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *                rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *                out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);
    volatile size_t       aoffset = Kr << 1;
    volatile size_t       mblock;
    volatile size_t       dst_offset = out_stride[1];
    volatile size_t       bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile _spe_fp16_ * bbuffer    = reinterpret_cast<_spe_fp16_ *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                          = std::min((int64_t) (m - mm), Mr);
        volatile _spe_fp16_ * abuffer   = reinterpret_cast<_spe_fp16_ *>(lhs_ptr);
        volatile _spe_fp16_ * cbuffer   = reinterpret_cast<_spe_fp16_ *>(out_ptr);
        volatile _spe_fp16_ * temp_bias = reinterpret_cast<_spe_fp16_ *>(bias);

        _spe_mmt4d_transb_fp16_m4n16k8_aligned_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                         (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                         (void *) cbuffer, dst_offset, min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m8n16k8,
    false,                                            //
    (0x01 << spe_epilogue_type::ADD_BIAS) |           //
        (0x01 << spe_epilogue_type::MinMaxClip)       //
    >(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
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

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    // bias may be nullptr
    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + (n_start / nb) * bias_stride_0;

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);
    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain  = (n - ni) > nb ? nb : (n - ni);
            auto * bias_temp = bias ? bias + (ni / nb) * bias_stride_0 : nullptr;
            _spe_mmt4d_transb_fp16_m8n16k8_exact_bias_clip(m_remain, n_remain, CountK, lhs_ptr,
                                                           rhs_ptr + (ni / nb) * rhs_stride[0], bias_temp,
                                                           out_ptr + ni * 2, out_stride[1], min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d_transb<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m8n16k8,
    false,                                            //
    EPILOGUE_TYPE_NONE                                //
    >(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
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

    const int64_t bias_stride_0 =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias_stride_0 : 0;
    // bias may be nullptr
    auto * bias = reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) + (n_start / nb) * bias_stride_0;

    auto min_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_min_value);
    auto max_f = static_cast<_spe_fp16_>(epilogue_params->parameters.MinMaxClip.f_max_value);

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain  = (n - ni) > nb ? nb : (n - ni);
            auto * bias_temp = bias ? bias + (ni / nb) * bias_stride_0 : nullptr;
            _spe_mmt4d_transb_fp16_m8n16k8_exact_none(m_remain, n_remain, CountK, lhs_ptr,
                                                      rhs_ptr + (ni / nb) * rhs_stride[0], bias_temp, out_ptr + ni * 2,
                                                      out_stride[1], min_f, max_f);
        }
    }
}

template <>
void spe_mmt4d_transb<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m8n16k8,
    false,                                            //
    EPILOGUE_TYPE_MULSCALAR                           //
    >(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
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
    auto              mul_scalar      = epilogue_params->parameters.MulScalar.mul_scalar;

    const int64_t CountK  = (k + kb - 1) / kb;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    for (size_t mi = 0; mi < m; mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        size_t m_remain = (m - mi) > mb ? mb : (m - mi);

        for (size_t ni = 0; ni < n; ni += nb) {
            size_t n_remain = (n - ni) > nb ? nb : (n - ni);
            _spe_mmt4d_transb_fp16_m8n16k8_exact_mulscalar(m_remain, n_remain, CountK, lhs_ptr,
                                                           rhs_ptr + (ni / nb) * rhs_stride[0], out_ptr + ni * 2,
                                                           out_stride[1], mul_scalar);
        }
    }
}

template <>
void spe_mmt4d_transb<  //
    _spe_fp16_,
    _spe_fp16_,
    _spe_fp16_,
    spe_kernel_block_m4n16k8,
    false,                                            //
    (0x01 << spe_epilogue_type::ADD_BIAS) |           //
        (0x01 << spe_epilogue_type::MinMaxClip)       //
    >(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = _spe_fp16_;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m4n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m4n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m4n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t         Kc      = (k + Kr - 1) / Kr;
    const int64_t         Mc      = (m + Mr - 1) / Mr;
    const int64_t         Nc      = (n + Nr - 1) / Nr;
    auto *                lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *                rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *                out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);
    volatile size_t       aoffset = Kr << 1;
    volatile size_t       mblock;
    volatile size_t       dst_offset = Nr << 1;
    volatile size_t       bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile _spe_fp16_ * bbuffer    = reinterpret_cast<_spe_fp16_ *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                          = std::min((int64_t) (m - mm), Mr);
        volatile _spe_fp16_ * abuffer   = reinterpret_cast<_spe_fp16_ *>(lhs_ptr);
        volatile _spe_fp16_ * cbuffer   = reinterpret_cast<_spe_fp16_ *>(out_ptr);
        volatile _spe_fp16_ * temp_bias = reinterpret_cast<_spe_fp16_ *>(bias);

        _spe_mmt4d_transb_fp16_m4n16k8_exact_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                       (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                       (void *) cbuffer, dst_offset, out_stride[1], min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    float,
    float,
    float,
    spe_kernel_block_m8n16k8,
    true,                                        //
    (0x01 << spe_epilogue_type::ADD_BIAS) |      //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = float;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m8n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m8n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m8n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = out_stride[1];
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                     = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer   = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer   = reinterpret_cast<float *>(out_ptr);
        volatile float * temp_bias = reinterpret_cast<float *>(bias);

        _spe_mmt4d_transb_fp32_m8n16k8_aligned_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                         (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                         (void *) cbuffer, dst_offset, min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    float,
    float,
    float,
    spe_kernel_block_m8n16k8,
    true,                                        //
    EPILOGUE_TYPE_NONE                           //
    >(MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = float;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m8n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m8n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m8n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = out_stride[1];
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                     = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer   = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer   = reinterpret_cast<float *>(out_ptr);
        volatile float * temp_bias = reinterpret_cast<float *>(bias);

        _spe_mmt4d_transb_fp32_m8n16k8_aligned_none(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                    (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                    (void *) cbuffer, dst_offset, min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    float,
    float,
    float,
    spe_kernel_block_m4n16k8,
    true,                                        //
    (0x01 << spe_epilogue_type::ADD_BIAS) |      //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = float;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m4n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m4n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m4n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = out_stride[1];
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                     = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer   = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer   = reinterpret_cast<float *>(out_ptr);
        volatile float * temp_bias = reinterpret_cast<float *>(bias);

        _spe_mmt4d_transb_fp32_m4n16k8_aligned_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                         (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                         (void *) cbuffer, dst_offset, min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    float,
    float,
    float,
    spe_kernel_block_m8n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::ADD_BIAS) |      //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = float;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m8n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m8n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m8n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = Nr << 2;
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                     = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer   = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer   = reinterpret_cast<float *>(out_ptr);
        volatile float * temp_bias = reinterpret_cast<float *>(bias);

        _spe_mmt4d_transb_fp32_m8n16k8_exact_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                       (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                       (void *) cbuffer, dst_offset, out_stride[1], min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    float,
    float,
    float,
    spe_kernel_block_m8n16k8,
    false,                                       //
    EPILOGUE_TYPE_NONE                           //
    >(MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = float;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m8n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m8n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m8n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = Nr << 2;
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                     = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer   = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer   = reinterpret_cast<float *>(out_ptr);
        volatile float * temp_bias = reinterpret_cast<float *>(bias);

        _spe_mmt4d_transb_fp32_m8n16k8_exact_none(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                  (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                  (void *) cbuffer, dst_offset, out_stride[1], min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<  //
    float,
    float,
    float,
    spe_kernel_block_m4n16k8,
    false,                                       //
    (0x01 << spe_epilogue_type::ADD_BIAS) |      //
        (0x01 << spe_epilogue_type::MinMaxClip)  //
    >(MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),  //
      MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),  //
      int64_t m,
      int64_t n,
      int64_t k,        //
      int64_t m_start,
      int64_t n_start,  // for epilogue
      void *  epilogue  //
) {
    using out_type                  = float;
    constexpr size_t  epilogue_type = (0x01 << spe_epilogue_type::ADD_BIAS) | (0x01 << spe_epilogue_type::MinMaxClip);
    constexpr int64_t Nr            = spe_kernel_block_m4n16k8::nb;
    constexpr int64_t Mr            = spe_kernel_block_m4n16k8::mb;
    constexpr int64_t Kr            = spe_kernel_block_m4n16k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = Nr << 2;
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                     = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer   = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer   = reinterpret_cast<float *>(out_ptr);
        volatile float * temp_bias = reinterpret_cast<float *>(bias);

        _spe_mmt4d_transb_fp32_m4n16k8_exact_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                       (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                       (void *) cbuffer, dst_offset, out_stride[1], min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_start,
    int64_t n_start,
    void *  epilogue) {
    using out_type                 = float;
    constexpr int64_t Nr           = spe_kernel_block_m8n32k8::nb;
    constexpr int64_t Mr           = spe_kernel_block_m8n32k8::mb;
    constexpr int64_t Kr           = spe_kernel_block_m8n32k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = Nr << 2;
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                     = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer   = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer   = reinterpret_cast<float *>(out_ptr);
        volatile float * temp_bias = reinterpret_cast<float *>(bias);

        _spe_mmt4d_transb_fp32_m8n32k8_exact_bias_clip(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                       (const void *) bbuffer, (void *) temp_bias, bias_off,
                                                       (void *) cbuffer, dst_offset, out_stride[1], min_f, max_f);
    }
}

template <>
void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_NONE>(
    MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_start,
    int64_t n_start,
    void *  epilogue) {
    using out_type                 = float;
    constexpr int64_t Nr           = spe_kernel_block_m8n32k8::nb;
    constexpr int64_t Mr           = spe_kernel_block_m8n32k8::mb;
    constexpr int64_t Kr           = spe_kernel_block_m8n32k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = Nr << 2;
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                   = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer = reinterpret_cast<float *>(out_ptr);

        _spe_mmt4d_transb_fp32_m8n32k8_exact_none(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                  (const void *) bbuffer, (void *) cbuffer, dst_offset, out_stride[1]);
    }
}

template <>
void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_MULSCALAR>(
    MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_start,
    int64_t n_start,
    void *  epilogue) {
    using out_type                 = float;
    constexpr int64_t Nr           = spe_kernel_block_m8n32k8::nb;
    constexpr int64_t Mr           = spe_kernel_block_m8n32k8::mb;
    constexpr int64_t Kr           = spe_kernel_block_m8n32k8::kb;
    auto *  epilogue_params        = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    auto    mul_scalar             = epilogue_params->parameters.MulScalar.mul_scalar;
    int64_t nci                    = n_start / Nr;
    // bias may be nullptr
    auto *  bias                   = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                         reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                                         nullptr;
    [[maybe_unused]] float   min_f = numeric_limits_min<out_type>();
    [[maybe_unused]] float   max_f = numeric_limits_max<out_type>();
    [[maybe_unused]] int32_t min_i = static_cast<int32_t>(numeric_limits_min<out_type>());
    [[maybe_unused]] int32_t max_i = static_cast<int32_t>(numeric_limits_max<out_type>());

    if (epilogue_params) {
        min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
        max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

        min_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.min_value);
        max_i = static_cast<int32_t>(epilogue_params->parameters.MinMaxClip.max_value);
    }

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = Nr << 2;
    volatile size_t  bias_off   = epilogue_params->parameters.AddBias.bias_stride_0;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                   = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer = reinterpret_cast<float *>(out_ptr);

        _spe_mmt4d_transb_fp32_m8n32k8_exact_mulscalar(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                       (const void *) bbuffer, (void *) cbuffer, dst_offset,
                                                       out_stride[1], mul_scalar);
    }
}

template <>
void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_MULSCALAR>(
    MEMREF_ARGDEF_STRIDEN_CXX(float, lhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, rhs, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_start,
    int64_t n_start,
    void *  epilogue) {
    using out_type         = float;
    constexpr int64_t Nr   = spe_kernel_block_m8n16k8::nb;
    constexpr int64_t Mr   = spe_kernel_block_m8n16k8::mb;
    constexpr int64_t Kr   = spe_kernel_block_m8n16k8::kb;
    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    auto   mul_scalar      = epilogue_params->parameters.MulScalar.mul_scalar;

    const int64_t Kc      = (k + Kr - 1) / Kr;
    const int64_t Mc      = (m + Mr - 1) / Mr;
    const int64_t Nc      = (n + Nr - 1) / Nr;
    auto *        lhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(lhs) + lhs_offset);
    auto *        rhs_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(rhs) + rhs_offset);
    auto *        out_ptr = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(out) + out_offset);

    volatile size_t  aoffset = Kr << 2;
    volatile size_t  mblock;
    volatile size_t  dst_offset = Nr << 2;
    volatile float * bbuffer    = reinterpret_cast<float *>(rhs_ptr);
    for (size_t mm = 0; mm < m; mm += Mr, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]) {
        mblock                   = std::min((int64_t) (m - mm), Mr);
        volatile float * abuffer = reinterpret_cast<float *>(lhs_ptr);
        volatile float * cbuffer = reinterpret_cast<float *>(out_ptr);

        _spe_mmt4d_transb_fp32_m8n16k8_exact_mulscalar(mblock, n, Kc, Nc, (const void *) abuffer, aoffset,
                                                       (const void *) bbuffer, (void *) cbuffer, dst_offset,
                                                       out_stride[1], mul_scalar);
    }
}

spe_mmt4d_transb_function_def get_spe_mmt4d_transb_function(const uint64_t         march,
                                                            const std::type_info & lhs_type,
                                                            const std::type_info & rhs_type,
                                                            const std::type_info & out_type,
                                                            std::array<int, 3>     kernel_block,
                                                            bool                   blockwise_output,
                                                            size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<size_t, std::type_index, std::type_index, std::type_index,
                                            std::array<int, 3>, bool, size_t, spe_mmt4d_transb_function_def>>
            func_table = {
                {
                 // fp16
                    { 32,
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 8, 16, 8 },
                      true,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, true,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 { 32,
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 8, 16, 8 },
                      true,
                      EPILOGUE_TYPE_NONE,
                      spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, true,
                                       EPILOGUE_TYPE_NONE> },
                 { 32,
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 4, 16, 8 },
                      true,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m4n16k8, true,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { 32,
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 8, 16, 8 },
                      false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { 32,
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 8, 16, 8 },
                      false,
                      EPILOGUE_TYPE_NONE,
                      spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                       EPILOGUE_TYPE_NONE> },
                 { 32,
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 8, 16, 8 },
                      false,
                      EPILOGUE_TYPE_MULSCALAR,
                      spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                       EPILOGUE_TYPE_MULSCALAR> },
                 { 32,
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      typeid(_spe_fp16_),
                      { 4, 16, 8 },
                      false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m4n16k8, false,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 // fp32
                    { 32,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 16, 8 },
                      true,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, true,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 { 32,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 16, 8 },
                      true,
                      EPILOGUE_TYPE_NONE,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, true, EPILOGUE_TYPE_NONE> },
                 { 32,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 4, 16, 8 },
                      true,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m4n16k8, true,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { 32,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 16, 8 },
                      false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { 32,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 16, 8 },
                      false,
                      EPILOGUE_TYPE_NONE,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE> },
                 { 32,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 16, 8 },
                      false,
                      EPILOGUE_TYPE_MULSCALAR,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_MULSCALAR> },
                 { 32,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 4, 16, 8 },
                      false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m4n16k8, false,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 { 128,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 32, 8 },
                      false,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 { 128,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 32, 8 },
                      false,
                      EPILOGUE_TYPE_NONE,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_NONE> },

                 { 128,
                      typeid(float),
                      typeid(float),
                      typeid(float),
                      { 8, 32, 8 },
                      false,
                      EPILOGUE_TYPE_MULSCALAR,
                      spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_MULSCALAR> },
                 }
        };
        for (const auto & [vector_info_def, lhs_type_def, rhs_type_def, out_type_def, kernel_block_def,
                           blockwise_output_def, epilogue_type_def, func_def] : func_table) {
            if ((vector_info_def == 0 || vector_info_def == arch_info.fields.vector_info) &&
                lhs_type_def == std::type_index(lhs_type) && rhs_type_def == std::type_index(rhs_type) &&
                out_type_def == std::type_index(out_type) && kernel_block_def[0] == kernel_block[0] &&
                kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
                blockwise_output_def == blockwise_output && epilogue_type_def == epilogue_type) {
                return func_def;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
