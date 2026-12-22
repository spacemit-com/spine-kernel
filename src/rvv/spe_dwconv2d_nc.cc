// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_dwconv2d_nc_inner_kernel.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
template <typename in_type,
          typename weight_type,
          typename out_type,
          size_t kh,
          size_t kw,
          size_t stride_h,
          size_t stride_w,
          size_t epilogue_type>
void spe_dwconv2d_nc(void *                 in,
                     int64_t                in_offset,
                     std::array<int64_t, 2> in_stride,
                     void *                 weight,
                     int64_t                weight_offset,
                     std::array<int64_t, 2> weight_stride,
                     void *                 out,
                     int64_t                out_offset,
                     std::array<int64_t, 2> out_stride,
                     int64_t                ih,
                     int64_t                iw,
                     int64_t                cin,
                     int64_t                cout,
                     int64_t                group,
                     int64_t                channel_start,
                     void *                 epilogue) {
    int64_t group_cin       = cin / group;
    int64_t group_cout      = cout / group;
    int64_t ratio           = group_cout / group_cin;
    int64_t ratio_bytes     = ratio * sizeof(_spe_fp16_);
    auto    in_stride_0     = in_stride[0];
    auto    in_stride_1     = in_stride[1];
    auto    weight_stride_0 = weight_stride[0];
    auto    weight_stride_1 = weight_stride[1];
    auto    out_stride_0    = out_stride[0];
    auto    out_stride_1    = out_stride[1];
    auto *  epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    [[maybe_unused]] const auto min_i = epilogue_params->parameters.MinMaxClip.min_value;
    [[maybe_unused]] const auto max_i = epilogue_params->parameters.MinMaxClip.max_value;
    [[maybe_unused]] const auto min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] const auto max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto *  accumulator_buffer = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);
    // bias may be nullptr
    float * bias               = epilogue_params->parameters.AddBias.bias ?
                                     reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                                     nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int64_t oh = (ih - kh) / stride_h + 1;
    int64_t ow = (iw - kw) / stride_w + 1;

    weight_type * weight_pptr[kh * kw];
    in_type *     in_pptr[kh * kw];
    for (int64_t khi = 0, i = 0; khi < kh; ++khi) {
        for (int64_t kwi = 0; kwi < kw; ++kwi) {
            weight_pptr[i++] =
                reinterpret_cast<weight_type *>(weight_ptr + khi * weight_stride_0 + kwi * weight_stride_1);
        }
    }

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            auto * tmp_out_ptr = reinterpret_cast<out_type *>(out_ptr + ohi * out_stride_0 + owi * out_stride_1);
            for (int64_t khi = 0, i = 0; khi < kh; ++khi) {
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    in_pptr[i++] = reinterpret_cast<in_type *>(in_ptr + (ohi * stride_h + khi) * in_stride_0 +
                                                               (owi * stride_w + kwi) * in_stride_1);
                }
            }

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
            size_t cvl = __riscv_vsetvl_e16mf2(cin);
            for (int64_t ci = 0; ci < cin; ci += cvl) {
                auto cblock             = cin - ci;
                cvl                     = __riscv_vsetvl_e16mf2(cblock);
                vfloat32m1_t reduce_sum = __riscv_vfmv_v_f_f32m1(0, cvl);
                for (int64_t idx = 0; idx < kh * kw; ++idx) {
                    vfloat16mf2_t a0 = __riscv_vle16_v_f16mf2(&in_pptr[idx][ci], cvl);
                    vfloat16mf2_t w0 = __riscv_vle16_v_f16mf2(&weight_pptr[idx][ci], cvl);
                    reduce_sum       = __riscv_vfwmacc_vv_f32m1(reduce_sum, a0, w0, cvl);
                }

                if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
                    if (bias) {
                        vfloat32m1_t bias_f32 = __riscv_vle32_v_f32m1(&bias[ci], cvl);
                        reduce_sum            = __riscv_vfadd_vv_f32m1(reduce_sum, bias_f32, cvl);
                    }
                    __riscv_vsetvl_e32m1(cvl);
                    reduce_sum = __riscv_vfmax_vf_f32m1(reduce_sum, min_f, cvl);
                    reduce_sum = __riscv_vfmin_vf_f32m1(reduce_sum, max_f, cvl);
                }
                __riscv_vsetvl_e16mf2(cvl);
                vfloat16mf2_t reduce_sum_f16 = __riscv_vfncvt_f_f_w_f16mf2(reduce_sum, cvl);
                __riscv_vsse16_v_f16mf2(tmp_out_ptr, ratio_bytes, reduce_sum_f16, cvl);
                tmp_out_ptr += ratio * cvl;
            }
#endif
        }
    }
}

template <>
void spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto    in_stride_0     = in_stride[0];
    auto    in_stride_1     = in_stride[1];
    auto    weight_stride_0 = weight_stride[0];
    auto    weight_stride_1 = weight_stride[1];
    auto    out_stride_0    = out_stride[0];
    auto    out_stride_1    = out_stride[1];
    auto *  epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const auto min_f  = epilogue_params->parameters.MinMaxClip.f_min_value;
    const auto max_f  = epilogue_params->parameters.MinMaxClip.f_max_value;
    // bias may be nullptr
    float * bias            = epilogue_params->parameters.AddBias.bias ?
                                  reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                                  nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 3) / 1 + 1;
    const int64_t ow = (iw - 3) / 1 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e16mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(_spe_fp16_);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            dwconv_k3s1d1_b1(in_ptr + ci * 2, in_stride_0, in_stride_1, weight_ptr + ci * 2, weight_stride_0,
                             weight_stride_1, out_ptr + ci * ratio * 2, out_stride_0, out_stride_1, oh, ow, c_remain,
                             ratio_bytes, bias + ci, min_f, max_f);
        } else {
            dwconv_k3s1d1_b1(in_ptr + ci * 2, in_stride_0, in_stride_1, weight_ptr + ci * 2, weight_stride_0,
                             weight_stride_1, out_ptr + ci * ratio * 2, out_stride_0, out_stride_1, oh, ow, c_remain,
                             ratio_bytes, nullptr, min_f, max_f);
        }
    }
}

template <>
void spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto    in_stride_0     = in_stride[0];
    auto    in_stride_1     = in_stride[1];
    auto    weight_stride_0 = weight_stride[0];
    auto    weight_stride_1 = weight_stride[1];
    auto    out_stride_0    = out_stride[0];
    auto    out_stride_1    = out_stride[1];
    auto *  epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const auto min_f  = epilogue_params->parameters.MinMaxClip.f_min_value;
    const auto max_f  = epilogue_params->parameters.MinMaxClip.f_max_value;
    // bias may be nullptr
    float * bias            = epilogue_params->parameters.AddBias.bias ?
                                  reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                                  nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 3) / 2 + 1;
    const int64_t ow = (iw - 3) / 2 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e16mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(_spe_fp16_);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            dwconv_k3s2d1_b1(in_ptr + ci * 2, in_stride_0, in_stride_1, weight_ptr + ci * 2, weight_stride_0,
                             weight_stride_1, out_ptr + ci * ratio * 2, out_stride_0, out_stride_1, oh, ow, c_remain,
                             ratio_bytes, bias + ci, min_f, max_f);
        } else {
            dwconv_k3s2d1_b1(in_ptr + ci * 2, in_stride_0, in_stride_1, weight_ptr + ci * 2, weight_stride_0,
                             weight_stride_1, out_ptr + ci * ratio * 2, out_stride_0, out_stride_1, oh, ow, c_remain,
                             ratio_bytes, nullptr, min_f, max_f);
        }
    }
}

template <>
void spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    using in_type                = _spe_fp16_;
    using weight_type            = _spe_fp16_;
    using out_type               = _spe_fp16_;
    const size_t kh              = 5;
    const size_t kw              = 5;
    const size_t stride_h        = 1;
    const size_t stride_w        = 1;
    const size_t epilogue_type   = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    auto         in_stride_0     = in_stride[0];
    auto         in_stride_1     = in_stride[1];
    auto         weight_stride_0 = weight_stride[0];
    auto         weight_stride_1 = weight_stride[1];
    auto         out_stride_0    = out_stride[0];
    auto         out_stride_1    = out_stride[1];
    auto *       epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    [[maybe_unused]] const auto min_i = epilogue_params->parameters.MinMaxClip.min_value;
    [[maybe_unused]] const auto max_i = epilogue_params->parameters.MinMaxClip.max_value;
    [[maybe_unused]] const auto min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] const auto max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto * accumulator_buffer = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int64_t oh = (ih - kh) / stride_h + 1;
    int64_t ow = (iw - kw) / stride_w + 1;

    weight_type * weight_pptr[kh * kw];
    in_type *     in_pptr[kw];
    size_t        cvl;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t cblock = __riscv_vsetvl_e16mf2(cin);
#endif
    size_t cblock_bytes         = cblock * sizeof(float);
    int64_t ratio_bytes         = ratio * sizeof(_spe_fp16_);
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (size_t ci = 0; ci < cin; ci += cvl) {
            auto cblock = cin - ci;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
            cvl = __riscv_vsetvl_e32m1(cblock);
#endif
            int64_t khi = 0;

            spe_dwconv2d_nc_ratio_fp16_1x5_bias_buffer(
                in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                khi * weight_stride_0 + ci * 2, weight_stride_1, nullptr, 0, 0, accumulator_buffer, 0, cblock_bytes,
                bias, ci * sizeof(float), weight_stride_1, ow, cvl, min_f, max_f, ratio_bytes);

            for (int64_t khi = 1; khi + 1 < kh; ++khi) {
                spe_dwconv2d_nc_ratio_fp16_1x5_buffer(
                    in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                    khi * weight_stride_0 + ci * 2, weight_stride_1, nullptr, 0, 0, accumulator_buffer, 0, cblock_bytes,
                    bias, ci * sizeof(float), weight_stride_1, ow, cvl, min_f, max_f, ratio_bytes);
            }

            khi = kh - 1;
            spe_dwconv2d_nc_ratio_fp16_1x5_buffer_ddr(
                in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                khi * weight_stride_0 + ci * 2, weight_stride_1, out_ptr, ohi * out_stride_0 + ci * ratio * 2,
                out_stride_1, accumulator_buffer, 0, cblock_bytes, bias, ci * sizeof(float), weight_stride_1, ow, cvl,
                min_f, max_f, ratio_bytes);
        }
    }
}

template <>
void spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin            = cin / group;
    int64_t group_cout           = cout / group;
    int64_t ratio                = group_cout / group_cin;
    using in_type                = _spe_fp16_;
    using weight_type            = _spe_fp16_;
    using out_type               = _spe_fp16_;
    const size_t kh              = 7;
    const size_t kw              = 7;
    const size_t stride_h        = 1;
    const size_t stride_w        = 1;
    const size_t epilogue_type   = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    auto         in_stride_0     = in_stride[0];
    auto         in_stride_1     = in_stride[1];
    auto         weight_stride_0 = weight_stride[0];
    auto         weight_stride_1 = weight_stride[1];
    auto         out_stride_0    = out_stride[0];
    auto         out_stride_1    = out_stride[1];
    auto *       epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    [[maybe_unused]] const auto min_i = epilogue_params->parameters.MinMaxClip.min_value;
    [[maybe_unused]] const auto max_i = epilogue_params->parameters.MinMaxClip.max_value;
    [[maybe_unused]] const auto min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] const auto max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto * accumulator_buffer = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int64_t oh = (ih - kh) / stride_h + 1;
    int64_t ow = (iw - kw) / stride_w + 1;

    weight_type * weight_pptr[kh * kw];
    in_type *     in_pptr[kh * kw];
    size_t        cvl;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t cblock = __riscv_vsetvl_e16mf2(cin);
#endif
    size_t cblock_bytes         = cblock * sizeof(float);

    int64_t ratio_bytes = ratio * sizeof(_spe_fp16_);
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (size_t ci = 0; ci < cin; ci += cvl) {
            auto cblock = cin - ci;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
            cvl = __riscv_vsetvl_e32m1(cblock);
#endif
            int64_t khi = 0;
            spe_dwconv2d_nc_ratio_fp16_1x7_bias_buffer(
                in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                khi * weight_stride_0 + ci * 2, weight_stride_1, nullptr, 0, 0, accumulator_buffer, 0, cblock_bytes,
                bias, ci * sizeof(float), weight_stride_1, ow, cvl, min_f, max_f, ratio_bytes);

            for (khi = 1; khi + 1 < kh; ++khi) {
                spe_dwconv2d_nc_ratio_fp16_1x7_buffer(
                    in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                    khi * weight_stride_0 + ci * 2, weight_stride_1, nullptr, 0, 0, accumulator_buffer, 0, cblock_bytes,
                    bias, ci * sizeof(float), weight_stride_1, ow, cvl, min_f, max_f, ratio_bytes);
            }

            khi = kh - 1;
            spe_dwconv2d_nc_ratio_fp16_1x7_buffer_ddr(
                in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                khi * weight_stride_0 + ci * 2, weight_stride_1, out_ptr, ohi * out_stride_0 + ci * ratio * 2,
                out_stride_1, accumulator_buffer, 0, cblock_bytes, bias, ci * sizeof(float), weight_stride_1, ow, cvl,
                min_f, max_f, ratio_bytes);
        }
    }
}

template <>
void spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 11, 11, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin            = cin / group;
    int64_t group_cout           = cout / group;
    int64_t ratio                = group_cout / group_cin;
    using in_type                = _spe_fp16_;
    using weight_type            = _spe_fp16_;
    using out_type               = _spe_fp16_;
    const size_t kh              = 11;
    const size_t kw              = 11;
    const size_t stride_h        = 1;
    const size_t stride_w        = 1;
    const size_t epilogue_type   = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    auto         in_stride_0     = in_stride[0];
    auto         in_stride_1     = in_stride[1];
    auto         weight_stride_0 = weight_stride[0];
    auto         weight_stride_1 = weight_stride[1];
    auto         out_stride_0    = out_stride[0];
    auto         out_stride_1    = out_stride[1];
    auto *       epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    [[maybe_unused]] const auto min_i = epilogue_params->parameters.MinMaxClip.min_value;
    [[maybe_unused]] const auto max_i = epilogue_params->parameters.MinMaxClip.max_value;
    [[maybe_unused]] const auto min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] const auto max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto * accumulator_buffer = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    int64_t oh = (ih - kh) / stride_h + 1;
    int64_t ow = (iw - kw) / stride_w + 1;

    weight_type * weight_pptr[kh * kw];
    in_type *     in_pptr[kh * kw];

    size_t cvl;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t cblock = __riscv_vsetvl_e16mf2(cin);
#endif
    size_t cblock_bytes         = cblock * sizeof(float);

    int64_t ratio_bytes = ratio * sizeof(_spe_fp16_);
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (size_t ci = 0; ci < cin; ci += cvl) {
            auto cblock = cin - ci;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
            cvl = __riscv_vsetvl_e32m1(cblock);
#endif
            int64_t khi = 0;
            spe_dwconv2d_nc_ratio_fp16_1x11_bias_buffer(
                in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                khi * weight_stride_0 + ci * 2, weight_stride_1, nullptr, 0, 0, accumulator_buffer, 0, cblock_bytes,
                bias, ci * sizeof(float), weight_stride_1, ow, cvl, min_f, max_f, ratio_bytes);

            for (khi = 1; khi + 1 < kh; ++khi) {
                spe_dwconv2d_nc_ratio_fp16_1x11_buffer(
                    in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                    khi * weight_stride_0 + ci * 2, weight_stride_1, nullptr, 0, 0, accumulator_buffer, 0, cblock_bytes,
                    bias, ci * sizeof(float), weight_stride_1, ow, cvl, min_f, max_f, ratio_bytes);
            }

            khi = kh - 1;
            spe_dwconv2d_nc_ratio_fp16_1x11_buffer_ddr(
                in_ptr, (ohi * stride_h + khi) * in_stride_0 + ci * 2, in_stride_1, weight_ptr,
                khi * weight_stride_0 + ci * 2, weight_stride_1, out_ptr, ohi * out_stride_0 + ci * ratio * 2,
                out_stride_1, accumulator_buffer, 0, cblock_bytes, bias, ci * sizeof(float), weight_stride_1, ow, cvl,
                min_f, max_f, ratio_bytes);
        }
    }
}

// Q8 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT
template <>
void spe_dwconv2d_nc<int8_t, int8_t, int8_t, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto          in_stride_0     = in_stride[0];
    auto          in_stride_1     = in_stride[1];
    auto          weight_stride_0 = weight_stride[0];
    auto          weight_stride_1 = weight_stride[1];
    auto          out_stride_0    = out_stride[0];
    auto          out_stride_1    = out_stride[1];
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t  min_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.min_value);
    const int8_t  max_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.max_value);
    const int16_t zero_point      = static_cast<int16_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

    float *   scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    int32_t * cols_sum = epilogue_params->parameters.MMT4D.cols_sum;

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }
    scale += channel_start;
    cols_sum += channel_start;

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 3) / 1 + 1;
    const int64_t ow = (iw - 3) / 1 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e8mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(int8_t);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            qdwconv_k3s1d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, bias + ci, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        } else {
            qdwconv_k3s1d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, nullptr, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        }
    }
}

template <>
void spe_dwconv2d_nc<int8_t, int8_t, int8_t, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto          in_stride_0     = in_stride[0];
    auto          in_stride_1     = in_stride[1];
    auto          weight_stride_0 = weight_stride[0];
    auto          weight_stride_1 = weight_stride[1];
    auto          out_stride_0    = out_stride[0];
    auto          out_stride_1    = out_stride[1];
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t  min_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.min_value);
    const int8_t  max_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.max_value);
    const int16_t zero_point      = static_cast<int16_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

    float *   scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    int32_t * cols_sum = epilogue_params->parameters.MMT4D.cols_sum;

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }
    scale += channel_start;
    cols_sum += channel_start;

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 3) / 2 + 1;
    const int64_t ow = (iw - 3) / 2 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e8mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(int8_t);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            qdwconv_k3s2d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, bias + ci, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        } else {
            qdwconv_k3s2d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, nullptr, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        }
    }
}

template <>
void spe_dwconv2d_nc<int8_t, int8_t, int8_t, 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto          in_stride_0     = in_stride[0];
    auto          in_stride_1     = in_stride[1];
    auto          weight_stride_0 = weight_stride[0];
    auto          weight_stride_1 = weight_stride[1];
    auto          out_stride_0    = out_stride[0];
    auto          out_stride_1    = out_stride[1];
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t  min_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.min_value);
    const int8_t  max_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.max_value);
    const int16_t zero_point      = static_cast<int16_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

    float *   scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    int32_t * cols_sum = epilogue_params->parameters.MMT4D.cols_sum;

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }
    scale += channel_start;
    cols_sum += channel_start;

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 5) / 1 + 1;
    const int64_t ow = (iw - 5) / 1 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e8mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(int8_t);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            qdwconv_k5s1d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, bias + ci, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        } else {
            qdwconv_k5s1d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, nullptr, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        }
    }
}

template <>
void spe_dwconv2d_nc<int8_t, int8_t, int8_t, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto          in_stride_0     = in_stride[0];
    auto          in_stride_1     = in_stride[1];
    auto          weight_stride_0 = weight_stride[0];
    auto          weight_stride_1 = weight_stride[1];
    auto          out_stride_0    = out_stride[0];
    auto          out_stride_1    = out_stride[1];
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t  min_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.min_value);
    const int8_t  max_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.max_value);
    const int16_t zero_point      = static_cast<int16_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

    float *   scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    int32_t * cols_sum = epilogue_params->parameters.MMT4D.cols_sum;

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }
    scale += channel_start;
    cols_sum += channel_start;

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 5) / 2 + 1;
    const int64_t ow = (iw - 5) / 2 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e8mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(int8_t);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            qdwconv_k5s2d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, bias + ci, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        } else {
            qdwconv_k5s2d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, nullptr, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        }
    }
}

template <>
void spe_dwconv2d_nc<int8_t, int8_t, int8_t, 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto          in_stride_0     = in_stride[0];
    auto          in_stride_1     = in_stride[1];
    auto          weight_stride_0 = weight_stride[0];
    auto          weight_stride_1 = weight_stride[1];
    auto          out_stride_0    = out_stride[0];
    auto          out_stride_1    = out_stride[1];
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t  min_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.min_value);
    const int8_t  max_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.max_value);
    const int16_t zero_point      = static_cast<int16_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

    float *   scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    int32_t * cols_sum = epilogue_params->parameters.MMT4D.cols_sum;

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }
    scale += channel_start;
    cols_sum += channel_start;

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 7) / 1 + 1;
    const int64_t ow = (iw - 7) / 1 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e8mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(int8_t);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            qdwconv_k7s1d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, bias + ci, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        } else {
            qdwconv_k7s1d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, nullptr, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        }
    }
}

template <>
void spe_dwconv2d_nc<int8_t, int8_t, int8_t, 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
    void *                 in,
    int64_t                in_offset,
    std::array<int64_t, 2> in_stride,
    void *                 weight,
    int64_t                weight_offset,
    std::array<int64_t, 2> weight_stride,
    void *                 out,
    int64_t                out_offset,
    std::array<int64_t, 2> out_stride,
    int64_t                ih,
    int64_t                iw,
    int64_t                cin,
    int64_t                cout,
    int64_t                group,
    int64_t                channel_start,
    void *                 epilogue) {
    int64_t group_cin  = cin / group;
    int64_t group_cout = cout / group;
    int64_t ratio      = group_cout / group_cin;

    auto          in_stride_0     = in_stride[0];
    auto          in_stride_1     = in_stride[1];
    auto          weight_stride_0 = weight_stride[0];
    auto          weight_stride_1 = weight_stride[1];
    auto          out_stride_0    = out_stride[0];
    auto          out_stride_1    = out_stride[1];
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t  min_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.min_value);
    const int8_t  max_i           = static_cast<int8_t>(epilogue_params->parameters.MinMaxClip.max_value);
    const int16_t zero_point      = static_cast<int16_t>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);

    float *   scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    int32_t * cols_sum = epilogue_params->parameters.MMT4D.cols_sum;

    // bias may be nullptr
    float * bias = epilogue_params->parameters.AddBias.bias ?
                       reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias) :
                       nullptr;
    if (bias != nullptr) {
        bias += channel_start;
    }
    scale += channel_start;
    cols_sum += channel_start;

    auto * in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto * out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

    const int64_t oh = (ih - 7) / 2 + 1;
    const int64_t ow = (iw - 7) / 2 + 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vl = __riscv_vsetvl_e8mf2(1024);
#endif
    int64_t ratio_bytes = ratio * sizeof(int8_t);
    for (size_t ci = 0; ci < cin; ci += vl) {
        int64_t c_remain = (cin - ci) > vl ? vl : (cin - ci);
        if (bias) {
            qdwconv_k7s2d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, bias + ci, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        } else {
            qdwconv_k7s2d1_b1_minmaxclip_requant(in_ptr + ci, in_stride_0, in_stride_1, weight_ptr + ci,
                                                 weight_stride_0, weight_stride_1, out_ptr + ci * ratio, out_stride_0,
                                                 out_stride_1, oh, ow, c_remain, ratio_bytes, nullptr, scale + ci,
                                                 cols_sum + ci, zero_point, min_i, max_i);
        }
    }
}

spe_dwconv2d_nc_function_def get_spe_dwconv2d_nc_function(const uint64_t         march,
                                                          const std::type_info & in_type,
                                                          const std::type_info & weight_type,
                                                          const std::type_info & out_type,
                                                          const size_t           kh,
                                                          const size_t           kw,
                                                          const size_t           stride_h,
                                                          const size_t           stride_w,
                                                          const size_t           epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, std::type_index, size_t, size_t, size_t,
                                            size_t, size_t, spe_dwconv2d_nc_function_def>>
            func_table = {
                {
                 // EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP

                    { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 1, 1, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 1, 1, 1, 1,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 1, 1,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 2, 2,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 2, 2,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 1, 1,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 2, 2,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 2, 2,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 1, 1,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 2, 2,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 2, 2,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 11, 11, 1, 1,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 2, 2,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 11, 11, 2, 2,
                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

                 //EPILOGUE_TYPE_NONE
                    { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 1, 1, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 2, 2, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 2, 2, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 1, 1, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 1, 1, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 2, 2, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 2, 2, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 1, 1, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 1, 1, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 2, 2, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 2, 2, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 1, 1, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 11, 11, 1, 1, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 2, 2, EPILOGUE_TYPE_NONE,
                      spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 11, 11, 2, 2, EPILOGUE_TYPE_NONE> },

                 //Q8 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT
                    { typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv2d_nc<int8_t, int8_t, int8_t, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 2, 2,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv2d_nc<int8_t, int8_t, int8_t, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

                 { typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv2d_nc<int8_t, int8_t, int8_t, 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 2, 2,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv2d_nc<int8_t, int8_t, int8_t, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 1, 1,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv2d_nc<int8_t, int8_t, int8_t, 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 2, 2,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv2d_nc<int8_t, int8_t, int8_t, 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 }
        };

        for (const auto & [in_type_def, weight_type_def, out_type_def, kh_def, kw_def, stride_h_def, stride_w_def,
                           epilogue_type_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(weight_type) == weight_type_def &&
                std::type_index(out_type) == out_type_def && kh == kh_def && kw == kw_def && stride_h == stride_h_def &&
                stride_w == stride_w_def && epilogue_type == epilogue_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
