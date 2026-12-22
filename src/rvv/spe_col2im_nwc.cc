// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_col2im_nwc_inner_kernel.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_dtype, typename out_dtype, size_t RANK, size_t epilogue_type>
void spe_col2im_nwc(const void *    data_col_raw,
                    int64_t         group_channels,
                    int64_t         output_channels,
                    const int64_t * output_shape,
                    const int64_t * kernel_shape,
                    const int64_t * stride,
                    const int64_t * dilation,
                    const int64_t * pad,
                    int64_t         rank_cur,
                    int64_t         output_start,
                    int64_t         output_count,
                    void *          data_im_raw,
                    const void *    padding_value_raw,
                    void *          epilogue_raw) {
    [[maybe_unused]] auto * epilogue_params =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue_raw);
    [[maybe_unused]] auto *  scale      = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    [[maybe_unused]] auto *  bias       = epilogue_params && epilogue_params->parameters.AddBias.bias ?
                                              epilogue_params->parameters.AddBias.bias :
                                              nullptr;
    [[maybe_unused]] int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    [[maybe_unused]] int32_t min_i      = epilogue_params->parameters.MinMaxClip.min_value;
    [[maybe_unused]] int32_t max_i      = epilogue_params->parameters.MinMaxClip.max_value;
    [[maybe_unused]] float   min_f      = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] float   max_f      = epilogue_params->parameters.MinMaxClip.f_max_value;

    constexpr bool is_i32_i8_requant = std::is_same_v<in_dtype, int32_t> && std::is_same_v<out_dtype, int8_t> &&
                                       epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;

    auto epilogue_func = [&](float out_val, int64_t ic) {
        // Requant epilogue: scale, optional bias, round, zero-point, and integer clip.
        if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
            out_val = out_val * scale[ic];
            if (bias) {
                out_val += static_cast<float>(bias[ic]);
            }
            out_val          = std::nearbyintf(out_val);
            auto out_val_i32 = static_cast<int32_t>(out_val) + zero_point;
            out_val_i32      = std::max(out_val_i32, min_i);
            out_val_i32      = std::min(out_val_i32, max_i);
            return static_cast<out_dtype>(out_val_i32);
        } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
            // Non-quantized epilogue: optional bias and floating-point clip.
            if (bias) {
                out_val += static_cast<float>(bias[ic]);
            }
            out_val = std::nearbyintf(out_val);
            out_val = std::max(out_val, min_f);
            out_val = std::min(out_val, max_f);
            return static_cast<out_dtype>(out_val);
        }
        return static_cast<out_dtype>(out_val);
    };

    // Rank-1 col2im: spatial layout is W x C.
    if constexpr (RANK == 1) {
        const int64_t dkernel_w = dilation[0] * (kernel_shape[0] - 1) + 1;
        const auto    pad_l     = pad[0];
        const auto    pad_r     = pad[1];
        const auto    stride_w  = stride[0];

        const auto output_w        = output_shape[0];
        int64_t    input_w         = (output_w + pad_l + pad_r - dkernel_w) / stride_w + 1;
        int64_t    i_hw_col_stride = dkernel_w * group_channels;

        const auto * data_col = reinterpret_cast<const in_dtype *>(data_col_raw);
        auto *       data_im  = reinterpret_cast<out_dtype *>(data_im_raw);

        // Rank-1 non-overlap: each output position maps to at most one col element.
        if (dkernel_w == stride_w) {
            for (int64_t mz = output_start; mz < output_start + output_count; mz++, data_im += output_channels) {
                int64_t pad_mw = mz + pad_l;
                int64_t iw     = pad_mw / stride_w;
                int64_t ikw    = pad_mw % stride_w;

                auto data_col_src = data_col + iw * i_hw_col_stride + ikw * group_channels;

                for (int64_t ic = 0; ic < group_channels; ic++) {
                    if (iw < input_w) {
                        data_im[ic] = epilogue_func(data_col_src[ic], ic);
                    } else {
                        data_im[ic] = epilogue_func(0.0, ic);
                    }
                }
            }
        } else {
            // Rank-1 overlap: accumulate all valid col elements that contribute to this output position.
            for (int64_t mz = output_start; mz < output_start + output_count; mz++, data_im += output_channels) {
                int64_t pad_mw = mz + pad_l;
                int64_t iw     = pad_mw / stride_w;
                int64_t ikw    = pad_mw % stride_w;

                for (int64_t ic = 0; ic < group_channels; ic++) {
                    float out_val = 0.0;
                    auto  cur_iw  = iw;
                    for (int64_t ikw_t = ikw; ikw_t < dkernel_w; ikw_t += stride_w, cur_iw--) {
                        if (cur_iw >= 0 && cur_iw < input_w) {
                            auto data_col_src = data_col + cur_iw * i_hw_col_stride + ikw_t * group_channels;
                            out_val += data_col_src[ic];
                        }
                    }
                    data_im[ic] = epilogue_func(out_val, ic);
                }
            }
        }
    } else if constexpr (RANK == 2) {
        // Rank-2 col2im: spatial layout is H x W x C.
        const int64_t dkernel_h = dilation[0] * (kernel_shape[0] - 1) + 1;
        const int64_t dkernel_w = dilation[1] * (kernel_shape[1] - 1) + 1;
        const auto    pad_t     = pad[0];
        const auto    pad_l     = pad[1];
        const auto    pad_b     = pad[2];
        const auto    pad_r     = pad[3];
        const auto    stride_h  = stride[0];
        const auto    stride_w  = stride[1];

        const auto output_h        = output_shape[0];
        const auto output_w        = output_shape[1];
        int64_t    input_h         = (output_h + pad_t + pad_b - dkernel_h) / stride_h + 1;
        int64_t    input_w         = (output_w + pad_l + pad_r - dkernel_w) / stride_w + 1;
        int64_t    i_hw_col_stride = dkernel_h * dkernel_w * group_channels;

        int64_t      mh       = output_start / output_w;
        int64_t      mw       = output_start % output_w;
        const auto * data_col = reinterpret_cast<const in_dtype *>(data_col_raw);
        auto *       data_im  = reinterpret_cast<out_dtype *>(data_im_raw);

        auto store_overlap_scalar = [&](out_dtype * dst, int64_t ih, int64_t iw, int64_t ikh, int64_t ikw) {
            for (int64_t ic = 0; ic < group_channels; ++ic) {
                float   out_val = 0.0f;
                int64_t cur_ih  = ih;
                for (int64_t ikh_t = ikh; ikh_t < dkernel_h; ikh_t += stride_h, --cur_ih) {
                    int64_t cur_iw = iw;
                    for (int64_t ikw_t = ikw; ikw_t < dkernel_w; ikw_t += stride_w, --cur_iw) {
                        if (cur_iw >= 0 && cur_ih >= 0 && cur_iw < input_w && cur_ih < input_h) {
                            auto data_col_src = data_col + (cur_ih * input_w + cur_iw) * i_hw_col_stride +
                                                (ikh_t * dkernel_w + ikw_t) * group_channels;
                            out_val += data_col_src[ic];
                        }
                    }
                }
                dst[ic] = epilogue_func(out_val, ic);
            }
        };

        // Rank-2 non-overlap: direct col lookup, no accumulation across kernel positions.
        if (dkernel_h == stride_h && dkernel_w == stride_w) {
            for (int64_t mz = output_start; mz < output_start + output_count; mz++, data_im += output_channels) {
                int64_t pad_mw = mw + pad_l;
                int64_t pad_mh = mh + pad_t;
                int64_t iw     = pad_mw / stride_w;
                int64_t ih     = pad_mh / stride_h;
                int64_t ikw    = pad_mw % stride_w;
                int64_t ikh    = pad_mh % stride_h;

                auto * data_col_src =
                    data_col + (ih * input_w + iw) * i_hw_col_stride + (ikh * dkernel_w + ikw) * group_channels;
                auto * data_im_dst = data_im;
                auto * data_scale  = scale;
                auto * data_bias   = bias;
                // Registered RVV fast path: int32 accumulator -> int8 requant.
                if constexpr (is_i32_i8_requant) {
                    int64_t ic_loop = group_channels;
                    if (iw < input_w && ih < input_h) {
                        while (ic_loop > 0) {
                            int64_t      vl = __riscv_vsetvl_e32m2(ic_loop);
                            vfloat32m2_t vec_f32 =
                                __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(data_col_src, vl), vl);
                            vfloat32m2_t vec_scaled = __riscv_vle32_v_f32m2(data_scale, vl);
                            vec_f32                 = __riscv_vfmul_vv_f32m2(vec_f32, vec_scaled, vl);

                            if (bias) {
                                vfloat32m2_t vec_bias = __riscv_vle32_v_f32m2(data_bias, vl);
                                vec_f32               = __riscv_vfadd_vv_f32m2(vec_f32, vec_bias, vl);
                                data_bias += vl;
                            }

                            vint16m1_t vec_s16     = __riscv_vfncvt_x_f_w_i16m1(vec_f32, vl);
                            vec_s16                = __riscv_vadd_vx_i16m1(vec_s16, zero_point, vl);
                            vint16m1_t vec_clipped = __riscv_vmin_vx_i16m1(
                                __riscv_vmax_vx_i16m1(vec_s16, (int16_t) min_i, vl), (int16_t) max_i, vl);
#if (__riscv_v_intrinsic > 11000)
                            vint8mf2_t vec_i8 = __riscv_vnclip_wx_i8mf2(vec_clipped, 0, __RISCV_VXRM_RNU, vl);
#else
                            vint8mf2_t vec_i8 = __riscv_vnclip_wx_i8mf2(vec_clipped, 0, vl);
#endif
                            __riscv_vse8_v_i8mf2(data_im_dst, vec_i8, vl);

                            data_col_src += vl;
                            data_im_dst += vl;
                            data_scale += vl;

                            ic_loop -= vl;
                        }
                    } else {
                        while (ic_loop > 0) {
                            int64_t      vl      = __riscv_vsetvl_e32m2(ic_loop);
                            vfloat32m2_t vec_f32 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

                            if (bias) {
                                vfloat32m2_t vec_bias = __riscv_vle32_v_f32m2(data_bias, vl);
                                vec_f32               = __riscv_vfadd_vv_f32m2(vec_f32, vec_bias, vl);
                                data_bias += vl;
                            }

                            vint16m1_t vec_s16     = __riscv_vfncvt_x_f_w_i16m1(vec_f32, vl);
                            vec_s16                = __riscv_vadd_vx_i16m1(vec_s16, zero_point, vl);
                            vint16m1_t vec_clipped = __riscv_vmin_vx_i16m1(
                                __riscv_vmax_vx_i16m1(vec_s16, (int16_t) min_i, vl), (int16_t) max_i, vl);
#if (__riscv_v_intrinsic > 11000)
                            vint8mf2_t vec_i8 = __riscv_vnclip_wx_i8mf2(vec_clipped, 0, __RISCV_VXRM_RNU, vl);
#else
                            vint8mf2_t vec_i8 = __riscv_vnclip_wx_i8mf2(vec_clipped, 0, vl);
#endif
                            __riscv_vse8_v_i8mf2(data_im_dst, vec_i8, vl);

                            data_im_dst += vl;
                            data_scale += vl;

                            ic_loop -= vl;
                        }
                    }
                } else {
                    // Generic non-overlap fallback for unregistered dtype/epilogue instantiations.
                    for (int64_t ic = 0; ic < group_channels; ic++) {
                        if (iw < input_w && ih < input_h) {
                            data_im_dst[ic] = epilogue_func(data_col_src[ic], ic);
                        } else {
                            data_im_dst[ic] = epilogue_func(0.0, ic);
                        }
                    }
                }

                if (++mw == output_w) {
                    ++mh;
                    mw = 0;
                }
            }
        } else {
            // Rank-2 overlap: multiple col entries may contribute to one output pixel.
            for (int64_t mz = output_start; mz < output_start + output_count; ++mz, data_im += output_channels) {
                int64_t pad_mw = mw + pad_l;
                int64_t pad_mh = mh + pad_t;
                int64_t iw     = pad_mw / stride_w;
                int64_t ih     = pad_mh / stride_h;
                int64_t ikw    = pad_mw % stride_w;
                int64_t ikh    = pad_mh % stride_h;

                // Registered RVV overlap path: int32 accumulator -> int8 requant.
                if constexpr (is_i32_i8_requant) {
                    bool handled = _spe_col2im_nwc_i32_i8_requant_overlap(
                        data_col, data_im, group_channels, input_h, input_w, dkernel_h, dkernel_w, stride_h, stride_w,
                        i_hw_col_stride, ih, iw, ikh, ikw, scale, bias, zero_point, min_i, max_i);
                    if (!handled) {
                        store_overlap_scalar(data_im, ih, iw, ikh, ikw);
                    }
                } else {
                    // Generic overlap fallback for unregistered dtype/epilogue instantiations.
                    store_overlap_scalar(data_im, ih, iw, ikh, ikw);
                }

                if (++mw == output_w) {
                    ++mh;
                    mw = 0;
                }
            }
        }
    } else {
        throw std::runtime_error("only rank 1 or 2.");
    }
}

spe_col2im_nwc_function_def get_spe_col2im_nwc_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type,
                                                        const size_t           rank,
                                                        size_t                 epilogue_type) {
    using col2im_func_entry_t =
        std::tuple<std::type_index, std::type_index, size_t, size_t, spe_col2im_nwc_function_def>;

    // clang-format off
    static const std::vector<col2im_func_entry_t> func_table = {
        // Active RVV config: rank-2 int32 accumulator to int8 requantized output.
        col2im_func_entry_t{
            typeid(int32_t), typeid(int8_t), 2UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
            spe_col2im_nwc<int32_t, int8_t, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>,
        },

        // Candidate configs kept disabled until RVV implementations are validated.
        // col2im_func_entry_t{
        //     typeid(float), typeid(float), 2UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
        //     spe_col2im_nwc<float, float, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>,
        // },
        // col2im_func_entry_t{
        //     typeid(_spe_fp16_), typeid(_spe_fp16_), 2UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
        //     spe_col2im_nwc<_spe_fp16_, _spe_fp16_, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>,
        // },
    };
    // clang-format on
    for (const auto & [in_type_def, out_type_def, rank_def, epilogue_type_def, func] : func_table) {
        if (in_type_def == std::type_index(in_type) && out_type_def == std::type_index(out_type) && rank == rank_def &&
            epilogue_type_def == epilogue_type) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
