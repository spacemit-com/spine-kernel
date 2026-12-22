// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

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

    auto epilogue_func = [&](float out_val, int64_t ic) {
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
        } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
            out_val = out_val * scale[ic];
            if (bias) {
                out_val += static_cast<float>(bias[ic]);
            }
            out_val = std::max(out_val, min_f);
            out_val = std::min(out_val, max_f);
            return static_cast<out_dtype>(out_val);
        } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
            if (bias) {
                out_val += static_cast<float>(bias[ic]);
            }
            out_val = std::max(out_val, min_f);
            out_val = std::min(out_val, max_f);
            return static_cast<out_dtype>(out_val);
        }
        return static_cast<out_dtype>(out_val);
    };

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
                            out_val += (float) data_col_src[ic];
                        }
                    }
                    data_im[ic] = epilogue_func(out_val, ic);
                }
            }
        }
    } else if constexpr (RANK == 2) {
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

        if (dkernel_h == stride_h && dkernel_w == stride_w) {
            for (int64_t mz = output_start; mz < output_start + output_count; mz++, data_im += output_channels) {
                int64_t pad_mw = mw + pad_l;
                int64_t pad_mh = mh + pad_t;
                int64_t iw     = pad_mw / stride_w;
                int64_t ih     = pad_mh / stride_h;
                int64_t ikw    = pad_mw % stride_w;
                int64_t ikh    = pad_mh % stride_h;

                auto data_col_src =
                    data_col + (ih * input_w + iw) * i_hw_col_stride + (ikh * dkernel_w + ikw) * group_channels;

                for (int64_t ic = 0; ic < group_channels; ic++) {
                    if (iw < input_w && ih < input_h) {
                        data_im[ic] = epilogue_func(data_col_src[ic], ic);
                    } else {
                        data_im[ic] = epilogue_func(0.0, ic);
                    }
                }

                if (++mw == output_w) {
                    ++mh;
                    mw = 0;
                }
            }
        } else {
            for (int64_t mz = output_start; mz < output_start + output_count; mz++, data_im += output_channels) {
                int64_t pad_mw = mw + pad_l;
                int64_t pad_mh = mh + pad_t;
                int64_t iw     = pad_mw / stride_w;
                int64_t ih     = pad_mh / stride_h;
                int64_t ikw    = pad_mw % stride_w;
                int64_t ikh    = pad_mh % stride_h;

                for (int64_t ic = 0; ic < group_channels; ic++) {
                    float out_val = 0.0;
                    auto  cur_ih  = ih;
                    for (int64_t ikh_t = ikh; ikh_t < dkernel_h; ikh_t += stride_h, cur_ih--) {
                        auto cur_iw = iw;
                        for (int64_t ikw_t = ikw; ikw_t < dkernel_w; ikw_t += stride_w, cur_iw--) {
                            if (cur_iw >= 0 && cur_ih >= 0 && cur_iw < input_w && cur_ih < input_h) {
                                auto data_col_src = data_col + (cur_ih * input_w + cur_iw) * i_hw_col_stride +
                                                    (ikh_t * dkernel_w + ikw_t) * group_channels;
                                out_val += (float) data_col_src[ic];
                            }
                        }
                    }
                    data_im[ic] = epilogue_func(out_val, ic);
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
    static const std::vector<std::tuple<std::type_index, std::type_index, size_t, size_t, spe_col2im_nwc_function_def>>
        func_table = {
            {
             { typeid(int32_t), typeid(int8_t), 2UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_col2im_nwc<int32_t, int8_t, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int32_t), typeid(float), 2UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_col2im_nwc<int32_t, float, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
             { typeid(float), typeid(float), 2UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_col2im_nwc<float, float, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), 2UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_col2im_nwc<_spe_fp16_, _spe_fp16_, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
             { typeid(int32_t), typeid(int8_t), 1UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_col2im_nwc<int32_t, int8_t, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int32_t), typeid(float), 1UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_col2im_nwc<int32_t, float, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
             { typeid(float), typeid(float), 1UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_col2im_nwc<float, float, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), 1UL, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_col2im_nwc<_spe_fp16_, _spe_fp16_, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
             }
    };
    for (const auto & [in_type_def, out_type_def, rank_def, epilogue_type_def, func] : func_table) {
        if (in_type_def == std::type_index(in_type) && out_type_def == std::type_index(out_type) && rank == rank_def &&
            epilogue_type_def == epilogue_type) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
