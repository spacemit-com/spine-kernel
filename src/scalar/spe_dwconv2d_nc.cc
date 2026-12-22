// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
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
    auto    in_stride_0     = in_stride[0];
    auto    in_stride_1     = in_stride[1];
    auto    weight_stride_0 = weight_stride[0];
    auto    weight_stride_1 = weight_stride[1];
    auto    out_stride_0    = out_stride[0];
    auto    out_stride_1    = out_stride[1];
    auto *  epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    [[maybe_unused]] const auto min_i      = epilogue_params->parameters.MinMaxClip.min_value;
    [[maybe_unused]] const auto max_i      = epilogue_params->parameters.MinMaxClip.max_value;
    [[maybe_unused]] const auto min_f      = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] const auto max_f      = epilogue_params->parameters.MinMaxClip.f_max_value;
    [[maybe_unused]] int32_t    zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    auto * accumulator_buffer = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);

    auto *    scale      = epilogue_params->parameters.ReQuantAndDeQuant.scale;
    auto *    cols_sum   = epilogue_params->parameters.MMT4D.cols_sum;
    // bias may be nullptr
    uint8_t * bias       = epilogue_params->parameters.AddBias.bias ?
                               reinterpret_cast<uint8_t *>(epilogue_params->parameters.AddBias.bias) :
                               nullptr;
    auto *    in_ptr     = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto *    weight_ptr = reinterpret_cast<uint8_t *>(weight) + weight_offset;
    auto *    out_ptr    = reinterpret_cast<uint8_t *>(out) + out_offset;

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

            for (int64_t ci = 0; ci < cin; ++ci) {
                int64_t co       = co * ratio;
                float   acc_fp32 = 0.0f;
                for (int64_t idx = 0; idx < kh * kw; ++idx) {
                    auto temp = acc_fp32 + (double) in_pptr[idx][ci] * (double) weight_pptr[idx][ci];
                    acc_fp32  = temp;
                }
                // TODO epilogue后处理相关，比如add bias, 比如Q8的量化操作
                if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                    tmp_out_ptr[0] = static_cast<out_type>(acc_fp32);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
                    if (bias) {
                        float * bias_fp32 = reinterpret_cast<float *>(bias);
                        acc_fp32          = acc_fp32 + bias_fp32[channel_start + ci];
                    }
                    acc_fp32 = std::min(acc_fp32, max_f);
                    acc_fp32 = std::max(acc_fp32, min_f);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
                    int32_t * cols_sum_i32 = reinterpret_cast<int32_t *>(cols_sum);
                    float *   scale_fp32   = reinterpret_cast<float *>(scale);
                    acc_fp32               = (acc_fp32 + static_cast<float>(cols_sum_i32[channel_start + ci])) *
                               scale_fp32[channel_start + ci];
                    if (bias) {
                        float * bias_fp32 = reinterpret_cast<float *>(bias);
                        acc_fp32          = acc_fp32 + bias_fp32[channel_start + ci];
                    }
                    acc_fp32 = std::nearbyintf(acc_fp32);
                    acc_fp32 += static_cast<float>(zero_point);
                    acc_fp32 = std::min(acc_fp32, static_cast<float>(max_i));
                    acc_fp32 = std::max(acc_fp32, static_cast<float>(min_i));
                } else {
                    // TODO
                }
                tmp_out_ptr[0] = static_cast<out_type>(acc_fp32);
                tmp_out_ptr += ratio;
            }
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
    static const std::vector<std::tuple<std::type_index, std::type_index, std::type_index, size_t, size_t, size_t,
                                        size_t, size_t, spe_dwconv2d_nc_function_def>>

        func_table = {
            {
             // EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP
                { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 1, 1, 1, 1,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

             { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

             { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 2, 2,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

             { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 1, 1,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

             { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 2, 2,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

             { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 1, 1,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

             { typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 2, 2,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_dwconv2d_nc<_spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },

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

             // Q8 IMPL
                { typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

             { typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

             { typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

             { typeid(int8_t), typeid(int8_t), typeid(int8_t), 11, 11, 1, 1,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 11, 11, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t), typeid(int8_t), typeid(int8_t), 11, 11, 2, 2,
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv2d_nc<int8_t, int8_t, int8_t, 11, 11, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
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
    return nullptr;
}
}  // namespace mlir::speir::spekernel::scalar
