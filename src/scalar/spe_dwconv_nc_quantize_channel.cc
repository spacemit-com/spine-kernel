// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
void spe_dwconv_nc_quantize_channel(  //
    const void **   in,
    int64_t         in_offset,
    int64_t         in_stride_0,  //
    const int64_t * in_mask,
    int64_t         mask_max,
    void *          pad_val,  //
    const void **   kernel,
    int64_t         kernel_offset,
    int64_t         kernel_stride_0,  //
    void *          out,
    int64_t         out_offset,
    int64_t         out_stride_0,  //
    int64_t         output_pixels,
    int64_t         channels,
    int64_t         kernel_elements,   //
    int64_t         input_increment,
    int64_t         output_increment,  //
    int64_t         channel_start,
    void *          epilogue) {
    float         kernel_elements_f32 = static_cast<float>(kernel_elements);
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int32_t min_i           = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_i           = epilogue_params->parameters.MinMaxClip.max_value;

    auto * accumulator_buffer = reinterpret_cast<int32_t *>(epilogue_params->tls_scratch_buffer);

    int64_t mask_len = (kernel_elements + kb - 1) / kb * kb;

    auto * scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale + channel_start;
    auto * cols_sum = epilogue_params->parameters.MMT4D.cols_sum + channel_start;

    // bias may be nullptr
    auto * bias =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias + channel_start : nullptr;

    [[maybe_unused]] int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    std::vector<int8_t *>  input_raw(mask_len);
    std::vector<int64_t>   mask(mask_len);
    std::vector<in_type *> kernel_data(kernel_elements);

    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i]   = (int8_t *) (in[i]) + in_offset;
        mask[i]        = in_mask[i];
        kernel_data[i] = reinterpret_cast<int8_t *>((int8_t *) (kernel[i]) + kernel_offset);
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }

    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * pad_ptr    = reinterpret_cast<in_type *>(pad_val) + channel_start;

    std::array<in_type *, kb> input_window;
    for (int64_t i = 0; i < output_pixels; ++i, output_raw += out_stride_0 * output_increment) {
        out_type * out_data = reinterpret_cast<out_type *>(output_raw);
        for (int64_t ki = 0; ki < kernel_elements; ki += kb) {
            const int64_t cur_kb = kernel_elements - ki >= kb ? kb : kernel_elements - ki;

            for (int64_t j = 0; j < kb; ++j) {
                if (mask[j + ki] < 0 || mask[j + ki] >= mask_max) {
                    input_window[j] = pad_ptr;
                } else {
                    input_window[j] = reinterpret_cast<in_type *>(input_raw[j + ki]);
                }
                if (j >= cur_kb) {
                    input_window[j] = pad_ptr;
                }
            }

            for (int64_t c = 0; c < channels; c++) {
                int32_t accumulator = 0;
                for (int64_t j = 0; j < cur_kb; ++j) {
                    accumulator +=
                        static_cast<int32_t>(input_window[j][c]) * static_cast<int32_t>(kernel_data[j + ki][c]);
                }

                if (ki > 0) {
                    accumulator += accumulator_buffer[c];
                }

                if ((ki + kb) >= kernel_elements) {
                    accumulator += static_cast<int32_t>(cols_sum[c]);
                    auto bias_val = bias ? bias[c] : 0;
                    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT  //
                    ) {
                        float out_val_f32 = std::nearbyintf(static_cast<float>(accumulator) * scale[c] + bias_val);
                        auto  out_val_i32 = static_cast<int32_t>(out_val_f32) + zero_point;
                        out_val_i32       = std::max(out_val_i32, min_i);
                        out_val_i32       = std::min(out_val_i32, max_i);
                        out_data[c]       = static_cast<out_type>(out_val_i32);
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT  //
                    ) {
                        float out_val_f32 = static_cast<float>(accumulator) * scale[c] + bias_val;
                        out_data[c]       = static_cast<out_type>(out_val_f32);
                    }
                } else {
                    accumulator_buffer[c] = accumulator;
                }
            }
        }
        for (int64_t j = 0; j < kernel_elements; ++j) {
            input_raw[j] += in_stride_0 * input_increment;
            mask[j] += input_increment;
        }
    }
}

spe_dwconv_nc_quantize_channel_function_def get_spe_dwconv_nc_quantize_channel_function(const uint64_t         march,
                                                                                        const std::type_info & in_type,
                                                                                        const std::type_info & out_type,
                                                                                        const size_t           kb,
                                                                                        const size_t epilogue_type) {
    static const std::vector<
        std::tuple<std::type_index, std::type_index, size_t, size_t, spe_dwconv_nc_quantize_channel_function_def>>
        func_table = {
            {
             { typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv_nc_quantize_channel<int8_t, int8_t, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t), typeid(int8_t), 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv_nc_quantize_channel<int8_t, int8_t, 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t), typeid(int8_t), 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                  spe_dwconv_nc_quantize_channel<int8_t, int8_t, 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
             { typeid(int8_t), typeid(float), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                  spe_dwconv_nc_quantize_channel<int8_t, float, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
             }
    };

    for (const auto & [in_type_def, out_type_def, kb_def, epilogue_type_def, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def && kb == kb_def &&
            epilogue_type == epilogue_type_def) {
            return func;
        }
    }

    for (const auto & [in_type_def, out_type_def, kb_def, epilogue_type_def, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
            epilogue_type == epilogue_type_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
