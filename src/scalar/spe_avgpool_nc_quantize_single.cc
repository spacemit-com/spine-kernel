// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <>
void spe_avgpool_nc_quantize_single<int8_t,
                                    int8_t,
                                    9,
                                    0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip>(  //
    const void **   in,
    int64_t         in_offset,
    int64_t         in_stride_0,  //
    const int64_t * in_mask,
    int64_t         mask_max,
    void *          pad_val,  //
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
    auto *       epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t min_value       = epilogue_params->parameters.MinMaxClip.min_value;
    const int8_t max_value       = epilogue_params->parameters.MinMaxClip.max_value;

    auto *        sumBuffer = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);
    const int64_t kb        = 9;
    int64_t       mask_len  = (kernel_elements + kb - 1) / kb * kb;

    float out_zp_f32    = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float in_zp_sum_f32 = static_cast<float>(epilogue_params->parameters.MMT4D.cols_sum[0]);
    float out_scale_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.scale[0]);

    std::vector<int8_t *> input_raw(mask_len);
    std::vector<int64_t>  mask(mask_len);

    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i] = (int8_t *) (in[i]) + in_offset;
        mask[i]      = in_mask[i];
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * pad_ptr    = reinterpret_cast<int8_t *>(pad_val);

    for (int64_t i = 0; i < output_pixels; ++i) {
        int8_t * o                     = reinterpret_cast<int8_t *>(output_raw);
        int64_t  valid_kernel_elements = mask_len;
        float    valid_output_scale    = out_scale_f32;
        for (int64_t eStart = 0; eStart < kernel_elements; eStart += kb) {
            int64_t        elementsblock = kernel_elements - eStart >= kb ? kb : kernel_elements - eStart;
            const int8_t * i0;
            const int8_t * i1;
            const int8_t * i2;
            const int8_t * i3;
            const int8_t * i4;
            const int8_t * i5;
            const int8_t * i6;
            const int8_t * i7;
            const int8_t * i8;
            const int64_t  index0 = eStart + 0;
            const int64_t  index1 = eStart + 1;
            const int64_t  index2 = eStart + 2;
            const int64_t  index3 = eStart + 3;
            const int64_t  index4 = eStart + 4;
            const int64_t  index5 = eStart + 5;
            const int64_t  index6 = eStart + 6;
            const int64_t  index7 = eStart + 7;
            const int64_t  index8 = eStart + 8;
            if (mask[index0] < 0 || mask[index0] >= mask_max) {
                i0 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i0 = (const int8_t *) (input_raw[index0]);
            }
            if (mask[index1] < 0 || mask[index1] >= mask_max || elementsblock <= 1) {
                i1 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i1 = (const int8_t *) (input_raw[index1]);
            }
            if (mask[index2] < 0 || mask[index2] >= mask_max || elementsblock <= 2) {
                i2 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i2 = (const int8_t *) (input_raw[index2]);
            }
            if (mask[index3] < 0 || mask[index3] >= mask_max || elementsblock <= 3) {
                i3 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i3 = (const int8_t *) (input_raw[index3]);
            }
            if (mask[index4] < 0 || mask[index4] >= mask_max || elementsblock <= 4) {
                i4 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i4 = (const int8_t *) (input_raw[index4]);
            }
            if (mask[index5] < 0 || mask[index5] >= mask_max || elementsblock <= 5) {
                i5 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i5 = (const int8_t *) (input_raw[index5]);
            }
            if (mask[index6] < 0 || mask[index6] >= mask_max || elementsblock <= 6) {
                i6 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i6 = (const int8_t *) (input_raw[index6]);
            }
            if (mask[index7] < 0 || mask[index7] >= mask_max || elementsblock <= 7) {
                i7 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i7 = (const int8_t *) (input_raw[index7]);
            }
            if (mask[index8] < 0 || mask[index8] >= mask_max || elementsblock <= 8) {
                i8 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i8 = (const int8_t *) (input_raw[index8]);
            }

            valid_output_scale = out_scale_f32 / valid_kernel_elements;

            for (int c = 0; c < channels; c++) {
                auto * i0_ptr = reinterpret_cast<const int8_t *>(i0);
                auto * i1_ptr = reinterpret_cast<const int8_t *>(i1);
                auto * i2_ptr = reinterpret_cast<const int8_t *>(i2);
                auto * i3_ptr = reinterpret_cast<const int8_t *>(i3);
                auto * i4_ptr = reinterpret_cast<const int8_t *>(i4);
                auto * i5_ptr = reinterpret_cast<const int8_t *>(i5);
                auto * i6_ptr = reinterpret_cast<const int8_t *>(i6);
                auto * i7_ptr = reinterpret_cast<const int8_t *>(i7);
                auto * i8_ptr = reinterpret_cast<const int8_t *>(i8);

                auto i0_val = static_cast<int32_t>(i0_ptr[c]);
                auto i1_val = static_cast<int32_t>(i1_ptr[c]);
                auto i2_val = static_cast<int32_t>(i2_ptr[c]);
                auto i3_val = static_cast<int32_t>(i3_ptr[c]);
                auto i4_val = static_cast<int32_t>(i4_ptr[c]);
                auto i5_val = static_cast<int32_t>(i5_ptr[c]);
                auto i6_val = static_cast<int32_t>(i6_ptr[c]);
                auto i7_val = static_cast<int32_t>(i7_ptr[c]);
                auto i8_val = static_cast<int32_t>(i8_ptr[c]);

                auto i0_fp_val = static_cast<float>(i0_val);
                auto i1_fp_val = static_cast<float>(i1_val);
                auto i2_fp_val = static_cast<float>(i2_val);
                auto i3_fp_val = static_cast<float>(i3_val);
                auto i4_fp_val = static_cast<float>(i4_val);
                auto i5_fp_val = static_cast<float>(i5_val);
                auto i6_fp_val = static_cast<float>(i6_val);
                auto i7_fp_val = static_cast<float>(i7_val);
                auto i8_fp_val = static_cast<float>(i8_val);

                float sum = i0_fp_val;
                if (eStart > 0) {
                    sum += sumBuffer[c];
                }
                sum += i1_fp_val;
                sum += i2_fp_val;
                sum += i3_fp_val;
                sum += i4_fp_val;
                sum += i5_fp_val;
                sum += i6_fp_val;
                sum += i7_fp_val;
                sum += i8_fp_val;

                if (eStart + kb >= kernel_elements) {
                    sum += in_zp_sum_f32;
                    sum  = std::nearbyintf(sum * valid_output_scale + out_zp_f32);
                    sum  = sum > min_value ? sum : min_value;
                    sum  = sum < max_value ? sum : max_value;
                    o[c] = static_cast<int8_t>(sum);
                }
                sumBuffer[c] = sum;
            }

            input_raw[index0] += in_stride_0 * input_increment;
            input_raw[index1] += in_stride_0 * input_increment;
            input_raw[index2] += in_stride_0 * input_increment;
            input_raw[index3] += in_stride_0 * input_increment;
            input_raw[index4] += in_stride_0 * input_increment;
            input_raw[index5] += in_stride_0 * input_increment;
            input_raw[index6] += in_stride_0 * input_increment;
            input_raw[index7] += in_stride_0 * input_increment;
            input_raw[index8] += in_stride_0 * input_increment;

            mask[index0] += input_increment;
            mask[index1] += input_increment;
            mask[index2] += input_increment;
            mask[index3] += input_increment;
            mask[index4] += input_increment;
            mask[index5] += input_increment;
            mask[index6] += input_increment;
            mask[index7] += input_increment;
            mask[index8] += input_increment;
        }

        output_raw += out_stride_0 * output_increment;
    }
}

template <>
void spe_avgpool_nc_quantize_single<uint8_t,
                                    uint8_t,
                                    9,
                                    0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip>(  //
    const void **   in,
    int64_t         in_offset,
    int64_t         in_stride_0,  //
    const int64_t * in_mask,
    int64_t         mask_max,
    void *          pad_val,  //
    void *          out,
    int64_t         out_offset,
    int64_t         out_stride_0,  //
    int64_t         output_pixels,
    int64_t         channels,
    int64_t         kernel_elements,   //
    int64_t         input_increment,
    int64_t         output_increment,  //
    int64_t         channel_start,
    void *          epilogue           //
) {
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const uint8_t min_value       = epilogue_params->parameters.MinMaxClip.min_value;
    const uint8_t max_value       = epilogue_params->parameters.MinMaxClip.max_value;
    auto *        sumBuffer       = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);
    const int64_t kb              = 9;
    int64_t       mask_len        = (kernel_elements + kb - 1) / kb * kb;

    float out_zp_f32    = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float in_zp_sum_f32 = static_cast<float>(epilogue_params->parameters.MMT4D.cols_sum[0]);
    float out_scale_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.scale[0]);

    std::vector<uint8_t *> input_raw(mask_len);
    std::vector<int64_t>   mask(mask_len);
    float                  buffer[8];
    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i] = (uint8_t *) (in[i]) + in_offset;
        mask[i]      = in_mask[i];
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }
    auto * output_raw = reinterpret_cast<uint8_t *>(out) + out_offset;
    auto * pad_ptr    = reinterpret_cast<uint8_t *>(pad_val);

    for (int64_t i = 0; i < output_pixels; ++i) {
        uint8_t * o                     = reinterpret_cast<uint8_t *>(output_raw);
        int64_t   valid_kernel_elements = mask_len;
        float     valid_output_scale    = out_scale_f32;

        for (int64_t eStart = 0; eStart < kernel_elements; eStart += kb) {
            int64_t         elementsblock = kernel_elements - eStart >= kb ? kb : kernel_elements - eStart;
            const uint8_t * i0;
            const uint8_t * i1;
            const uint8_t * i2;
            const uint8_t * i3;
            const uint8_t * i4;
            const uint8_t * i5;
            const uint8_t * i6;
            const uint8_t * i7;
            const uint8_t * i8;
            const int64_t   index0 = eStart + 0;
            const int64_t   index1 = eStart + 1;
            const int64_t   index2 = eStart + 2;
            const int64_t   index3 = eStart + 3;
            const int64_t   index4 = eStart + 4;
            const int64_t   index5 = eStart + 5;
            const int64_t   index6 = eStart + 6;
            const int64_t   index7 = eStart + 7;
            const int64_t   index8 = eStart + 8;
            if (mask[index0] < 0 || mask[index0] >= mask_max) {
                i0 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i0 = (const uint8_t *) (input_raw[index0]);
            }
            if (mask[index1] < 0 || mask[index1] >= mask_max || elementsblock <= 1) {
                i1 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i1 = (const uint8_t *) (input_raw[index1]);
            }
            if (mask[index2] < 0 || mask[index2] >= mask_max || elementsblock <= 2) {
                i2 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i2 = (const uint8_t *) (input_raw[index2]);
            }
            if (mask[index3] < 0 || mask[index3] >= mask_max || elementsblock <= 3) {
                i3 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i3 = (const uint8_t *) (input_raw[index3]);
            }
            if (mask[index4] < 0 || mask[index4] >= mask_max || elementsblock <= 4) {
                i4 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i4 = (const uint8_t *) (input_raw[index4]);
            }
            if (mask[index5] < 0 || mask[index5] >= mask_max || elementsblock <= 5) {
                i5 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i5 = (const uint8_t *) (input_raw[index5]);
            }
            if (mask[index6] < 0 || mask[index6] >= mask_max || elementsblock <= 6) {
                i6 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i6 = (const uint8_t *) (input_raw[index6]);
            }
            if (mask[index7] < 0 || mask[index7] >= mask_max || elementsblock <= 7) {
                i7 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i7 = (const uint8_t *) (input_raw[index7]);
            }
            if (mask[index8] < 0 || mask[index8] >= mask_max || elementsblock <= 8) {
                i8 = pad_ptr;
                valid_kernel_elements--;
            } else {
                i8 = (const uint8_t *) (input_raw[index8]);
            }

            valid_output_scale = out_scale_f32 / valid_kernel_elements;
            for (int c = 0; c < channels; c++) {
                auto * i0_ptr = reinterpret_cast<const uint8_t *>(i0);
                auto * i1_ptr = reinterpret_cast<const uint8_t *>(i1);
                auto * i2_ptr = reinterpret_cast<const uint8_t *>(i2);
                auto * i3_ptr = reinterpret_cast<const uint8_t *>(i3);
                auto * i4_ptr = reinterpret_cast<const uint8_t *>(i4);
                auto * i5_ptr = reinterpret_cast<const uint8_t *>(i5);
                auto * i6_ptr = reinterpret_cast<const uint8_t *>(i6);
                auto * i7_ptr = reinterpret_cast<const uint8_t *>(i7);
                auto * i8_ptr = reinterpret_cast<const uint8_t *>(i8);

                auto i0_val = static_cast<int32_t>(i0_ptr[c]);
                auto i1_val = static_cast<int32_t>(i1_ptr[c]);
                auto i2_val = static_cast<int32_t>(i2_ptr[c]);
                auto i3_val = static_cast<int32_t>(i3_ptr[c]);
                auto i4_val = static_cast<int32_t>(i4_ptr[c]);
                auto i5_val = static_cast<int32_t>(i5_ptr[c]);
                auto i6_val = static_cast<int32_t>(i6_ptr[c]);
                auto i7_val = static_cast<int32_t>(i7_ptr[c]);
                auto i8_val = static_cast<int32_t>(i8_ptr[c]);

                auto i0_fp_val = static_cast<float>(i0_val);
                auto i1_fp_val = static_cast<float>(i1_val);
                auto i2_fp_val = static_cast<float>(i2_val);
                auto i3_fp_val = static_cast<float>(i3_val);
                auto i4_fp_val = static_cast<float>(i4_val);
                auto i5_fp_val = static_cast<float>(i5_val);
                auto i6_fp_val = static_cast<float>(i6_val);
                auto i7_fp_val = static_cast<float>(i7_val);
                auto i8_fp_val = static_cast<float>(i8_val);

                float sum = i0_fp_val;
                if (eStart > 0) {
                    sum += sumBuffer[c];
                }
                sum += i1_fp_val;
                sum += i2_fp_val;
                sum += i3_fp_val;
                sum += i4_fp_val;
                sum += i5_fp_val;
                sum += i6_fp_val;
                sum += i7_fp_val;
                sum += i8_fp_val;
                if (eStart + kb >= kernel_elements) {
                    sum += in_zp_sum_f32;
                    sum  = std::nearbyintf(sum * valid_output_scale + out_zp_f32);
                    sum  = sum > min_value ? sum : min_value;
                    sum  = sum < max_value ? sum : max_value;
                    o[c] = static_cast<uint8_t>(sum);
                }
                sumBuffer[c] = sum;
            }
            input_raw[index0] += in_stride_0 * input_increment;
            input_raw[index1] += in_stride_0 * input_increment;
            input_raw[index2] += in_stride_0 * input_increment;
            input_raw[index3] += in_stride_0 * input_increment;
            input_raw[index4] += in_stride_0 * input_increment;
            input_raw[index5] += in_stride_0 * input_increment;
            input_raw[index6] += in_stride_0 * input_increment;
            input_raw[index7] += in_stride_0 * input_increment;
            input_raw[index8] += in_stride_0 * input_increment;

            mask[index0] += input_increment;
            mask[index1] += input_increment;
            mask[index2] += input_increment;
            mask[index3] += input_increment;
            mask[index4] += input_increment;
            mask[index5] += input_increment;
            mask[index6] += input_increment;
            mask[index7] += input_increment;
            mask[index8] += input_increment;
        }

        output_raw += out_stride_0 * output_increment;
    }
}

spe_avgpool_nc_quantize_single_function_def get_spe_avgpool_nc_quantize_single_function(const uint64_t         march,
                                                                                        const std::type_info & in_type,
                                                                                        const std::type_info & out_type,
                                                                                        const size_t           kb,
                                                                                        const size_t epilogue_type) {
    static const std::vector<
        std::tuple<std::type_index, std::type_index, size_t, size_t, spe_avgpool_nc_quantize_single_function_def>>
        func_table = {
            {
             { typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_avgpool_nc_quantize_single<int8_t, int8_t, 9, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(uint8_t), typeid(uint8_t), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_avgpool_nc_quantize_single<uint8_t, uint8_t, 9, EPILOGUE_TYPE_MINMAXCLIP> },
             }
    };

    for (const auto & [in_type_def, out_type_def, kb_def, epilogue, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def && kb == kb_def &&
            epilogue_type == epilogue) {
            return func;
        }
    }

    for (const auto & [in_type_def, out_type_def, kb_def, epilogue, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
            epilogue_type == epilogue) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
