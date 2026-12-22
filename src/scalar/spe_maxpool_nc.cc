// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <>
void spe_maxpool_nc<int8_t,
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
    void *          epilogue           //
) {
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int8_t  min_value       = epilogue_params->parameters.MinMaxClip.min_value;
    const int8_t  max_value       = epilogue_params->parameters.MinMaxClip.max_value;
    const int64_t kb              = 9;
    int64_t       mask_len        = (kernel_elements + kb - 1) / kb * kb;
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

    float out_zp_f32    = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float in_zp_sum_f32 = static_cast<float>(epilogue_params->parameters.MMT4D.cols_sum[0]) / mask_len;
    float out_scale_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.scale[0]);
    float zp_f32        = in_zp_sum_f32 * out_scale_f32 + out_zp_f32;

    if (out_scale_f32 == 1 && zp_f32 == 0) {
        for (int64_t i = 0; i < output_pixels; ++i) {
            int8_t * o = reinterpret_cast<int8_t *>(output_raw);
            for (int64_t eStart = 0; eStart < kernel_elements; eStart += 9) {
                int64_t        elementsblock = kernel_elements - eStart >= 9 ? 9 : kernel_elements - eStart;
                const int8_t * i0;
                const int8_t * i1;
                const int8_t * i2;
                const int8_t * i3;
                const int8_t * i4;
                const int8_t * i5;
                const int8_t * i6;
                const int8_t * i7;
                const int8_t * i8;

                const int64_t index0 = eStart + 0;
                const int64_t index1 = eStart + 1;
                const int64_t index2 = eStart + 2;
                const int64_t index3 = eStart + 3;
                const int64_t index4 = eStart + 4;
                const int64_t index5 = eStart + 5;
                const int64_t index6 = eStart + 6;
                const int64_t index7 = eStart + 7;
                const int64_t index8 = eStart + 8;
                if (mask[index0] < 0 || mask[index0] >= mask_max) {
                    i0 = pad_ptr;
                } else {
                    i0 = (const int8_t *) (input_raw[index0]);
                }

                if (mask[index1] < 0 || mask[index1] >= mask_max) {
                    i1 = pad_ptr;
                } else {
                    i1 = (const int8_t *) (input_raw[index1]);
                }

                if (mask[index2] < 0 || mask[index2] >= mask_max) {
                    i2 = pad_ptr;
                } else {
                    i2 = (const int8_t *) (input_raw[index2]);
                }

                if (mask[index3] < 0 || mask[index3] >= mask_max) {
                    i3 = pad_ptr;
                } else {
                    i3 = (const int8_t *) (input_raw[index3]);
                }

                if (mask[index4] < 0 || mask[index4] >= mask_max) {
                    i4 = pad_ptr;
                } else {
                    i4 = (const int8_t *) (input_raw[index4]);
                }

                if (mask[index5] < 0 || mask[index5] >= mask_max) {
                    i5 = pad_ptr;
                } else {
                    i5 = (const int8_t *) (input_raw[index5]);
                }

                if (mask[index6] < 0 || mask[index6] >= mask_max) {
                    i6 = pad_ptr;
                } else {
                    i6 = (const int8_t *) (input_raw[index6]);
                }

                if (mask[index7] < 0 || mask[index7] >= mask_max) {
                    i7 = pad_ptr;
                } else {
                    i7 = (const int8_t *) (input_raw[index7]);
                }

                if (mask[index8] < 0 || mask[index8] >= mask_max) {
                    i8 = pad_ptr;
                } else {
                    i8 = (const int8_t *) (input_raw[index8]);
                }

                if (elementsblock < 2) {
                    i1 = i0;
                }
                if (elementsblock <= 2) {
                    i2 = i0;
                }
                if (elementsblock < 4) {
                    i3 = i0;
                }
                if (elementsblock <= 4) {
                    i4 = i0;
                }
                if (elementsblock < 6) {
                    i5 = i0;
                }
                if (elementsblock <= 6) {
                    i6 = i0;
                }
                if (elementsblock < 8) {
                    i7 = i0;
                }
                if (elementsblock <= 8) {
                    i8 = i0;
                }

                for (int c = 0; c < channels; c++) {
                    int8_t max = i0[c];
                    if (eStart > 0) {
                        max = max > o[c] ? max : o[c];
                    }
                    max = max > i1[c] ? max : i1[c];
                    max = max > i2[c] ? max : i2[c];
                    max = max > i3[c] ? max : i3[c];
                    max = max > i4[c] ? max : i4[c];
                    max = max > i5[c] ? max : i5[c];
                    max = max > i6[c] ? max : i6[c];
                    max = max > i7[c] ? max : i7[c];
                    max = max > i8[c] ? max : i8[c];

                    max  = std::max(max, min_value);
                    max  = std::min(max, max_value);
                    o[c] = max;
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
    } else {
        for (int64_t i = 0; i < output_pixels; ++i) {
            int8_t * o = reinterpret_cast<int8_t *>(output_raw);
            for (int64_t eStart = 0; eStart < kernel_elements; eStart += 9) {
                int64_t        elementsblock = kernel_elements - eStart >= 9 ? 9 : kernel_elements - eStart;
                const int8_t * i0;
                const int8_t * i1;
                const int8_t * i2;
                const int8_t * i3;
                const int8_t * i4;
                const int8_t * i5;
                const int8_t * i6;
                const int8_t * i7;
                const int8_t * i8;

                const int64_t index0 = eStart + 0;
                const int64_t index1 = eStart + 1;
                const int64_t index2 = eStart + 2;
                const int64_t index3 = eStart + 3;
                const int64_t index4 = eStart + 4;
                const int64_t index5 = eStart + 5;
                const int64_t index6 = eStart + 6;
                const int64_t index7 = eStart + 7;
                const int64_t index8 = eStart + 8;
                if (mask[index0] < 0 || mask[index0] >= mask_max) {
                    i0 = pad_ptr;
                } else {
                    i0 = (const int8_t *) (input_raw[index0]);
                }

                if (mask[index1] < 0 || mask[index1] >= mask_max) {
                    i1 = pad_ptr;
                } else {
                    i1 = (const int8_t *) (input_raw[index1]);
                }

                if (mask[index2] < 0 || mask[index2] >= mask_max) {
                    i2 = pad_ptr;
                } else {
                    i2 = (const int8_t *) (input_raw[index2]);
                }

                if (mask[index3] < 0 || mask[index3] >= mask_max) {
                    i3 = pad_ptr;
                } else {
                    i3 = (const int8_t *) (input_raw[index3]);
                }

                if (mask[index4] < 0 || mask[index4] >= mask_max) {
                    i4 = pad_ptr;
                } else {
                    i4 = (const int8_t *) (input_raw[index4]);
                }

                if (mask[index5] < 0 || mask[index5] >= mask_max) {
                    i5 = pad_ptr;
                } else {
                    i5 = (const int8_t *) (input_raw[index5]);
                }

                if (mask[index6] < 0 || mask[index6] >= mask_max) {
                    i6 = pad_ptr;
                } else {
                    i6 = (const int8_t *) (input_raw[index6]);
                }

                if (mask[index7] < 0 || mask[index7] >= mask_max) {
                    i7 = pad_ptr;
                } else {
                    i7 = (const int8_t *) (input_raw[index7]);
                }

                if (mask[index8] < 0 || mask[index8] >= mask_max) {
                    i8 = pad_ptr;
                } else {
                    i8 = (const int8_t *) (input_raw[index8]);
                }

                if (elementsblock < 2) {
                    i1 = i0;
                }
                if (elementsblock <= 2) {
                    i2 = i0;
                }
                if (elementsblock < 4) {
                    i3 = i0;
                }
                if (elementsblock <= 4) {
                    i4 = i0;
                }
                if (elementsblock < 6) {
                    i5 = i0;
                }
                if (elementsblock <= 6) {
                    i6 = i0;
                }
                if (elementsblock < 8) {
                    i7 = i0;
                }
                if (elementsblock <= 8) {
                    i8 = i0;
                }

                for (int c = 0; c < channels; c++) {
                    int8_t max = i0[c];
                    if (eStart > 0) {
                        max = max > o[c] ? max : o[c];
                    }
                    max = max > i1[c] ? max : i1[c];
                    max = max > i2[c] ? max : i2[c];
                    max = max > i3[c] ? max : i3[c];
                    max = max > i4[c] ? max : i4[c];
                    max = max > i5[c] ? max : i5[c];
                    max = max > i6[c] ? max : i6[c];
                    max = max > i7[c] ? max : i7[c];
                    max = max > i8[c] ? max : i8[c];
                    if (eStart + 9 < kernel_elements) {
                        o[c] = max;

                    } else {
                        float max_f = ((float) max + in_zp_sum_f32) * out_scale_f32 + out_zp_f32;
                        max_f       = std::max(max_f, (float) min_value);
                        max_f       = std::min(max_f, (float) max_value);
                        o[c]        = static_cast<int8_t>(std::nearbyintf(max_f));
                    }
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
}

template <>
void spe_maxpool_nc<uint8_t,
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
    const int64_t kb              = 9;
    int64_t       mask_len        = (kernel_elements + kb - 1) / kb * kb;
    std::vector<uint8_t *> input_raw(mask_len);
    std::vector<int64_t>   mask(mask_len);
    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i] = (uint8_t *) (in[i]) + in_offset;
        mask[i]      = in_mask[i];
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }
    auto * output_raw = reinterpret_cast<uint8_t *>(out) + out_offset;
    auto * pad_ptr    = reinterpret_cast<uint8_t *>(pad_val);

    float out_zp_f32    = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.zero_point);
    float in_zp_sum_f32 = static_cast<float>(epilogue_params->parameters.MMT4D.cols_sum[0]) / mask_len;
    float out_scale_f32 = static_cast<float>(epilogue_params->parameters.ReQuantAndDeQuant.scale[0]);
    float zp_f32        = in_zp_sum_f32 * out_scale_f32 + out_zp_f32;

    if (out_scale_f32 == 1 && zp_f32 == 0) {
        for (int64_t i = 0; i < output_pixels; ++i) {
            uint8_t * o = reinterpret_cast<uint8_t *>(output_raw);
            for (int64_t eStart = 0; eStart < kernel_elements; eStart += 9) {
                int64_t         elementsblock = kernel_elements - eStart >= 9 ? 9 : kernel_elements - eStart;
                const uint8_t * i0;
                const uint8_t * i1;
                const uint8_t * i2;
                const uint8_t * i3;
                const uint8_t * i4;
                const uint8_t * i5;
                const uint8_t * i6;
                const uint8_t * i7;
                const uint8_t * i8;

                const int64_t index0 = eStart + 0;
                const int64_t index1 = eStart + 1;
                const int64_t index2 = eStart + 2;
                const int64_t index3 = eStart + 3;
                const int64_t index4 = eStart + 4;
                const int64_t index5 = eStart + 5;
                const int64_t index6 = eStart + 6;
                const int64_t index7 = eStart + 7;
                const int64_t index8 = eStart + 8;
                if (mask[index0] < 0 || mask[index0] >= mask_max) {
                    i0 = pad_ptr;
                } else {
                    i0 = (const uint8_t *) (input_raw[index0]);
                }

                if (mask[index1] < 0 || mask[index1] >= mask_max) {
                    i1 = pad_ptr;
                } else {
                    i1 = (const uint8_t *) (input_raw[index1]);
                }

                if (mask[index2] < 0 || mask[index2] >= mask_max) {
                    i2 = pad_ptr;
                } else {
                    i2 = (const uint8_t *) (input_raw[index2]);
                }

                if (mask[index3] < 0 || mask[index3] >= mask_max) {
                    i3 = pad_ptr;
                } else {
                    i3 = (const uint8_t *) (input_raw[index3]);
                }

                if (mask[index4] < 0 || mask[index4] >= mask_max) {
                    i4 = pad_ptr;
                } else {
                    i4 = (const uint8_t *) (input_raw[index4]);
                }

                if (mask[index5] < 0 || mask[index5] >= mask_max) {
                    i5 = pad_ptr;
                } else {
                    i5 = (const uint8_t *) (input_raw[index5]);
                }

                if (mask[index6] < 0 || mask[index6] >= mask_max) {
                    i6 = pad_ptr;
                } else {
                    i6 = (const uint8_t *) (input_raw[index6]);
                }

                if (mask[index7] < 0 || mask[index7] >= mask_max) {
                    i7 = pad_ptr;
                } else {
                    i7 = (const uint8_t *) (input_raw[index7]);
                }

                if (mask[index8] < 0 || mask[index8] >= mask_max) {
                    i8 = pad_ptr;
                } else {
                    i8 = (const uint8_t *) (input_raw[index8]);
                }

                if (elementsblock < 2) {
                    i1 = i0;
                }
                if (elementsblock <= 2) {
                    i2 = i0;
                }
                if (elementsblock < 4) {
                    i3 = i0;
                }
                if (elementsblock <= 4) {
                    i4 = i0;
                }
                if (elementsblock < 6) {
                    i5 = i0;
                }
                if (elementsblock <= 6) {
                    i6 = i0;
                }
                if (elementsblock < 8) {
                    i7 = i0;
                }
                if (elementsblock <= 8) {
                    i8 = i0;
                }

                for (int c = 0; c < channels; c++) {
                    uint8_t max = i0[c];
                    if (eStart > 0) {
                        max = max > o[c] ? max : o[c];
                    }
                    max = max > i1[c] ? max : i1[c];
                    max = max > i2[c] ? max : i2[c];
                    max = max > i3[c] ? max : i3[c];
                    max = max > i4[c] ? max : i4[c];
                    max = max > i5[c] ? max : i5[c];
                    max = max > i6[c] ? max : i6[c];
                    max = max > i7[c] ? max : i7[c];
                    max = max > i8[c] ? max : i8[c];

                    max  = std::max(max, min_value);
                    max  = std::min(max, max_value);
                    o[c] = max;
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
    } else {
        for (int64_t i = 0; i < output_pixels; ++i) {
            uint8_t * o = reinterpret_cast<uint8_t *>(output_raw);
            for (int64_t eStart = 0; eStart < kernel_elements; eStart += 9) {
                int64_t         elementsblock = kernel_elements - eStart >= 9 ? 9 : kernel_elements - eStart;
                const uint8_t * i0;
                const uint8_t * i1;
                const uint8_t * i2;
                const uint8_t * i3;
                const uint8_t * i4;
                const uint8_t * i5;
                const uint8_t * i6;
                const uint8_t * i7;
                const uint8_t * i8;

                const int64_t index0 = eStart + 0;
                const int64_t index1 = eStart + 1;
                const int64_t index2 = eStart + 2;
                const int64_t index3 = eStart + 3;
                const int64_t index4 = eStart + 4;
                const int64_t index5 = eStart + 5;
                const int64_t index6 = eStart + 6;
                const int64_t index7 = eStart + 7;
                const int64_t index8 = eStart + 8;
                if (mask[index0] < 0 || mask[index0] >= mask_max) {
                    i0 = pad_ptr;
                } else {
                    i0 = (const uint8_t *) (input_raw[index0]);
                }

                if (mask[index1] < 0 || mask[index1] >= mask_max) {
                    i1 = pad_ptr;
                } else {
                    i1 = (const uint8_t *) (input_raw[index1]);
                }

                if (mask[index2] < 0 || mask[index2] >= mask_max) {
                    i2 = pad_ptr;
                } else {
                    i2 = (const uint8_t *) (input_raw[index2]);
                }

                if (mask[index3] < 0 || mask[index3] >= mask_max) {
                    i3 = pad_ptr;
                } else {
                    i3 = (const uint8_t *) (input_raw[index3]);
                }

                if (mask[index4] < 0 || mask[index4] >= mask_max) {
                    i4 = pad_ptr;
                } else {
                    i4 = (const uint8_t *) (input_raw[index4]);
                }

                if (mask[index5] < 0 || mask[index5] >= mask_max) {
                    i5 = pad_ptr;
                } else {
                    i5 = (const uint8_t *) (input_raw[index5]);
                }

                if (mask[index6] < 0 || mask[index6] >= mask_max) {
                    i6 = pad_ptr;
                } else {
                    i6 = (const uint8_t *) (input_raw[index6]);
                }

                if (mask[index7] < 0 || mask[index7] >= mask_max) {
                    i7 = pad_ptr;
                } else {
                    i7 = (const uint8_t *) (input_raw[index7]);
                }

                if (mask[index8] < 0 || mask[index8] >= mask_max) {
                    i8 = pad_ptr;
                } else {
                    i8 = (const uint8_t *) (input_raw[index8]);
                }

                if (elementsblock < 2) {
                    i1 = i0;
                }
                if (elementsblock <= 2) {
                    i2 = i0;
                }
                if (elementsblock < 4) {
                    i3 = i0;
                }
                if (elementsblock <= 4) {
                    i4 = i0;
                }
                if (elementsblock < 6) {
                    i5 = i0;
                }
                if (elementsblock <= 6) {
                    i6 = i0;
                }
                if (elementsblock < 8) {
                    i7 = i0;
                }
                if (elementsblock <= 8) {
                    i8 = i0;
                }

                for (int c = 0; c < channels; c++) {
                    uint8_t max = i0[c];
                    if (eStart > 0) {
                        max = max > o[c] ? max : o[c];
                    }
                    max = max > i1[c] ? max : i1[c];
                    max = max > i2[c] ? max : i2[c];
                    max = max > i3[c] ? max : i3[c];
                    max = max > i4[c] ? max : i4[c];
                    max = max > i5[c] ? max : i5[c];
                    max = max > i6[c] ? max : i6[c];
                    max = max > i7[c] ? max : i7[c];
                    max = max > i8[c] ? max : i8[c];
                    if (eStart + 9 < kernel_elements) {
                        o[c] = max;

                    } else {
                        float max_f = ((float) max + in_zp_sum_f32) * out_scale_f32 + out_zp_f32;
                        max_f       = std::max(max_f, (float) min_value);
                        max_f       = std::min(max_f, (float) max_value);
                        o[c]        = static_cast<uint8_t>(std::nearbyintf(max_f));
                    }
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
}

template <>
void spe_maxpool_nc<_spe_fp16_,
                    _spe_fp16_,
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
    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<_spe_fp16_> *>(epilogue);
    const _spe_fp16_ min_value = (_spe_fp16_) (epilogue_params->parameters.MinMaxClip.f_min_value);
    const _spe_fp16_ max_value = (_spe_fp16_) (epilogue_params->parameters.MinMaxClip.f_max_value);
    const int64_t    kb        = 9;

    int64_t               mask_len = (kernel_elements + kb - 1) / kb * kb;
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
    auto * pad_ptr    = reinterpret_cast<_spe_fp16_ *>(pad_val);
    for (int64_t i = 0; i < output_pixels; ++i) {
        _spe_fp16_ * o = reinterpret_cast<_spe_fp16_ *>(output_raw);
        for (int64_t eStart = 0; eStart < kernel_elements; eStart += 9) {
            int64_t            elementsblock = kernel_elements - eStart >= 9 ? 9 : kernel_elements - eStart;
            const _spe_fp16_ * i0;
            const _spe_fp16_ * i1;
            const _spe_fp16_ * i2;
            const _spe_fp16_ * i3;
            const _spe_fp16_ * i4;
            const _spe_fp16_ * i5;
            const _spe_fp16_ * i6;
            const _spe_fp16_ * i7;
            const _spe_fp16_ * i8;

            const int64_t index0 = eStart + 0;
            const int64_t index1 = eStart + 1;
            const int64_t index2 = eStart + 2;
            const int64_t index3 = eStart + 3;
            const int64_t index4 = eStart + 4;
            const int64_t index5 = eStart + 5;
            const int64_t index6 = eStart + 6;
            const int64_t index7 = eStart + 7;
            const int64_t index8 = eStart + 8;
            if (mask[index0] < 0 || mask[index0] >= mask_max) {
                i0 = pad_ptr;
            } else {
                i0 = reinterpret_cast<_spe_fp16_ *>(input_raw[index0]);
            }

            if (mask[index1] < 0 || mask[index1] >= mask_max) {
                i1 = pad_ptr;
            } else {
                i1 = reinterpret_cast<_spe_fp16_ *>(input_raw[index1]);
            }

            if (mask[index2] < 0 || mask[index2] >= mask_max) {
                i2 = pad_ptr;
            } else {
                i2 = reinterpret_cast<_spe_fp16_ *>(input_raw[index2]);
            }

            if (mask[index3] < 0 || mask[index3] >= mask_max) {
                i3 = pad_ptr;
            } else {
                i3 = reinterpret_cast<_spe_fp16_ *>(input_raw[index3]);
            }

            if (mask[index4] < 0 || mask[index4] >= mask_max) {
                i4 = pad_ptr;
            } else {
                i4 = reinterpret_cast<_spe_fp16_ *>(input_raw[index4]);
            }

            if (mask[index5] < 0 || mask[index5] >= mask_max) {
                i5 = pad_ptr;
            } else {
                i5 = reinterpret_cast<_spe_fp16_ *>(input_raw[index5]);
            }

            if (mask[index6] < 0 || mask[index6] >= mask_max) {
                i6 = pad_ptr;
            } else {
                i6 = reinterpret_cast<_spe_fp16_ *>(input_raw[index6]);
            }

            if (mask[index7] < 0 || mask[index7] >= mask_max) {
                i7 = pad_ptr;
            } else {
                i7 = reinterpret_cast<_spe_fp16_ *>(input_raw[index7]);
            }

            if (mask[index8] < 0 || mask[index8] >= mask_max) {
                i8 = pad_ptr;
            } else {
                i8 = reinterpret_cast<_spe_fp16_ *>(input_raw[index8]);
            }
            if (elementsblock < 2) {
                i1 = i0;
            }
            if (elementsblock <= 2) {
                i2 = i0;
            }
            if (elementsblock < 4) {
                i3 = i0;
            }
            if (elementsblock <= 4) {
                i4 = i0;
            }
            if (elementsblock < 6) {
                i5 = i0;
            }
            if (elementsblock <= 6) {
                i6 = i0;
            }
            if (elementsblock < 8) {
                i7 = i0;
            }
            if (elementsblock <= 8) {
                i8 = i0;
            }

            for (int c = 0; c < channels; c++) {
                _spe_fp16_ max = i0[c];
                if (eStart > 0) {
                    max = (float) max > (float) o[c] ? max : o[c];
                }
                max  = (float) max > (float) i1[c] ? max : i1[c];
                max  = (float) max > (float) i2[c] ? max : i2[c];
                max  = (float) max > (float) i3[c] ? max : i3[c];
                max  = (float) max > (float) i4[c] ? max : i4[c];
                max  = (float) max > (float) i5[c] ? max : i5[c];
                max  = (float) max > (float) i6[c] ? max : i6[c];
                max  = (float) max > (float) i7[c] ? max : i7[c];
                max  = (float) max > (float) i8[c] ? max : i8[c];
                max  = (float) max > (float) min_value ? max : min_value;
                max  = (float) max < (float) max_value ? max : max_value;
                o[c] = max;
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
void spe_maxpool_nc<float,
                    float,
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
    const float   min_value       = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   max_value       = epilogue_params->parameters.MinMaxClip.f_max_value;
    const int64_t kb              = 9;

    int64_t               mask_len = (kernel_elements + kb - 1) / kb * kb;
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
    auto * pad_ptr    = reinterpret_cast<float *>(pad_val);
    for (int64_t i = 0; i < output_pixels; ++i) {
        float * o = reinterpret_cast<float *>(output_raw);
        for (int64_t eStart = 0; eStart < kernel_elements; eStart += 9) {
            int64_t       elementsblock = kernel_elements - eStart >= 9 ? 9 : kernel_elements - eStart;
            const float * i0;
            const float * i1;
            const float * i2;
            const float * i3;
            const float * i4;
            const float * i5;
            const float * i6;
            const float * i7;
            const float * i8;

            const int64_t index0 = eStart + 0;
            const int64_t index1 = eStart + 1;
            const int64_t index2 = eStart + 2;
            const int64_t index3 = eStart + 3;
            const int64_t index4 = eStart + 4;
            const int64_t index5 = eStart + 5;
            const int64_t index6 = eStart + 6;
            const int64_t index7 = eStart + 7;
            const int64_t index8 = eStart + 8;
            if (mask[index0] < 0 || mask[index0] >= mask_max) {
                i0 = pad_ptr;
            } else {
                i0 = reinterpret_cast<float *>(input_raw[index0]);
            }

            if (mask[index1] < 0 || mask[index1] >= mask_max) {
                i1 = pad_ptr;
            } else {
                i1 = reinterpret_cast<float *>(input_raw[index1]);
            }

            if (mask[index2] < 0 || mask[index2] >= mask_max) {
                i2 = pad_ptr;
            } else {
                i2 = reinterpret_cast<float *>(input_raw[index2]);
            }

            if (mask[index3] < 0 || mask[index3] >= mask_max) {
                i3 = pad_ptr;
            } else {
                i3 = reinterpret_cast<float *>(input_raw[index3]);
            }

            if (mask[index4] < 0 || mask[index4] >= mask_max) {
                i4 = pad_ptr;
            } else {
                i4 = reinterpret_cast<float *>(input_raw[index4]);
            }

            if (mask[index5] < 0 || mask[index5] >= mask_max) {
                i5 = pad_ptr;
            } else {
                i5 = reinterpret_cast<float *>(input_raw[index5]);
            }

            if (mask[index6] < 0 || mask[index6] >= mask_max) {
                i6 = pad_ptr;
            } else {
                i6 = reinterpret_cast<float *>(input_raw[index6]);
            }

            if (mask[index7] < 0 || mask[index7] >= mask_max) {
                i7 = pad_ptr;
            } else {
                i7 = reinterpret_cast<float *>(input_raw[index7]);
            }

            if (mask[index8] < 0 || mask[index8] >= mask_max) {
                i8 = pad_ptr;
            } else {
                i8 = reinterpret_cast<float *>(input_raw[index8]);
            }
            if (elementsblock < 2) {
                i1 = i0;
            }
            if (elementsblock <= 2) {
                i2 = i0;
            }
            if (elementsblock < 4) {
                i3 = i0;
            }
            if (elementsblock <= 4) {
                i4 = i0;
            }
            if (elementsblock < 6) {
                i5 = i0;
            }
            if (elementsblock <= 6) {
                i6 = i0;
            }
            if (elementsblock < 8) {
                i7 = i0;
            }
            if (elementsblock <= 8) {
                i8 = i0;
            }

            for (int c = 0; c < channels; c++) {
                float max = i0[c];
                if (eStart > 0) {
                    max = max > o[c] ? max : o[c];
                }
                max  = max > i1[c] ? max : i1[c];
                max  = max > i2[c] ? max : i2[c];
                max  = max > i3[c] ? max : i3[c];
                max  = max > i4[c] ? max : i4[c];
                max  = max > i5[c] ? max : i5[c];
                max  = max > i6[c] ? max : i6[c];
                max  = max > i7[c] ? max : i7[c];
                max  = max > i8[c] ? max : i8[c];
                max  = max > min_value ? max : min_value;
                max  = max < max_value ? max : max_value;
                o[c] = max;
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

spe_maxpool_nc_function_def get_spe_maxpool_nc_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type,
                                                        const size_t           kb,
                                                        const size_t           epilogue_type) {
    static const std::vector<std::tuple<std::type_index, std::type_index, size_t, size_t, spe_maxpool_nc_function_def>>
        func_table = {
            {
             { typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_maxpool_nc<int8_t, int8_t, 9, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(uint8_t), typeid(uint8_t), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_maxpool_nc<uint8_t, uint8_t, 9, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_maxpool_nc<_spe_fp16_, _spe_fp16_, 9, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(float), typeid(float), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_maxpool_nc<float, float, 9, EPILOGUE_TYPE_MINMAXCLIP> },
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
