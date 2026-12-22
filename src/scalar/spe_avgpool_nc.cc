// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <>
void spe_avgpool_nc<float,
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
    void *          epilogue) {
    float element_f32             = static_cast<float>(kernel_elements);
    element_f32                   = 1.0 / element_f32;
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float   min_value       = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   max_value       = epilogue_params->parameters.MinMaxClip.f_max_value;
    auto *        sumBuffer       = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer);
    const int64_t kb              = 9;
    int64_t       mask_len        = (kernel_elements + kb - 1) / kb * kb;
    std::vector<int8_t *> input_raw(mask_len);
    std::vector<int64_t>  mask(mask_len);
    float                 buffer[8];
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
        float * o = reinterpret_cast<float *>(output_raw);

        int64_t valid_kernel_elements = mask_len;
        for (int64_t eStart = 0; eStart < kernel_elements; eStart += kb) {
            int64_t       elementsblock = kernel_elements - eStart >= kb ? kb : kernel_elements - eStart;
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
                i0 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i0 = (const float *) (input_raw[index0]);
            }
            if (mask[index1] < 0 || mask[index1] >= mask_max || elementsblock <= 1) {
                i1 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i1 = (const float *) (input_raw[index1]);
            }
            if (mask[index2] < 0 || mask[index2] >= mask_max || elementsblock <= 2) {
                i2 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i2 = (const float *) (input_raw[index2]);
            }
            if (mask[index3] < 0 || mask[index3] >= mask_max || elementsblock <= 3) {
                i3 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i3 = (const float *) (input_raw[index3]);
            }
            if (mask[index4] < 0 || mask[index4] >= mask_max || elementsblock <= 4) {
                i4 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i4 = (const float *) (input_raw[index4]);
            }
            if (mask[index5] < 0 || mask[index5] >= mask_max || elementsblock <= 5) {
                i5 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i5 = (const float *) (input_raw[index5]);
            }
            if (mask[index6] < 0 || mask[index6] >= mask_max || elementsblock <= 6) {
                i6 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i6 = (const float *) (input_raw[index6]);
            }
            if (mask[index7] < 0 || mask[index7] >= mask_max || elementsblock <= 7) {
                i7 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i7 = (const float *) (input_raw[index7]);
            }
            if (mask[index8] < 0 || mask[index8] >= mask_max || elementsblock <= 8) {
                i8 = (const float *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i8 = (const float *) (input_raw[index8]);
            }
            element_f32 = 1.0 / valid_kernel_elements;

            for (int c = 0; c < channels; c++) {
                auto i0_fp_val = i0[c];
                auto i1_fp_val = i1[c];
                auto i2_fp_val = i2[c];
                auto i3_fp_val = i3[c];
                auto i4_fp_val = i4[c];
                auto i5_fp_val = i5[c];
                auto i6_fp_val = i6[c];
                auto i7_fp_val = i7[c];
                auto i8_fp_val = i8[c];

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
                    sum  = sum * element_f32;
                    sum  = sum > min_value ? sum : min_value;
                    sum  = sum < max_value ? sum : max_value;
                    o[c] = sum;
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
void spe_avgpool_nc<_spe_fp16_,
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
    void *          epilogue) {
    _spe_fp16_ element_fp16 = static_cast<_spe_fp16_>((float) kernel_elements);
    element_fp16            = (_spe_fp16_) (1.0f / (float) (element_fp16));
    auto * epilogue_params  = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<_spe_fp16_> *>(epilogue);
    const _spe_fp16_      min_value = (_spe_fp16_) (epilogue_params->parameters.MinMaxClip.f_min_value);
    const _spe_fp16_      max_value = (_spe_fp16_) (epilogue_params->parameters.MinMaxClip.f_max_value);
    auto *                sumBuffer = reinterpret_cast<_spe_fp16_ *>(epilogue_params->tls_scratch_buffer);
    const int64_t         kb        = 9;
    int64_t               mask_len  = (kernel_elements + kb - 1) / kb * kb;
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
        _spe_fp16_ * o = reinterpret_cast<_spe_fp16_ *>(output_raw);

        int64_t valid_kernel_elements = mask_len;
        for (int64_t eStart = 0; eStart < kernel_elements; eStart += kb) {
            int64_t            elementsblock = kernel_elements - eStart >= kb ? kb : kernel_elements - eStart;
            const _spe_fp16_ * i0;
            const _spe_fp16_ * i1;
            const _spe_fp16_ * i2;
            const _spe_fp16_ * i3;
            const _spe_fp16_ * i4;
            const _spe_fp16_ * i5;
            const _spe_fp16_ * i6;
            const _spe_fp16_ * i7;
            const _spe_fp16_ * i8;
            const int64_t      index0 = eStart + 0;
            const int64_t      index1 = eStart + 1;
            const int64_t      index2 = eStart + 2;
            const int64_t      index3 = eStart + 3;
            const int64_t      index4 = eStart + 4;
            const int64_t      index5 = eStart + 5;
            const int64_t      index6 = eStart + 6;
            const int64_t      index7 = eStart + 7;
            const int64_t      index8 = eStart + 8;
            if (mask[index0] < 0 || mask[index0] >= mask_max) {
                i0 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i0 = (const _spe_fp16_ *) (input_raw[index0]);
            }
            if (mask[index1] < 0 || mask[index1] >= mask_max || elementsblock <= 1) {
                i1 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i1 = (const _spe_fp16_ *) (input_raw[index1]);
            }
            if (mask[index2] < 0 || mask[index2] >= mask_max || elementsblock <= 2) {
                i2 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i2 = (const _spe_fp16_ *) (input_raw[index2]);
            }
            if (mask[index3] < 0 || mask[index3] >= mask_max || elementsblock <= 3) {
                i3 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i3 = (const _spe_fp16_ *) (input_raw[index3]);
            }
            if (mask[index4] < 0 || mask[index4] >= mask_max || elementsblock <= 4) {
                i4 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i4 = (const _spe_fp16_ *) (input_raw[index4]);
            }
            if (mask[index5] < 0 || mask[index5] >= mask_max || elementsblock <= 5) {
                i5 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i5 = (const _spe_fp16_ *) (input_raw[index5]);
            }
            if (mask[index6] < 0 || mask[index6] >= mask_max || elementsblock <= 6) {
                i6 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i6 = (const _spe_fp16_ *) (input_raw[index6]);
            }
            if (mask[index7] < 0 || mask[index7] >= mask_max || elementsblock <= 7) {
                i7 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i7 = (const _spe_fp16_ *) (input_raw[index7]);
            }
            if (mask[index8] < 0 || mask[index8] >= mask_max || elementsblock <= 8) {
                i8 = (const _spe_fp16_ *) pad_ptr;
                valid_kernel_elements--;
            } else {
                i8 = (const _spe_fp16_ *) (input_raw[index8]);
            }
            element_fp16 = (_spe_fp16_) (1.0f / (float) (valid_kernel_elements));

            // error: no match for ‘operator+=’ (operand types are ‘_spe_fp16_’ and ‘_spe_fp16_’)
            for (int c = 0; c < channels; c++) {
                auto i0_fp_val = i0[c];
                auto i1_fp_val = i1[c];
                auto i2_fp_val = i2[c];
                auto i3_fp_val = i3[c];
                auto i4_fp_val = i4[c];
                auto i5_fp_val = i5[c];
                auto i6_fp_val = i6[c];
                auto i7_fp_val = i7[c];
                auto i8_fp_val = i8[c];

                _spe_fp16_ sum = i0_fp_val;
                if (eStart > 0) {
                    sum = (_spe_fp16_) ((float) sum + (float) sumBuffer[c]);
                }
                sum = (_spe_fp16_) ((float) sum + (float) i1_fp_val);
                sum = (_spe_fp16_) ((float) sum + (float) i2_fp_val);
                sum = (_spe_fp16_) ((float) sum + (float) i3_fp_val);
                sum = (_spe_fp16_) ((float) sum + (float) i4_fp_val);
                sum = (_spe_fp16_) ((float) sum + (float) i5_fp_val);
                sum = (_spe_fp16_) ((float) sum + (float) i6_fp_val);
                sum = (_spe_fp16_) ((float) sum + (float) i7_fp_val);
                sum = (_spe_fp16_) ((float) sum + (float) i8_fp_val);
                if (eStart + kb >= kernel_elements) {
                    sum  = (_spe_fp16_) ((float) sum * (float) element_fp16);
                    sum  = (float) sum > (float) min_value ? sum : min_value;
                    sum  = (float) sum < (float) max_value ? sum : max_value;
                    o[c] = sum;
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

spe_avgpool_nc_function_def get_spe_avgpool_nc_function(const uint64_t         march,
                                                        const std::type_info & in_type,
                                                        const std::type_info & out_type,
                                                        const size_t           kb,
                                                        const size_t           epilogue_type) {
    static const std::vector<std::tuple<std::type_index, std::type_index, size_t, size_t, spe_avgpool_nc_function_def>>
        func_table = {
            {
             { typeid(_spe_fp16_), typeid(_spe_fp16_), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_avgpool_nc<_spe_fp16_, _spe_fp16_, 9, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(float), typeid(float), 9, EPILOGUE_TYPE_MINMAXCLIP,
                  spe_avgpool_nc<float, float, 9, EPILOGUE_TYPE_MINMAXCLIP> },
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
