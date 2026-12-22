// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc_quantize_single(           //
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),    //
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),  //
    int64_t channels,
    int64_t kernel_elements,                      //
    int64_t channel_start,
    void *  epilogue                              //
) {
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const in_type min_value       = epilogue_params->parameters.MinMaxClip.min_value;
    const in_type max_value       = epilogue_params->parameters.MinMaxClip.max_value;
    const int32_t zero_point      = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    const float   scale           = epilogue_params->parameters.ReQuantAndDeQuant.scale[0] / kernel_elements;
    int32_t       zero_point_sum  = epilogue_params->parameters.MMT4D.cols_sum[0];
    int64_t       in_stride_0     = in_stride[0];
    int64_t       out_stride_0    = out_stride[0];
    auto *        input_raw       = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *        output_raw      = reinterpret_cast<int8_t *>(out) + out_offset;
    int64_t       cvl;
    for (; channels > 0; channels -= cvl) {
        auto *  input_ptr_k  = reinterpret_cast<int8_t *>(input_raw);
        auto *  output_ptr_k = reinterpret_cast<out_type *>(output_raw);
        int64_t ksize        = kernel_elements;

        cvl       = 1;
        float sum = 0.0f;
        for (int64_t j = 0; j < kernel_elements; j++) {
            auto * input_data = reinterpret_cast<in_type *>(input_ptr_k);
            sum += input_data[0];
            input_ptr_k += in_stride_0;
        }
        sum += zero_point_sum;
        sum *= scale;
        sum += zero_point;
        sum             = std::nearbyintf(std::max((float) min_value, std::min((float) max_value, sum)));
        output_ptr_k[0] = (out_type) sum;

        input_raw += cvl * sizeof(in_type);
        output_raw += cvl * sizeof(out_type);
    }
}

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc_quantize_channel(          //
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),    //
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),  //
    int64_t channels,
    int64_t kernel_elements,                      //
    int64_t channel_start,
    void *  epilogue                              //
) {
    // TODO
}

spe_reduce_avg_nc_quantize_single_function_def get_spe_reduce_avg_nc_quantize_single_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    static const std::vector<
        std::tuple<std::type_index, std::type_index, size_t, spe_reduce_avg_nc_quantize_single_function_def>>
        func_table = {
            {
             { typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP,
                  spe_reduce_avg_nc_quantize_single<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP,
                  spe_reduce_avg_nc_quantize_single<uint8_t, uint8_t, EPILOGUE_TYPE_MINMAXCLIP> },
             }
    };

    for (const auto & [in_type_def, out_type_def, epilogue, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
            epilogue_type == epilogue) {
            return func;
        }
    }
    return nullptr;
}

spe_reduce_avg_nc_quantize_channel_function_def get_spe_reduce_avg_nc_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    static const std::vector<
        std::tuple<std::type_index, std::type_index, size_t, spe_reduce_avg_nc_quantize_channel_function_def>>
        func_table = {
            { { typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP,
                spe_reduce_avg_nc_quantize_channel<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP,
                spe_reduce_avg_nc_quantize_channel<uint8_t, uint8_t, EPILOGUE_TYPE_MINMAXCLIP> } }
    };

    for (const auto & [in_type_def, out_type_def, epilogue, func] : func_table) {
        if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
            epilogue_type == epilogue) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
