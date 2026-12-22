// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

// CN layout: input [C, N], c (reduce) walks in_stride[0], n (#outputs) walks in_stride[1].
// Static per-tensor requantized average: out[ni] = requant( sum_ci(in) / c ).
// n_start only offsets epilogue parameters. Mirrors spe_reduce_avg_nc_quantize_single but
// in the cn arg convention (c=reduce, n=#outputs, contiguous output stride in out_stride[0]).
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn_quantize_single(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                       int64_t c,
                                       int64_t n,
                                       int64_t n_start,
                                       void *  epilogue) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[0] == sizeof(out_type));

    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const in_type min_value       = epilogue_params->parameters.MinMaxClip.min_value;
    const in_type max_value       = epilogue_params->parameters.MinMaxClip.max_value;
    const int32_t zero_point      = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    const float   scale           = epilogue_params->parameters.ReQuantAndDeQuant.scale[0] / c;
    const int32_t zero_point_sum  = epilogue_params->parameters.MMT4D.cols_sum[0];

    auto * in_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        float sum = 0.0f;
        for (int64_t ci = 0; ci < c; ++ci) {
            auto * in_ptr = reinterpret_cast<in_type *>(in_raw + ci * in_stride[0] + ni * in_stride[1]);
            sum += in_ptr[0];
        }
        sum += zero_point_sum;
        sum *= scale;
        sum += zero_point;
        sum = std::nearbyintf(std::max((float) min_value, std::min((float) max_value, sum)));

        auto * out_ptr = reinterpret_cast<out_type *>(out_raw + ni * out_stride[0]);
        out_ptr[0]     = (out_type) sum;
    }
}

spe_reduce_avg_cn_quantize_single_function_def get_spe_reduce_avg_cn_quantize_single_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    static const std::vector<
        std::tuple<std::type_index, std::type_index, size_t, spe_reduce_avg_cn_quantize_single_function_def>>
        func_table = {
            {
             { typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP,
                  spe_reduce_avg_cn_quantize_single<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP> },
             { typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP,
                  spe_reduce_avg_cn_quantize_single<uint8_t, uint8_t, EPILOGUE_TYPE_MINMAXCLIP> },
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

}  // namespace mlir::speir::spekernel::scalar
