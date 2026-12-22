// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename T>
void spe_reduce_L2_cn(
    void *  input,
    int64_t input_offset,
    int64_t input_stride,
    void *  output,
    int64_t output_offset,
    int64_t output_stride,
    int64_t n,
    int64_t c,
    void *  buffer
) {
    SPE_UNUSED_PARAMETER(output_stride);
    SPE_UNUSED_PARAMETER(buffer);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);

    auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        double sum = 0.0;
        for (int64_t ci = 0; ci < c; ++ci) {
            auto * in_ptr = reinterpret_cast<const T *>(input_raw_ptr + ci * input_stride);
            double in_val = static_cast<double>(in_ptr[ni]);
            sum += in_val * in_val;
        }

        auto * out_ptr = reinterpret_cast<T *>(output_raw_ptr);
        out_ptr[ni]    = static_cast<T>(std::sqrt(sum));
    }
}

spe_reduce_L2_cn_function_def get_spe_reduce_L2_cn_function(
    const uint64_t         march,
    const std::type_info & datatype
) {
    static const std::vector<std::tuple<std::type_index, spe_reduce_L2_cn_function_def>> func_table = {
        {
            { typeid(float), spe_reduce_L2_cn<float> },
            { typeid(_spe_fp16_), spe_reduce_L2_cn<_spe_fp16_> },
    }
    };

    for (const auto & [data_type_def, func] : func_table) {
        if (std::type_index(datatype) == data_type_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
