// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

// CN layout: input [C, N], c walks in_stride[0], n walks in_stride[1].
// out[ni] = max over ci in [0, c). n_start only offsets epilogue parameters.
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_UNUSED_PARAMETER(epilogue);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1] == sizeof(in_type));
    SPE_ASSERT(out_stride[0] == sizeof(out_type));

    auto * in_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        double out_val = numeric_limits_min<out_type>();
        for (int64_t ci = 0; ci < c; ++ci) {
            auto * in_ptr = reinterpret_cast<in_type *>(in_raw + ci * in_stride[0] + ni * in_stride[1]);
            out_val       = std::max(out_val, static_cast<double>(in_ptr[0]));
        }

        auto * out_ptr = reinterpret_cast<out_type *>(out_raw + ni * out_stride[0]);
        out_ptr[0]     = static_cast<out_type>(out_val);
    }
}

spe_reduce_max_cn_function_def get_spe_reduce_max_cn_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    static const std::vector<std::tuple<std::type_index, std::type_index, size_t, spe_reduce_max_cn_function_def>>
        func_table = {
            {
             { typeid(float), typeid(float), EPILOGUE_TYPE_NONE,
                  spe_reduce_max_cn<float, float, EPILOGUE_TYPE_NONE> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE,
                  spe_reduce_max_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE> },
             { typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_NONE,
                  spe_reduce_max_cn<int8_t, int8_t, EPILOGUE_TYPE_NONE> },
             { typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_NONE,
                  spe_reduce_max_cn<uint8_t, uint8_t, EPILOGUE_TYPE_NONE> },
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
