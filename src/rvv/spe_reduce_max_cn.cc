// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_reduce_max_cn_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_reduce_max_cn<float, float, EPILOGUE_TYPE_NONE>(MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),
                                                         MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
                                                         int64_t c,
                                                         int64_t n,
                                                         int64_t n_start,
                                                         void *  epilogue) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_UNUSED_PARAMETER(epilogue);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1] == sizeof(float));
    SPE_ASSERT(out_stride[0] == sizeof(float));

    auto * in_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    _spe_reduce_max_cn_f32_f32_none(in_raw, out_raw, n, c, in_stride[0]);
}

template <>
void spe_reduce_max_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
                                                                   int64_t c,
                                                                   int64_t n,
                                                                   int64_t n_start,
                                                                   void *  epilogue) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_UNUSED_PARAMETER(epilogue);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1] == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride[0] == sizeof(_spe_fp16_));

    auto * in_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    _spe_reduce_max_cn_f16_f16_none(in_raw, out_raw, n, c, in_stride[0]);
}

spe_reduce_max_cn_function_def get_spe_reduce_max_cn_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, size_t, spe_reduce_max_cn_function_def>>
            func_table = {
                {
                 { typeid(float), typeid(float), EPILOGUE_TYPE_NONE,
                      spe_reduce_max_cn<float, float, EPILOGUE_TYPE_NONE> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE,
                      spe_reduce_max_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE> },
                 }
        };

        for (const auto & [in_type_def, out_type_def, epilogue, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
                epilogue_type == epilogue) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
