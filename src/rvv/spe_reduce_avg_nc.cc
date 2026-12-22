// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc(
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
    int64_t c,
    int64_t n,
    int64_t n_start,
    void *  epilogue
) {
    throw std::invalid_argument("in_type not implemented");
}

template <>
void spe_reduce_avg_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>(
    MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
    int64_t c,
    int64_t n,
    int64_t n_start,
    void *  epilogue
) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1]  == sizeof(float));
    SPE_ASSERT(out_stride[0] == sizeof(float));

    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float min_value = epilogue ? epilogue_params->parameters.MinMaxClip.f_min_value : numeric_limits_min<float>();
    const float max_value = epilogue ? epilogue_params->parameters.MinMaxClip.f_max_value : numeric_limits_max<float>();
    auto * input_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        float out_val = 0.0f;
        spe_reduce<float, float, spe_reduce_op::ReduceMean>(input_raw + ni * in_stride[0], 0, sizeof(float), &out_val, 0, sizeof(float), c);
        out_val = std::max(out_val, min_value);
        out_val = std::min(out_val, max_value);

        auto * output_ptr = reinterpret_cast<float *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = out_val;
    }
}

template <>
void spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>(
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
    int64_t c,
    int64_t n,
    int64_t n_start,
    void *  epilogue
) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1]  == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride[0] == sizeof(_spe_fp16_));

    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float min_value = epilogue ? epilogue_params->parameters.MinMaxClip.f_min_value : numeric_limits_min<_spe_fp16_>();
    const float max_value = epilogue ? epilogue_params->parameters.MinMaxClip.f_max_value : numeric_limits_max<_spe_fp16_>();
    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        _spe_fp16_ reduced_val = 0.0f;
        spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceMean>(input_raw + ni * in_stride[0], 0, sizeof(_spe_fp16_), &reduced_val, 0, sizeof(_spe_fp16_), c);
        float out_val = static_cast<float>(reduced_val);
        out_val       = std::max(out_val, min_value);
        out_val       = std::min(out_val, max_value);

        auto * output_ptr = reinterpret_cast<_spe_fp16_ *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = static_cast<_spe_fp16_>(out_val);
    }
}

spe_reduce_avg_nc_function_def get_spe_reduce_avg_nc_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type
) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, size_t, spe_reduce_avg_nc_function_def>>
            func_table = {
                {
                    { typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP,
                        spe_reduce_avg_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP> },
                    { typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP,
                        spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP> },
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
