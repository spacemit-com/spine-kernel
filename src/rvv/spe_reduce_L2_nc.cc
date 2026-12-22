// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE float spe_reduce_L2_nc_f32_row(int64_t c, const void * input) {
    float out_val  = 0.0f;
    float init_val = 0.0f;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v8, %[init_val]                 \n\t"
        "vfmv.v.f             v16, %[init_val]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[c], e32, m8, tu, mu       \n\t"
        "sub                  %[c], %[c], t0                  \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfmacc.vv            v8, v0, v0                      \n\t"
        "bnez                 %[c], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredosum.vs         v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsqrt.s              ft0, ft0                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [c] "+r"(c), [SRC] "+r"(input)
        : [init_val] "f"(init_val), [DST] "r"(&out_val)
        : "memory", "cc", "t0", "ft0");
    return out_val;
}

SPINE_FORCE_INLINE float spe_reduce_L2_nc_f16_row(int64_t c, const void * input) {
    float out_val  = 0.0f;
    float init_val = 0.0f;
    __asm__ volatile(
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v8, %[init_val]                 \n\t"
        "vfmv.v.f             v16, %[init_val]                \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[c], e16, m4, tu, mu       \n\t"
        "sub                  %[c], %[c], t0                  \n\t"
        "vle16.v              v0, (%[SRC])                    \n\t"
        "sh1add               %[SRC], t0, %[SRC]              \n\t"
        "vfwmacc.vv           v8, v0, v0                      \n\t"
        "bnez                 %[c], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredosum.vs         v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsqrt.s              ft0, ft0                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [c] "+r"(c), [SRC] "+r"(input)
        : [init_val] "f"(init_val), [DST] "r"(&out_val)
        : "memory", "cc", "t0", "ft0");
    return out_val;
}

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_L2_nc(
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
void spe_reduce_L2_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>(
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
        float out_val = spe_reduce_L2_nc_f32_row(c, input_raw + ni * in_stride[0]);
        out_val       = std::max(out_val, min_value);
        out_val       = std::min(out_val, max_value);

        auto * output_ptr = reinterpret_cast<float *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = out_val;
    }
}

template <>
void spe_reduce_L2_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>(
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
    const float min_value  = epilogue ? epilogue_params->parameters.MinMaxClip.f_min_value : numeric_limits_min<_spe_fp16_>();
    const float max_value  = epilogue ? epilogue_params->parameters.MinMaxClip.f_max_value : numeric_limits_max<_spe_fp16_>();
    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        float out_val = spe_reduce_L2_nc_f16_row(c, input_raw + ni * in_stride[0]);
        out_val       = std::max(out_val, min_value);
        out_val       = std::min(out_val, max_value);

        auto * output_ptr = reinterpret_cast<_spe_fp16_ *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = static_cast<_spe_fp16_>(out_val);
    }
}

template <>
void spe_reduce_L2_nc<float, float, EPILOGUE_TYPE_NONE>(
    MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
    int64_t c,
    int64_t n,
    int64_t n_start,
    void *  epilogue
) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_UNUSED_PARAMETER(epilogue);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1]  == sizeof(float));
    SPE_ASSERT(out_stride[0] == sizeof(float));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        auto * output_ptr = reinterpret_cast<float *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = spe_reduce_L2_nc_f32_row(c, input_raw + ni * in_stride[0]);
    }
}

template <>
void spe_reduce_L2_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>(
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
    int64_t c,
    int64_t n,
    int64_t n_start,
    void *  epilogue
) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_UNUSED_PARAMETER(epilogue);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1]  == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride[0] == sizeof(_spe_fp16_));

    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        auto * output_ptr = reinterpret_cast<_spe_fp16_ *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = static_cast<_spe_fp16_>(spe_reduce_L2_nc_f16_row(c, input_raw + ni * in_stride[0]));
    }
}

spe_reduce_L2_nc_function_def get_spe_reduce_L2_nc_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type
) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, size_t, spe_reduce_L2_nc_function_def>>
            func_table = {
                {
                    { typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP,
                        spe_reduce_L2_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP> },
                    { typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP,
                        spe_reduce_L2_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP> },
                    { typeid(float), typeid(float), EPILOGUE_TYPE_NONE,
                        spe_reduce_L2_nc<float, float, EPILOGUE_TYPE_NONE> },
                    { typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE,
                        spe_reduce_L2_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE> },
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
