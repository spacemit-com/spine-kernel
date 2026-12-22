// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_layernorm_cn_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_layernorm_cn<float>(  //
    void *  in,
    int64_t in_offset,
    int64_t in_stride,
    void *  gamma,
    int64_t gamma_offset,
    void *  beta,
    int64_t beta_offset,
    void *  out,
    int64_t out_offset,
    int64_t out_stride,
    int64_t n,
    int64_t c,
    float   epsilon) {
    if (n <= 0 || c <= 0) {
        return;
    }
    auto *        in_base    = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *        out_base   = reinterpret_cast<int8_t *>(out) + out_offset;
    const float * gamma_data = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);

    if (beta != nullptr) {
        const float * beta_data = reinterpret_cast<const float *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
        _spe_layernorm_cn_f32(in_base, in_stride, out_base, out_stride, gamma_data, beta_data, n, c, epsilon);
    } else {
        std::vector<float> beta_zero(c, 0.0f);
        _spe_layernorm_cn_f32(in_base, in_stride, out_base, out_stride, gamma_data, beta_zero.data(), n, c, epsilon);
    }
}

template <>
void spe_layernorm_cn<_spe_fp16_>(  //
    void *  in,
    int64_t in_offset,
    int64_t in_stride,
    void *  gamma,
    int64_t gamma_offset,
    void *  beta,
    int64_t beta_offset,
    void *  out,
    int64_t out_offset,
    int64_t out_stride,
    int64_t n,
    int64_t c,
    float   epsilon) {
    if (n <= 0 || c <= 0) {
        return;
    }
    auto * in_base  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_base = reinterpret_cast<int8_t *>(out) + out_offset;

    // gamma/beta are fp16; widen to f32 once so the inner kernel can broadcast them as f32 scalars.
    const _spe_fp16_ * gamma_h = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(gamma) + gamma_offset);
    std::vector<float> gamma_f(static_cast<size_t>(c));
    for (int64_t i = 0; i < c; ++i) {
        gamma_f[i] = static_cast<float>(gamma_h[i]);
    }
    std::vector<float> beta_f(static_cast<size_t>(c), 0.0f);
    if (beta != nullptr) {
        const _spe_fp16_ * beta_h = reinterpret_cast<const _spe_fp16_ *>(reinterpret_cast<int8_t *>(beta) + beta_offset);
        for (int64_t i = 0; i < c; ++i) {
            beta_f[i] = static_cast<float>(beta_h[i]);
        }
    }

    _spe_layernorm_cn_f16(in_base, in_stride, out_base, out_stride, gamma_f.data(), beta_f.data(), n, c, epsilon);
}

spe_layernorm_cn_function_def get_spe_layernorm_cn_function(const uint64_t march, const std::type_info & datatype) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, spe_layernorm_cn_function_def>> func_table = {
            {
             { typeid(float), spe_layernorm_cn<float> },
             { typeid(_spe_fp16_), spe_layernorm_cn<_spe_fp16_> },
             }
        };

        for (const auto & [data_type_def, func] : func_table) {
            if (std::type_index(datatype) == data_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
