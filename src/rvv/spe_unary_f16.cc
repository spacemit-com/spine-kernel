// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_unary_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                           MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                           int64_t size,
                                                           void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_relu(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                                MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                                int64_t size,
                                                                void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    const spe_unary_config * unary_cfg  = (spe_unary_config *) config;
    const _spe_fp16_         relu_min   = (_spe_fp16_) (0);
    const _spe_fp16_         relu_alpha = (_spe_fp16_) (unary_cfg->parameters.LeakyRelu.alpha);
    auto *                   in_ptr     = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *                   out_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;

    // max(0, x) + a * min(0, x)
    _spe_unary_f16f16_leakyrelu(in_ptr, out_ptr, size, relu_min, relu_alpha);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                           MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                           int64_t size,
                                                           void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_tanh(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                              MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                              int64_t size,
                                                              void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_sigmoid(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Clip>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                           MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                           int64_t size,
                                                           void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const _spe_fp16_         minimum   = (_spe_fp16_) (unary_cfg->parameters.Clip.minimum);
    const _spe_fp16_         maximum   = (_spe_fp16_) (unary_cfg->parameters.Clip.maximum);
    auto *                   in_ptr    = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *                   out_ptr   = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_clip(in_ptr, out_ptr, size, minimum, maximum);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                                  MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                                  int64_t size,
                                                                  void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const _spe_fp16_         alpha     = _spe_fp16_(unary_cfg->parameters.HardSigmoid.alpha);
    const _spe_fp16_         beta      = _spe_fp16_(unary_cfg->parameters.HardSigmoid.beta);
    auto *                   in_ptr    = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *                   out_ptr   = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_fp16_ temp_min = (_spe_fp16_) (0);
    _spe_fp16_ temp_max = (_spe_fp16_) (1);
    _spe_unary_f16f16_hardsigmoid(in_ptr, out_ptr, size, alpha, beta, temp_min, temp_max);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                            MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                            int64_t size,
                                                            void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_swish(in_ptr, out_ptr, size, alpha);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                                MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                                int64_t size,
                                                                void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = (float) (unary_cfg->parameters.HardSigmoid.alpha);
    const float              beta      = (float) (unary_cfg->parameters.HardSigmoid.beta);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_hardswish(in_ptr, out_ptr, size, alpha, beta);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;
    auto *                   in_ptr    = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *                   out_ptr   = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_elu(in_ptr, out_ptr, size, alpha);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                           MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                           int64_t size,
                                                           void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Selu.alpha;
    const float              gamma     = unary_cfg->parameters.Selu.gamma;
    auto *                   in_ptr    = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *                   out_ptr   = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_selu(in_ptr, out_ptr, size, alpha, gamma);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                               MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                               int64_t size,
                                                               void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_gelutanh(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                              MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                              int64_t size,
                                                              void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto *  in_ptr         = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *  out_ptr        = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 1;
    if (precision_mode == 1) {
        _spe_unary_f16f16_quickgelu(in_ptr, out_ptr, size);
    } else {
        _spe_unary_f16f16_geluerf(in_ptr, out_ptr, size);
    }
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto *  in_ptr         = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto *  out_ptr        = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 0) {
        _spe_unary_f16f16_exp_hp(in_ptr, out_ptr, size);
    } else {
        _spe_unary_f16f16_exp_lp(in_ptr, out_ptr, size);
    }
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                           MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                           int64_t size,
                                                           void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_sqrt(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                                 MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                                 int64_t size,
                                                                 void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_reciprocal(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                            MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                            int64_t size,
                                                            void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_rsqrt(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_abs(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_f16f16_neg(in_ptr, out_ptr, size);
}



template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_unary_f16f16_log(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_unary_f16f16_sin(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>(MEMREF_ARGDEF_STRIDEN(_spe_fp16_, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(_spe_fp16_, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);

    _spe_unary_f16f16_cos(in_ptr, out_ptr, size);
}

template <>
void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>(MEMREF_ARGDEF_STRIDEN(float, in, 1),   //
                                                          MEMREF_ARGDEF_STRIDEN(float, out, 1),  //
                                                          int64_t size,
                                                          void *  config) {
    SPE_ASSERT(in_stride_0 == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride_0 == in_stride_0);

    auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(reinterpret_cast<int8_t *>(out) + out_offset);

    for (int i = 0; i < size; i++) {
        out_ptr[i] = (_spe_fp16_) std::erff((float) in_ptr[i]);
    }
}

}  // namespace mlir::speir::spekernel::rvv
