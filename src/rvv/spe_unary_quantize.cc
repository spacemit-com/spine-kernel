// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_unary_quantize_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::Relu>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                            MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                            int64_t size,
                                                            void *  config,                         //
                                                            QUANTIZE_ARGDEF(int8_t, in),            //
                                                            QUANTIZE_ARGDEF(int8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto *         in_ptr       = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *         out_ptr      = reinterpret_cast<int8_t *>(out) + out_offset;
    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_relu(in_ptr, out_ptr, size, MinimumValue, MaximumValue, in_scale, out_scale_d,
                                  in_zero_point, out_zero_point);
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                                 MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                 int64_t size,
                                                                 void *  config,                         //
                                                                 QUANTIZE_ARGDEF(int8_t, in),            //
                                                                 QUANTIZE_ARGDEF(int8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.LeakyRelu.alpha;

    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_leakyrelu(in_ptr, out_ptr, size, MinimumValue, MaximumValue, in_scale, out_scale_d,
                                       in_zero_point, out_zero_point, alpha);
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::Tanh>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                            MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                            int64_t size,
                                                            void *  config,                         //
                                                            QUANTIZE_ARGDEF(int8_t, in),            //
                                                            QUANTIZE_ARGDEF(int8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto *      in_ptr      = reinterpret_cast<char *>(in) + in_offset;
    auto *      out_ptr     = reinterpret_cast<char *>(out) + out_offset;
    const float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_tanh(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point);
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                               MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                               int64_t size,
                                                               void *  config,                         //
                                                               QUANTIZE_ARGDEF(int8_t, in),            //
                                                               QUANTIZE_ARGDEF(int8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    size_t      vlenb          = __riscv_vlenb();
    auto *      in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *      out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    const float out_scale_d    = 1.0 / out_scale;
    int64_t     precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 1 && size >= 512 && vlenb == 128) {
        _spe_unary_quantize_s8s8_sigmoid_table(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point,
                                               out_zero_point);
    } else {
        _spe_unary_quantize_s8s8_sigmoid(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point);
    }
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::Clip>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                            MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                            int64_t size,
                                                            void *  config,                         //
                                                            QUANTIZE_ARGDEF(int8_t, in),            //
                                                            QUANTIZE_ARGDEF(int8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              minimum   = unary_cfg->parameters.Clip.minimum;
    const float              maximum   = unary_cfg->parameters.Clip.maximum;

    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    const float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_clip(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point, minimum,
                                  maximum);
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                                   MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                   int64_t size,
                                                                   void *  config,                         //
                                                                   QUANTIZE_ARGDEF(int8_t, in),            //
                                                                   QUANTIZE_ARGDEF(int8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_hardsigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                         alpha, beta);
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::Swish>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                             MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                             int64_t size,
                                                             void *  config,                         //
                                                             QUANTIZE_ARGDEF(int8_t, in),            //
                                                             QUANTIZE_ARGDEF(int8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    size_t  vlenb          = __riscv_vlenb();
    auto *  in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *  out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 1 && size >= 512 && vlenb == 128) {
        _spe_unary_quantize_s8s8_swish_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                             alpha);
    } else {
        _spe_unary_quantize_s8s8_swish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                       alpha);
    }
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSwish>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                                 MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                 int64_t size,
                                                                 void *  config,                         //
                                                                 QUANTIZE_ARGDEF(int8_t, in),            //
                                                                 QUANTIZE_ARGDEF(int8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_hardswish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       beta);
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::Elu>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                           MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                           int64_t size,
                                                           void *  config,                         //
                                                           QUANTIZE_ARGDEF(int8_t, in),            //
                                                           QUANTIZE_ARGDEF(int8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;

    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_elu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha);
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                                MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                                int64_t size,
                                                                void *  config,                         //
                                                                QUANTIZE_ARGDEF(int8_t, in),            //
                                                                QUANTIZE_ARGDEF(int8_t, out)            //
) {
    auto *  in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *  out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t  vlenb          = __riscv_vlenb();
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 1 && size >= 512 && vlenb == 128) {
        _spe_unary_quantize_s8s8_gelutanh_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point,
                                                out_zero_point);
    } else {
        _spe_unary_quantize_s8s8_gelutanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point);
    }
}

template <>
void spe_unary_quantize<int8_t, int8_t, spe_unary_op::GeluErf>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),   //
                                                               MEMREF_ARGDEF_STRIDEN(int8_t, out, 1),  //
                                                               int64_t size,
                                                               void *  config,                         //
                                                               QUANTIZE_ARGDEF(int8_t, in),            //
                                                               QUANTIZE_ARGDEF(int8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(int8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto *  in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *  out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t  vlenb          = __riscv_vlenb();
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (precision_mode == 1 && size >= 512 && vlenb == 128) {
        _spe_unary_quantize_s8s8_geluerf_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point,
                                               out_zero_point);
    } else {
        _spe_unary_quantize_s8s8_geluerf(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point);
    }
}

/**
 * @brief uint8_t
 *
 */

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Relu>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                              MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                              int64_t size,
                                                              void *  config,                          //
                                                              QUANTIZE_ARGDEF(uint8_t, in),            //
                                                              QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_relu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                                   MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                                   int64_t size,
                                                                   void *  config,                          //
                                                                   QUANTIZE_ARGDEF(uint8_t, in),            //
                                                                   QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.LeakyRelu.alpha;

    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_leakyrelu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                       alpha);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                              MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                              int64_t size,
                                                              void *  config,                          //
                                                              QUANTIZE_ARGDEF(uint8_t, in),            //
                                                              QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<char *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<char *>(out) + out_offset;
    _spe_unary_quantize_u8u8_tanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                                 MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                                 int64_t size,
                                                                 void *  config,                          //
                                                                 QUANTIZE_ARGDEF(uint8_t, in),            //
                                                                 QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<char *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<char *>(out) + out_offset;
    _spe_unary_quantize_u8u8_sigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Clip>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                              MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                              int64_t size,
                                                              void *  config,                          //
                                                              QUANTIZE_ARGDEF(uint8_t, in),            //
                                                              QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              minimum   = unary_cfg->parameters.Clip.minimum;
    const float              maximum   = unary_cfg->parameters.Clip.maximum;

    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_clip(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, minimum,
                                  maximum);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                                     MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                                     int64_t size,
                                                                     void *  config,                          //
                                                                     QUANTIZE_ARGDEF(uint8_t, in),            //
                                                                     QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_hardsigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                         alpha, beta);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Swish>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                               MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                               int64_t size,
                                                               void *  config,                          //
                                                               QUANTIZE_ARGDEF(uint8_t, in),            //
                                                               QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_swish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                                   MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                                   int64_t size,
                                                                   void *  config,                          //
                                                                   QUANTIZE_ARGDEF(uint8_t, in),            //
                                                                   QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_hardswish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       beta);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Elu>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                             MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                             int64_t size,
                                                             void *  config,                          //
                                                             QUANTIZE_ARGDEF(uint8_t, in),            //
                                                             QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;

    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;

    _spe_unary_quantize_u8u8_elu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                                  MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                                  int64_t size,
                                                                  void *  config,                          //
                                                                  QUANTIZE_ARGDEF(uint8_t, in),            //
                                                                  QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_gelutanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point);
}

template <>
void spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 1),   //
                                                                 MEMREF_ARGDEF_STRIDEN(uint8_t, out, 1),  //
                                                                 int64_t size,
                                                                 void *  config,                          //
                                                                 QUANTIZE_ARGDEF(uint8_t, in),            //
                                                                 QUANTIZE_ARGDEF(uint8_t, out)            //
) {
    SPE_ASSERT(in_stride_0 == sizeof(uint8_t));
    SPE_ASSERT(out_stride_0 == in_stride_0);
    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_geluerf(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point);
}

template <>
void spe_unary_quantize<int8_t, float, spe_unary_op::Exp>(MEMREF_ARGDEF_STRIDEN(int8_t, in, 1),  //
                                                          MEMREF_ARGDEF_STRIDEN(float, out, 1),  //
                                                          int64_t size,
                                                          void *  config,                        //
                                                          QUANTIZE_ARGDEF(int8_t, in),           //
                                                          QUANTIZE_ARGDEF(float, out)            //
) {
    auto * in_ptr  = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_quantize_s8f32_exp(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point);
}

spe_unary_quantize_function_def get_spe_unary_quantize_function(const uint64_t         march,
                                                                const std::type_info & in_type,
                                                                const std::type_info & out_type,
                                                                const spe_unary_op     op) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<
            std::tuple<std::type_index, std::type_index, spe_unary_op, spe_unary_quantize_function_def>>
            func_table = {
                {
                 // for int8_t
                    { typeid(int8_t), typeid(int8_t), spe_unary_op::Relu,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::Relu> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::LeakyRelu,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::Tanh,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::Tanh> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::Sigmoid,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::Sigmoid> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::Clip,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::Clip> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::HardSigmoid,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::Swish,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::Swish> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::HardSwish,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSwish> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::Elu,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::Elu> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::GeluTanh,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::GeluTanh> },
                 { typeid(int8_t), typeid(int8_t), spe_unary_op::GeluErf,
                      spe_unary_quantize<int8_t, int8_t, spe_unary_op::GeluErf> },
                 //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Exp,
                    //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Exp>},
                    //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Sqrt,
                    //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Sqrt>},
                    //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Reciprocal,
                    //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Reciprocal>},
                    //   {typeid(int8_t), typeid(int8_t), spe_unary_op::RSqrt,
                    //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::RSqrt>},
                    //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Abs,
                    //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Abs>},
                    //   {typeid(int8_t), typeid(int8_t), spe_unary_op::Erf,
                    //    spe_unary_quantize<int8_t, int8_t, spe_unary_op::Erf>},
                    // for uint8_t
                    { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Relu,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Relu> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::LeakyRelu,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Tanh,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Tanh> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Sigmoid,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Clip,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Clip> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::HardSigmoid,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Swish,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Swish> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::HardSwish,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::Elu,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Elu> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::GeluTanh,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh> },
                 { typeid(uint8_t), typeid(uint8_t), spe_unary_op::GeluErf,
                      spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf> },
                 //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Exp,
                    //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Exp>},
                    //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Sqrt,
                    //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Sqrt>},
                    //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Reciprocal,
                    //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Reciprocal>},
                    //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::RSqrt,
                    //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::RSqrt>},
                    //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Abs,
                    //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Abs>},
                    //   {typeid(uint8_t), typeid(uint8_t), spe_unary_op::Erf,
                    //    spe_unary_quantize<uint8_t, uint8_t, spe_unary_op::Erf>},
                    // for int8_t, float
                    { typeid(int8_t), typeid(float), spe_unary_op::Exp,
                      spe_unary_quantize<int8_t, float, spe_unary_op::Exp> },

                 }
        };

        for (const auto & [in_type_def, out_type_def, op_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def && op == op_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
