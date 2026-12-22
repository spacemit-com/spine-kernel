// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_data_types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mlir::speir {
template <size_t epilogue_type, size_t epilogue_type_item> struct IsBitSet {
    static constexpr bool value = (epilogue_type & (size_t{ 1 } << epilogue_type_item)) != 0;
};

template <size_t epilogue_type, size_t first, size_t... rest> struct AnyBitSet {
    static constexpr bool value = IsBitSet<epilogue_type, first>::value || AnyBitSet<epilogue_type, rest...>::value;
};

template <size_t epilogue_type, size_t last> struct AnyBitSet<epilogue_type, last> {
    static constexpr bool value = IsBitSet<epilogue_type, last>::value;
};

}  // namespace mlir::speir

namespace mlir::speir::spekernel {
enum class spe_unary_op : int64_t {
    UNARY_NONE = 0,
    Relu,         // y = x > 0 ? x : 0
    LeakyRelu,    // y = x > 0 ? x : alpha * x
    PReLU,        // y = x > 0 ? x : alpha[channel] * x (per-channel alpha)
    Sigmoid,      // y = 1 / (1 + exp(-x))
    Clip,         // y = x > min ? x : min; y = x < max ? x : max
    HardSigmoid,  // y = max(0, min(1, alpha * x + beta))
    Swish,        // y = Sigmoid(alpha * x) * x
    HardSwish,    // y = max(0, min(1, alpha * x + beta)) * x
    Elu,
    GeluTanh,
    GeluErf,
    Celu,
    Selu,
    Exp,
    Sqrt,
    Reciprocal,
    RSqrt,
    Abs,
    Neg,
    Log,
    Erf,
    Softplus,
    Softsign,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Floor,
    Ceil,
    Expm1,
    Log1p,
    Round,
    Sign,
    Mish,
    Shrink,
    ThresholdedRelu
};

enum class spe_reduce_op : int64_t {
    REDUCE_NONE = 0,
    ReduceMax,
    ReduceMin,
    ReduceMinMax,
    ReduceSum,
    ReduceMean,
    ReduceL2,
    ArgMax,
    ArgMin
};

enum class SpinePadMode : int64_t { Constant = 0, Reflect = 1, Edge = 2 };

struct spe_unary_config {
    spe_unary_op op                      = spe_unary_op::UNARY_NONE;
    int64_t      precision_mode          = 0;
    void *       tls_scratch_buffer      = nullptr;
    int64_t      tls_scratch_buffer_size = 0;

    union {
        struct {
            float alpha;
        } LeakyRelu;

        struct {
            const float * alpha;
            int64_t       channel_offset;
        } PReLU;

        struct {
            float alpha;
        } Swish;

        struct {
            float alpha;
        } Elu;

        struct {
            float minimum;
            float maximum;
        } Clip;

        struct {
            float alpha;
            float beta;
        } HardSigmoid;

        struct {
            float alpha;
        } Celu;

        struct {
            float alpha;
            float gamma;
        } Selu;

        struct {
            float bias;
            float lambd;
        } Shrink;

        struct {
            float alpha;
        } ThresholdedRelu;

        float values[2];
    } parameters;
};

enum class spe_binary_op : int64_t {
    BINARY_NONE = 0,
    ADD         = 1,
    SUB         = 2,
    MUL         = 3,
    DIV         = 4,
    MUL_ADD     = 5,
    POW         = 6,
    PReLU       = 7,
    GegluErf    = 8,
    GegluTanh   = 9,
    Swiglu      = 10,
    ModFloor    = 11,
    ModTrunc    = 12
};

enum class spe_nary_op : int64_t { NARY_NONE = 0, Sum = 1, Mean = 2, Max = 3, Min = 4 };

enum class spe_resize_op_coordinate_mode : int64_t {
    COORDINATE_MODE_ASYMMETRIC    = 0,
    COORDINATE_MODE_HALF_PIXEL    = 1,
    COORDINATE_MODE_ALIGN_CORNERS = 2
};

enum class spe_epilogue_type : int64_t {
    EPILOGUE_NONE = 0,
    DEQUANT       = 1,
    REQUANT       = 2,
    ADD_BIAS      = 3,
    HP_DEQUANT    = 4,
    HP_REQUANT    = 5,
    HP_ADD_BIAS   = 6,
    MinMaxClip    = 7,
    InplaceADD    = 8,
    InplaceMul    = 9,
    MulScalar     = 10,
    Swish         = 11,
    LeakyRelu     = 12,
    PReLU         = 13,
};

constexpr uint32_t operator<<(uint32_t lhs, spe_epilogue_type rhs) {
    return lhs << static_cast<uint32_t>(rhs);
}

constexpr uint32_t operator<<(int lhs, spe_epilogue_type rhs) {
    return lhs << static_cast<uint32_t>(rhs);
}

template <size_t epilogue_type, size_t... epilogue_type_items> struct EpilogueDataType {
    static constexpr bool is_half = AnyBitSet<epilogue_type, epilogue_type_items...>::value;
    using type                    = std::conditional_t<is_half, _spe_fp16_, float>;
};

template <size_t epilogue_type>
using EpilogueScaleType = typename EpilogueDataType<epilogue_type,
                                                    static_cast<size_t>(spe_epilogue_type::HP_DEQUANT),
                                                    static_cast<size_t>(spe_epilogue_type::HP_REQUANT)>::type;

template <size_t epilogue_type>
using EpilogueBiasType =
    typename EpilogueDataType<epilogue_type, static_cast<size_t>(spe_epilogue_type::HP_ADD_BIAS)>::type;

template <typename fp_type> struct spe_epilogue_params_t {
    void *  tls_scratch_buffer;
    int64_t tls_scratch_buffer_size;

    void Advance(int64_t m, int64_t n, int64_t c) {
        if (parameters.MMT4D.rows_sum) {
            parameters.MMT4D.rows_sum =
                (int32_t *) ((uintptr_t) parameters.MMT4D.rows_sum + m * parameters.MMT4D.rows_sum_stride_0 +
                             c * parameters.MMT4D.rows_sum_stride_1);
        }
        if (parameters.MMT4D.cols_zp) {
            parameters.MMT4D.cols_zp =
                (int32_t *) ((uintptr_t) parameters.MMT4D.cols_zp + n * parameters.MMT4D.cols_zp_stride_0 +
                             c * parameters.MMT4D.cols_zp_stride_1);
        }
        if (parameters.MMT4D.cols_sum) {
            parameters.MMT4D.cols_sum =
                (int32_t *) ((uintptr_t) parameters.MMT4D.cols_sum + n * parameters.MMT4D.cols_sum_stride_0 +
                             c * parameters.MMT4D.cols_sum_stride_1);
        }
        if (parameters.ReQuantAndDeQuant.scale) {
            parameters.ReQuantAndDeQuant.scale = (fp_type *) ((uintptr_t) parameters.ReQuantAndDeQuant.scale +
                                                              n * parameters.ReQuantAndDeQuant.scale_stride_0 +
                                                              c * parameters.ReQuantAndDeQuant.scale_stride_1);
        }
        if (parameters.AddBias.bias) {
            parameters.AddBias.bias =
                (fp_type *) ((uintptr_t) parameters.AddBias.bias + n * parameters.AddBias.bias_stride_0 +
                             c * parameters.AddBias.bias_stride_1);
        }
        if (parameters.MMT4DX4.group_dequant_multiplier) {
            parameters.MMT4DX4.group_dequant_multiplier =
                (void *) ((uintptr_t) parameters.MMT4DX4.group_dequant_multiplier +
                          n * parameters.MMT4DX4.group_dequant_stride_0 +
                          c * parameters.MMT4DX4.group_dequant_stride_1);
        }
    }

    struct {
        struct {
            // [n, c]
            int32_t * rows_sum;
            int64_t   rows_sum_stride_0;
            int64_t   rows_sum_stride_1;
            // [n, c]
            int32_t * cols_zp;
            int64_t   cols_zp_stride_0;
            int64_t   cols_zp_stride_1;
            // [n, c]
            int32_t * cols_sum;
            int64_t   cols_sum_stride_0;
            int64_t   cols_sum_stride_1;
        } MMT4D;

        struct {
            // Packed x4 MMT4D group multiplier. It is laid out as
            // [N block][K32 group][N-block output channels]: N32/fp16 for HP
            // epilogues and N16/fp32 for non-HP epilogues. Strides are bytes.
            // For non-HP x4, optional MMT4D.cols_sum is
            // [N16 block][K32 group][16 output channels], and rows_sum is
            // [M16 block][K32 group][16 output rows]. Both use their own byte
            // strides, so zero-point correction is applied before each K32
            // group is dequantized.
            void *  group_dequant_multiplier;
            int64_t group_dequant_stride_0;
            int64_t group_dequant_stride_1;

            // Packed x4 and A8W4 MMT4D use these output quantization fields.
            // real_value * rq_multiplier is output-domain normalization;
            // rq_multiplier is explicitly 1 / output_scale.
            float   rq_multiplier;
            int32_t output_zero_point;
        } MMT4DX4;

        struct {
            // [n, c], normally oscale / (fscale * wscale). For A8W4 MMT4D,
            // scale[n] is the fp32 dequant multiplier fscale * wscale[n];
            // output normalization is MMT4DX4.rq_multiplier.
            fp_type * scale;
            int64_t   scale_stride_0;
            int64_t   scale_stride_1;
            int32_t   zero_point;
        } ReQuantAndDeQuant;

        struct {
            // [n, c]
            fp_type * bias;
            int64_t   bias_stride_0;
            int64_t   bias_stride_1;
        } AddBias;

        struct {
            int32_t min_value;
            int32_t max_value;
            float   f_min_value;
            float   f_max_value;
        } MinMaxClip;

        struct {
            float   rhs_scale;
            int32_t rhs_zero_point;
            float   out_scale;
            int32_t out_zero_point;
        } InplaceAddOrMul;

        struct {
            float mul_scalar;
        } MulScalar;

        struct {
            float alpha;
        } LeakyRelu;

        struct {
            float alpha;
        } PReLU;

        // Fused activation with quantization parameters
        struct {
            float   in_scale;
            int32_t in_zero_point;
            float   out_scale;
            int32_t out_zero_point;
        } FuseActivationQuant;
    } parameters;
};

}  // namespace mlir::speir::spekernel

// Only For Float
constexpr size_t EPILOGUE_TYPE_NONE = (0x01 << mlir::speir::spekernel::spe_epilogue_type::EPILOGUE_NONE);

constexpr size_t EPILOGUE_TYPE_MULSCALAR = (0x01 << mlir::speir::spekernel::spe_epilogue_type::MulScalar);

constexpr size_t EPILOGUE_TYPE_SWISH = (0x01 << mlir::speir::spekernel::spe_epilogue_type::Swish);

constexpr size_t EPILOGUE_TYPE_LEAKYRELU = (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);

constexpr size_t EPILOGUE_TYPE_MINMAXCLIP = (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS = (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);

constexpr size_t EPILOGUE_TYPE_INPLACE_ADD = (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD);

constexpr size_t EPILOGUE_TYPE_MINMAXCLIP_INPLACE_ADD =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP = (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
                                                     (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::PReLU) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU = (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
                                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_HP_ADD_BIAS_LEAKYRELU =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);

// Only For Quantize
constexpr size_t EPILOGUE_TYPE_MINMAXCLIP_REQUANT = (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
                                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);
constexpr size_t EPILOGUE_TYPE_MINMAXCLIP_DEQUANT = (0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |
                                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

// INPLACE_ADD need in_type == out_type
constexpr size_t EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::PReLU) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_DEQUANT = (0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |
                                                  (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD);

constexpr size_t EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_DEQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

constexpr size_t EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD);

constexpr size_t EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT =
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip) |
    (0x01 << mlir::speir::spekernel::spe_epilogue_type::Swish);
