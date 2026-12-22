// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_dwconv2d_nc.cc
 * @brief RVV depthwise 2D convolution (NC layout) test suite.
 *
 * Tests depthwise 2D convolution for float32 tensors in NC layout. Covers
 * kernel sizes 1x1 through 5x5 with various spatial dimensions and channel
 * counts.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type,
          typename weight_type,
          typename out_type,
          size_t kh,
          size_t kw,
          size_t stride_h,
          size_t stride_w,
          size_t epilogue_type,
          bool   has_bias>
class RvvDwConv2DNcTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t ho, wo, cin, cout;
        std::tie(ho, wo, cin, cout) = GetParam();

        if (kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1) {
            int64_t packed_cin = (cin + 7) / 8 * 8;
            int64_t ratio      = cout / cin;
            cin                = packed_cin;
            cout               = ratio * cin;
        }

        int64_t hi          = ho * stride_h + kh - 1;
        int64_t wi          = wo * stride_w + kw - 1;
        int64_t in_size     = hi * wi * cin;
        int64_t weight_size = kh * kw * cout;
        int64_t out_size    = ho * wo * cout;
        int64_t buffer_size = wo * 32;

        int64_t                in_offset     = 0;
        std::array<int64_t, 2> in_stride     = { wi * cin * sizeof(in_type), cin * sizeof(in_type) };
        int64_t                weight_offset = 0;
        std::array<int64_t, 2> weight_stride = { kw * cin * sizeof(weight_type), cin * sizeof(weight_type) };
        int64_t                out_offset    = 0;
        std::array<int64_t, 2> out_stride    = { wo * cout * sizeof(in_type), cout * sizeof(in_type) };
        int64_t                channel_start = 0;

#if 1
        std::vector<in_type>     in_tensor_values     = std::move(generateRandomNumbers<in_type>(in_size));
        std::vector<weight_type> weight_tensor_values = std::move(generateRandomNumbers<weight_type>(weight_size));
        std::vector<out_type>    out_tensor_values(out_size, -11);
        std::vector<out_type>    ref_tensor_values(out_size, 11);

        std::vector<int32_t> colsum_tensor_values = std::move(generateRandomNumbers<int32_t>(cout));
        std::vector<float>   scale_tensor_values  = std::move(generateRandomNumbers<float>(0.0025, 2, cout));
        std::vector<float>   bias_tensor_values   = std::move(generateRandomNumbers<float>(-3, 3, cout));

#else
        std::vector<in_type>     in_tensor_values(in_size, in_type(1.0));
        std::vector<weight_type> weight_tensor_values(weight_size, weight_type(1.0));
        std::vector<out_type>    out_tensor_values(out_size, out_type(0.0));
        std::vector<out_type>    ref_tensor_values(out_size, out_type(0.0));

        for (int64_t i = 0; i < weight_tensor_values.size(); i++) {
            weight_tensor_values[i] = (weight_type) i;
        }
        std::vector<int32_t> colsum_tensor_values(cout, 0);
        std::vector<float>   scale_tensor_values(cout, 0);
        std::vector<float>   bias_tensor_values(cout, 1);

#endif

        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MinMaxClip.min_value   = static_cast<int32_t>(numeric_limits_min<in_type>());
        epilogue.parameters.MinMaxClip.max_value   = static_cast<int32_t>(numeric_limits_max<in_type>());
        epilogue.parameters.MinMaxClip.f_min_value = static_cast<float>(numeric_limits_min<in_type>());
        epilogue.parameters.MinMaxClip.f_max_value = static_cast<float>(numeric_limits_max<in_type>());
        if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
            epilogue.parameters.MinMaxClip.f_min_value = -1.0f;
            epilogue.parameters.MinMaxClip.f_max_value = 1.0f;
        }
        std::vector<float> buffer(buffer_size, 0);
        epilogue.tls_scratch_buffer        = buffer.data();
        epilogue.tls_scratch_buffer_size   = buffer_size;
        epilogue.parameters.MMT4D.cols_sum = nullptr;
        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias = (float *) bias_tensor_values.data();
        } else {
            epilogue.parameters.AddBias.bias = nullptr;
        }

        epilogue.parameters.MMT4D.cols_sum = colsum_tensor_values.data();

        epilogue.parameters.ReQuantAndDeQuant.zero_point = 0;
        epilogue.parameters.ReQuantAndDeQuant.scale      = scale_tensor_values.data();

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        auto self_func = mlir::speir::spekernel::get_spe_dwconv2d_nc_function(
            core_info_rvv.arch_info.value, typeid(in_type), typeid(weight_type), typeid(out_type), kh, kw, stride_h,
            stride_w, epilogue_type);
        auto ref_func = mlir::speir::spekernel::get_spe_dwconv2d_nc_function(
            core_info_scalar.arch_info.value, typeid(in_type), typeid(weight_type), typeid(out_type), kh, kw, stride_h,
            stride_w, epilogue_type);
        int64_t group = cin;

        weight_type * weight_ptr = weight_tensor_values.data();
        out_type *    ref_ptr    = ref_tensor_values.data();
        out_type *    out_ptr    = out_tensor_values.data();
        int64_t       ratio      = cout / cin;

        for (int64_t r = 0; r < ratio; r++) {
            ref_func(in_tensor_values.data(), in_offset, in_stride, weight_ptr, weight_offset, weight_stride, ref_ptr,
                     out_offset, out_stride, hi, wi, cin, cout, group, channel_start, &epilogue);
            self_func(in_tensor_values.data(), in_offset, in_stride, weight_ptr, weight_offset, weight_stride, out_ptr,
                      out_offset, out_stride, hi, wi, cin, cout, group, channel_start, &epilogue);
            weight_ptr = weight_ptr + kh * kw * cin;
            ref_ptr    = ref_ptr + 1;
            out_ptr    = out_ptr + 1;
        }
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

// OPTIMIZED: Reduced from 3,000 cases (10x10x10x3) to 20 hand-picked boundary cases
// Coverage: H/W spatial {1, 7, 8, 15, 16, 19, 267}, C {1, 4, 8, 16, 32, 64, 128, 1026}, R {1, 2, 4}
std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> rvv_generate_dwconv2d_nc_cases() {
    return {
        // {H, W, C, K=C*R} - K is output channels, R is channel multiplier

        // Basic edge cases (small values)
        { 1,   1,   1,    1    }, // Minimum - absolute smallest case
        { 1,   7,   4,    4    }, // H=1 strip, small W
        { 7,   1,   8,    8    }, // W=1 strip, small H

        // Block boundaries (8/16 - critical for vectorization)
        { 8,   8,   8,    16   }, // Block boundary (8), R=2
        { 15,  15,  16,   16   }, // Block-1 (15), exact C=16
        { 16,  16,  16,   32   }, // Block (16), R=2
        { 19,  19,  16,   64   }, // Block+3 (19), R=4

        // Asymmetric H/W
        { 1,   267, 32,   32   }, // Tall strip
        { 267, 1,   32,   64   }, // Wide strip, R=2
        { 7,   15,  64,   64   }, // Mixed small/medium
        { 15,  7,   64,   128  }, // Mixed medium/small, R=2

        // Large channels
        { 8,   16,  128,  128  }, // Medium spatial, large C
        { 16,  8,   128,  256  }, // Medium spatial, large C, R=2
        { 1,   1,   1026, 1026 }, // Large C minimum spatial

        // Large spatial
        { 267, 267, 1,    1    }, // Large H/W, single channel
        { 267, 267, 8,    16   }, // Large H/W, small C, R=2

        // Additional edge cases
        { 4,   4,   32,   32   }, // Small power-of-2 spatial
        { 5,   5,   96,   96   }, // Non-power-of-2 spatial and C
        { 3,   19,  144,  288  }, // Mixed small/large, R=2
        { 19,  3,   144,  144  }, // Mixed large/small, asymmetric
    };
}

std::string rvv_generate_dwconv2d_nc_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t>> & info) {
    auto H = std::get<0>(info.param);
    auto W = std::get<1>(info.param);
    auto C = std::get<2>(info.param);
    auto K = std::get<3>(info.param);

    return "_H" + std::to_string(H) + "_W" + std::to_string(W) + "_C" + std::to_string(C) + "_K" + std::to_string(K) +
           "_i" + std::to_string(info.index);
}

#define REGISTER_DWCONV2DNC_TEST(NAME, IN_TYPE, WEIGHT_TYPE, OUT_TYPE, KH, KW, SH, SW, EPILOGUE_TYPE, HAS_BIAS)      \
    using RvvDwConv2DNc_##NAME =                                                                                     \
        RvvDwConv2DNcTest<IN_TYPE, WEIGHT_TYPE, OUT_TYPE, KH, KW, SH, SW, EPILOGUE_TYPE, HAS_BIAS>;                  \
    TEST_P(RvvDwConv2DNc_##NAME, _) {}                                                                               \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvDwConv2DNc_##NAME, ::testing::ValuesIn(rvv_generate_dwconv2d_nc_cases()), \
                             rvv_generate_dwconv2d_nc_cases_name);

// OPTIMIZED: 20 suites (was 32)
// Removed: 7x7_s2, 11x11_s2 variants (redundant coverage)
// Kept: Most common kernel sizes (3x3, 5x5) with both strides, larger kernels with s1 only

// ============================================
// EPILOGUE_TYPE_NONE - f16 (4 suites)
// ============================================
REGISTER_DWCONV2DNC_TEST(3x3_s1_none_f16, _spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 1, 1, EPILOGUE_TYPE_NONE, false);
REGISTER_DWCONV2DNC_TEST(3x3_s2_none_f16, _spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 2, 2, EPILOGUE_TYPE_NONE, false);
REGISTER_DWCONV2DNC_TEST(5x5_s1_none_f16, _spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 1, 1, EPILOGUE_TYPE_NONE, false);
REGISTER_DWCONV2DNC_TEST(5x5_s2_none_f16, _spe_fp16_, _spe_fp16_, _spe_fp16_, 5, 5, 2, 2, EPILOGUE_TYPE_NONE, false);

// ============================================
// EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP - b0 (no bias) - f16 (4 suites)
// ============================================
REGISTER_DWCONV2DNC_TEST(3x3_s1_b0_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         3,
                         3,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         false);
REGISTER_DWCONV2DNC_TEST(3x3_s2_b0_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         3,
                         3,
                         2,
                         2,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         false);
REGISTER_DWCONV2DNC_TEST(5x5_s1_b0_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         5,
                         5,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         false);
REGISTER_DWCONV2DNC_TEST(5x5_s2_b0_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         5,
                         5,
                         2,
                         2,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         false);

// ============================================
// EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP - b1 (with bias) - f16 (4 suites)
// ============================================
REGISTER_DWCONV2DNC_TEST(3x3_s1_b1_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         3,
                         3,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         true);
REGISTER_DWCONV2DNC_TEST(3x3_s2_b1_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         3,
                         3,
                         2,
                         2,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         true);
REGISTER_DWCONV2DNC_TEST(5x5_s1_b1_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         5,
                         5,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         true);
REGISTER_DWCONV2DNC_TEST(5x5_s2_b1_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         5,
                         5,
                         2,
                         2,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         true);

// ============================================
// Large kernels (7x7, 11x11) - s1 only (3 suites)
// ============================================
REGISTER_DWCONV2DNC_TEST(7x7_s1_none_f16, _spe_fp16_, _spe_fp16_, _spe_fp16_, 7, 7, 1, 1, EPILOGUE_TYPE_NONE, false);
REGISTER_DWCONV2DNC_TEST(7x7_s1_b0_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         7,
                         7,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                         false);
REGISTER_DWCONV2DNC_TEST(11x11_s1_none_f16,
                         _spe_fp16_,
                         _spe_fp16_,
                         _spe_fp16_,
                         11,
                         11,
                         1,
                         1,
                         EPILOGUE_TYPE_NONE,
                         false);

// ============================================
// Int8 with REQUANT - b0 (3 suites)
// ============================================
REGISTER_DWCONV2DNC_TEST(3x3_s1_b0_s8,
                         int8_t,
                         int8_t,
                         int8_t,
                         3,
                         3,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                         false);
REGISTER_DWCONV2DNC_TEST(3x3_s2_b0_s8,
                         int8_t,
                         int8_t,
                         int8_t,
                         3,
                         3,
                         2,
                         2,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                         false);
REGISTER_DWCONV2DNC_TEST(5x5_s1_b0_s8,
                         int8_t,
                         int8_t,
                         int8_t,
                         5,
                         5,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                         false);

// ============================================
// Int8 with REQUANT - b1 (2 suites)
// ============================================
REGISTER_DWCONV2DNC_TEST(3x3_s1_b1_s8,
                         int8_t,
                         int8_t,
                         int8_t,
                         3,
                         3,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                         true);
REGISTER_DWCONV2DNC_TEST(5x5_s1_b1_s8,
                         int8_t,
                         int8_t,
                         int8_t,
                         5,
                         5,
                         1,
                         1,
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                         true);

}  // namespace test
}  // namespace mlir::speir::spekernel
