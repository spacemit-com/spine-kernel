// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_unary_quantize.cc
 * @brief RVV quantized unary operation test suite.
 *
 * Tests quantized unary activations on int8/uint8 tensors. Compares
 * RVV-accelerated and scalar implementations to ensure numerical equivalence.
 */

#include "test_utils.h"
#include <sstream>

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, spe_unary_op op>
class RvvUnaryQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t>> {
  protected:
    void SetUp() override {
        int64_t in_offset = 0, in_stride_0, out_offset = 0, out_stride_0, in_size, out_size;
        float   in_scale  = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 2, 1))[0];
        float   out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 2, 1))[0];

        in_type in_zero_point  = generateRandomNumbers(-3, 3, 1)[0] + (std::is_unsigned_v<in_type> ? 128 : 0);
        in_type out_zero_point = generateRandomNumbers(-2, 2, 1)[0] + (std::is_unsigned_v<in_type> ? 128 : 0);

        std::tie(out_size) = GetParam();
        in_size            = out_size;

        in_stride_0  = sizeof(in_type);
        out_stride_0 = sizeof(out_type);

        float            alpha = generateRandomNumbers((float) TEST_FP32_MIN, (float) TEST_FP32_MAX, 1)[0];
        float            beta  = generateRandomNumbers((float) alpha, (float) TEST_FP32_MAX, 1)[0];
        spe_unary_config unary_cfg = {};
        unary_cfg.precision_mode                = 0;
        unary_cfg.parameters.values[0]          = alpha;
        unary_cfg.parameters.values[1]          = beta;
        std::vector<in_type> in_tensor_values   = generateRandomNumbers<in_type>(
            (std::is_unsigned_v<in_type> ? 128 : 0) - 5, (std::is_unsigned_v<in_type> ? 128 : 0) + 5, in_size);
        std::vector<out_type> out_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        std::vector<out_type> ref_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        auto self_func = mlir::speir::spekernel::get_spe_unary_quantize_function(core_info_rvv.arch_info.value,
                                                                                 typeid(in_type), typeid(out_type), op);
        auto ref_func  = mlir::speir::spekernel::get_spe_unary_quantize_function(core_info_scalar.arch_info.value,
                                                                                 typeid(in_type), typeid(out_type), op);
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
                  out_size, &unary_cfg, in_scale, in_zero_point, out_scale, out_zero_point);
        ref_func(in_tensor_values.data(), in_offset, in_stride_0, ref_tensor_values.data(), out_offset, out_stride_0,
                 out_size, &unary_cfg, in_scale, in_zero_point, out_scale, out_zero_point);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

// ~15 explicit N values: {1,7,8,16,32,1024} and boundary values
static const std::vector<std::tuple<int64_t>> unary_quantize_cases = {
    { 1 }, { 7 }, { 8 }, { 15 }, { 16 }, { 31 }, { 32 }, { 63 }, { 64 }, { 127 }, { 128 }, { 256 }, { 512 }, { 1024 },
};

std::string rvv_unary_quantize_name(const ::testing::TestParamInfo<std::tuple<int64_t>> & info) {
    auto N = std::get<0>(info.param);
    return "N" + std::to_string(N);
}

static void RunRvvS8S8SwishPrecisionModeTest(int64_t precision_mode, int64_t size, double max_abs_diff) {
    constexpr int64_t in_offset    = 0;
    constexpr int64_t out_offset   = 0;
    constexpr int64_t in_stride_0  = sizeof(int8_t);
    constexpr int64_t out_stride_0 = sizeof(int8_t);
    constexpr float   in_scale     = 0.1f;
    constexpr float   out_scale    = 0.1f;
    constexpr int8_t  in_zp        = 0;
    constexpr int8_t  out_zp       = 0;

    spe_unary_config unary_cfg = {};
    unary_cfg.precision_mode   = precision_mode;
    unary_cfg.parameters.Swish.alpha = 1.0f;

    std::vector<int8_t> in_tensor_values(size);
    std::vector<int8_t> out_tensor_values(size);
    std::vector<int8_t> ref_tensor_values(size);
    for (int64_t i = 0; i < size; ++i) {
        in_tensor_values[i] = static_cast<int8_t>((i % 256) - 128);
    }

    auto core_info_rvv                                      = SpineCoreInfo();
    core_info_rvv.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info_rvv.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_info_rvv.arch_info.fields.core_ext_info.fields.ime = 0;
    auto core_info_scalar                                      = SpineCoreInfo();
    core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

    auto self_func = mlir::speir::spekernel::get_spe_unary_quantize_function(
        core_info_rvv.arch_info.value, typeid(int8_t), typeid(int8_t), spe_unary_op::Swish);
    auto ref_func = mlir::speir::spekernel::get_spe_unary_quantize_function(
        core_info_scalar.arch_info.value, typeid(int8_t), typeid(int8_t), spe_unary_op::Swish);

    self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
              size, &unary_cfg, in_scale, in_zp, out_scale, out_zp);
    ref_func(in_tensor_values.data(), in_offset, in_stride_0, ref_tensor_values.data(), out_offset, out_stride_0,
             size, &unary_cfg, in_scale, in_zp, out_scale, out_zp);

    int64_t total_diff = 0;
    int64_t sq_diff    = 0;
    int     max_diff   = 0;
    for (int64_t i = 0; i < size; ++i) {
        int diff = std::abs(static_cast<int>(out_tensor_values[i]) - static_cast<int>(ref_tensor_values[i]));
        total_diff += diff;
        sq_diff    += static_cast<int64_t>(diff) * diff;
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    std::cout << "[Swish precision] mode=" << precision_mode
              << " size=" << size
              << " max_abs_diff=" << max_diff
              << " MAE=" << (static_cast<double>(total_diff) / size)
              << " MSE=" << (static_cast<double>(sq_diff) / size)
              << std::endl;
    EXPECT_LE(max_diff, max_abs_diff);
}

TEST(RvvUnaryQuantizeSwish, S8S8FbPm0) {
    for (int64_t size : { 512, 1024, 2048, 4096, 8192, 16384 }) {
        RunRvvS8S8SwishPrecisionModeTest(0, size, 1);
    }
}

TEST(RvvUnaryQuantizeSwish, S8S8TablePm1) {
    for (int64_t size : { 512, 1024, 2048, 4096, 8192, 16384 }) {
        RunRvvS8S8SwishPrecisionModeTest(1, size, 1);
    }
}

TEST(RvvUnaryQuantizeSwish, S8S8InterpTablePm2) {
    for (int64_t size : { 512, 1024, 2048, 4096, 8192, 16384 }) {
        RunRvvS8S8SwishPrecisionModeTest(2, size, 1);
    }
}

static std::string FormatInt8CodeRanges(const std::vector<int> & codes) {
    if (codes.empty()) {
        return "none";
    }

    std::ostringstream os;
    int start = codes[0];
    int prev  = codes[0];
    for (size_t i = 1; i <= codes.size(); ++i) {
        if (i < codes.size() && codes[i] == prev + 1) {
            prev = codes[i];
            continue;
        }
        if (start == prev) {
            os << start;
        } else {
            os << start << ".." << prev;
        }
        if (i < codes.size()) {
            os << ",";
            start = prev = codes[i];
        }
    }
    return os.str();
}

TEST(RvvUnaryQuantizeSwish, S8S8LeftOnlyPm23Stats) {
    constexpr int64_t size         = 512;
    constexpr int64_t in_offset    = 0;
    constexpr int64_t out_offset   = 0;
    constexpr int64_t in_stride_0  = sizeof(int8_t);
    constexpr int64_t out_stride_0 = sizeof(int8_t);
    constexpr float   in_scale     = 0.1f;
    constexpr float   out_scale    = 0.1f;
    constexpr int8_t  in_zp        = 0;
    constexpr int8_t  out_zp       = 0;

    std::vector<int8_t> in_tensor_values(size);
    std::vector<int8_t> pm1_values(size);
    std::vector<int8_t> pm23_values(size);
    for (int64_t i = 0; i < size; ++i) {
        in_tensor_values[i] = static_cast<int8_t>((i % 256) - 128);
    }

    auto core_info_rvv                                      = SpineCoreInfo();
    core_info_rvv.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info_rvv.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_info_rvv.arch_info.fields.core_ext_info.fields.ime = 0;

    auto rvv_func = mlir::speir::spekernel::get_spe_unary_quantize_function(
        core_info_rvv.arch_info.value, typeid(int8_t), typeid(int8_t), spe_unary_op::Swish);

    spe_unary_config pm1_cfg = {};
    pm1_cfg.precision_mode   = 1;
    pm1_cfg.parameters.Swish.alpha = 1.0f;
    spe_unary_config pm23_cfg = pm1_cfg;
    pm23_cfg.precision_mode   = 23;

    rvv_func(in_tensor_values.data(), in_offset, in_stride_0, pm1_values.data(), out_offset, out_stride_0, size,
             &pm1_cfg, in_scale, in_zp, out_scale, out_zp);
    rvv_func(in_tensor_values.data(), in_offset, in_stride_0, pm23_values.data(), out_offset, out_stride_0, size,
             &pm23_cfg, in_scale, in_zp, out_scale, out_zp);

    int              diff0 = 0;
    int              diff1 = 0;
    int              diff_ge2 = 0;
    int              max_diff = 0;
    std::vector<int> diff1_codes;
    std::vector<int> diff_ge2_codes;
    for (int i = 0; i < 256; ++i) {
        const int q    = i - 128;
        const int diff = std::abs(static_cast<int>(pm1_values[i]) - static_cast<int>(pm23_values[i]));
        max_diff       = std::max(max_diff, diff);
        if (diff == 0) {
            ++diff0;
        } else if (diff == 1) {
            ++diff1;
            diff1_codes.push_back(q);
        } else {
            ++diff_ge2;
            diff_ge2_codes.push_back(q);
        }
    }

    std::cout << "[Swish pm23 left-only stats] compare=pm1_full_lut size=256"
              << " diff0=" << diff0
              << " diff1=" << diff1
              << " diff_ge2=" << diff_ge2
              << " max_abs_diff=" << max_diff
              << " diff1_ranges=" << FormatInt8CodeRanges(diff1_codes)
              << " diff_ge2_ranges=" << FormatInt8CodeRanges(diff_ge2_codes)
              << std::endl;
}

#define REGISTER_UNARY_QUANTIZE_TEST(NAME, IN_TYPE, OUT_TYPE, OP)                                           \
    using RvvUnaryQuantize_##NAME = RvvUnaryQuantizeTest<IN_TYPE, OUT_TYPE, OP>;                            \
    TEST_P(RvvUnaryQuantize_##NAME, _) {}                                                                   \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvUnaryQuantize_##NAME, ::testing::ValuesIn(unary_quantize_cases), \
                             rvv_unary_quantize_name);

// Key int8 unary ops (reduced set)
REGISTER_UNARY_QUANTIZE_TEST(s8s8_relu, int8_t, int8_t, spe_unary_op::Relu);
REGISTER_UNARY_QUANTIZE_TEST(s8s8_leakyrelu, int8_t, int8_t, spe_unary_op::LeakyRelu);
REGISTER_UNARY_QUANTIZE_TEST(s8s8_tanh, int8_t, int8_t, spe_unary_op::Tanh);
REGISTER_UNARY_QUANTIZE_TEST(s8s8_sigmoid, int8_t, int8_t, spe_unary_op::Sigmoid);
REGISTER_UNARY_QUANTIZE_TEST(s8s8_gelutanh, int8_t, int8_t, spe_unary_op::GeluTanh);
REGISTER_UNARY_QUANTIZE_TEST(s8s8_hardswish, int8_t, int8_t, spe_unary_op::HardSwish);

// Key uint8 unary ops (reduced set)
REGISTER_UNARY_QUANTIZE_TEST(u8u8_relu, uint8_t, uint8_t, spe_unary_op::Relu);
REGISTER_UNARY_QUANTIZE_TEST(u8u8_leakyrelu, uint8_t, uint8_t, spe_unary_op::LeakyRelu);
REGISTER_UNARY_QUANTIZE_TEST(u8u8_tanh, uint8_t, uint8_t, spe_unary_op::Tanh);
REGISTER_UNARY_QUANTIZE_TEST(u8u8_sigmoid, uint8_t, uint8_t, spe_unary_op::Sigmoid);
REGISTER_UNARY_QUANTIZE_TEST(u8u8_gelutanh, uint8_t, uint8_t, spe_unary_op::GeluTanh);
REGISTER_UNARY_QUANTIZE_TEST(u8u8_hardswish, uint8_t, uint8_t, spe_unary_op::HardSwish);

// Mixed type
REGISTER_UNARY_QUANTIZE_TEST(s8f32_exp, int8_t, float, spe_unary_op::Exp);

}  // namespace test
}  // namespace mlir::speir::spekernel
