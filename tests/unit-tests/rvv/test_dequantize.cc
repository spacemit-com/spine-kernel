// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_dequantize.cc
 * @brief RVV dequantize operation test suite.
 *
 * Tests int8/uint8-to-float32/float16 dequantization with per-tensor scale and
 * zero-point. Validates output precision against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type>
class RvvDequantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c] = GetParam();

        int64_t in_offset = 0, out_offset = 0, scale_offset = 0, zp_offset = 0;
        auto    scale_tensor_values = generateRandomNumbers<out_type>(n);
        auto    in_tensor_values    = generateRandomNumbers<in_type>(n * c);
        auto    zp_tensor_values    = generateRandomNumbers<out_type>(n);
        auto    out_tensor_values   = generateRandomNumbers<out_type>(n * c);
        auto    ref_tensor_values   = generateRandomNumbers<out_type>(n * c);

        const std::array<int64_t, 2> in_stride    = { 1, sizeof(in_type) };
        const std::array<int64_t, 2> out_stride   = { 1, sizeof(out_type) };
        const std::array<int64_t, 1> scale_stride = { sizeof(in_type) };
        const std::array<int64_t, 1> zp_stride    = { sizeof(in_type) };

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_dequantize_function(core_info_rvv.arch_info.value, typeid(in_type), typeid(out_type));
        auto ref_func =
            get_spe_dequantize_function(core_info_scalar.arch_info.value, typeid(in_type), typeid(out_type));

        self_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                  zp_tensor_values.data(), zp_offset, zp_stride, out_tensor_values.data(), out_offset, out_stride, n,
                  c);
        ref_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                 zp_tensor_values.data(), zp_offset, zp_stride, ref_tensor_values.data(), out_offset, out_stride, n, c);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_dequantize_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_QUANTIZE_N_RANGE) {
        for (auto C : TEST_DATA_QUANTIZE_C_RANGE) {
            test_cases.emplace_back(N, C);
        }
    }
    return test_cases;
}

std::string rvv_generate_dequantize_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [N, C] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_DEQUANTIZE_TEST(NAME, IN_TYPE, OUT_TYPE)                                                       \
    using RvvDequantize_##NAME = RvvDequantizeTest<IN_TYPE, OUT_TYPE>;                                              \
    TEST_P(RvvDequantize_##NAME, _) {}                                                                              \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvDequantize_##NAME, ::testing::ValuesIn(rvv_generate_dequantize_cases()), \
                             rvv_generate_dequantize_cases_name);

REGISTER_RVV_DEQUANTIZE_TEST(s32_f32, int32_t, float)
REGISTER_RVV_DEQUANTIZE_TEST(s16_f32, int16_t, float)
REGISTER_RVV_DEQUANTIZE_TEST(s8_f32, int8_t, float)
REGISTER_RVV_DEQUANTIZE_TEST(u8_f32, uint8_t, float)
REGISTER_RVV_DEQUANTIZE_TEST(s8_f16, int8_t, _spe_fp16_)
REGISTER_RVV_DEQUANTIZE_TEST(u8_f16, uint8_t, _spe_fp16_)

}  // namespace test
}  // namespace mlir::speir::spekernel
