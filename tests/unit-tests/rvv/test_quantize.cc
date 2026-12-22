// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_quantize.cc
 * @brief RVV quantize operation test suite.
 *
 * Tests float-to-int8/uint8 quantization with per-tensor scale and zero-point.
 * Verifies clipping and rounding behavior against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type>
class RvvQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c] = GetParam();

        int64_t in_offset = 0, out_offset = 0, scale_offset = 0, zp_offset = 0;
        auto    scale_tensor_values = generateRandomNumbers<in_type>(n);
        auto    in_tensor_values    = generateRandomNumbers<in_type>(n * c);
        auto    zp_tensor_values    = generateRandomNumbers<out_type>(n);
        auto    out_tensor_values   = generateRandomNumbers<out_type>(n * c);
        auto    ref_tensor_values   = generateRandomNumbers<out_type>(n * c);

        const std::array<int64_t, 2> in_stride    = { 1, sizeof(in_type) };
        const std::array<int64_t, 2> out_stride   = { 1, sizeof(out_type) };
        const std::array<int64_t, 1> scale_stride = { sizeof(in_type) };
        const std::array<int64_t, 1> zp_stride    = { sizeof(out_type) };

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_quantize_function(core_info_rvv.arch_info.value, typeid(in_type), typeid(out_type));
        auto ref_func  = get_spe_quantize_function(core_info_scalar.arch_info.value, typeid(in_type), typeid(out_type));

        self_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                  zp_tensor_values.data(), zp_offset, zp_stride, out_tensor_values.data(), out_offset, out_stride, n,
                  c);
        ref_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                 zp_tensor_values.data(), zp_offset, zp_stride, ref_tensor_values.data(), out_offset, out_stride, n, c);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

template <typename in_type, typename scale_type, typename out_type>
class RvvQuantizeWithScaleTypeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c] = GetParam();

        int64_t in_offset = 0, out_offset = 0, scale_offset = 0, zp_offset = 0;
        auto    scale_tensor_values = generateRandomNumbers<scale_type>(0.05f, 2.0f, n);
        auto    in_tensor_values    = generateRandomNumbers<in_type>(n * c);
        auto    zp_tensor_values    = generateRandomNumbers<out_type>(n);
        auto    out_tensor_values   = generateRandomNumbers<out_type>(n * c);
        auto    ref_tensor_values   = generateRandomNumbers<out_type>(n * c);

        const std::array<int64_t, 2> in_stride    = { 1, sizeof(in_type) };
        const std::array<int64_t, 2> out_stride   = { 1, sizeof(out_type) };
        const std::array<int64_t, 1> scale_stride = { sizeof(scale_type) };
        const std::array<int64_t, 1> zp_stride    = { sizeof(out_type) };

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_quantize_with_scale_type_function(core_info_rvv.arch_info.value, typeid(in_type),
                                                                   typeid(scale_type), typeid(out_type));
        auto ref_func  = get_spe_quantize_with_scale_type_function(core_info_scalar.arch_info.value, typeid(in_type),
                                                                   typeid(scale_type), typeid(out_type));

        self_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                  zp_tensor_values.data(), zp_offset, zp_stride, out_tensor_values.data(), out_offset, out_stride, n,
                  c);
        ref_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                 zp_tensor_values.data(), zp_offset, zp_stride, ref_tensor_values.data(), out_offset, out_stride, n, c);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_quantize_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_QUANTIZE_N_RANGE) {
        for (auto C : TEST_DATA_QUANTIZE_C_RANGE) {
            test_cases.emplace_back(N, C);
        }
    }
    return test_cases;
}

std::string rvv_generate_quantize_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [N, C] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_QUANTIZE_TEST(NAME, IN_TYPE, OUT_TYPE)                                                     \
    using RvvQuantize_##NAME = RvvQuantizeTest<IN_TYPE, OUT_TYPE>;                                              \
    TEST_P(RvvQuantize_##NAME, _) {}                                                                            \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvQuantize_##NAME, ::testing::ValuesIn(rvv_generate_quantize_cases()), \
                             rvv_generate_quantize_cases_name);

REGISTER_RVV_QUANTIZE_TEST(f32_s32, float, int32_t)
REGISTER_RVV_QUANTIZE_TEST(f32_s16, float, int16_t)
REGISTER_RVV_QUANTIZE_TEST(f32_s8, float, int8_t)
REGISTER_RVV_QUANTIZE_TEST(f32_u8, float, uint8_t)
REGISTER_RVV_QUANTIZE_TEST(f16_s8, _spe_fp16_, int8_t)
REGISTER_RVV_QUANTIZE_TEST(f16_u8, _spe_fp16_, uint8_t)

#define REGISTER_RVV_QUANTIZE_WITH_SCALE_TYPE_TEST(NAME, IN_TYPE, SCALE_TYPE, OUT_TYPE)                  \
    using RvvQuantizeWithScaleType_##NAME = RvvQuantizeWithScaleTypeTest<IN_TYPE, SCALE_TYPE, OUT_TYPE>; \
    TEST_P(RvvQuantizeWithScaleType_##NAME, _) {}                                                        \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvQuantizeWithScaleType_##NAME,                                 \
                             ::testing::ValuesIn(rvv_generate_quantize_cases()), rvv_generate_quantize_cases_name);

REGISTER_RVV_QUANTIZE_WITH_SCALE_TYPE_TEST(f16_f32_s8, _spe_fp16_, float, int8_t)
REGISTER_RVV_QUANTIZE_WITH_SCALE_TYPE_TEST(f16_f32_u8, _spe_fp16_, float, uint8_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
