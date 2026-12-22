// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type>
class RvvMemcpyQuantizeTest : public ::testing::TestWithParam<int64_t> {
  protected:
    void SetUp() override {
        int64_t size           = GetParam();
        float   in_scale       = generateRandomNumbers((float) 1.0 / 128, (float) 3, 1)[0];
        float   out_scale      = generateRandomNumbers((float) 1.0 / 128, (float) 3, 1)[0];
        int32_t in_zero_point  = 2;
        int32_t out_zero_point = 3;
        int64_t in_offset      = 0;
        int64_t out_offset     = 0;
        int64_t in_stride      = sizeof(data_type);
        int64_t out_stride     = sizeof(data_type);

        auto in_tensor_values  = generateRandomNumbers<data_type>(size);
        auto out_tensor_values = generateRandomNumbers<data_type>(size);
        auto ref_tensor_values = generateRandomNumbers<data_type>(size);

        auto core_info_rvv                                      = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime = 0;

        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_memcpy_quantize_function(core_info_rvv.arch_info.value, typeid(data_type));
        auto ref_func  = get_spe_memcpy_quantize_function(core_info_scalar.arch_info.value, typeid(data_type));

        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        ref_func(in_tensor_values.data(), in_offset, in_stride, ref_tensor_values.data(), out_offset,
                 out_stride, in_scale, in_zero_point, out_scale, out_zero_point, size);
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset,
                  out_stride, in_scale, in_zero_point, out_scale, out_zero_point, size);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<int64_t> rvv_generate_memcpy_quantize_cases() {
    return { 1, 4, 8, 16, 32, 63, 128, 1029 };
}

std::string rvv_generate_memcpy_quantize_cases_name(const ::testing::TestParamInfo<int64_t> & info) {
    return "_Size" + std::to_string(info.param) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_MEMCPY_QUANTIZE_TEST(NAME, TYPE)                           \
    using RvvMemcpyQuantize##NAME = RvvMemcpyQuantizeTest<TYPE>;                \
    TEST_P(RvvMemcpyQuantize##NAME, _) {}                                       \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvMemcpyQuantize##NAME,                \
                             ::testing::ValuesIn(rvv_generate_memcpy_quantize_cases()), \
                             rvv_generate_memcpy_quantize_cases_name);

REGISTER_RVV_MEMCPY_QUANTIZE_TEST(S8, int8_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
