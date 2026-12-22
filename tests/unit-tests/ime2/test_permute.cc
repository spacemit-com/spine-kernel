// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

class Ime2PermuteTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [m, n]       = GetParam();
        int64_t size      = m * n;
        int64_t in_offset = 0, out_offset = 0;

        auto                in_tensor_values = generateRandomNumbers<int8_t>(size);
        std::vector<int8_t> out_tensor_values(size, -55);
        std::vector<int8_t> ref_tensor_values(size, 55);

        auto core_info_ime2                                        = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func =
            mlir::speir::spekernel::get_spe_permute_function(core_info_ime2.arch_info.value, sizeof(int8_t));
        auto ref_func =
            mlir::speir::spekernel::get_spe_permute_function(core_info_scalar.arch_info.value, sizeof(int8_t));

        ASSERT_NE(self_func, nullptr) << "IME2 permute function not found";
        ASSERT_NE(ref_func, nullptr) << "Scalar permute function not found";

        std::array<int64_t, 2> in_stride  = { n * (int64_t) sizeof(int8_t), (int64_t) sizeof(int8_t) };
        std::array<int64_t, 2> out_stride = { m * (int64_t) sizeof(int8_t), (int64_t) sizeof(int8_t) };
        std::array<int64_t, 2> in_size    = { m, n };

        ref_func(in_tensor_values.data(), in_offset, in_stride, ref_tensor_values.data(), out_offset, out_stride,
                 in_size, nullptr);
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride,
                  in_size, nullptr);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> ime2_generate_permute_cases() {
    return {
        { 4,  224  },
        { 4,  640  }, // IME2 optimized path
        { 16, 32   },
        { 16, 64   },
        { 16, 1026 },
    };
}

std::string ime2_generate_permute_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [M, N] = info.param;
    return "_M" + std::to_string(M) + "_N" + std::to_string(N);
}

TEST_P(Ime2PermuteTest, Int8Permute) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         Ime2PermuteTest,
                         ::testing::ValuesIn(ime2_generate_permute_cases()),
                         ime2_generate_permute_cases_name);

class Ime2PermuteTestX32 : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [m, n, out_stride0] = GetParam();
        int64_t in_offset = 0, out_offset = 0;

        auto in_tensor_values = generateRandomNumbers<int32_t>(m * n);

        int64_t out_size = ((n - 1) * out_stride0 + m * (int64_t) sizeof(int32_t)) / (int64_t) sizeof(int32_t);
        constexpr int32_t    sentinel = 0xDEADBEEF;
        std::vector<int32_t> out_tensor_values(out_size, sentinel);
        std::vector<int32_t> ref_tensor_values(out_size, sentinel);

        auto core_info_ime2 = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func =
            mlir::speir::spekernel::get_spe_permute_function(core_info_ime2.arch_info.value, sizeof(int32_t));
        auto ref_func =
            mlir::speir::spekernel::get_spe_permute_function(core_info_scalar.arch_info.value, sizeof(int32_t));

        ASSERT_NE(self_func, nullptr) << "IME2 permute function not found for int32_t";
        ASSERT_NE(ref_func, nullptr) << "Scalar permute function not found for int32_t";

        std::array<int64_t, 2> in_stride  = { n * (int64_t) sizeof(int32_t), (int64_t) sizeof(int32_t) };
        std::array<int64_t, 2> out_stride = { out_stride0, (int64_t) sizeof(int32_t) };
        std::array<int64_t, 2> in_size    = { m, n };

        ref_func(in_tensor_values.data(), in_offset, in_stride, ref_tensor_values.data(), out_offset, out_stride,
                 in_size, nullptr);
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride,
                  in_size, nullptr);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t>> ime2_generate_permute_cases_x32() {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> cases;
    std::set<int64_t>                                  seen_n;
    for (auto n : TEST_DATA_COL_RANGE) {
        if (seen_n.count(n)) continue;
        seen_n.insert(n);
        cases.emplace_back(16, n, 256);
    }
    return cases;
}

std::string ime2_generate_permute_cases_x32_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto [M, N, O] = info.param;
    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_O" + std::to_string(O);
}

TEST_P(Ime2PermuteTestX32, Int32Permute) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         Ime2PermuteTestX32,
                         ::testing::ValuesIn(ime2_generate_permute_cases_x32()),
                         ime2_generate_permute_cases_x32_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
