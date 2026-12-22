// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_layernorm_nc.cc
 * @brief RVV NC layer normalization test suite.
 *
 * Tests NC layer normalization and skip layer normalization against the scalar
 * NC implementation. Each row is normalized along the C dimension.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, bool simplified>
class RvvLayernormNcTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, bool, bool, bool>> {
  protected:
    void SetUp() override {
        auto [n, c, bmean, binv_norm, bbeta] = GetParam();

        int64_t in_offset    = 0;
        int64_t gamma_offset = 0;
        int64_t beta_offset  = 0;
        int64_t out_offset   = 0;
        int64_t size         = n * c;

        float epsilon = 1e-6;

        auto in_tensor_values    = generateRandomNumbers<in_type>(size);
        auto gamma_tensor_values = generateRandomNumbers<in_type>(c);
        auto beta_tensor_values  = generateRandomNumbers<in_type>(c);

        auto out_tensor_values = generateRandomNumbers<in_type>(size);
        auto ref_tensor_values = generateRandomNumbers<in_type>(size);

        auto mean_out_tensor_values     = generateRandomNumbers<float>(n);
        auto ref_mean_out_tensor_values = generateRandomNumbers<float>(n);
        auto inv_norm_tensor_values     = generateRandomNumbers<float>(n);
        auto ref_inv_norm_tensor_values = generateRandomNumbers<float>(n);

        in_type * beta_ptr = nullptr;
        if (bbeta) {
            beta_ptr = beta_tensor_values.data();
        }
        float * ref_mean_ptr = nullptr;
        if (bmean) {
            ref_mean_ptr = ref_mean_out_tensor_values.data();
        }
        float * mean_ptr = nullptr;
        if (bmean) {
            mean_ptr = mean_out_tensor_values.data();
        }
        float * ref_inv_norm_ptr = nullptr;
        if (binv_norm) {
            ref_inv_norm_ptr = ref_inv_norm_tensor_values.data();
        }
        float * inv_norm_ptr = nullptr;
        if (binv_norm) {
            inv_norm_ptr = inv_norm_tensor_values.data();
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_layernorm_nc_function(core_info_rvv.arch_info.value, typeid(in_type), simplified);
        auto ref_func  = get_spe_layernorm_nc_function(core_info_scalar.arch_info.value, typeid(in_type), simplified);
        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        ref_func(in_tensor_values.data(), in_offset, gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset,
                 ref_tensor_values.data(), out_offset, n, c, epsilon, ref_mean_ptr, ref_inv_norm_ptr);
        self_func(in_tensor_values.data(), in_offset, gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset,
                  out_tensor_values.data(), out_offset, n, c, epsilon, mean_ptr, inv_norm_ptr);

        CheckValue(out_tensor_values, ref_tensor_values);
        if (mean_ptr) {
            CheckValue(mean_out_tensor_values, ref_mean_out_tensor_values);
        }
        if (inv_norm_ptr) {
            CheckValue(inv_norm_tensor_values, ref_inv_norm_tensor_values);
        }
    }
};

template <typename in_type, bool simplified>
class RvvSkipLayernormNcTest
    : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, bool, bool, bool, bool, bool>> {
  protected:
    void SetUp() override {
        auto [n, c, bstore_in, bmean, binv_norm, bbias, bbeta] = GetParam();

        int64_t in_offset       = 0;
        int64_t skip_in_offset  = 0;
        int64_t gamma_offset    = 0;
        int64_t beta_offset     = 0;
        int64_t bias_offset     = 0;
        int64_t out_offset      = 0;
        int64_t skip_out_offset = 0;
        int64_t size            = n * c;

        float epsilon = 1e-6;

        auto in_tensor_values      = generateRandomNumbers<in_type>(size);
        auto skip_in_tensor_values = generateRandomNumbers<in_type>(size);
        auto gamma_tensor_values   = generateRandomNumbers<in_type>(c);
        auto beta_tensor_values    = generateRandomNumbers<in_type>(c);
        auto bias_tensor_values    = generateRandomNumbers<in_type>(c);

        auto out_tensor_values = generateRandomNumbers<in_type>(size);
        auto ref_tensor_values = generateRandomNumbers<in_type>(size);

        auto skip_out_tensor_values     = generateRandomNumbers<in_type>(size);
        auto ref_skip_out_tensor_values = generateRandomNumbers<in_type>(size);

        auto mean_out_tensor_values     = generateRandomNumbers<float>(n);
        auto ref_mean_out_tensor_values = generateRandomNumbers<float>(n);
        auto inv_norm_tensor_values     = generateRandomNumbers<float>(n);
        auto ref_inv_norm_tensor_values = generateRandomNumbers<float>(n);

        in_type * ref_skip_out_ptr = nullptr;
        if (bstore_in) {
            ref_skip_out_ptr = ref_skip_out_tensor_values.data();
        }
        in_type * skip_out_ptr = nullptr;
        if (bstore_in) {
            skip_out_ptr = skip_out_tensor_values.data();
        }
        in_type * bias_ptr = nullptr;
        if (bbias) {
            bias_ptr = bias_tensor_values.data();
        }
        in_type * beta_ptr = nullptr;
        if (bbeta) {
            beta_ptr = beta_tensor_values.data();
        }
        float * ref_mean_ptr = nullptr;
        if (bmean) {
            ref_mean_ptr = ref_mean_out_tensor_values.data();
        }
        float * mean_ptr = nullptr;
        if (bmean) {
            mean_ptr = mean_out_tensor_values.data();
        }
        float * ref_inv_norm_ptr = nullptr;
        if (binv_norm) {
            ref_inv_norm_ptr = ref_inv_norm_tensor_values.data();
        }
        float * inv_norm_ptr = nullptr;
        if (binv_norm) {
            inv_norm_ptr = inv_norm_tensor_values.data();
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_skip_layernorm_nc_function(core_info_rvv.arch_info.value, typeid(in_type), simplified);
        auto ref_func =
            get_spe_skip_layernorm_nc_function(core_info_scalar.arch_info.value, typeid(in_type), simplified);
        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        ref_func(in_tensor_values.data(), in_offset, skip_in_tensor_values.data(), skip_in_offset,
                 gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset, bias_ptr, bias_offset,
                 ref_tensor_values.data(), out_offset, ref_skip_out_ptr, skip_out_offset, n, c, epsilon, ref_mean_ptr,
                 ref_inv_norm_ptr);
        self_func(in_tensor_values.data(), in_offset, skip_in_tensor_values.data(), skip_in_offset,
                  gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset, bias_ptr, bias_offset,
                  out_tensor_values.data(), out_offset, skip_out_ptr, skip_out_offset, n, c, epsilon, mean_ptr,
                  inv_norm_ptr);

        CheckValue(out_tensor_values, ref_tensor_values);
        if (skip_out_ptr) {
            CheckValue(skip_out_tensor_values, ref_skip_out_tensor_values);
        }
        if (mean_ptr) {
            CheckValue(mean_out_tensor_values, ref_mean_out_tensor_values);
        }
        if (inv_norm_ptr) {
            CheckValue(inv_norm_tensor_values, ref_inv_norm_tensor_values);
        }
    }
};

std::vector<std::tuple<int64_t, int64_t, bool, bool, bool>> rvv_generate_layernorm_nc_cases() {
    std::vector<std::tuple<int64_t, int64_t, bool, bool, bool>> test_cases;

    const std::vector<std::pair<int64_t, int64_t>> shape_cases = {
        {1,   1  },
        { 1,  7  },
        { 2,  16 },
        { 3,  17 },
        { 4,  63 },
        { 8,  64 },
        { 16, 129},
        { 33, 267},
    };
    const std::vector<std::tuple<bool, bool, bool>> bool_cases = {
        {false,  false, false},
        { true,  false, false},
        { false, true,  false},
        { true,  true,  true },
    };

    for (const auto & [n, c] : shape_cases) {
        for (const auto & [bmean, binv_norm, bbeta] : bool_cases) {
            test_cases.emplace_back(n, c, bmean, binv_norm, bbeta);
        }
    }
    return test_cases;
}

std::string rvv_generate_layernorm_nc_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, bool, bool, bool>> & info) {
    auto [N, C, bmean, binv_norm, bbeta] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_bmean" + std::to_string(bmean) + "_binv" +
           std::to_string(binv_norm) + "_bbeta" + std::to_string(bbeta);
}

std::vector<std::tuple<int64_t, int64_t, bool, bool, bool, bool, bool>> rvv_generate_skip_layernorm_nc_cases() {
    std::vector<std::tuple<int64_t, int64_t, bool, bool, bool, bool, bool>> test_cases;

    const std::vector<std::pair<int64_t, int64_t>> shape_cases = {
        {1,   1  },
        { 1,  7  },
        { 2,  16 },
        { 3,  17 },
        { 4,  63 },
        { 8,  64 },
        { 16, 129},
        { 33, 267},
    };
    const std::vector<std::tuple<bool, bool, bool, bool, bool>> bool_cases = {
        {false,  false, false, false, false},
        { true,  false, false, false, true },
        { false, true,  true,  false, false},
        { true,  true,  true,  true,  true },
    };

    for (const auto & [n, c] : shape_cases) {
        for (const auto & [bstore_in, bmean, binv_norm, bbias, bbeta] : bool_cases) {
            test_cases.emplace_back(n, c, bstore_in, bmean, binv_norm, bbias, bbeta);
        }
    }
    return test_cases;
}

std::string rvv_generate_skip_layernorm_nc_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, bool, bool, bool, bool, bool>> & info) {
    auto [N, C, bstore_in, bmean, binv_norm, bbias, bbeta] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_bin" + std::to_string(bstore_in) + "_bmean" +
           std::to_string(bmean) + "_binv" + std::to_string(binv_norm) + "_bbias" + std::to_string(bbias) + "_bbeta" +
           std::to_string(bbeta);
}

using RvvLayernormNcF32S0     = RvvLayernormNcTest<float, false>;
using RvvLayernormNcF32S1     = RvvLayernormNcTest<float, true>;
using RvvLayernormNcF16S0     = RvvLayernormNcTest<_spe_fp16_, false>;
using RvvLayernormNcF16S1     = RvvLayernormNcTest<_spe_fp16_, true>;
using RvvSkipLayernormNcF32S0 = RvvSkipLayernormNcTest<float, false>;
using RvvSkipLayernormNcF32S1 = RvvSkipLayernormNcTest<float, true>;
using RvvSkipLayernormNcF16S0 = RvvSkipLayernormNcTest<_spe_fp16_, false>;
using RvvSkipLayernormNcF16S1 = RvvSkipLayernormNcTest<_spe_fp16_, true>;

TEST_P(RvvLayernormNcF32S0, _) {}

TEST_P(RvvLayernormNcF32S1, _) {}

TEST_P(RvvLayernormNcF16S0, _) {}

TEST_P(RvvLayernormNcF16S1, _) {}

TEST_P(RvvSkipLayernormNcF32S0, _) {}

TEST_P(RvvSkipLayernormNcF32S1, _) {}

TEST_P(RvvSkipLayernormNcF16S0, _) {}

TEST_P(RvvSkipLayernormNcF16S1, _) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvLayernormNcF32S0,
                         ::testing::ValuesIn(rvv_generate_layernorm_nc_cases()),
                         rvv_generate_layernorm_nc_cases_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvLayernormNcF32S1,
                         ::testing::ValuesIn(rvv_generate_layernorm_nc_cases()),
                         rvv_generate_layernorm_nc_cases_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvLayernormNcF16S0,
                         ::testing::ValuesIn(rvv_generate_layernorm_nc_cases()),
                         rvv_generate_layernorm_nc_cases_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvLayernormNcF16S1,
                         ::testing::ValuesIn(rvv_generate_layernorm_nc_cases()),
                         rvv_generate_layernorm_nc_cases_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvSkipLayernormNcF32S0,
                         ::testing::ValuesIn(rvv_generate_skip_layernorm_nc_cases()),
                         rvv_generate_skip_layernorm_nc_cases_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvSkipLayernormNcF32S1,
                         ::testing::ValuesIn(rvv_generate_skip_layernorm_nc_cases()),
                         rvv_generate_skip_layernorm_nc_cases_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvSkipLayernormNcF16S0,
                         ::testing::ValuesIn(rvv_generate_skip_layernorm_nc_cases()),
                         rvv_generate_skip_layernorm_nc_cases_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvSkipLayernormNcF16S1,
                         ::testing::ValuesIn(rvv_generate_skip_layernorm_nc_cases()),
                         rvv_generate_skip_layernorm_nc_cases_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
