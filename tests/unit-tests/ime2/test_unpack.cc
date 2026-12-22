// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_unpack.cc
 * @brief IME2 matrix unpack operation test suite.
 *
 * Tests the inverse of the pack operation for the IME2 accelerator — unpacking
 * from tiled MB×NB format back to flat layout. Validates correctness across
 * various element sizes and dimensions.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Template function to test IME2 unpack operation.
 *
 * This function validates the unpack kernel for IME2 architecture with:
 * - Configurable element sizes (in/out)
 * - Configurable block sizes (MB, NB)
 * - Permutation options (Perm_inner, Perm_outer)
 *
 * Note: Input dimensions are aligned to MB/NB boundaries.
 */
template <size_t in_element_bytes, size_t out_element_bytes, size_t MB, size_t NB, bool Perm_inner, bool Perm_outer>
void test_ime2_unpack_func(int64_t in_size_0, int64_t in_size_1) {
    int64_t pad_value = 1;
    using in_type     = typename type_selector<in_element_bytes>::type;
    using out_type    = typename type_selector<out_element_bytes>::type;

    // Align input dimensions to block boundaries
    in_size_0 = in_size_0 / MB * MB;
    in_size_1 = in_size_1 / NB * NB;

    int64_t in_stride_0 = in_element_bytes * in_size_1;
    int64_t in_stride_1 = in_element_bytes;
    int64_t out_size_0  = ceil((float) in_size_0 / MB);
    int64_t out_size_1  = ceil((float) in_size_1 / NB);
    int64_t out_size_2  = MB;
    int64_t out_size_3  = NB;

    if (Perm_outer) {
        out_size_0 = ceil((float) in_size_1 / NB);
        out_size_1 = ceil((float) in_size_0 / MB);
    }

    if (Perm_inner) {
        out_size_2 = NB;
        out_size_3 = MB;
    }

    int64_t out_stride_0 = out_element_bytes * MB * NB * out_size_1;
    int64_t out_stride_1 = out_element_bytes * MB * NB;

    // Generate test data
    std::vector<in_type> output_tensor_values = std::move(
        generateRandomNumbers<in_type>((in_type) TEST_INT8_MIN, (in_type) TEST_INT8_MAX, in_size_0 * in_size_1));
    std::vector<in_type> ref_tensor_values = std::move(
        generateRandomNumbers<in_type>((in_type) TEST_INT8_MIN, (in_type) TEST_INT8_MAX, in_size_0 * in_size_1));
    std::vector<out_type> input_tensor_values = std::move(generateRandomNumbers<out_type>(in_size_0 * in_size_1));

    const std::array<int64_t, 2> out_size_array   = { in_size_0, in_size_1 };
    const std::array<int64_t, 2> out_stride_array = { in_stride_0, in_stride_1 };
    const std::array<int64_t, 4> in_size_array    = { out_size_0, out_size_1, out_size_2, out_size_3 };
    const std::array<int64_t, 2> in_stride_array  = { out_stride_0, out_stride_1 };

    // Setup core info for IME2 (target) and scalar (reference)
    auto core_info_ime2                                        = SpineCoreInfo();
    core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
    core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
    core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
    auto core_info_scalar                                      = SpineCoreInfo();
    core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

    // Get kernel functions
    auto self_func = mlir::speir::spekernel::get_spe_unpack_function(core_info_ime2.arch_info.value, in_element_bytes,
                                                                     out_element_bytes, MB, NB, Perm_inner, Perm_outer);
    auto ref_func  = mlir::speir::spekernel::get_spe_unpack_function(core_info_scalar.arch_info.value, in_element_bytes,
                                                                     out_element_bytes, MB, NB, Perm_inner, Perm_outer);

    // Execute target and reference implementations
    self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
              out_stride_array, in_size_array, out_size_array);
    ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
             out_stride_array, in_size_array, out_size_array);

    // Verify results match
    CheckValue(output_tensor_values, ref_tensor_values);
}

/**
 * @brief Test fixture for IME2 unpack operation.
 *
 * Uses a function table to dispatch to the correct template instantiation
 * based on template parameters.
 */
class Ime2UnpackTest : public ::testing::TestWithParam<std::tuple<TestPackParams, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [template_params, M, N] = GetParam();
        template_params_             = template_params;
        M_                           = M;
        N_                           = N;
    }

    void executeTest() {
        using TestFunction       = std::function<void(int64_t, int64_t)>;
        TestFunction target_func = nullptr;
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, bool, bool, TestFunction>> func_table = {
            // Template 1: int8_t, MB=32, NB=16
            { 1, 1, 32, 16, false, false, test_ime2_unpack_func<1, 1, 32, 16, false, false> },
            // Template 2: int8_t, MB=8, NB=8
            { 1, 1, 8,  8,  false, false, test_ime2_unpack_func<1, 1, 8,  8,  false, false> },
        };

        for (const auto & [in_element_bytes_def, out_element_bytes_def, mb_def, nb_def, perm_inner_def, perm_outer_def,
                           func] : func_table) {
            if (template_params_.in_element_bytes == in_element_bytes_def &&
                template_params_.out_element_bytes == out_element_bytes_def && template_params_.mb == mb_def &&
                template_params_.nb == nb_def && template_params_.perm_inner == perm_inner_def &&
                template_params_.perm_outer == perm_outer_def) {
                target_func = func;
                break;
            }
        }

        if (target_func) {
            target_func(M_, N_);
        } else {
            FAIL() << "Unsupported template parameter combination";
        }
    }

  private:
    TestPackParams template_params_;
    int64_t        M_;
    int64_t        N_;
};

/**
 * @brief Generate comprehensive test cases for unpack operation.
 *
 * Test case selection strategy for each (MB, NB) template:
 * - M must be >= MB, N must be >= NB (due to alignment requirement)
 * - Cover exact block, just above, multiple blocks, and large sizes
 *
 * Categories:
 * 1. Exact block size: M=MB, N=NB
 * 2. Just above block: M=MB+1, N=NB+1 (tests alignment truncation)
 * 3. Multiple of block: 2x, 4x block size
 * 4. Large sizes: Stress test with remainder
 */
std::vector<std::tuple<TestPackParams, int64_t, int64_t>> ime2_generate_unpack_cases() {
    std::vector<TestPackParams> selected_templates = {
        // Template 1: int8_t, MB=32, NB=16
        { 1UL, 1UL, 32, 16, false, false },
        // Template 2: int8_t, MB=8, NB=8
        { 1UL, 1UL, 8,  8,  false, false },
    };

    std::vector<std::tuple<TestPackParams, int64_t, int64_t>> test_cases;

    for (const auto & template_params : selected_templates) {
        size_t MB = template_params.mb;
        size_t NB = template_params.nb;

        // Category 1: Exact block size
        test_cases.emplace_back(template_params, MB, NB);

        // Category 2: Just above block (tests alignment truncation)
        test_cases.emplace_back(template_params, MB + 1, NB);
        test_cases.emplace_back(template_params, MB, NB + 1);
        test_cases.emplace_back(template_params, MB + 1, NB + 1);

        // Category 3: Multiple of block
        test_cases.emplace_back(template_params, MB * 2, NB * 2);
        test_cases.emplace_back(template_params, MB * 4, NB);
        test_cases.emplace_back(template_params, MB, NB * 4);

        // Category 4: Large sizes
        test_cases.emplace_back(template_params, MB * 8 + 1, NB * 8 + 1);
        test_cases.emplace_back(template_params, 1024, 1024);
        test_cases.emplace_back(template_params, 2048, 512);
    }

    return test_cases;
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_unpack_test_name(
    const ::testing::TestParamInfo<std::tuple<TestPackParams, int64_t, int64_t>> & info) {
    auto    params = std::get<0>(info.param);
    int64_t M      = std::get<1>(info.param);
    int64_t N      = std::get<2>(info.param);

    return "in" + std::to_string(params.in_element_bytes) + "out" + std::to_string(params.out_element_bytes) + "mb" +
           std::to_string(params.mb) + "nb" + std::to_string(params.nb) + "M" + std::to_string(M) + "N" +
           std::to_string(N);
}

TEST_P(Ime2UnpackTest, test_ime2_unpack) {
    EXPECT_NO_THROW({ executeTest(); });
}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         Ime2UnpackTest,
                         ::testing::ValuesIn(ime2_generate_unpack_cases()),
                         ime2_generate_unpack_test_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
