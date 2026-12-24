// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_im2col_pack_2d.cc
 * @brief IME2 im2col + 2D pack combined operation test suite.
 *
 * Tests the fused image-to-column transformation with 2D packing for the IME2
 * accelerator. Verifies output against sequential scalar im2col and pack
 * operations.
 */

#include "ime2/spe_kernel_helper.h"
#include "rvv/spe_kernel_helper.h"
#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Test fixture for IME2 im2col pack 2D operation.
 *
 * This test validates the im2col_pack_2d kernel for IME2 architecture with:
 * - int8_t input/output types
 * - Configurable block sizes (mb, kb)
 * - Configurable kernel size, stride, dilation
 * - Channel dimension support
 *
 * The test compares IME2 implementation against scalar reference implementation.
 */
template <typename in_type,
          typename out_type,
          size_t  mb,
          size_t  kb,
          size_t  kernel_h,
          size_t  kernel_w,
          size_t  stride_h,
          size_t  stride_w,
          size_t  dilation_h,
          size_t  dilation_w,
          int64_t channel>
class Ime2Im2colPack2dTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t oh, ow;
        std::tie(oh, ow)          = GetParam();
        int64_t in_element_bytes  = sizeof(in_type);
        int64_t out_element_bytes = sizeof(out_type);

        int64_t output_count = oh * ow;
        ASSERT_EQ(output_count % mb, 0);

        // Calculate input dimensions
        int64_t hi          = 1 + (kernel_h - 1) * dilation_h + (oh - 1) * stride_h;
        int64_t wi          = 1 + (kernel_w - 1) * dilation_w + (ow - 1) * stride_w;
        int64_t in_stride_0 = in_element_bytes * wi * channel;
        int64_t in_stride_1 = in_element_bytes * channel;

        // Calculate output dimensions
        int64_t out_size_0   = ceil((float) output_count / mb);
        int64_t out_size_1   = ceil((float) (kernel_h * kernel_w * channel) / kb);
        int64_t out_size_2   = mb;
        int64_t out_size_3   = kb;
        int64_t out_stride_0 = out_element_bytes * mb * kb * out_size_1;
        int64_t out_stride_1 = out_element_bytes * mb * kb;

        // Input shape must be kb aligned
        int64_t in_size  = hi * wi * (channel + kb - 1) / kb * kb;
        int64_t out_size = out_size_0 * out_size_1 * mb * kb;

        // Generate test data
        std::vector<in_type>  input_tensor_values  = std::move(generateRandomNumbers<in_type>(in_size));
        std::vector<out_type> output_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        std::vector<out_type> ref_tensor_values    = std::move(generateRandomNumbers<out_type>(out_size));

        int64_t               pad_value = 1;
        std::vector<out_type> pad_tensor_values(kb, pad_value);

        const std::array<int64_t, 3> in_shape_array   = { hi, wi, channel };
        const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 4> out_shape_array  = { oh, ow, channel };
        const std::array<int64_t, 2> out_stride_array = { out_stride_0, out_stride_1 };

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                        = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        using Layout  = PackedPtr<std::array<std::byte, sizeof(out_type)>, Tile2D<mb, kb>>;
        auto ref_func = mlir::speir::spekernel::get_spe_im2col_pack_2d_function_v2(
            core_info_scalar.arch_info.value, typeid(Layout), { kernel_h, kernel_w }, { stride_h, stride_w },
            { dilation_h, dilation_w });
        auto self_func = mlir::speir::spekernel::get_spe_im2col_pack_2d_function_v2(
            core_info_ime2.arch_info.value, typeid(Layout), { kernel_h, kernel_w }, { stride_h, stride_w },
            { dilation_h, dilation_w });
        ASSERT_TRUE(ref_func && self_func);

        // Execute reference and target implementations
        ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
                 out_stride_array, in_shape_array.data(), out_shape_array.data(), 0, 0, 0, 0, (int64_t) 0, output_count,
                 (out_type *) pad_tensor_values.data());
        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_shape_array.data(), out_shape_array.data(), 0, 0, 0, 0, (int64_t) 0,
                  output_count, (out_type *) pad_tensor_values.data());

        // Verify results match
        CheckValue(output_tensor_values, ref_tensor_values);
    }
};

/**
 * @brief Generate comprehensive test cases for im2col pack 2D.
 *
 * Test case selection strategy:
 * - oh (output height): Cover 1, small, around mb, large
 * - ow (output width): Cover small, around 16, large
 *
 * Unpadded INT8 kernels require oh * ow to be a multiple of mb.
 */
std::vector<std::tuple<int64_t, int64_t>> ime2_generate_im2col_pack_2d_cases(int64_t mb) {
    return {
        // ===== Category 1: Edge cases =====
        { mb, 7   }, // Narrow rows
        { 7,  mb  }, // One block per row
        { 1,  mb  }, // Single row
        { mb, 1   }, // Single column

        // ===== Category 2: Around mb (mb=16 or 32) =====
        { 15, mb  },
        { 16, 16  },
        { 17, mb  },
        { 31, mb  },
        { 32, 16  },
        { 33, mb  },

        // ===== Category 3: Around output width 16 =====
        { mb, 15  },
        { mb, 17  },

        // ===== Category 4: Large sizes =====
        { 48, 48  }, // Medium-large
        { 64, 65  }, // Large with odd width
        { 64, 128 },
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_im2col_pack_2d_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    int64_t h = std::get<0>(info.param);
    int64_t w = std::get<1>(info.param);
    return "h" + std::to_string(h) + "w" + std::to_string(w);
}

#define REGISTER_IME2_IM2COL_PACK_2D_TEST(NAME, IN_TYPE, OUT_TYPE, MB, KB, KH, KW, SH, SW, DH, DW, CO, CASES)    \
    using Ime2Im2colPack2d_##NAME = Ime2Im2colPack2dTest<IN_TYPE, OUT_TYPE, MB, KB, KH, KW, SH, SW, DH, DW, CO>; \
    TEST_P(Ime2Im2colPack2d_##NAME, _) {}                                                                        \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Im2colPack2d_##NAME, ::testing::ValuesIn(CASES),                     \
                             ime2_generate_im2col_pack_2d_cases_name);

// Hardcoded test cases for ResNet50 configurations
std::vector<std::tuple<int64_t, int64_t>> s8s8_m16n16_k7x8_s2x2_d1x1_case_resnet50 = {
    { 112, 112 }
};
std::vector<std::tuple<int64_t, int64_t>> s8s8_m16n16_k6x8_s2x2_d1x1_case_resnet50 = {
    { 320, 320 }
};
std::vector<std::tuple<int64_t, int64_t>> s8s8_m16n16_k3x4_s2x2_d1x1_case_resnet50 = {
    { 112, 112 },
    { 160, 149 }
};

// Test mb=16, kb=16, channel=4 configurations
// k7x8_s2x2_d1x1_c4
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m16n16_k7x8_s2x2_d1x1_c4,
                                  int8_t,
                                  int8_t,
                                  16,
                                  16,
                                  7,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  ime2_generate_im2col_pack_2d_cases(16));
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m16n16_k7x8_s2x2_d1x1_c4_resnet50,
                                  int8_t,
                                  int8_t,
                                  16,
                                  16,
                                  7,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  s8s8_m16n16_k7x8_s2x2_d1x1_case_resnet50);

// k6x8_s2x2_d1x1_c4
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m16n16_k6x8_s2x2_d1x1_c4,
                                  int8_t,
                                  int8_t,
                                  16,
                                  16,
                                  6,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  ime2_generate_im2col_pack_2d_cases(16));
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m16n16_k6x8_s2x2_d1x1_c4_resnet50,
                                  int8_t,
                                  int8_t,
                                  16,
                                  16,
                                  6,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  s8s8_m16n16_k6x8_s2x2_d1x1_case_resnet50);

// k3x4_s2x2_d1x1_c4
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m16n16_k3x4_s2x2_d1x1_c4,
                                  int8_t,
                                  int8_t,
                                  16,
                                  16,
                                  3,
                                  4,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  ime2_generate_im2col_pack_2d_cases(16));
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m16n16_k3x4_s2x2_d1x1_c4_resnet50,
                                  int8_t,
                                  int8_t,
                                  16,
                                  16,
                                  3,
                                  4,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  s8s8_m16n16_k3x4_s2x2_d1x1_case_resnet50);

// Test mb=32, kb=16, channel=4 configurations
// k7x8_s2x2_d1x1_c4
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m32n16_k7x8_s2x2_d1x1_c4,
                                  int8_t,
                                  int8_t,
                                  32,
                                  16,
                                  7,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  ime2_generate_im2col_pack_2d_cases(32));
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m32n16_k7x8_s2x2_d1x1_c4_resnet50,
                                  int8_t,
                                  int8_t,
                                  32,
                                  16,
                                  7,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  s8s8_m16n16_k7x8_s2x2_d1x1_case_resnet50);

// k6x8_s2x2_d1x1_c4
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m32n16_k6x8_s2x2_d1x1_c4,
                                  int8_t,
                                  int8_t,
                                  32,
                                  16,
                                  6,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  ime2_generate_im2col_pack_2d_cases(32));
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m32n16_k6x8_s2x2_d1x1_c4_resnet50,
                                  int8_t,
                                  int8_t,
                                  32,
                                  16,
                                  6,
                                  8,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  s8s8_m16n16_k6x8_s2x2_d1x1_case_resnet50);

// k3x4_s2x2_d1x1_c4
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m32n16_k3x4_s2x2_d1x1_c4,
                                  int8_t,
                                  int8_t,
                                  32,
                                  16,
                                  3,
                                  4,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  ime2_generate_im2col_pack_2d_cases(32));
REGISTER_IME2_IM2COL_PACK_2D_TEST(s8s8_m32n16_k3x4_s2x2_d1x1_c4_resnet50,
                                  int8_t,
                                  int8_t,
                                  32,
                                  16,
                                  3,
                                  4,
                                  2,
                                  2,
                                  1,
                                  1,
                                  4,
                                  s8s8_m16n16_k3x4_s2x2_d1x1_case_resnet50);

struct Im2colPack3x3Case {
    int64_t out_h;
    int64_t out_w;
    int64_t input_channels;
    int64_t pad_left;
    int64_t pad_right;
    int64_t pad_top;
    int64_t pad_bottom;
    int64_t output_start;
    int64_t output_count;
};

template <typename T>
void ExpectIm2colPackExact(const std::vector<T> & actual, const std::vector<T> & expected, const char * backend) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); i++) {
        ASSERT_EQ(static_cast<float>(actual[i]), static_cast<float>(expected[i]))
            << backend << " mismatch at packed element " << i;
    }
}

template <typename T, int64_t kb> void RunIm2colPack3x3Case(const Im2colPack3x3Case & test_case) {
    constexpr int64_t mb = 16;

    const int64_t in_h = (test_case.out_h - 1) * 2 + 3 - test_case.pad_top - test_case.pad_bottom;
    const int64_t in_w = (test_case.out_w - 1) * 2 + 3 - test_case.pad_left - test_case.pad_right;
    ASSERT_GT(in_h, 0);
    ASSERT_GT(in_w, 0);
    ASSERT_GT(test_case.input_channels, 0);
    ASSERT_GE(test_case.output_start, 0);
    ASSERT_GE(test_case.output_count, 0);
    ASSERT_LE(test_case.output_start + test_case.output_count, test_case.out_h * test_case.out_w);

    const int64_t k               = 3 * 3 * test_case.input_channels;
    const int64_t kc              = (k + kb - 1) / kb;
    const int64_t mc              = (test_case.output_count + mb - 1) / mb;
    const int64_t in_stride_1     = test_case.input_channels * sizeof(T);
    const int64_t in_stride_0     = in_w * in_stride_1;
    const int64_t out_stride_1    = mb * kb * sizeof(T);
    const int64_t out_stride_0    = kc * out_stride_1;
    const int64_t input_elements  = in_h * in_w * test_case.input_channels;
    const int64_t output_elements = mc * kc * mb * kb;

    std::vector<T> input(input_elements);
    for (int64_t i = 0; i < input_elements; i++) {
        input[i] = static_cast<T>(static_cast<float>((i * 17 + 11) % 61 - 30));
    }

    T              pad_value = static_cast<T>(-101.0f);
    const T        sentinel  = static_cast<T>(53.0f);
    std::vector<T> scalar_output(output_elements, sentinel);
    std::vector<T> ime2_output(output_elements, sentinel);
    std::vector<T> expected(output_elements, pad_value);

    for (int64_t local_m = 0; local_m < test_case.output_count; local_m++) {
        const int64_t output_index = test_case.output_start + local_m;
        const int64_t oh           = output_index / test_case.out_w;
        const int64_t ow           = output_index % test_case.out_w;
        const int64_t mci          = local_m / mb;
        const int64_t mbi          = local_m % mb;

        for (int64_t ki = 0; ki < k; ki++) {
            const int64_t kh           = ki / (3 * test_case.input_channels);
            const int64_t row_ki       = ki % (3 * test_case.input_channels);
            const int64_t kw           = row_ki / test_case.input_channels;
            const int64_t ic           = row_ki % test_case.input_channels;
            const int64_t ih           = oh * 2 + kh - test_case.pad_top;
            const int64_t iw           = ow * 2 + kw - test_case.pad_left;
            const int64_t kci          = ki / kb;
            const int64_t kbi          = ki % kb;
            const int64_t packed_index = ((mci * kc + kci) * mb + mbi) * kb + kbi;

            if (is_a_ge_zero_and_a_lt_b(ih, in_h) && is_a_ge_zero_and_a_lt_b(iw, in_w)) {
                expected[packed_index] = input[(ih * in_w + iw) * test_case.input_channels + ic];
            }
        }
    }

    const std::array<int64_t, 3> input_shape   = { in_h, in_w, test_case.input_channels };
    const std::array<int64_t, 2> output_shape  = { test_case.out_h, test_case.out_w };
    const std::array<int64_t, 2> input_stride  = { in_stride_0, in_stride_1 };
    const std::array<int64_t, 2> output_stride = { out_stride_0, out_stride_1 };

    using Layout = PackedPtr<std::array<std::byte, sizeof(T)>, Tile2D<mb, kb>>;
    SpineCoreInfo scalar_core_info;
    scalar_core_info.arch_info.fields.core_ext_info.fields.rvv = 0;
    scalar_core_info.arch_info.fields.core_ext_info.fields.ime = 0;
    auto scalar_func = mlir::speir::spekernel::get_spe_im2col_pack_2d_function_v2(
        scalar_core_info.arch_info.value, typeid(Layout), { 3, 3 }, { 2, 2 }, { 1, 1 });
    ASSERT_TRUE(scalar_func);

    SpineCoreInfo ime2_core_info;
    ime2_core_info.arch_info.fields.vector_info              = __riscv_vlenb();
    ime2_core_info.arch_info.fields.core_ext_info.fields.rvv = 1;
    ime2_core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    auto ime2_func = ime2::get_spe_im2col_pack_2d_function_v2(ime2_core_info.arch_info.value, typeid(Layout), { 3, 3 },
                                                              { 2, 2 }, { 1, 1 });
    ASSERT_TRUE(ime2_func);

    scalar_func(input.data(), 0, input_stride, scalar_output.data(), 0, output_stride, input_shape.data(),
                output_shape.data(), test_case.pad_left, test_case.pad_right, test_case.pad_top, test_case.pad_bottom,
                test_case.output_start, test_case.output_count, &pad_value);
    ime2_func(input.data(), 0, input_stride, ime2_output.data(), 0, output_stride, input_shape.data(),
              output_shape.data(), test_case.pad_left, test_case.pad_right, test_case.pad_top, test_case.pad_bottom,
              test_case.output_start, test_case.output_count, &pad_value);

    ExpectIm2colPackExact(scalar_output, expected, "scalar");
    ExpectIm2colPackExact(ime2_output, expected, "ime2");
}

TEST(Ime2Im2colPack2dDispatchTest, RejectsUnsupportedArchitectureAndConfiguration) {
    using S8M16K16 = PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>;
    using S8M32K16 = PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>;
    using F16M16K8 = PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>;

    SpineCoreInfo core_info;
    core_info.arch_info.fields.vector_info = 128;

    auto no_ime2 = ime2::get_spe_im2col_pack_2d_function_v2(core_info.arch_info.value, typeid(S8M16K16), { 3, 3 },
                                                            { 2, 2 }, { 1, 1 });
    EXPECT_FALSE(no_ime2);

    core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    core_info.arch_info.fields.vector_info              = 64;
    auto wrong_vector = ime2::get_spe_im2col_pack_2d_function_v2(core_info.arch_info.value, typeid(S8M16K16), { 3, 3 },
                                                                 { 2, 2 }, { 1, 1 });
    EXPECT_FALSE(wrong_vector);

    core_info.arch_info.fields.vector_info = 128;
    auto s8_func     = ime2::get_spe_im2col_pack_2d_function_v2(core_info.arch_info.value, typeid(S8M16K16), { 3, 3 },
                                                                { 2, 2 }, { 1, 1 });
    auto f16_func    = ime2::get_spe_im2col_pack_2d_function_v2(core_info.arch_info.value, typeid(F16M16K8), { 3, 3 },
                                                                { 2, 2 }, { 1, 1 });
    auto unsupported = ime2::get_spe_im2col_pack_2d_function_v2(core_info.arch_info.value, typeid(S8M16K16), { 5, 5 },
                                                                { 2, 2 }, { 1, 1 });
    auto legacy_m16  = ime2::get_spe_im2col_pack_2d_function_v2(core_info.arch_info.value, typeid(S8M16K16), { 3, 4 },
                                                                { 2, 2 }, { 1, 1 });
    auto legacy_m32  = ime2::get_spe_im2col_pack_2d_function_v2(core_info.arch_info.value, typeid(S8M32K16), { 7, 8 },
                                                                { 2, 2 }, { 1, 1 });

    EXPECT_TRUE(s8_func);
    EXPECT_TRUE(f16_func);
    EXPECT_TRUE(legacy_m16);
    EXPECT_TRUE(legacy_m32);
    EXPECT_FALSE(unsupported);
}

// clang-format off
static const std::array<Im2colPack3x3Case, 9> im2col_pack_3x3_large_ic_cases = {
    Im2colPack3x3Case{ 1,  1,   64, 0, 0, 0, 0,  0,  1 },  // Minimum M tail.
    Im2colPack3x3Case{ 3, 18,   64, 1, 1, 1, 1, 19, 16 },  // One full interior m16 fast-path block.
    Im2colPack3x3Case{ 3, 18,  128, 1, 1, 1, 1, 19, 16 },  // Fast path with a larger pack K loop.
    Im2colPack3x3Case{ 3, 18,  256, 1, 1, 1, 1, 19, 16 },  // Fast path with a larger pack K loop.
    Im2colPack3x3Case{ 3, 18, 1024, 1, 1, 1, 1, 19, 16 },  // Fast path with the largest required IC.
    Im2colPack3x3Case{ 2,  3,   65, 1, 1, 1, 1,  0,  6 },  // Non-kb-aligned IC and K tail fallback.
    Im2colPack3x3Case{ 2,  8,  128, 1, 0, 0, 1,  0, 16 },  // Cross-row block with asymmetric padding.
    Im2colPack3x3Case{ 4,  9,  256, 1, 1, 1, 1,  8, 16 },  // Non-zero output_start and cross-row block.
    Im2colPack3x3Case{ 5,  7, 1024, 2, 0, 0, 2, 18, 17 },  // Two local mc blocks and M tail.
};

// clang-format on

TEST(Ime2Im2colPack2dLargeIcTest, S8M16K16PaddingAndSlices) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "IME2 m16k16 pack requires VLENB=128";
    }
    for (const auto & test_case : im2col_pack_3x3_large_ic_cases) {
        SCOPED_TRACE("IC=" + std::to_string(test_case.input_channels));
        RunIm2colPack3x3Case<int8_t, 16>(test_case);
    }
}

TEST(Ime2Im2colPack2dLargeIcTest, F16M16K8PaddingAndSlices) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "IME2 m16k8 pack requires VLENB=128";
    }
    for (const auto & test_case : im2col_pack_3x3_large_ic_cases) {
        SCOPED_TRACE("IC=" + std::to_string(test_case.input_channels));
        RunIm2colPack3x3Case<_spe_fp16_, 8>(test_case);
    }
}

struct Im2colV2ByteLayout {
    int64_t input_offset, row_gap, output_offset, block_gap;
};

template <int mb, int kb, int bytes = 1, int channels = 4, int stride = 2>
void CheckIm2colV2Slice(SpineArchInfoDef                                    arch,
                        int                                                 kh,
                        int                                                 kw,
                        int                                                 width,
                        int                                                 start,
                        int                                                 count,
                        int                                                 panel_gap,
                        Im2colV2ByteLayout                                  layout = { 5, 7, 5, 13 },
                        decltype(&ime2::get_spe_im2col_pack_2d_function_v2) native_factory =
                            kb == 16 ? ime2::get_spe_im2col_pack_2d_function_v2 :
                                       rvv::get_spe_im2col_pack_2d_function_v2) {
    SCOPED_TRACE(::testing::Message() << "mb=" << mb << " window=" << kh << "x" << kw << " width=" << width
                                      << " start=" << start << " count=" << count << " panel gap=" << panel_gap
                                      << " offsets=" << layout.input_offset << "," << layout.output_offset
                                      << " row/block gaps=" << layout.row_gap << "," << layout.block_gap);
    constexpr int64_t            height = 3;
    const std::array<int64_t, 2> output_shape{ height, width },
        input_shape{ (height - 1) * stride + kh, (width - 1) * stride + kw };
    const int64_t                row_bytes = input_shape[1] * channels * bytes;
    const std::array<int64_t, 2> input_stride{ row_bytes + layout.row_gap, channels * bytes };
    const int64_t                panels = (kh * kw * channels + kb - 1) / kb, panel_pitch = mb * kb * bytes + panel_gap;
    const std::array<int64_t, 2> output_stride{ panels * panel_pitch + layout.block_gap, panel_pitch };
    std::vector<int8_t>          input(layout.input_offset + (input_shape[0] - 1) * input_stride[0] + row_bytes);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<int8_t>(static_cast<int>(i % 113) - 56);
    }
    std::vector<int8_t>       expected(layout.output_offset + (count + mb - 1) / mb * output_stride[0] + 7, 101);
    auto                      actual = expected;
    std::array<int8_t, bytes> pad;
    for (int i = 0; i < bytes; ++i) {
        pad[i] = static_cast<int8_t>(-79 + i);
    }
    using Element        = std::array<std::byte, bytes>;
    const auto type      = std::type_index(typeid(PackedPtr<Element, Tile2D<mb, kb>>));
    auto       reference = get_spe_im2col_pack_2d_function_v2(0, type, { kh, kw }, { stride, stride }, { 1, 1 });
    auto       kernel    = native_factory(arch.value, type, { kh, kw }, { stride, stride }, { 1, 1 });
    ASSERT_TRUE(reference);
    ASSERT_TRUE(kernel);
    reference(input.data(), layout.input_offset, input_stride, expected.data(), layout.output_offset, output_stride,
              input_shape.data(), output_shape.data(), 0, 0, 0, 0, start, count, pad.data());
    kernel(input.data(), layout.input_offset, input_stride, actual.data(), layout.output_offset, output_stride,
           input_shape.data(), output_shape.data(), 0, 0, 0, 0, start, count, pad.data());
    ExpectIm2colPackExact(actual, expected, "v2");
}

TEST(Ime2Im2colPack2dV2Test, Ic4SlicesKeepPanelGapsAndPadOnlyTheFinalTile) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "IME2 IC4 pack requires VLENB=128";
    }
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = 128;
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    for (const auto & window : {
             std::array<int, 2>{ 3, 4 },
              { 6, 8 },
              { 7, 8 }
    }) {
        // Non-aligned widths with full, row-crossing and short tiles ending at the final image position.
        CheckIm2colV2Slice<16, 16>(arch, window[0], window[1], 111, 96, 237, 9);
        CheckIm2colV2Slice<32, 16>(arch, window[0], window[1], 149, 130, 317, 9);
        // A multiple of 16 allows the row assembly only for complete rows and contiguous K panels.
        CheckIm2colV2Slice<32, 16>(arch, window[0], window[1], 48, 0, 96, 0);
        CheckIm2colV2Slice<16, 16>(arch, window[0], window[1], 48, 37, 103, 0);
    }
}

TEST(RvvIm2colPack2dV2Test, Ic4SlicesHonorBothOutputPitches) {
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.rvv = 1;
    for (const auto & window : {
             std::array<int, 2>{ 3, 4 },
              { 6, 6 },
              { 7, 8 }
    }) {
        CheckIm2colV2Slice<8, 8>(arch, window[0], window[1], 21, 6, 57, 9);
    }
}

TEST(RvvIm2colPack2dV2Test, WordScatterChecksEveryAddressUsedByTheSlice) {
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.rvv = 1;
    // Each call changes one address or pitch used by e64. A 28-panel block adds four bytes to restore its M pitch.
    CheckIm2colV2Slice<8, 8>(arch, 7, 8, 21, 6, 57, 0, { 0, 0, 0, 0 });
    CheckIm2colV2Slice<8, 8>(arch, 7, 8, 21, 6, 57, 0, { 1, 0, 0, 0 });
    CheckIm2colV2Slice<8, 8>(arch, 7, 8, 21, 6, 57, 0, { 0, 1, 0, 0 });
    CheckIm2colV2Slice<8, 8>(arch, 7, 8, 21, 6, 57, 0, { 0, 0, 1, 0 });
    CheckIm2colV2Slice<8, 8>(arch, 7, 8, 21, 6, 57, 1, { 0, 0, 0, 4 });
    CheckIm2colV2Slice<8, 8>(arch, 7, 8, 21, 6, 57, 0, { 0, 0, 0, 1 });
}

TEST(RvvIm2colPack2dV2Test, Fp32ByteMemrefsKeepUnalignedBitPatterns) {
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.rvv = 1;
    CheckIm2colV2Slice<16, 8, 4, 1, 8>(arch, 8, 8, 19, 1, 34, 5, { 1, 3, 1, 7 });
}

TEST(Ime2Im2colPack2dV2Test, Fp16ByteMemrefsKeepUnalignedBitPatterns) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "IME2 FP16 pack requires VLENB=128";
    }
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = 128;
    arch.fields.core_ext_info.fields.rvv = 1;
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    CheckIm2colV2Slice<16, 8, 2, 8>(arch, 3, 3, 21, 2, 35, 3, { 5, 7, 5, 13 },
                                    ime2::get_spe_im2col_pack_2d_function_v2);
}

}  // namespace test
}  // namespace mlir::speir::spekernel
