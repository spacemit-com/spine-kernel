// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_pack_slide.cc
 * @brief RVV sliding pack operation test suite.
 *
 * Tests sliding-window matrix packing with configurable slide offsets. Covers
 * inner and outer permutation modes for various block sizes and matrix
 * dimensions.
 */

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t MB, size_t NB, bool Perm_inner, bool Perm_outer>
class RvvPackSlideTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t in_size_0, in_size_1, Slide;
        std::tie(in_size_0, in_size_1, Slide) = GetParam();
        int64_t pad_value                     = 1;
        int64_t in_element_bytes              = sizeof(in_type);
        int64_t out_element_bytes             = sizeof(out_type);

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

        std::vector<in_type>  input_tensor_values = std::move(generateRandomNumbers<in_type>(in_size_0 * in_size_1));
        std::vector<out_type> output_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));
        std::vector<out_type> ref_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));

        const std::array<int64_t, 2> in_size_array    = { in_size_0, in_size_1 };
        const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 4> out_size_array   = { out_size_0, out_size_1, out_size_2, out_size_3 };
        const std::array<int64_t, 2> out_stride_array = { out_stride_0, out_stride_1 };
        const std::array<int64_t, 2> InSlide          = { Slide, 0 };

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;

        using Tile  = std::conditional_t<Perm_inner, Tile2D_T<MB, NB>, Tile2D<MB, NB>>;
        using Outer = std::conditional_t<Perm_outer, ColMajor, RowMajor>;
        using Src   = ConstPackedPtr<in_type, Tile2D<1, 1>>;
        using Out   = PackedPtr<out_type, Tile, Outer>;
        std::vector<out_type> pad_tensor_values((in_size_1 + NB - 1) / NB * NB, pad_value);
        auto                  self_func =
            mlir::speir::spekernel::get_spe_pack_slide_function_v2<Src, Out>(core_info_rvv.arch_info.value);
        auto ref_func =
            mlir::speir::spekernel::get_spe_pack_slide_function_v2<Src, Out>(core_info_scalar.arch_info.value);
        ASSERT_TRUE(self_func && ref_func);

        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_size_array, out_size_array, InSlide, pad_tensor_values.data());
        ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
                 out_stride_array, in_size_array, out_size_array, InSlide, pad_tensor_values.data());
        CheckValue(output_tensor_values, ref_tensor_values);
    }
};

static void check_pitched_slide(int64_t block,
                                int64_t pitch,
                                int64_t src_offset,
                                int64_t dst_offset,
                                int64_t outer_gap) {
    constexpr int64_t   rows = 35, columns = 19, slide = 3, guard = 256;
    const int64_t       mc = (rows + slide + block - 1) / block + 1, nc = (columns + block - 1) / block;
    const int64_t       tile_bytes = block * block, outer_stride = nc * tile_bytes + outer_gap;
    std::vector<int8_t> input(src_offset + (rows - 1) * pitch + columns, -1);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < columns; ++col) {
            input[src_offset + row * pitch + col] = (row + col) % 127;
        }
    }
    std::vector<int8_t> actual(guard + dst_offset + mc * outer_stride + guard, -2);
    auto                expected = actual;
    int8_t              pad      = -3;
    SpineCoreInfo       core{};
    core.arch_info.fields.vector_info              = __riscv_vlenb();
    core.arch_info.fields.core_ext_info.fields.rvv = 1;
    auto native =
        block == 8 ?
            get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<8, 8>>>(
                core.arch_info.value) :
            get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<16, 16>>>(
                core.arch_info.value);
    auto scalar =
        block == 8 ?
            get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<8, 8>>>(0) :
            get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<16, 16>>>(0);
    ASSERT_TRUE(native);
    ASSERT_TRUE(scalar);
    native(input.data(), src_offset, { pitch, 1 }, actual.data(), guard + dst_offset, { outer_stride, tile_bytes },
           { rows, columns }, { mc, nc, block, block }, { slide, 0 }, &pad);
    scalar(input.data(), src_offset, { pitch, 1 }, expected.data(), guard + dst_offset, { outer_stride, tile_bytes },
           { rows, columns }, { mc, nc, block, block }, { slide, 0 }, &pad);
    for (size_t i = 0; i < actual.size(); ++i) {
        ASSERT_EQ(actual[i], expected[i]) << "block " << block << ", output byte " << i;
    }
}

TEST(RvvPackSlide, M16N16PitchedRows) {
    check_pitched_slide(16, 27, 0, 0, 0);
}

TEST(RvvPackSlide, UnalignedOutputBlockRows) {
    for (int64_t block : { 8, 16 }) {
        check_pitched_slide(block, 27, 3, 6, 0);
        check_pitched_slide(block, 31, 2, 0, 3);
    }
}

/**
 * @brief Generate optimized pack_slide test cases (~15 cases)
 *
 * Covers boundary values for M, N dimensions and slide values 1-7
 */
std::vector<std::tuple<int64_t, int64_t, int64_t>> rvv_generate_pack_slide_cases() {
    return {
        // Small cases with various slide values
        { 8,  8,  1 },
        { 8,  8,  2 },
        { 8,  8,  4 },

        // Block+1 with slide
        { 9,  9,  1 },
        { 9,  16, 2 },

        // 2x block (16) with slide
        { 16, 16, 1 },
        { 16, 16, 3 },
        { 16, 32, 2 },

        // 4x block (32) with slide
        { 32, 32, 1 },
        { 32, 32, 4 },

        // Large cases with slide
        { 64, 64, 1 },
        { 64, 64, 7 },

        // Non-aligned with various slides
        { 17, 17, 1 },
        { 17, 32, 2 },
        { 33, 33, 3 },
    };
}

std::string rvv_generate_pack_slide_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    int64_t M = std::get<0>(info.param);
    int64_t N = std::get<1>(info.param);
    int64_t S = std::get<2>(info.param);
    return "M" + std::to_string(M) + "_N" + std::to_string(N) + "_S" + std::to_string(S);
}

#define REGISTER_RVV_PACKSLIDE_TEST(NAME, IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT)                            \
    using RvvPackSlide_##NAME = RvvPackSlideTest<IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT>;                    \
    TEST_P(RvvPackSlide_##NAME, _) {}                                                                              \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvPackSlide_##NAME, ::testing::ValuesIn(rvv_generate_pack_slide_cases()), \
                             rvv_generate_pack_slide_cases_name);

// int8_t m8n8 - most common configuration
REGISTER_RVV_PACKSLIDE_TEST(x8m8n8p0p0, int8_t, int8_t, 8, 8, false, false);

}  // namespace test
}  // namespace mlir::speir::spekernel
