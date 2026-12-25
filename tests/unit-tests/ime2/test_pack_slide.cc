// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_pack_slide.cc
 * @brief IME2 sliding pack operation test suite.
 *
 * Tests the sliding-window matrix packing operation for the IME2 accelerator. Covers inner and
 * outer permutation modes for block sizes m8n16, m16n16, m16n8, and m8n8 with configurable slide
 * offsets.
 */

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Test fixture for IME2 pack slide operation.
 *
 * This test validates the pack_slide kernel for IME2 architecture with:
 * - Configurable block sizes (MB, NB)
 * - Permutation options (Perm_inner, Perm_outer)
 * - Variable slide values
 *
 * Key test points:
 * 1. slide[1] === 0 (no slide in second dimension)
 * 2. slide[0] > 0 && < MB (slide within block size)
 *
 * The test compares IME2 implementation against scalar reference implementation.
 */
template <typename in_type, typename out_type, size_t MB, size_t NB, bool Perm_inner, bool Perm_outer>
class Ime2PackSlideTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t in_size_0, in_size_1, Slide;
        std::tie(in_size_0, in_size_1, Slide) = GetParam();
        int64_t pad_value                     = 3;
        int64_t in_element_bytes              = sizeof(in_type);
        int64_t out_element_bytes             = sizeof(out_type);

        int64_t in_stride_0 = in_element_bytes * in_size_1;
        int64_t in_stride_1 = in_element_bytes;
        int64_t out_size_0  = ceil((float) (in_size_0 + Slide) / MB);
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
        out_size_0           = generateRandomNumbers<int64_t>(out_size_0, out_size_0 + 3, 1)[0];
        //out_size_1 = generateRandomNumbers<int64_t>(std::max((int64_t) 1, out_size_1 - 3), out_size_1 + 3, 1)[0];
        int64_t out_stride_0 = out_element_bytes * MB * NB * out_size_1;
        int64_t out_stride_1 = out_element_bytes * MB * NB;

        // Generate test data
        std::vector<in_type>  input_tensor_values = std::move(generateRandomNumbers<in_type>(in_size_0 * in_size_1));
        std::vector<out_type> output_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));
        std::vector<out_type> ref_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));

        std::vector<out_type>        pad_tensor_values(in_size_1, pad_value);
        const std::array<int64_t, 2> in_size_array    = { in_size_0, in_size_1 };
        const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 4> out_size_array   = { out_size_0, out_size_1, out_size_2, out_size_3 };
        const std::array<int64_t, 2> out_stride_array = { out_stride_0, out_stride_1 };
        const std::array<int64_t, 2> InSlide          = { Slide, 0 };

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        using Tile  = std::conditional_t<Perm_inner, Tile2D_T<MB, NB>, Tile2D<MB, NB>>;
        using Outer = std::conditional_t<Perm_outer, ColMajor, RowMajor>;
        using Src   = ConstPackedPtr<in_type, Tile2D<1, 1>>;
        using Out   = PackedPtr<out_type, Tile, Outer>;
        auto self_func =
            mlir::speir::spekernel::get_spe_pack_slide_function_v2<Src, Out>(core_info_rvv.arch_info.value);
        auto ref_func =
            mlir::speir::spekernel::get_spe_pack_slide_function_v2<Src, Out>(core_info_scalar.arch_info.value);
        ASSERT_TRUE(self_func && ref_func);

        // Execute target and reference implementations
        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_size_array, out_size_array, InSlide, pad_tensor_values.data());
        ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
                 out_stride_array, in_size_array, out_size_array, InSlide, pad_tensor_values.data());

        // Verify results match
        CheckValue(output_tensor_values, ref_tensor_values);
    }
};

TEST(Ime2PackSlide, M8N16SingleBlockStopsAtAllocation) {
    constexpr int64_t                  pitch = 20, tile_bytes = 8 * 16;
    std::array<int8_t, 7 * pitch>      input{};
    std::array<int8_t, 2 * tile_bytes> output;
    output.fill(-1);
    int8_t        pad = 3;
    SpineCoreInfo core{};
    core.arch_info.fields.vector_info              = __riscv_vlenb();
    core.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    auto pack = get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<8, 16>>>(
        core.arch_info.value);
    ASSERT_TRUE(pack);
    pack(input.data(), 0, { pitch, 1 }, output.data(), 0, { tile_bytes, tile_bytes }, { 7, 16 }, { 1, 1, 8, 16 },
         { 1, 0 }, &pad);
    for (int64_t i = 0; i < tile_bytes; ++i) {
        ASSERT_EQ(output[i], i < 16 ? pad : 0);
        ASSERT_EQ(output[tile_bytes + i], -1);
    }
}

TEST(Ime2PackSlide, M16N16PreservesOutputBlockRowGap) {
    constexpr int64_t             tile_bytes = 16 * 16, pitch = tile_bytes + 3;
    std::array<int8_t, 31 * 16>   input{};
    std::array<int8_t, 2 * pitch> output;
    output.fill(-1);
    int8_t        pad = 2;
    SpineCoreInfo core{};
    core.arch_info.fields.vector_info              = __riscv_vlenb();
    core.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    auto native =
        get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<16, 16>>>(
            core.arch_info.value);
    ASSERT_TRUE(native);
    native(input.data(), 0, { 16, 1 }, output.data(), 0, { pitch, tile_bytes }, { 31, 16 }, { 2, 1, 16, 16 }, { 1, 0 },
           &pad);
    for (int64_t i = tile_bytes; i < pitch; ++i) {
        ASSERT_EQ(output[i], -1);
        ASSERT_EQ(output[pitch + i], -1);
    }
    ASSERT_EQ(output[0], pad);
    ASSERT_EQ(output[pitch + tile_bytes - 1], 0);
}

TEST(Ime2PackSlide, M16N8OddByteOffsetsAndPitch) {
    constexpr int64_t    rows = 22, columns = 9, pitch = 21, tile_bytes = 16 * 8 * 2;
    constexpr int64_t    mc = 3, nc = 2, guard = 16, outer_stride = nc * tile_bytes;
    std::vector<uint8_t> input(1 + (rows - 1) * pitch + columns * 2);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<uint8_t>(i);
    }
    std::vector<uint8_t>                     actual(guard + 3 + mc * outer_stride + guard, 0xf1);
    auto                                     expected = actual;
    alignas(uint16_t) std::array<uint8_t, 3> pad{ 0, 0x53, 0xc7 };
    SpineCoreInfo                            core{};
    core.arch_info.fields.vector_info              = __riscv_vlenb();
    core.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    auto native =
        get_spe_pack_slide_function_v2<ConstPackedPtr<uint16_t, Tile2D<1, 1>>, PackedPtr<uint16_t, Tile2D<16, 8>>>(
            core.arch_info.value);
    auto scalar =
        get_spe_pack_slide_function_v2<ConstPackedPtr<uint16_t, Tile2D<1, 1>>, PackedPtr<uint16_t, Tile2D<16, 8>>>(0);
    ASSERT_TRUE(native);
    ASSERT_TRUE(scalar);
    native(input.data(), 1, { pitch, 2 }, actual.data(), guard + 3, { outer_stride, tile_bytes }, { rows, columns },
           { mc, nc, 16, 8 }, { 2, 0 }, pad.data() + 1);
    scalar(input.data(), 1, { pitch, 2 }, expected.data(), guard + 3, { outer_stride, tile_bytes }, { rows, columns },
           { mc, nc, 16, 8 }, { 2, 0 }, pad.data() + 1);
    for (size_t i = 0; i < actual.size(); ++i) {
        ASSERT_EQ(actual[i], expected[i]) << "output byte " << i;
    }
}

/**
 * @brief Generate comprehensive test cases for pack slide operation.
 *
 * Test case selection strategy for block size (MB, NB):
 * - M: Cover < MB, = MB, > MB (including MB-1, MB+1)
 * - N: Cover < NB, = NB, > NB (including NB-1, NB+1)
 * - Slide: Cover 0 (no slide), 1 (minimum), MB/2 (middle), MB-1 (maximum for Perm_inner=false)
 *
 * Categories:
 * 1. Edge cases: M/N near block boundaries
 * 2. Small sizes: M/N much smaller than block
 * 3. Exact match: M=MB, N=NB
 * 4. Large sizes: M/N much larger than block
 * 5. Slide variation: Test all critical slide values
 */
template <size_t MB, size_t NB, bool Perm_inner>
std::vector<std::tuple<int64_t, int64_t, int64_t>> ime2_generate_pack_slide_cases() {
    // Determine max slide based on permutation
    int64_t max_slide = Perm_inner ? NB - 1 : MB - 1;
    int64_t mid_slide = Perm_inner ? NB / 2 : MB / 2;

    return {
        // ===== Category 1: Small sizes (< <) =====
        { 1,          1,          0             }, // Minimum values, no slide
        { 4,          4,          1             }, // Small, minimal slide
        { MB / 2,     NB / 2,     mid_slide     }, // Half block, middle slide

        // ===== Category 2: M around MB =====
        { MB - 1,     NB,         1             }, // M just below block
        { MB,         NB,         mid_slide     }, // M exact match
        { MB + 1,     NB,         max_slide - 1 }, // M just above block

        // ===== Category 3: N around NB =====
        { MB,         NB - 1,     1             }, // N just below block
        { MB,         NB + 1,     mid_slide     }, // N just above block

        // ===== Category 4: Both M and N around block =====
        { MB - 1,     NB - 1,     1             }, // Both just below
        { MB + 1,     NB + 1,     max_slide     }, // Both just above

        // ===== Category 5: Slide variation =====
        { MB,         NB,         0             }, // No slide
        { MB,         NB,         1             }, // Minimum slide
        { MB,         NB,         max_slide     }, // Maximum slide

        // ===== Category 6: Large sizes =====
        { MB * 2,     NB * 2,     mid_slide     }, // 2x block
        { MB * 4,     NB * 4,     1             }, // 4x block
        { MB * 8 + 1, NB * 8 + 1, max_slide     }
    };                                  // Large with remainder
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_pack_slide_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    int64_t M = std::get<0>(info.param);
    int64_t N = std::get<1>(info.param);
    int64_t S = std::get<2>(info.param);

    return "M" + std::to_string(M) + "N" + std::to_string(N) + "S" + std::to_string(S);
}

/**
 * @brief Macro to register test suites with different configurations.
 *
 * Test configurations:
 * - MB=8, NB=8: Small square block, int8_t
 * - MB=8, NB=16: Small block, int8_t
 * - MB=16, NB=16: Square block, int8_t
 * - MB=16, NB=8: Wide block, fp16
 */
#define REGISTER_IME2_PACKSlide_TEST(NAME, IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT)             \
    using Ime2PackSlide_##NAME = Ime2PackSlideTest<IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT>;    \
    TEST_P(Ime2PackSlide_##NAME, _) {}                                                               \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2PackSlide_##NAME,                                        \
                             ::testing::ValuesIn(ime2_generate_pack_slide_cases<MB, NB, PERM_IN>()), \
                             ime2_generate_pack_slide_cases_name);

// [SUPPLEMENTARY] Test suite 1: MB=8, NB=8, int8_t
// Slide range: 1 ~ 7 (MB-1)
//REGISTER_IME2_PACKSlide_TEST(X8M8N8P0P0, int8_t, int8_t, 8, 8, false, false);

// Test suite 2: MB=8, NB=16, int8_t
// Slide range: 1 ~ 7 (MB-1)
//REGISTER_IME2_PACKSlide_TEST(X8M8N16P0P0, int8_t, int8_t, 8, 16, false, false);

// Test suite 3: MB=16, NB=16, int8_t
// Slide range: 1 ~ 15 (MB-1)
REGISTER_IME2_PACKSlide_TEST(X8M16N16P0P0, int8_t, int8_t, 16, 16, false, false);

TEST(Ime2PackSlide, M16N16DilatedRowStrides) {
    SpineCoreInfo core_ime2{};
    core_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
    core_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    SpineCoreInfo core_scalar{};

    using Src   = ConstPackedPtr<int8_t, Tile2D<1, 1>>;
    using Out   = PackedPtr<int8_t, Tile2D<16, 16>>;
    auto native = get_spe_pack_slide_function_v2<Src, Out>(core_ime2.arch_info.value);
    auto ref    = get_spe_pack_slide_function_v2<Src, Out>(core_scalar.arch_info.value);
    ASSERT_TRUE(native && ref);

    constexpr int64_t mb = 16, kb = 16, tile_bytes = mb * kb;
    for (int64_t dilation : { 2, 3, 5, 6, 12 }) {
        for (int64_t ic : { 16, 23, 64, 129 }) {
            const int64_t       total_rows = 45;
            const int64_t       kc         = (ic + kb - 1) / kb;
            std::vector<int8_t> input      = generateRandomNumbers<int8_t>(total_rows * ic);
            int8_t              pad        = -7;
            for (int64_t r = 0; r < dilation; ++r) {
                const int64_t                slide = (r * 3) % mb;
                const int64_t                rows  = total_rows > r ? (total_rows - r + dilation - 1) / dilation : 0;
                const int64_t                mc    = (rows + slide + mb - 1) / mb + 1;
                std::vector<int8_t>          actual(mc * kc * tile_bytes, 0x5a);
                auto                         expected = actual;
                const std::array<int64_t, 2> in_stride{ ic * dilation, 1 };
                const std::array<int64_t, 2> out_stride{ kc * tile_bytes, tile_bytes };
                const std::array<int64_t, 4> out_size{ mc, kc, mb, kb };
                native(input.data() + r * ic, 0, in_stride, actual.data(), 0, out_stride, { rows, ic }, out_size,
                       { slide, 0 }, &pad);
                ref(input.data() + r * ic, 0, in_stride, expected.data(), 0, out_stride, { rows, ic }, out_size,
                    { slide, 0 }, &pad);
                CheckValue(actual, expected);
            }
        }
    }
}

// Test suite 4: MB=16, NB=8, fp16
// Slide range: 1 ~ 15 (MB-1)
//REGISTER_IME2_PACKSlide_TEST(X16M16N8P0P0, _spe_fp16_, _spe_fp16_, 16, 8, false, false);

}  // namespace test
}  // namespace mlir::speir::spekernel
