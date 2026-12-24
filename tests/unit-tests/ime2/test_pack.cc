// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_pack.cc
 * @brief IME2 matrix pack operation test suite.
 *
 * Tests 2D matrix packing into tiled MB×NB format for the IME2 accelerator.
 * Covers various element widths, permutation modes (inner/outer), pad values,
 * and matrix dimensions.
 */

#include <sys/mman.h>
#include <unistd.h>

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Test fixture for IME2 pack operation.
 *
 * This test validates the pack kernel for IME2 architecture with:
 * - Configurable block sizes (MB, NB)
 * - Permutation options (Perm_inner, Perm_outer)
 * - Various input data types (int8_t, fp16)
 *
 * The test compares IME2 implementation against scalar reference implementation.
 */
template <typename in_type, typename out_type, size_t MB, size_t NB, bool Perm_inner, bool Perm_outer>
class Ime2PackTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t in_size_0, in_size_1;
        std::tie(in_size_0, in_size_1) = GetParam();
        int64_t pad_value              = 1;
        int64_t in_element_bytes       = sizeof(in_type);
        int64_t out_element_bytes      = sizeof(out_type);

        int64_t in_stride_0 = in_element_bytes * in_size_1;
        int64_t in_stride_1 = in_element_bytes;
        int64_t out_size_0  = ceil((float) in_size_0 / MB);
        int64_t out_size_1  = ceil((float) in_size_1 / NB);

        int64_t out_size_2 = MB;
        int64_t out_size_3 = NB;
        if (Perm_outer) {
            out_size_0 = ceil((float) in_size_1 / NB);
            out_size_1 = ceil((float) in_size_0 / MB);
        }
        if constexpr (!(Perm_inner && Perm_outer)) {
            out_size_0 = generateRandomNumbers<int64_t>(std::max((int64_t) 1, out_size_0 - 3), out_size_0 + 3, 1)[0];
            out_size_1 = generateRandomNumbers<int64_t>(std::max((int64_t) 1, out_size_1 - 3), out_size_1 + 3, 1)[0];
        }
        if (Perm_inner) {
            out_size_2 = NB;
            out_size_3 = MB;
        }
        int64_t out_stride_0 = out_element_bytes * MB * NB * out_size_1;
        int64_t out_stride_1 = out_element_bytes * MB * NB;

        // Generate test data
        std::vector<in_type>  input_tensor_values = std::move(generateRandomNumbers<in_type>(in_size_0 * in_size_1));
        std::vector<out_type> output_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));
        std::vector<out_type> ref_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));

        std::vector<out_type> pad_tensor_values((in_size_1 + NB - 1) / NB * NB, pad_value);

        const std::array<int64_t, 2> in_size_array    = { in_size_0, in_size_1 };
        const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 4> out_size_array   = { out_size_0, out_size_1, out_size_2, out_size_3 };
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
        using Tile     = std::conditional_t<Perm_inner, Tile2D_T<MB, NB>, Tile2D<MB, NB>>;
        using Outer    = std::conditional_t<Perm_outer, ColMajor, RowMajor>;
        using Src      = ConstPackedPtr<in_type, Tile2D<1, 1>>;
        using Out      = PackedPtr<out_type, Tile, Outer>;
        auto self_func = mlir::speir::spekernel::get_spe_pack_function_v2<Src, Out>(core_info_ime2.arch_info.value);
        auto ref_func  = mlir::speir::spekernel::get_spe_pack_function_v2<Src, Out>(core_info_scalar.arch_info.value);
        ASSERT_TRUE(self_func && ref_func);

        // Execute target and reference implementations
        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_size_array, out_size_array, (out_type *) pad_tensor_values.data());
        ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
                 out_stride_array, in_size_array, out_size_array, (out_type *) pad_tensor_values.data());

        // Verify results match
        CheckValue(output_tensor_values, ref_tensor_values);
    }
};

/**
 * @brief Generate comprehensive test cases for pack operation.
 *
 * Test case selection strategy for block size (MB, NB):
 * - M: Cover 1, MB/2, MB-1, MB, MB+1, 2*MB, 4*MB, large
 * - N: Cover 1, NB/2, NB-1, NB, NB+1, 2*NB, 4*NB, large
 *
 * Categories:
 * 1. Small sizes: M/N much smaller than block
 * 2. Around block size: M/N near MB/NB boundaries
 * 3. Multiple of block: 2x, 4x block size
 * 4. Large sizes: Stress test for performance
 */
template <size_t MB, size_t NB> std::vector<std::tuple<int64_t, int64_t>> ime2_generate_pack_cases() {
    return {
        // ===== Category 1: Small sizes (< <) =====
        { 1,      1      }, // Minimum values
        { 1,      NB / 2 }, // Small M, medium N
        { MB / 2, 1      }, // Medium M, small N
        { MB / 2, NB / 2 }, // Half block both dimensions

        // ===== Category 2: Around block size =====
        { MB - 1, NB     }, // M just below block
        { MB,     NB - 1 }, // N just below block
        { MB,     NB     }, // Exact block match
        { MB + 1, NB     }, // M just above block
        { MB,     NB + 1 }, // N just above block
        { MB - 1, NB - 1 }, // Both just below
        { MB + 1, NB + 1 }, // Both just above

        // ===== Category 3: Multiple of block =====
        { MB * 2, NB * 2 }, // 2x block
        { MB * 4, NB     }, // 4x M, 1x N
        { MB,     NB * 4 }, // 1x M, 4x N
        { MB * 4, NB * 4 }, // 4x block

        // ===== Category 4: Large sizes =====
        { MB * 8, NB * 8 }, // 8x block
        { 1024,   1024   }, // Large square
        { 2048,   512    }  // Large rectangular
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_pack_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    int64_t M = std::get<0>(info.param);
    int64_t N = std::get<1>(info.param);
    return "M" + std::to_string(M) + "N" + std::to_string(N);
}

/**
 * @brief Macro to register test suites with different configurations.
 *
 * Test configurations:
 * - int8_t: MB=16/NB=16, MB=16/NB=32, MB=32/NB=16
 * - fp16:   MB=8/NB=16, MB=8/NB=32, MB=16/NB=8, MB=32/NB=8
 */
#define REGISTER_IME2_PACK_TEST(NAME, IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT)                               \
    using Ime2Pack_##NAME = Ime2PackTest<IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT>;                           \
    TEST_P(Ime2Pack_##NAME, _) {}                                                                                 \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Pack_##NAME, ::testing::ValuesIn(ime2_generate_pack_cases<MB, NB>()), \
                             ime2_generate_pack_cases_name);

// Test suite 1: int8_t, MB=16, NB=16
REGISTER_IME2_PACK_TEST(x8x8m16n16in0out0, int8_t, int8_t, 16, 16, false, false);

// Test suite 2: int8_t, MB=16, NB=16, perm_inner=true, perm_outer=true
REGISTER_IME2_PACK_TEST(x8x8m16n16in1out1, int8_t, int8_t, 16, 16, true, true);

// Test suite 3: int8_t, MB=16, NB=32, perm_inner=true, perm_outer=true
REGISTER_IME2_PACK_TEST(x8x8m16n32in1out1, int8_t, int8_t, 16, 32, true, true);

// Test suite 4: int8_t, MB=32, NB=16
REGISTER_IME2_PACK_TEST(x8x8m32n16in0out0, int8_t, int8_t, 32, 16, false, false);

// Test suite 5: fp16, MB=8, NB=16, perm_inner=true, perm_outer=true
REGISTER_IME2_PACK_TEST(x16x16m8n16in1out1, _spe_fp16_, _spe_fp16_, 8, 16, true, true);

// Test suite 6: fp16, MB=8, NB=32, perm_inner=true, perm_outer=true
REGISTER_IME2_PACK_TEST(x16x16m8n32in1out1, _spe_fp16_, _spe_fp16_, 8, 32, true, true);

// Test suite 7: fp16, MB=16, NB=8
REGISTER_IME2_PACK_TEST(x16x16m16n8in0out0, _spe_fp16_, _spe_fp16_, 16, 8, false, false);

// Test suite 8: fp16, MB=32, NB=8
REGISTER_IME2_PACK_TEST(x16x16m32n8in0out0, _spe_fp16_, _spe_fp16_, 32, 8, false, false);

// Exercise both public entries because V2 delegates row-contiguous views to the native V1 kernel.
template <typename Out> void CheckPitchedPackGrid() {
    using Src                  = ConstPackedPtr<typename Out::elem_t, Tile2D<1, 1>>;
    constexpr int64_t    bytes = sizeof(typename Out::elem_t), mb = Out::tile_r, nb = Out::tile_c;
    constexpr bool       col_major = has_col_major_outer<Out>, transposed = is_col_major_tile<Out>;
    constexpr int64_t    rows = mb + 3, cols = 131, row_bytes = (cols + 5) * bytes, prefix = 16;
    constexpr int64_t    tile = Out::tile_bytes, mc = (rows + mb - 1) / mb, nc = (cols + nb - 1) / nb;
    std::vector<uint8_t> input(prefix + (rows - 1) * row_bytes + cols * bytes);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<uint8_t>(i * 37 + i / 23);
    }
    typename Out::elem_t pad = static_cast<typename Out::elem_t>(0x97ab);
    SpineArchInfoDef     arch{};
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    const auto native_v2                 = get_spe_pack_function_v2<Src, Out>(arch.value);
    const auto reference                 = get_spe_pack_function_v2<Src, Out>(0);
    ASSERT_TRUE(native_v2 && reference);

    for (int64_t row_blocks : { mc - 1, mc + 1 }) {
        for (int64_t col_blocks : { nc - 1, nc + 1 }) {
            const int64_t outer0 = col_major ? col_blocks : row_blocks, outer1 = col_major ? row_blocks : col_blocks;
            SCOPED_TRACE(::testing::Message()
                         << "tile=" << mb << "x" << nb << " bytes=" << bytes << " grid=" << outer0 << "x" << outer1);
            std::vector<uint8_t> expected(prefix + outer0 * outer1 * tile + prefix, 0x51), actual = expected;
            auto                 pack = [&](const spe_pack_function_def & kernel, std::vector<uint8_t> & out) {
                kernel(input.data(), prefix, { row_bytes, bytes }, out.data() + 2 * prefix, -prefix,
                                       { outer1 * tile, tile }, { rows, cols },
                                       { outer0, outer1, transposed ? nb : mb, transposed ? mb : nb }, &pad);
            };
            pack(reference, expected);
            std::fill(actual.begin(), actual.end(), 0x51);
            pack(native_v2, actual);
            EXPECT_EQ(actual, expected);
        }
    }
}

TEST(Ime2PackStrideTest, TransposedTilesUseTheDeclaredGrid) {
    CheckPitchedPackGrid<PackedPtr<uint8_t, Tile2D_T<16, 16>, ColMajor>>();
    CheckPitchedPackGrid<PackedPtr<uint8_t, Tile2D_T<16, 32>, ColMajor>>();
    CheckPitchedPackGrid<PackedPtr<uint16_t, Tile2D_T<8, 16>, ColMajor>>();
    CheckPitchedPackGrid<PackedPtr<uint16_t, Tile2D_T<8, 32>, ColMajor>>();
}

TEST(Ime2PackStrideTest, RowMajorTilesFillReservedRowBlocks) {
    CheckPitchedPackGrid<PackedPtr<uint16_t, Tile2D<32, 8>>>();
}

template <size_t MB> void verify_x8_partial_m_full_vlen_and_guard_page() {
    auto core_info_ime2                                        = SpineCoreInfo();
    core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
    core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
    core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
    auto core_info_scalar                                      = SpineCoreInfo();
    core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

    using Src      = ConstPackedPtr<int8_t, Tile2D<1, 1>>;
    using Out      = PackedPtr<int8_t, Tile2D<MB, 16>>;
    auto ime2_func = mlir::speir::spekernel::get_spe_pack_function_v2<Src, Out>(core_info_ime2.arch_info.value);
    auto ref_func  = mlir::speir::spekernel::get_spe_pack_function_v2<Src, Out>(core_info_scalar.arch_info.value);
    ASSERT_NE(ime2_func, nullptr);
    ASSERT_NE(ref_func, nullptr);

    const long page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    // Map two pages: readable data page followed by an unreadable guard page.
    // Placing the last valid input byte right before the guard page traps any
    // out-of-bounds load of padded rows or tail columns.
    void * mapped =
        mmap(nullptr, static_cast<size_t>(page_size) * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapped, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<int8_t *>(mapped) + page_size, static_cast<size_t>(page_size), PROT_NONE), 0);

    const std::vector<int64_t> k_values = { 0, 1, 7, 16, 17, 127, 128, 129, 255, 256, 513 };
    const int8_t               pad_val  = -7;

    for (int64_t m = 1; m < static_cast<int64_t>(MB); ++m) {
        for (const int64_t k : k_values) {
            const int64_t input_bytes = m * k;
            if (input_bytes > page_size) {
                continue;
            }
            auto * in_ptr = static_cast<int8_t *>(mapped) + (page_size - input_bytes);
            for (int64_t idx = 0; idx < input_bytes; ++idx) {
                in_ptr[idx] = static_cast<int8_t>((idx * 37 + m * 13 + 5) & 0x7f);
            }
            for (const int64_t extra_n_blocks : { int64_t(0), int64_t(2) }) {
                const int64_t out_size0    = 1;
                const int64_t out_size1    = std::max<int64_t>(1, (k + 15) / 16 + extra_n_blocks);
                const int64_t out_stride_1 = static_cast<int64_t>(MB) * 16;
                const int64_t out_stride_0 = out_size1 * out_stride_1;
                const size_t  out_elems    = static_cast<size_t>(out_size0 * out_stride_0);

                std::vector<int8_t> out_ime2(out_elems, 0x5a);
                std::vector<int8_t> out_ref(out_elems, 0x5a);
                int8_t              pad_buf = pad_val;

                const std::array<int64_t, 2> in_size_arr    = { m, k };
                const std::array<int64_t, 2> in_stride_arr  = { k, 1 };
                const std::array<int64_t, 4> out_size_arr   = { out_size0, out_size1, static_cast<int64_t>(MB), 16 };
                const std::array<int64_t, 2> out_stride_arr = { out_stride_0, out_stride_1 };

                ime2_func(in_ptr, 0, in_stride_arr, out_ime2.data(), 0, out_stride_arr, in_size_arr, out_size_arr,
                          &pad_buf);
                ref_func(in_ptr, 0, in_stride_arr, out_ref.data(), 0, out_stride_arr, in_size_arr, out_size_arr,
                         &pad_buf);

                ASSERT_EQ(out_ime2, out_ref)
                    << "Mismatch for MB=" << MB << " m=" << m << " k=" << k << " extra_n=" << extra_n_blocks;
            }
        }
    }
    munmap(mapped, static_cast<size_t>(page_size) * 2);
}

TEST(Ime2PackTailVlenTest, X8M16N16PartialMGuardPageAndFullVlen) {
    verify_x8_partial_m_full_vlen_and_guard_page<16>();
}

TEST(Ime2PackTailVlenTest, X8M32N16PartialMGuardPageAndFullVlen) {
    verify_x8_partial_m_full_vlen_and_guard_page<32>();
}

}  // namespace test
}  // namespace mlir::speir::spekernel
