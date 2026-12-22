// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

class Ime2PackSlideShuffleTest
    : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        constexpr int64_t mb = 16;
        constexpr int64_t kb = 16;

        int64_t in_size0, in_size1, dilation, slide0;
        std::tie(in_size0, in_size1, dilation, slide0) = GetParam();

        // Test case info removed for clean output

        const int64_t out_size1 = (in_size1 + kb - 1) / kb;
        const int64_t out_size2 = mb;
        const int64_t out_size3 = kb;

        std::vector<int8_t> input(in_size0 * in_size1);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<int8_t>((i / 32) + 1);
        }

        std::vector<int64_t> group_in_slide0(dilation);
        std::vector<int64_t> group_in_size_0(dilation);
        std::vector<std::array<int64_t, 4>> out_sizes(dilation);

        for (int64_t g = 0; g < dilation; ++g) {
            group_in_slide0[g] = (slide0 - g + dilation - 1) / dilation;

            group_in_size_0[g] = (in_size0 > g - slide0 + group_in_slide0[g] * dilation)
                                  ? ((in_size0 - g + slide0 - group_in_slide0[g] * dilation + dilation - 1) / dilation)
                                  : 0;
            int64_t group_out_size0 = (group_in_size_0[g] + group_in_slide0[g] + mb - 1) / mb;
            out_sizes[g] = { group_out_size0, out_size1, out_size2, out_size3 };

            // Group info removed for clean output
        }

        std::vector<std::vector<int8_t>> out_ime2(dilation);
        std::vector<std::vector<int8_t>> out_scalar(dilation);

        std::array<MemRef2D, 5> outs_ime2   = {};
        std::array<MemRef2D, 5> outs_scalar = {};
        for (int64_t g = 0; g < dilation; ++g) {
            int64_t buf_size = out_sizes[g][0] * out_size1 * mb * kb;
            out_ime2[g].resize(buf_size, 55);
            out_scalar[g].resize(buf_size, -55);
            outs_ime2[g].ptr    = out_ime2[g].data();
            outs_ime2[g].offset = 0;
            outs_ime2[g].stride = { out_size1 * mb * kb * static_cast<int64_t>(sizeof(int8_t)),
                                    mb * kb * static_cast<int64_t>(sizeof(int8_t)) };
            outs_scalar[g].ptr    = out_scalar[g].data();
            outs_scalar[g].offset = 0;
            outs_scalar[g].stride = { out_size1 * mb * kb * static_cast<int64_t>(sizeof(int8_t)),
                                      mb * kb * static_cast<int64_t>(sizeof(int8_t)) };
        }

        auto core_info_ime2                                      = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;

        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = mlir::speir::spekernel::get_spe_pack_slide_shuffle_function(
            core_info_ime2.arch_info.value, sizeof(int8_t), sizeof(int8_t), mb, kb, false, false);
        auto ref_func = mlir::speir::spekernel::get_spe_pack_slide_shuffle_function(
            core_info_scalar.arch_info.value, sizeof(int8_t), sizeof(int8_t), mb, kb, false, false);

        std::vector<int8_t> pad(in_size1, 0);
        self_func(input.data(), 0,
                  { in_size1 * static_cast<int64_t>(sizeof(int8_t)), static_cast<int64_t>(sizeof(int8_t)) },
                  outs_ime2.data(), { in_size0, in_size1 }, out_sizes.data(),
                  { slide0, 0 }, dilation, pad.data());
        ref_func(input.data(), 0,
                  { in_size1 * static_cast<int64_t>(sizeof(int8_t)), static_cast<int64_t>(sizeof(int8_t)) },
                  outs_scalar.data(), { in_size0, in_size1 }, out_sizes.data(),
                  { slide0, 0 }, dilation, pad.data());

        for (int64_t g = 0; g < dilation; ++g) {
            CheckValue(out_ime2[g], out_scalar[g]);
        }
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> ime2_pack_slide_shuffle_cases() {
    return {
        // in_size0, in_size1, dilation, slide0
        // === existing cases ===
        { 2,   16,  1, 0 },
        { 32,  16,  1, 0 },
        { 56,  64,  1, 0 },
        { 28,  128, 1, 1 },
        { 14,  256, 1, 0 },
        { 7,   512, 1, 3 },
        { 17,  16,  3, 0 },
        { 31,  32,  3, 1 },
        { 64,  48,  3, 3 },
        { 127, 65,  3, 0 },
        { 19,  17,  5, 0 },
        { 64,  96,  5, 5 },
        { 127, 31,  5, 3 },
        { 255, 127, 5, 5 },
        { 512, 256, 1, 1 },
        { 511, 257, 3, 3 },
        { 509, 193, 5, 5 },
        // === boundary / coverage additions ===
        { 1,   1,   1, 0 },   // minimum dimensions
        { 1,   16,  1, 0 },   // in_size0 = 1
        { 16,  1,   1, 0 },   // in_size1 = 1
        { 16,  8,   1, 0 },   // in_size1 < 16
        { 16,  16,  1, 15 },  // slide0 at max (mb-1)
        { 15,  16,  1, 15 },  // in_size0 < mb, slide0 = mb-1
        { 33,  16,  1, 0 },   // in_size0 just over mb
        { 16,  16,  3, 0 },   // exact multiple, dilation=3
        { 16,  16,  5, 5 },   // exact multiple, slide0 = mb-11 (dilation=5)
        { 100, 16,  5, 4 },   // large in_size0, non-zero slide0
        { 3,   24,  1, 2 },   // small in_size0, in_size1 not multiple of 16
        { 20,  20,  3, 2 },   // in_size0/in_size1 not multiples of 16, with slide
        { 128, 128, 1, 0 },   // power-of-2 boundary
        { 128, 128, 3, 7 },   // power-of-2 with slide
        { 256, 256, 1, 0 },   // larger power-of-2
        { 256, 256, 5, 10 },  // larger power-of-2 with slide
        { 1024, 1024, 1, 0 }, // very large dimensions
        { 1024, 1024, 3, 5 }, // very large with slide
        { 1024, 16,  5, 3 },  // large in_size0, small in_size1
        { 16,  1024, 1, 0 },  // small in_size0, large in_size1
    };
}

std::string ime2_pack_slide_shuffle_case_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t>> & info) {
    auto [M, K, D, S] = info.param;
    return "M" + std::to_string(M) + "K" + std::to_string(K) + "D" + std::to_string(D) + "S" +
           std::to_string(S);
}

TEST_P(Ime2PackSlideShuffleTest, _) {}
INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2PackSlideShuffleTest,
                         ::testing::ValuesIn(ime2_pack_slide_shuffle_cases()), ime2_pack_slide_shuffle_case_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
