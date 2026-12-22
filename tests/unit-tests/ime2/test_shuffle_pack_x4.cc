// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "test_utils.h"

namespace mlir::speir::spekernel::test {
namespace {

constexpr int64_t kNb        = 32;
constexpr int64_t kKb        = 16;
constexpr int64_t kTileBytes = kNb * kKb / 2;

struct ShufflePackX4Case {
    int64_t n;
    int64_t k;
    bool    aligned;
};

uint8_t logical_weight(const int64_t n, const int64_t k) {
    return static_cast<uint8_t>((5 * n + 7 * k + 3) & 0x0F);
}

void store_adjacent_k(uint8_t * row, const int64_t k, const uint8_t nibble) {
    auto & byte = row[k / 2];
    if ((k & 1) == 0) {
        byte = static_cast<uint8_t>((byte & 0xF0) | nibble);
    } else {
        byte = static_cast<uint8_t>((byte & 0x0F) | (nibble << 4));
    }
}

SpineCoreInfo ime2_core_info() {
    SpineCoreInfo core_info;
    core_info.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 1;
    core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    return core_info;
}

void run_shuffle_pack_x4_case(const ShufflePackX4Case & test_case) {
    constexpr int64_t output_offset   = 7;
    constexpr uint8_t input_sentinel  = 0xA5;
    constexpr uint8_t output_sentinel = 0xCD;

    const int64_t n         = test_case.n;
    const int64_t k         = test_case.k;
    const int64_t nc        = (n + kNb - 1) / kNb;
    const int64_t kc        = (k + kKb - 1) / kKb;
    const int64_t row_bytes = (k + 1) / 2;

    const int64_t                in_stride_0 = test_case.aligned ? ((row_bytes + 7) & ~int64_t{ 7 }) : row_bytes + 3;
    const std::array<int64_t, 2> in_stride   = { in_stride_0, 1 };
    const std::array<int64_t, 2> out_stride  = { kc * kTileBytes + 13, kTileBytes };
    const std::array<int64_t, 2> in_size     = { n, k };
    const std::array<int64_t, 4> out_size    = { nc, kc, kNb / 2, kKb };

    std::vector<uint8_t> input(n * in_stride[0] + 24, input_sentinel);
    const auto           aligned_offset =
        static_cast<int64_t>((-reinterpret_cast<uintptr_t>(input.data())) & (alignof(uint64_t) - 1));
    const int64_t input_offset = test_case.aligned ? aligned_offset : aligned_offset + 1;
    ASSERT_EQ((reinterpret_cast<uintptr_t>(input.data() + input_offset) & 7U) == 0, test_case.aligned);

    for (int64_t ni = 0; ni < n; ++ni) {
        auto * row = input.data() + input_offset + ni * in_stride[0];
        for (int64_t ki = 0; ki < k; ++ki) {
            store_adjacent_k(row, ki, logical_weight(ni, ki));
        }
    }

    const int64_t        output_bytes = output_offset + nc * out_stride[0] + 16;
    std::vector<uint8_t> expected(output_bytes, output_sentinel);
    for (int64_t nci = 0; nci < nc; ++nci) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            auto * tile = expected.data() + output_offset + nci * out_stride[0] + kci * out_stride[1];
            for (int64_t np = 0; np < kNb / 2; ++np) {
                const int64_t n0 = nci * kNb + 2 * np;
                const int64_t n1 = n0 + 1;
                for (int64_t ki = 0; ki < kKb; ++ki) {
                    const int64_t logical_k = kci * kKb + ki;
                    const uint8_t low       = (n0 < n && logical_k < k) ? logical_weight(n0, logical_k) : 0;
                    const uint8_t high      = (n1 < n && logical_k < k) ? logical_weight(n1, logical_k) : 0;
                    tile[np * kKb + ki]     = static_cast<uint8_t>(low | (high << 4));
                }
            }
        }
    }

    const auto ime2_func   = get_spe_shuffle_pack_x4_function(ime2_core_info().arch_info.value, kNb, kKb);
    const auto scalar_func = get_spe_shuffle_pack_x4_function(SpineCoreInfo().arch_info.value, kNb, kKb);
    ASSERT_TRUE(ime2_func);
    ASSERT_TRUE(scalar_func);

    std::vector<uint8_t> ime2_output(output_bytes, output_sentinel);
    std::vector<uint8_t> scalar_output(output_bytes, output_sentinel);
    ime2_func(input.data(), input_offset, in_stride, ime2_output.data(), output_offset, out_stride, in_size, out_size);
    scalar_func(input.data(), input_offset, in_stride, scalar_output.data(), output_offset, out_stride, in_size,
                out_size);

    EXPECT_EQ(ime2_output, expected);
    EXPECT_EQ(scalar_output, expected);
    EXPECT_EQ(ime2_output, scalar_output);
}

class Ime2ShufflePackX4Test : public ::testing::TestWithParam<ShufflePackX4Case> {};

TEST_P(Ime2ShufflePackX4Test, ConvertsAdjacentKToPairedN) {
    run_shuffle_pack_x4_case(GetParam());
}

std::string shuffle_pack_x4_case_name(const ::testing::TestParamInfo<ShufflePackX4Case> & info) {
    return "N" + std::to_string(info.param.n) + "K" + std::to_string(info.param.k) +
           (info.param.aligned ? "Aligned" : "Unaligned");
}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         Ime2ShufflePackX4Test,
                         ::testing::Values(ShufflePackX4Case{ 1, 1, false },
                                           ShufflePackX4Case{ 2, 2, false },
                                           ShufflePackX4Case{ 3, 5, false },
                                           ShufflePackX4Case{ 31, 15, false },
                                           ShufflePackX4Case{ 32, 16, false },
                                           ShufflePackX4Case{ 33, 17, false },
                                           ShufflePackX4Case{ 63, 31, false },
                                           ShufflePackX4Case{ 64, 32, false },
                                           ShufflePackX4Case{ 32, 16, true },
                                           ShufflePackX4Case{ 64, 32, true },
                                           ShufflePackX4Case{ 33, 17, true }),
                         shuffle_pack_x4_case_name);

TEST(Ime2ShufflePackX4DispatchTest, RejectsUnsupportedBlock) {
    EXPECT_FALSE(get_spe_shuffle_pack_x4_function(ime2_core_info().arch_info.value, 16, 16));
}

}  // namespace
}  // namespace mlir::speir::spekernel::test
