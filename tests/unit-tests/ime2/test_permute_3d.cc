// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

namespace {

template <typename T>
void RunPermute3dTest(const std::array<int64_t, 3> & in_size, const std::array<int, 3> & permute_order) {
    int64_t size      = in_size[0] * in_size[1] * in_size[2];
    int64_t in_offset = 0, out_offset = 0;

    auto in_tensor_values  = generateRandomNumbers<T>(size);
    auto out_tensor_values = generateRandomNumbers<T>(size);
    auto ref_tensor_values = generateRandomNumbers<T>(size);

    auto core_info_ime2                                        = SpineCoreInfo();
    core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
    core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
    core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
    auto core_info_scalar                                      = SpineCoreInfo();
    core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

    auto self_func = get_spe_permute_3d_function(core_info_ime2.arch_info.value, sizeof(T));
    auto ref_func  = get_spe_permute_3d_function(core_info_scalar.arch_info.value, sizeof(T));

    std::array<int64_t, 3> in_stride = { in_size[1] * in_size[2] * (int64_t) sizeof(T),
                                         in_size[2] * (int64_t) sizeof(T), (int64_t) sizeof(T) };

    std::array<int64_t, 3> out_size = {
        in_size[permute_order[0]],
        in_size[permute_order[1]],
        in_size[permute_order[2]],
    };

    std::array<int64_t, 3> out_stride = { out_size[1] * out_size[2] * (int64_t) sizeof(T),
                                          out_size[2] * (int64_t) sizeof(T), (int64_t) sizeof(T) };

    ref_func(in_tensor_values.data(), in_offset, in_stride, ref_tensor_values.data(), out_offset, out_stride, in_size,
             out_size, permute_order);

    self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride, in_size,
              out_size, permute_order);
    CheckValue(out_tensor_values, ref_tensor_values);
}

}  // namespace

class Ime2Permute3dTest
    : public ::testing::TestWithParam<std::tuple<std::array<int64_t, 3>, std::array<int, 3>, size_t>> {
  protected:
    void SetUp() override {
        auto [in_size, permute_order, element_bytes] = GetParam();
        if (element_bytes == 1) {
            RunPermute3dTest<int8_t>(in_size, permute_order);
        } else if (element_bytes == 2) {
            RunPermute3dTest<int16_t>(in_size, permute_order);
        } else if (element_bytes == 4) {
            RunPermute3dTest<float>(in_size, permute_order);
        } else {
            GTEST_SKIP() << "Unsupported element_bytes=" << element_bytes;
        }
    }
};

std::vector<std::tuple<std::array<int64_t, 3>, std::array<int, 3>, size_t>> ime2_generate_permute_3d_cases() {
    return {
        { { 8, 32, 2 },    { 2, 0, 1 }, 4},
        { { 16, 32, 2 },   { 2, 0, 1 }, 4},
        { { 32, 32, 2 },   { 2, 0, 1 }, 4},
        { { 256, 32, 2 },  { 2, 0, 1 }, 4},
        { { 1024, 32, 2 }, { 2, 0, 1 }, 4},

        { { 2, 8, 32 },    { 1, 2, 0 }, 4},
        { { 2, 16, 32 },   { 1, 2, 0 }, 4},
        { { 2, 33, 32 },   { 1, 2, 0 }, 4},
        { { 2, 512, 32 },  { 1, 2, 0 }, 4},
        { { 2, 1024, 32 }, { 1, 2, 0 }, 4},
    };
}

std::string ime2_generate_permute_3d_cases_name(
    const ::testing::TestParamInfo<std::tuple<std::array<int64_t, 3>, std::array<int, 3>, size_t>> & info) {
    auto [S, P, E] = info.param;
    return "_S" + std::to_string(S[0]) + "x" + std::to_string(S[1]) + "x" + std::to_string(S[2]) + "_P" +
           std::to_string(P[0]) + std::to_string(P[1]) + std::to_string(P[2]) + "_E" + std::to_string(E);
}

TEST_P(Ime2Permute3dTest, Permute3d) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         Ime2Permute3dTest,
                         ::testing::ValuesIn(ime2_generate_permute_3d_cases()),
                         ime2_generate_permute_3d_cases_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
