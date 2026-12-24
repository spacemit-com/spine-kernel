// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel::test {
namespace {

constexpr int64_t kMb           = 16;
constexpr int64_t kNb           = 16;
constexpr int64_t kKb           = 32;
constexpr int64_t kPackedKBytes = kKb / 2;
constexpr int64_t kLhsTileBytes = kMb * kPackedKBytes;
constexpr int64_t kRhsTileBytes = kNb * kPackedKBytes;
constexpr size_t  kEpilogue     = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;

void set_x4(int8_t * row, int64_t index, int32_t value) {
    auto &        byte   = row[index / 2];
    const uint8_t nibble = static_cast<uint8_t>(value) & 0x0F;
    if ((index & 1) == 0) {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0xF0) | nibble);
    } else {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0x0F) | (nibble << 4));
    }
}

int8_t load_x4(const int8_t * row, int64_t index) {
    const uint8_t packed = static_cast<uint8_t>(row[index / 2]);
    const uint8_t nibble = static_cast<uint8_t>((packed >> ((index & 1) * 4)) & 0x0F);
    return static_cast<int8_t>((nibble & 0x08) ? (nibble | 0xF0) : nibble);
}

SpineCoreInfo ime2_core_info() {
    SpineCoreInfo core_info;
    core_info.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 1;
    core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    return core_info;
}

void run_x4_case(int64_t k, bool lhs_unsigned, bool use_cols_sum, bool use_rows_sum) {
    constexpr int64_t m             = 17;
    constexpr int64_t n             = 35;
    const int64_t     mc            = (m + kMb - 1) / kMb;
    const int64_t     nc            = (n + kNb - 1) / kNb;
    const int64_t     kc            = (k + kKb - 1) / kKb;
    const int64_t     out_row_bytes = (n + 1) / 2;

    std::vector<int8_t>  lhs(mc * kc * kLhsTileBytes, 0);
    std::vector<int8_t>  rhs(nc * kc * kRhsTileBytes, 0);
    std::vector<int8_t>  ime2_out(mc * kMb * out_row_bytes, static_cast<int8_t>(0xA5));
    auto                 scalar_out = ime2_out;
    std::vector<float>   scale(nc * kc * kNb);
    std::vector<float>   bias(nc * kNb);
    std::vector<int32_t> cols_sum(nc * kc * kNb, 0);
    std::vector<int32_t> rows_sum(mc * kc * kMb, 0);

    auto lhs_row = [&](int64_t mi, int64_t ki) {
        return lhs.data() + (mi / kMb) * kc * kLhsTileBytes + (ki / kKb) * kLhsTileBytes + (mi % kMb) * kPackedKBytes;
    };
    auto rhs_row = [&](int64_t ni, int64_t ki) {
        return rhs.data() + (ni / kNb) * kc * kRhsTileBytes + (ki / kKb) * kRhsTileBytes + (ni % kNb) * kPackedKBytes;
    };

    for (int64_t mi = 0; mi < m; ++mi) {
        for (int64_t ki = 0; ki < k; ++ki) {
            const int32_t value =
                lhs_unsigned ? static_cast<int32_t>((mi + 3 * ki) % 16) : static_cast<int32_t>((mi + 3 * ki) % 15) - 7;
            set_x4(lhs_row(mi, ki), ki % kKb, value);
        }
    }
    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ki = 0; ki < k; ++ki) {
            set_x4(rhs_row(ni, ki), ki % kKb, static_cast<int32_t>((2 * ni + ki) % 15) - 7);
        }
    }

    constexpr int32_t lhs_zero_point = 5;
    for (int64_t nci = 0; nci < nc; ++nci) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t ni = 0; ni < kNb; ++ni) {
                const int64_t index = (nci * kc + kci) * kNb + ni;
                scale[index]        = 0.002f * static_cast<float>(kci + 1) * static_cast<float>(ni % 3 + 1);
                if (use_cols_sum && nci * kNb + ni < n) {
                    int32_t weight_sum = 0;
                    for (int64_t kri = 0; kri < kKb && kci * kKb + kri < k; ++kri) {
                        weight_sum += load_x4(rhs_row(nci * kNb + ni, kci * kKb + kri), kri);
                    }
                    cols_sum[index] = -lhs_zero_point * weight_sum;
                }
            }
        }
        for (int64_t ni = 0; ni < kNb; ++ni) {
            bias[nci * kNb + ni] = 0.125f * static_cast<float>((ni % 5) - 2);
        }
    }
    if (use_rows_sum) {
        for (int64_t mci = 0; mci < mc; ++mci) {
            for (int64_t kci = 0; kci < kc; ++kci) {
                for (int64_t mri = 0; mri < kMb && mci * kMb + mri < m; ++mri) {
                    rows_sum[(mci * kc + kci) * kMb + mri] = static_cast<int32_t>((mri + 2 * kci) % 7) - 3;
                }
            }
        }
    }

    spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4DX4.group_dequant_multiplier = scale.data();
    epilogue.parameters.MMT4DX4.group_dequant_stride_0   = kc * kNb * sizeof(float);
    epilogue.parameters.MMT4DX4.group_dequant_stride_1   = kNb * sizeof(float);
    epilogue.parameters.MMT4DX4.rq_multiplier            = 0.75f;
    epilogue.parameters.MMT4DX4.output_zero_point        = lhs_unsigned ? 7 : 0;
    epilogue.parameters.MMT4D.cols_sum                   = use_cols_sum ? cols_sum.data() : nullptr;
    epilogue.parameters.MMT4D.cols_sum_stride_0          = kc * kNb * sizeof(int32_t);
    epilogue.parameters.MMT4D.cols_sum_stride_1          = kNb * sizeof(int32_t);
    epilogue.parameters.MMT4D.rows_sum                   = use_rows_sum ? rows_sum.data() : nullptr;
    epilogue.parameters.MMT4D.rows_sum_stride_0          = kc * kMb * sizeof(int32_t);
    epilogue.parameters.MMT4D.rows_sum_stride_1          = kMb * sizeof(int32_t);
    epilogue.parameters.AddBias.bias                     = bias.data();
    epilogue.parameters.AddBias.bias_stride_0            = kNb * sizeof(float);
    epilogue.parameters.AddBias.bias_stride_1            = sizeof(float);
    epilogue.parameters.MinMaxClip.f_min_value           = lhs_unsigned ? -2.0f : -4.0f;
    epilogue.parameters.MinMaxClip.f_max_value           = lhs_unsigned ? 8.0f : 4.0f;

    const std::array<int64_t, 2> lhs_stride = { kc * kLhsTileBytes, kLhsTileBytes };
    const std::array<int64_t, 2> rhs_stride = { kc * kRhsTileBytes, kRhsTileBytes };
    const std::array<int64_t, 2> out_stride = { kMb * out_row_bytes, out_row_bytes };

    auto ime2_func   = lhs_unsigned ? get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<uint4x2_t, Tile2D<16, 16>>,
                                                                         ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                                                                         PackedPtr<uint4x2_t, Tile2D<1, 1>>>(
                                        ime2_core_info().arch_info.value, kEpilogue) :
                                      get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                                                                         ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                                                                         PackedPtr<int4x2_t, Tile2D<1, 1>>>(
                                        ime2_core_info().arch_info.value, kEpilogue);
    auto scalar_func = lhs_unsigned ? get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<uint4x2_t, Tile2D<16, 16>>,
                                                                         ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                                                                         PackedPtr<uint4x2_t, Tile2D<1, 1>>>(
                                          SpineCoreInfo().arch_info.value, kEpilogue) :
                                      get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                                                                         ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                                                                         PackedPtr<int4x2_t, Tile2D<1, 1>>>(
                                          SpineCoreInfo().arch_info.value, kEpilogue);
    ASSERT_TRUE(ime2_func);
    ASSERT_TRUE(scalar_func);

    scalar_func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, scalar_out.data(), 0, out_stride, m, n, k, 0, 0,
                &epilogue);
    ime2_func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, ime2_out.data(), 0, out_stride, m, n, k, 0, 0,
              &epilogue);
    EXPECT_EQ(ime2_out, scalar_out);
}

}  // namespace

TEST(Ime2Mmt4dQuantizeX4x4, SignedPerK32ScaleMatchesScalar) {
    for (const int64_t k : { 31, 32, 33, 64, 65 }) {
        run_x4_case(k, false, false, false);
    }
}

TEST(Ime2Mmt4dQuantizeX4x4, UnsignedPerK32ScaleAndRowColSumsMatchScalar) {
    for (const int64_t k : { 31, 32, 33, 64, 65 }) {
        run_x4_case(k, true, true, true);
    }
}

}  // namespace mlir::speir::spekernel::test
