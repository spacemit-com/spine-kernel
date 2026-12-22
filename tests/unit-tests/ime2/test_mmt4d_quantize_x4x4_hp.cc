// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel::test {
namespace {

constexpr int64_t kMb              = 32;
constexpr int64_t kNb              = 32;
constexpr int64_t kKb              = 32;
constexpr int64_t kPackedRowBytes  = kKb / 2;
constexpr int64_t kPackedTileBytes = kMb * kPackedRowBytes;

static_assert(sizeof(int4x2_t) == 1, "packed x4 MMT4D requires one-byte int4x2_t storage");
static_assert(sizeof(uint4x2_t) == 1, "packed x4 MMT4D requires one-byte uint4x2_t storage");

void set_x4(int8_t * row, int64_t index, int32_t value) {
    auto &        byte   = row[index / 2];
    const uint8_t nibble = static_cast<uint8_t>(value) & 0x0F;
    if ((index & 1) == 0) {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0xF0) | nibble);
    } else {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0x0F) | (nibble << 4));
    }
}

struct X4Buffers {
    int64_t m;
    int64_t n;
    int64_t k;
    int64_t mc;
    int64_t nc;
    int64_t kc;
    int64_t out_row_bytes;

    std::vector<int8_t>     lhs;
    std::vector<int8_t>     rhs;
    std::vector<int8_t>     out;
    std::vector<_spe_fp16_> scale;
    std::vector<_spe_fp16_> bias;

    explicit X4Buffers(int64_t m_value, int64_t n_value, int64_t k_value) :
        m(m_value),
        n(n_value),
        k(k_value),
        mc((m + kMb - 1) / kMb),
        nc((n + kNb - 1) / kNb),
        kc((k + kKb - 1) / kKb),
        out_row_bytes((n + 1) / 2),
        lhs(mc * kc * kPackedTileBytes, 0),
        rhs(nc * kc * kPackedTileBytes, 0),
        out(mc * kMb * out_row_bytes, static_cast<int8_t>(0xA5)),
        scale(nc * kc * kNb, static_cast<_spe_fp16_>(1.0f)),
        bias(nc * kNb, static_cast<_spe_fp16_>(0.0f)) {}

    int8_t * lhs_row(int64_t mi, int64_t ki) {
        return lhs.data() + (mi / kMb) * kc * kPackedTileBytes + (ki / kKb) * kPackedTileBytes +
               (mi % kMb) * kPackedRowBytes;
    }

    int8_t * rhs_row(int64_t ni, int64_t ki) {
        return rhs.data() + (ni / kNb) * kc * kPackedTileBytes + (ki / kKb) * kPackedTileBytes +
               (ni % kNb) * kPackedRowBytes;
    }

    std::array<int64_t, 2> lhs_stride() const { return { kc * kPackedTileBytes, kPackedTileBytes }; }

    std::array<int64_t, 2> rhs_stride() const { return { kc * kPackedTileBytes, kPackedTileBytes }; }

    std::array<int64_t, 2> out_stride() const { return { kMb * out_row_bytes, out_row_bytes }; }

    spe_epilogue_params_t<float> epilogue(float   rq_multiplier,
                                          int32_t output_zero_point,
                                          float   clip_min,
                                          float   clip_max) {
        spe_epilogue_params_t<float> params{};
        params.parameters.MMT4DX4.group_dequant_multiplier = scale.data();
        params.parameters.MMT4DX4.group_dequant_stride_0   = kc * kNb * static_cast<int64_t>(sizeof(_spe_fp16_));
        params.parameters.MMT4DX4.group_dequant_stride_1   = kNb * sizeof(_spe_fp16_);
        params.parameters.MMT4DX4.rq_multiplier            = rq_multiplier;
        params.parameters.MMT4DX4.output_zero_point        = output_zero_point;
        params.parameters.AddBias.bias                     = reinterpret_cast<float *>(bias.data());
        params.parameters.AddBias.bias_stride_0            = kNb * sizeof(_spe_fp16_);
        params.parameters.AddBias.bias_stride_1            = sizeof(_spe_fp16_);
        params.parameters.MinMaxClip.f_min_value           = clip_min;
        params.parameters.MinMaxClip.f_max_value           = clip_max;
        return params;
    }
};

SpineCoreInfo ime2_core_info() {
    SpineCoreInfo core_info;
    core_info.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 1;
    core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    return core_info;
}

}  // namespace

TEST(Ime2Mmt4dQuantizeX4x4Hp, DispatchAndGenericKLoopMatchScalar) {
    X4Buffers buffers(33, 33, 65);
    for (int64_t mi = 0; mi < buffers.m; ++mi) {
        for (int64_t ki = 0; ki < buffers.k; ++ki) {
            set_x4(buffers.lhs_row(mi, ki), ki % kKb, static_cast<int32_t>((mi + ki) % 16) - 8);
        }
    }
    for (int64_t ni = 0; ni < buffers.n; ++ni) {
        for (int64_t ki = 0; ki < buffers.k; ++ki) {
            set_x4(buffers.rhs_row(ni, ki), ki % kKb, static_cast<int32_t>((3 * ni + ki) % 16) - 8);
        }
    }
    for (int64_t nci = 0; nci < buffers.nc; ++nci) {
        for (int64_t kci = 0; kci < buffers.kc; ++kci) {
            for (int64_t ni = 0; ni < kNb; ++ni) {
                buffers.scale[(nci * buffers.kc + kci) * kNb + ni] =
                    static_cast<_spe_fp16_>(0.001f * static_cast<float>(kci + 1));
            }
        }
    }
    std::fill(buffers.bias.begin(), buffers.bias.end(), static_cast<_spe_fp16_>(0.25f));

    auto params  = buffers.epilogue(0.5f, 1, -3.0f, 3.0f);
    auto ref_out = buffers.out;

    auto ime2_func   = get_spe_mmt4d_quantize_function(ime2_core_info().arch_info.value, typeid(int4x2_t),
                                                       typeid(int4x2_t), typeid(int4x2_t), { kMb, kNb, kKb }, false,
                                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    auto scalar_func = get_spe_mmt4d_quantize_function(SpineCoreInfo().arch_info.value, typeid(int4x2_t),
                                                       typeid(int4x2_t), typeid(int4x2_t), { kMb, kNb, kKb }, false,
                                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);

    ASSERT_NE(ime2_func, nullptr);
    ASSERT_NE(scalar_func, nullptr);

    const auto lhs_stride = buffers.lhs_stride();
    const auto rhs_stride = buffers.rhs_stride();
    const auto out_stride = buffers.out_stride();
    scalar_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, ref_out.data(), 0, out_stride,
                buffers.m, buffers.n, buffers.k, 0, 0, &params);
    ime2_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, buffers.out.data(), 0, out_stride,
              buffers.m, buffers.n, buffers.k, 0, 0, &params);

    EXPECT_EQ(buffers.out, ref_out);
}

TEST(Ime2Mmt4dQuantizeX4x4Hp, HandComputedTwoKGroupsAndOddNTail) {
    X4Buffers buffers(1, 3, 33);
    for (int64_t ki = 0; ki < buffers.k; ++ki) {
        set_x4(buffers.lhs_row(0, ki), ki % kKb, 1);
        for (int64_t ni = 0; ni < buffers.n; ++ni) {
            set_x4(buffers.rhs_row(ni, ki), ki % kKb, 1);
        }
    }
    for (int64_t ni = 0; ni < kNb; ++ni) {
        buffers.scale[ni]       = static_cast<_spe_fp16_>(0.03125f);
        buffers.scale[kNb + ni] = static_cast<_spe_fp16_>(0.5f);
        buffers.bias[ni]        = static_cast<_spe_fp16_>(0.25f);
    }

    auto params = buffers.epilogue(2.0f, -1, -1.75f, 1.75f);
    auto func   = get_spe_mmt4d_quantize_function(ime2_core_info().arch_info.value, typeid(int4x2_t), typeid(int4x2_t),
                                                  typeid(int4x2_t), { kMb, kNb, kKb }, false,
                                                  EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    ASSERT_NE(func, nullptr);

    const auto lhs_stride = buffers.lhs_stride();
    const auto rhs_stride = buffers.rhs_stride();
    const auto out_stride = buffers.out_stride();
    func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, buffers.out.data(), 0, out_stride,
         buffers.m, buffers.n, buffers.k, 0, 0, &params);

    EXPECT_EQ(static_cast<uint8_t>(buffers.out[0]), 0x33);
    EXPECT_EQ(static_cast<uint8_t>(buffers.out[1]), 0xA3);
}

TEST(Ime2Mmt4dQuantizeX4x4Hp, AlignedNLoopAsmMLoopMatchesScalar) {
    X4Buffers buffers(64, 64, 65);
    for (int64_t mi = 0; mi < buffers.m; ++mi) {
        for (int64_t ki = 0; ki < buffers.k; ++ki) {
            set_x4(buffers.lhs_row(mi, ki), ki % kKb, static_cast<int32_t>((mi + 2 * ki) % 7) - 3);
        }
    }
    for (int64_t ni = 0; ni < buffers.n; ++ni) {
        for (int64_t ki = 0; ki < buffers.k; ++ki) {
            set_x4(buffers.rhs_row(ni, ki), ki % kKb, static_cast<int32_t>((2 * ni + ki) % 9) - 4);
        }
    }
    for (int64_t nci = 0; nci < buffers.nc; ++nci) {
        for (int64_t kci = 0; kci < buffers.kc; ++kci) {
            for (int64_t ni = 0; ni < kNb; ++ni) {
                buffers.scale[(nci * buffers.kc + kci) * kNb + ni] =
                    static_cast<_spe_fp16_>(0.002f * static_cast<float>(kci + 1));
            }
        }
    }
    for (int64_t ni = 0; ni < static_cast<int64_t>(buffers.bias.size()); ++ni) {
        buffers.bias[ni] = static_cast<_spe_fp16_>(0.125f * static_cast<float>((ni % 5) - 2));
    }

    auto params  = buffers.epilogue(0.75f, -1, -4.0f, 4.0f);
    auto ref_out = buffers.out;

    auto ime2_func   = get_spe_mmt4d_quantize_function(ime2_core_info().arch_info.value, typeid(int4x2_t),
                                                       typeid(int4x2_t), typeid(int4x2_t), { kMb, kNb, kKb }, false,
                                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    auto scalar_func = get_spe_mmt4d_quantize_function(SpineCoreInfo().arch_info.value, typeid(int4x2_t),
                                                       typeid(int4x2_t), typeid(int4x2_t), { kMb, kNb, kKb }, false,
                                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    ASSERT_NE(ime2_func, nullptr);
    ASSERT_NE(scalar_func, nullptr);

    const auto lhs_stride = buffers.lhs_stride();
    const auto rhs_stride = buffers.rhs_stride();
    const auto out_stride = buffers.out_stride();
    scalar_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, ref_out.data(), 0, out_stride,
                buffers.m, buffers.n, buffers.k, 0, 0, &params);
    ime2_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, buffers.out.data(), 0, out_stride,
              buffers.m, buffers.n, buffers.k, 0, 0, &params);

    EXPECT_EQ(buffers.out, ref_out);
}

TEST(Ime2Mmt4dQuantizeX4x4Hp, KLoopPairAndTailCountsMatchScalar) {
    for (const int64_t k_value : { 32, 64, 65, 96, 128, 129 }) {
        SCOPED_TRACE(k_value);
        X4Buffers buffers(32, 32, k_value);
        for (int64_t mi = 0; mi < buffers.m; ++mi) {
            for (int64_t ki = 0; ki < buffers.k; ++ki) {
                set_x4(buffers.lhs_row(mi, ki), ki % kKb, static_cast<int32_t>((3 * mi + 5 * ki) % 11) - 5);
            }
        }
        for (int64_t ni = 0; ni < buffers.n; ++ni) {
            for (int64_t ki = 0; ki < buffers.k; ++ki) {
                set_x4(buffers.rhs_row(ni, ki), ki % kKb, static_cast<int32_t>((7 * ni + 2 * ki) % 13) - 6);
            }
        }
        for (int64_t kci = 0; kci < buffers.kc; ++kci) {
            for (int64_t ni = 0; ni < kNb; ++ni) {
                buffers.scale[kci * kNb + ni] =
                    static_cast<_spe_fp16_>(0.001f * static_cast<float>((kci + 1) * ((ni % 3) + 1)));
            }
        }
        for (int64_t ni = 0; ni < kNb; ++ni) {
            buffers.bias[ni] = static_cast<_spe_fp16_>(0.0625f * static_cast<float>((ni % 7) - 3));
        }

        auto params  = buffers.epilogue(0.75f, 1, -5.0f, 5.0f);
        auto ref_out = buffers.out;

        auto ime2_func   = get_spe_mmt4d_quantize_function(ime2_core_info().arch_info.value, typeid(int4x2_t),
                                                           typeid(int4x2_t), typeid(int4x2_t), { kMb, kNb, kKb }, false,
                                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
        auto scalar_func = get_spe_mmt4d_quantize_function(SpineCoreInfo().arch_info.value, typeid(int4x2_t),
                                                           typeid(int4x2_t), typeid(int4x2_t), { kMb, kNb, kKb }, false,
                                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
        ASSERT_NE(ime2_func, nullptr);
        ASSERT_NE(scalar_func, nullptr);

        const auto lhs_stride = buffers.lhs_stride();
        const auto rhs_stride = buffers.rhs_stride();
        const auto out_stride = buffers.out_stride();
        scalar_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, ref_out.data(), 0, out_stride,
                    buffers.m, buffers.n, buffers.k, 0, 0, &params);
        ime2_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, buffers.out.data(), 0,
                  out_stride, buffers.m, buffers.n, buffers.k, 0, 0, &params);

        EXPECT_EQ(buffers.out, ref_out);
    }
}

TEST(Ime2Mmt4dQuantizeX4x4Hp, UnsignedLhsHandComputedSaturation) {
    X4Buffers buffers(1, 2, 32);
    for (int64_t ki = 0; ki < buffers.k; ++ki) {
        set_x4(buffers.lhs_row(0, ki), ki % kKb, 15);
        set_x4(buffers.rhs_row(0, ki), ki % kKb, 1);
        set_x4(buffers.rhs_row(1, ki), ki % kKb, -1);
    }
    std::fill(buffers.scale.begin(), buffers.scale.end(), static_cast<_spe_fp16_>(0.03125f));

    auto params = buffers.epilogue(1.0f, 8, -16.0f, 16.0f);
    auto func   = get_spe_mmt4d_quantize_function(ime2_core_info().arch_info.value, typeid(uint4x2_t), typeid(int4x2_t),
                                                  typeid(uint4x2_t), { kMb, kNb, kKb }, false,
                                                  EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    ASSERT_NE(func, nullptr);

    const auto lhs_stride = buffers.lhs_stride();
    const auto rhs_stride = buffers.rhs_stride();
    const auto out_stride = buffers.out_stride();
    func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, buffers.out.data(), 0, out_stride,
         buffers.m, buffers.n, buffers.k, 0, 0, &params);

    EXPECT_EQ(static_cast<uint8_t>(buffers.out[0]), 0x0F);
}

TEST(Ime2Mmt4dQuantizeX4x4Hp, UnsignedLhsMatchesScalarForAlignedAndTailShapes) {
    constexpr std::array<std::array<int64_t, 3>, 2> shapes = {
        {
         { 33, 33, 65 },
         { 64, 64, 65 },
         }
    };

    for (const auto & shape : shapes) {
        SCOPED_TRACE(::testing::Message() << "m=" << shape[0] << ", n=" << shape[1] << ", k=" << shape[2]);
        X4Buffers buffers(shape[0], shape[1], shape[2]);
        for (int64_t mi = 0; mi < buffers.m; ++mi) {
            for (int64_t ki = 0; ki < buffers.k; ++ki) {
                set_x4(buffers.lhs_row(mi, ki), ki % kKb, static_cast<int32_t>((3 * mi + 5 * ki) % 16));
            }
        }
        for (int64_t ni = 0; ni < buffers.n; ++ni) {
            for (int64_t ki = 0; ki < buffers.k; ++ki) {
                set_x4(buffers.rhs_row(ni, ki), ki % kKb, static_cast<int32_t>((7 * ni + 2 * ki) % 16) - 8);
            }
        }
        for (int64_t nci = 0; nci < buffers.nc; ++nci) {
            for (int64_t kci = 0; kci < buffers.kc; ++kci) {
                for (int64_t ni = 0; ni < kNb; ++ni) {
                    buffers.scale[(nci * buffers.kc + kci) * kNb + ni] =
                        static_cast<_spe_fp16_>(0.001f * static_cast<float>((kci + 1) * ((ni % 3) + 1)));
                }
            }
        }
        for (int64_t ni = 0; ni < static_cast<int64_t>(buffers.bias.size()); ++ni) {
            buffers.bias[ni] = static_cast<_spe_fp16_>(0.0625f * static_cast<float>((ni % 7) - 3));
        }

        auto params  = buffers.epilogue(0.75f, 7, -4.0f, 4.0f);
        auto ref_out = buffers.out;

        auto ime2_func   = get_spe_mmt4d_quantize_function(ime2_core_info().arch_info.value, typeid(uint4x2_t),
                                                           typeid(int4x2_t), typeid(uint4x2_t), { kMb, kNb, kKb }, false,
                                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
        auto scalar_func = get_spe_mmt4d_quantize_function(SpineCoreInfo().arch_info.value, typeid(uint4x2_t),
                                                           typeid(int4x2_t), typeid(uint4x2_t), { kMb, kNb, kKb },
                                                           false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
        ASSERT_NE(ime2_func, nullptr);
        ASSERT_NE(scalar_func, nullptr);

        const auto lhs_stride = buffers.lhs_stride();
        const auto rhs_stride = buffers.rhs_stride();
        const auto out_stride = buffers.out_stride();
        scalar_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, ref_out.data(), 0, out_stride,
                    buffers.m, buffers.n, buffers.k, 0, 0, &params);
        ime2_func(buffers.lhs.data(), 0, lhs_stride, buffers.rhs.data(), 0, rhs_stride, buffers.out.data(), 0,
                  out_stride, buffers.m, buffers.n, buffers.k, 0, 0, &params);

        EXPECT_EQ(buffers.out, ref_out);
    }
}

}  // namespace mlir::speir::spekernel::test
