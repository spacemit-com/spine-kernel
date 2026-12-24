// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "bench_backend_traits.h"
#include "bench_util.h"
#include "spe_kernel_cxx_v2.h"

namespace {

constexpr int64_t kMb             = 16;
constexpr int64_t kNb             = 32;
constexpr int64_t kKb             = 16;
constexpr int64_t kPackedKBytes   = kKb / 2;
constexpr int64_t kLhsTileBytes   = kMb * kKb;
constexpr int64_t kRhsS4TileBytes = kNb * kPackedKBytes;
constexpr int64_t kRhsS8TileBytes = kNb * kKb;

constexpr float   kRequantMultiplier = 2.0f;
constexpr int32_t kOutputZeroPoint   = -3;
constexpr float   kFloatClipMin      = -16.0f;
constexpr float   kFloatClipMax      = 16.0f;

enum class A8WMode {
    A8W4Current,
    A8W8,
};

void store_s4_paired_n(int8_t * tile, int64_t n, int64_t k, int32_t value) {
    auto &        byte   = tile[(n / 2) * kKb + k];
    const uint8_t nibble = static_cast<uint8_t>(value) & 0x0F;
    if ((n & 1) == 0) {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0xF0) | nibble);
    } else {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0x0F) | (nibble << 4));
    }
}

int64_t paired_n_parameter_index(int64_t n) {
    const int64_t tile_base = (n / kNb) * kNb;
    const int64_t local_n   = n % kNb;
    const int64_t group     = (local_n / 16) * 2 + (local_n & 1);
    return tile_base + group * 8 + (local_n % 16) / 2;
}

template <typename Backend, A8WMode mode> void bench_mmt4d_quantize_a8wx(benchmark::State & state) {
    const int64_t m  = state.range(0);
    const int64_t n  = state.range(1);
    const int64_t k  = state.range(2);
    const int64_t mc = (m + kMb - 1) / kMb;
    const int64_t nc = (n + kNb - 1) / kNb;
    const int64_t kc = (k + kKb - 1) / kKb;

    constexpr bool    uses_x8x4       = mode == A8WMode::A8W4Current;
    constexpr int64_t input_tile_size = uses_x8x4 ? kRhsS4TileBytes : kRhsS8TileBytes;

    constexpr int32_t lhs_zero_point = 5;

    std::vector<int8_t> lhs(mc * kc * kLhsTileBytes, static_cast<int8_t>(lhs_zero_point));
    std::vector<int8_t> rhs(nc * kc * input_tile_size, 0);
    std::vector<int8_t> out(mc * kMb * nc * kNb, 0);

    for (int64_t mi = 0; mi < m; ++mi) {
        for (int64_t ki = 0; ki < k; ++ki) {
            auto * lhs_row    = lhs.data() + ((mi / kMb) * kc + ki / kKb) * kLhsTileBytes + (mi % kMb) * kKb;
            lhs_row[ki % kKb] = static_cast<int8_t>((7 * mi + 3 * ki + 1) % 9 - 4 + lhs_zero_point);
        }
    }

    std::vector<int32_t> cols_sum(nc * kNb, 0);
    for (int64_t ni = 0; ni < n; ++ni) {
        int32_t weight_sum = 0;
        for (int64_t ki = 0; ki < k; ++ki) {
            const int8_t weight = static_cast<int8_t>((5 * ni + 7 * ki + 3) % 16 - 8);
            if constexpr (uses_x8x4) {
                auto * rhs_tile = rhs.data() + ((ni / kNb) * kc + ki / kKb) * input_tile_size;
                store_s4_paired_n(rhs_tile, ni % kNb, ki % kKb, weight);
            } else {
                auto * rhs_row    = rhs.data() + ((ni / kNb) * kc + ki / kKb) * input_tile_size + (ni % kNb) * kKb;
                rhs_row[ki % kKb] = weight;
            }
            weight_sum += weight;
        }
        cols_sum[ni] = -lhs_zero_point * weight_sum;
    }

    std::vector<float> dequant_multiplier(nc * kNb);
    std::vector<float> bias(nc * kNb);
    for (int64_t ni = 0; ni < nc * kNb; ++ni) {
        const float base_dequant_multiplier = 0.03125f * static_cast<float>(ni % 3 + 1);
        const float base_bias               = 0.25f * static_cast<float>(ni % 5 - 2);
        dequant_multiplier[ni] = uses_x8x4 ? base_dequant_multiplier : base_dequant_multiplier * kRequantMultiplier;
        bias[ni]               = uses_x8x4 ? base_bias : base_bias * kRequantMultiplier;
    }

    std::vector<int32_t> paired_cols_sum;
    std::vector<float>   paired_dequant_multiplier;
    std::vector<float>   paired_bias;
    if constexpr (uses_x8x4) {
        paired_cols_sum.resize(cols_sum.size());
        paired_dequant_multiplier.resize(dequant_multiplier.size());
        paired_bias.resize(bias.size());
        for (int64_t ni = 0; ni < nc * kNb; ++ni) {
            const int64_t paired_index              = paired_n_parameter_index(ni);
            paired_cols_sum[paired_index]           = cols_sum[ni];
            paired_dequant_multiplier[paired_index] = dequant_multiplier[ni];
            paired_bias[paired_index]               = bias[ni];
        }
    }

    auto * kernel_cols_sum = uses_x8x4 ? paired_cols_sum.data() : cols_sum.data();
    auto * kernel_scale    = uses_x8x4 ? paired_dequant_multiplier.data() : dequant_multiplier.data();
    auto * kernel_bias     = uses_x8x4 ? paired_bias.data() : bias.data();

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4D.rows_sum                   = nullptr;
    epilogue.parameters.MMT4D.rows_sum_stride_0          = 0;
    epilogue.parameters.MMT4D.rows_sum_stride_1          = 0;
    epilogue.parameters.MMT4D.cols_sum                   = kernel_cols_sum;
    epilogue.parameters.MMT4D.cols_sum_stride_0          = kNb * sizeof(int32_t);
    epilogue.parameters.MMT4D.cols_sum_stride_1          = sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.scale          = kernel_scale;
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = kNb * sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.zero_point     = uses_x8x4 ? 0 : kOutputZeroPoint;
    epilogue.parameters.MMT4DX4.rq_multiplier            = kRequantMultiplier;
    epilogue.parameters.MMT4DX4.output_zero_point        = kOutputZeroPoint;
    epilogue.parameters.AddBias.bias                     = kernel_bias;
    epilogue.parameters.AddBias.bias_stride_0            = kNb * sizeof(float);
    epilogue.parameters.AddBias.bias_stride_1            = sizeof(float);
    epilogue.parameters.MinMaxClip.min_value =
        uses_x8x4 ? -128 : static_cast<int32_t>(kFloatClipMin * kRequantMultiplier) + kOutputZeroPoint;
    epilogue.parameters.MinMaxClip.max_value =
        uses_x8x4 ? 127 : static_cast<int32_t>(kFloatClipMax * kRequantMultiplier) + kOutputZeroPoint;
    epilogue.parameters.MinMaxClip.f_min_value = kFloatClipMin;
    epilogue.parameters.MinMaxClip.f_max_value = kFloatClipMax;

    const std::array<int64_t, 2> lhs_stride = { kc * kLhsTileBytes, kLhsTileBytes };
    const std::array<int64_t, 2> rhs_stride = { kc * input_tile_size, input_tile_size };
    const std::array<int64_t, 2> out_stride = { kMb * nc * kNb, nc * kNb };

    const auto core_info = Backend::GetCoreInfo();
    using Lhs            = mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<16, 16>>;
    using Rhs =
        std::conditional_t<uses_x8x4,
                           mlir::speir::ConstPackedPtr<int4x2_t, mlir::speir::Tile2D<16, 16>, mlir::speir::RowMajor,
                                                       alignof(int4x2_t), mlir::speir::Axis::R>,
                           mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<32, 16>>>;
    using Out       = mlir::speir::PackedPtr<int8_t, mlir::speir::Tile2D<1, 1>>;
    const auto func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(
        core_info.arch_info.value, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    if (!func) {
        state.SkipWithError(uses_x8x4 ? "A8W4 mmt4d_quantize function is not registered" :
                                        "A8W8 mmt4d_quantize function is not registered");
        return;
    }

    const auto invoke = [&]() {
        func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, out.data(), 0, out_stride, m, n, k, 0, 0, &epilogue);
    };

    if constexpr (uses_x8x4) {
        const auto scalar_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(
            ScalarBackend::GetCoreInfo().arch_info.value, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
        if (!scalar_func) {
            state.SkipWithError("scalar A8W4 mmt4d_quantize function is not registered");
            return;
        }
        std::vector<int8_t> reference_out(out.size(), 0);
        scalar_func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, reference_out.data(), 0, out_stride, m, n, k,
                    0, 0, &epilogue);
        invoke();
        if (!std::equal(out.begin(), out.end(), reference_out.begin())) {
            state.SkipWithError("production A8W4 paired-N output does not match scalar reference");
            return;
        }
    }

    invoke();
    benchmark::DoNotOptimize(out.data());

    for (auto _ : state) {
        invoke();
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }

    const double logical_ops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    state.counters["GOPS"] =
        benchmark::Counter(static_cast<double>(state.iterations()) * logical_ops / 1.0e9, benchmark::Counter::kIsRate);
}

template <typename Backend> void bench_mmt4d_quantize_a8w4(benchmark::State & state) {
    bench_mmt4d_quantize_a8wx<Backend, A8WMode::A8W4Current>(state);
}

template <typename Backend> void bench_mmt4d_quantize_a8w8(benchmark::State & state) {
    bench_mmt4d_quantize_a8wx<Backend, A8WMode::A8W8>(state);
}

void mmt4d_quantize_a8w4_a8w8_cases(benchmark::internal::Benchmark * benchmark) {
    benchmark->ArgNames({ "M", "N", "K" });

    // K-loop sweep: M and N stay at one complete block while K crosses cache regimes.
    constexpr std::array<std::array<int64_t, 3>, 13> k_sweep_shapes = {
        {
         { 16, 32, 16 },
         { 16, 32, 32 },
         { 16, 32, 64 },
         { 16, 32, 128 },
         { 16, 32, 256 },
         { 16, 32, 512 },
         { 16, 32, 1024 },
         { 16, 32, 2048 },
         { 16, 32, 4096 },
         { 16, 32, 8192 },
         { 16, 32, 16384 },
         { 16, 32, 32768 },
         { 16, 32, 65536 },
         }
    };
    for (const auto & shape : k_sweep_shapes) {
        benchmark->Args({ shape[0], shape[1], shape[2] });
    }

    // Balanced block counts: M/16 == N/32 == K/16.
    constexpr std::array<std::array<int64_t, 3>, 5> balanced_shapes = {
        {
         { 32, 64, 32 },
         { 64, 128, 64 },
         { 128, 256, 128 },
         { 256, 512, 256 },
         { 512, 1024, 512 },
         }
    };
    for (const auto & shape : balanced_shapes) {
        benchmark->Args({ shape[0], shape[1], shape[2] });
    }
}

}  // namespace

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_a8w4, ScalarBackend)->Apply(mmt4d_quantize_a8w4_a8w8_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_a8w8, ScalarBackend)->Apply(mmt4d_quantize_a8w4_a8w8_cases)->UseRealTime();
#endif

#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_a8w4, Ime2Backend)->Apply(mmt4d_quantize_a8w4_a8w8_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_a8w8, Ime2Backend)->Apply(mmt4d_quantize_a8w4_a8w8_cases)->UseRealTime();
#endif
