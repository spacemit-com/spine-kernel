// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

static const std::vector<std::string> bench_direct_conv2d_quantize_channel_x8x8_arg_names = { "B",  "H",  "M",     "N",
                                                                                              "K",  "MB", "NB",    "KB",
                                                                                              "KH", "KW", "STRIDE" };

template <typename Backend> void bench_direct_conv2d_quantize_channel_x8x8_k5s1d1(benchmark::State & state) {
    const int64_t b      = state.range(0);
    const int64_t h      = state.range(1);
    const int64_t m      = state.range(2);
    const int64_t n      = state.range(3);
    const int64_t k      = state.range(4);
    const int64_t mb     = state.range(5);
    const int64_t nb     = state.range(6);
    const int64_t kb     = state.range(7);
    const int64_t kh     = state.range(8);
    const int64_t kw     = state.range(9);
    const int64_t stride = state.range(10);

    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(h);
    benchmark::DoNotOptimize(m);
    benchmark::DoNotOptimize(n);
    benchmark::DoNotOptimize(k);
    benchmark::DoNotOptimize(mb);
    benchmark::DoNotOptimize(nb);
    benchmark::DoNotOptimize(kb);
    benchmark::DoNotOptimize(kh);
    benchmark::DoNotOptimize(kw);
    benchmark::DoNotOptimize(stride);

    const int64_t mc       = std::ceil(static_cast<double>(m) / mb);
    const int64_t nc       = std::ceil(static_cast<double>(n) / nb);
    const int64_t kc       = std::ceil(static_cast<double>(k) / kb);
    const int64_t input_h  = h * stride + kh - 1;
    const int64_t input_mc = std::ceil(static_cast<double>(m * stride + kw - 1) / mb);

    const int64_t feature_batch_stride = input_h * input_mc * mb * kc * kb;
    const int64_t oc_stride            = kc * kb * kh * kw;
    const int64_t output_batch_stride  = h * m * n;

    std::vector<int8_t> feature =
        generateRandomNumbers<int8_t>(static_cast<int8_t>(-8), static_cast<int8_t>(8), b * feature_batch_stride);
    std::vector<int8_t> weight =
        generateRandomNumbers<int8_t>(static_cast<int8_t>(-8), static_cast<int8_t>(8), nc * nb * oc_stride);
    std::vector<int8_t> out(b * output_batch_stride, 0);

    std::array<int64_t, 4> feature_stride = { feature_batch_stride, input_mc * mb * kc * kb, kc * kb * mb, mb * kb };
    std::array<int64_t, 4> weight_stride  = { kb * kc * kh * kw * nb, kh * kw * nb * kb, kw * nb * kb, nb * kb };
    std::array<int64_t, 3> out_stride     = { h * m * n, m * n, n };

    for (int64_t bi = 0; bi < b; ++bi) {
        for (int64_t ih = 0; ih < input_h; ++ih) {
            for (int64_t mci = 0; mci < input_mc; ++mci) {
                for (int64_t kci = 0; kci < kc; ++kci) {
                    for (int64_t mi = 0; mi < mb; ++mi) {
                        for (int64_t ki = 0; ki < kb; ++ki) {
                            if (kci * kb + ki >= k) {
                                feature[bi * feature_batch_stride + ih * input_mc * mb * kc * kb + mci * kc * kb * mb +
                                        kci * mb * kb + mi * kb + ki] = 0;
                            }
                        }
                    }
                }
            }
        }
    }
    for (int64_t nci_idx = 0; nci_idx < nc; ++nci_idx) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t khi = 0; khi < kh; ++khi) {
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    for (int64_t ni = 0; ni < nb; ++ni) {
                        for (int64_t ki = 0; ki < kb; ++ki) {
                            if (kci * kb + ki >= k) {
                                weight[nci_idx * nb * oc_stride + (((kci * kh + khi) * kw + kwi) * nb * kb) + ni * kb +
                                       ki] = 0;
                            }
                        }
                    }
                }
            }
        }
    }

    std::vector<int32_t> cols_sum(nc * nb, 0);
    std::vector<float>   scale(nc * nb, 0.03125f);
    std::vector<float>   bias(nc * nb, 1.0f);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.zero_point     = 8;
    epilogue.parameters.AddBias.bias                     = bias.data();
    epilogue.parameters.AddBias.bias_stride_0            = nb * sizeof(float);
    epilogue.parameters.MinMaxClip.min_value = static_cast<int32_t>(mlir::speir::numeric_limits_min<int8_t>());
    epilogue.parameters.MinMaxClip.max_value = static_cast<int32_t>(mlir::speir::numeric_limits_max<int8_t>());

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_direct_conv2d_quantize_function_v2<
        mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<16, 16>>,
        mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<32, 16>>,
        mlir::speir::PackedPtr<int8_t, mlir::speir::Tile2D<1, 1>>>(core_info.arch_info.value, 1, { 5, 5 }, { 1, 1 },
                                                                   { 1, 1 }, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    if (!self_func) {
        state.SkipWithError("direct_conv2d_quantize_channel x8x8 k5s1d1 function not found");
        return;
    }

    self_func(feature.data(), 0, feature_stride, weight.data(), 0, weight_stride, out.data(), 0, out_stride, b, h, m, n,
              k, 0, 0, &epilogue);
    for (auto _ : state) {
        self_func(feature.data(), 0, feature_stride, weight.data(), 0, weight_stride, out.data(), 0, out_stride, b, h,
                  m, n, k, 0, 0, &epilogue);
        benchmark::DoNotOptimize(out.data());
    }

    const double ops = static_cast<double>(b) * h * m * n * (k * kh * kw) * 2.0;
    state.counters["GOPS"] =
        benchmark::Counter(static_cast<double>(state.iterations()) * ops / 1e9, benchmark::Counter::kIsRate);
}

static void bench_direct_conv2d_quantize_channel_x8x8_k5s1d1_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_direct_conv2d_quantize_channel_x8x8_arg_names);
    b->Args({ 1, 1, 16, 32, 1, 16, 32, 16, 5, 5, 1 });
    b->Args({ 1, 7, 16, 32, 1, 16, 32, 16, 5, 5, 1 });
    b->Args({ 1, 7, 32, 64, 1, 16, 32, 16, 5, 5, 1 });
    b->Args({ 1, 256, 320, 64, 1, 16, 32, 16, 5, 5, 1 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_direct_conv2d_quantize_channel_x8x8_k5s1d1, ScalarBackend)
    ->Apply(bench_direct_conv2d_quantize_channel_x8x8_k5s1d1_cases)
    ->UseRealTime();
#endif

#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_direct_conv2d_quantize_channel_x8x8_k5s1d1, Ime2Backend)
    ->Apply(bench_direct_conv2d_quantize_channel_x8x8_k5s1d1_cases)
    ->UseRealTime();
#endif
