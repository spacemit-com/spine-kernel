// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> scalar_bench_direct_conv1d_arg_names = { "B",  "M",  "N",  "K",
                                                                               "MB", "NB", "KB", "KW" };

template <typename Backend, typename feature_type, typename weight_type, typename out_type, size_t epilogue_type>
void bench_direct_conv1d_quantize_channel(benchmark::State & state) {
    int64_t b  = state.range(0);
    int64_t m  = state.range(1);
    int64_t n  = state.range(2);
    int64_t k  = state.range(3);
    int64_t mb = state.range(4);
    int64_t nb = state.range(5);
    int64_t kb = state.range(6);
    int64_t kw = state.range(7);

    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(m);
    benchmark::DoNotOptimize(n);
    benchmark::DoNotOptimize(k);
    benchmark::DoNotOptimize(mb);
    benchmark::DoNotOptimize(nb);
    benchmark::DoNotOptimize(kb);
    benchmark::DoNotOptimize(kw);

    int64_t feature_datawidth = static_cast<int64_t>(sizeof(feature_type));
    int64_t weight_datawidth  = static_cast<int64_t>(sizeof(weight_type));
    int64_t out_datawidth     = static_cast<int64_t>(sizeof(out_type));

    int64_t mc       = std::ceil(static_cast<double>(m) / mb);
    int64_t nc       = std::ceil(static_cast<double>(n) / nb);
    int64_t kc       = std::ceil(static_cast<double>(k) / kb);
    int64_t lhs_size = b * mc * mb * kc * kb;
    int64_t rhs_size = nc * nb * kc * kb * kw;
    int64_t out_size = b * mc * mb * nc * nb;

    std::vector<feature_type> feature(lhs_size);
    std::vector<weight_type>  weight(rhs_size);
    std::vector<out_type>     out(out_size);
    std::vector<int32_t>      cols_sum(nc * nb, 0);
    std::vector<float>        scale(nc * nb, 0);
    std::vector<float>        bias(nc * nb, 0);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
    epilogue.parameters.AddBias.bias                     = bias.data();
    epilogue.parameters.AddBias.bias_stride_0            = nb * sizeof(float);
    epilogue.parameters.MinMaxClip.min_value             = 0;
    epilogue.parameters.MinMaxClip.max_value             = 0;

    std::array<int64_t, 3> feature_stride = { static_cast<int64_t>(mc * mb * kc * kb * feature_datawidth),
                                              static_cast<int64_t>(mb * kc * kb * feature_datawidth),
                                              static_cast<int64_t>(kc * kb * feature_datawidth) };
    std::array<int64_t, 2> weight_stride  = { static_cast<int64_t>(kc * kb * kw * nb * weight_datawidth),
                                              static_cast<int64_t>(kw * nb * kb * weight_datawidth) };
    std::array<int64_t, 2> out_stride     = { static_cast<int64_t>(mc * mb * nc * nb * out_datawidth),
                                              static_cast<int64_t>(mb * nc * nb * out_datawidth) };

    auto core_info = Backend::GetCoreInfo();

    auto self_func = mlir::speir::spekernel::get_spe_direct_conv1d_quantize_channel_function(
        core_info.arch_info.value, typeid(feature_type), typeid(weight_type), typeid(out_type), { mb, nb, kb }, kw,
        epilogue_type);
    if (self_func == nullptr) {
        state.SkipWithError("scalar direct_conv1d_quantize_channel kernel is not registered");
        return;
    }

    for (auto _ : state) {
        self_func(feature.data(), 0, feature_stride, weight.data(), 0, weight_stride, out.data(), 0, out_stride, b, m,
                  n, k, 0, 0, &epilogue);
    }
    double gops = b * m * n * k * kw * 2;
    state.counters["GOPS"] =
        benchmark::Counter(uint64_t(state.iterations()) * gops / 1e09, benchmark::Counter::kIsRate);
}

static void scalar_direct_conv1d_quantize_channel_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(scalar_bench_direct_conv1d_arg_names);
    b->Args({ 1, 16, 32, 256, 16, 32, 16, 3 });
    b->Args({ 1, 32, 64, 128, 16, 32, 16, 3 });
    b->Args({ 4, 16, 32, 256, 16, 32, 16, 3 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_direct_conv1d_quantize_channel, ScalarBackend, int8_t, int8_t, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(scalar_direct_conv1d_quantize_channel_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_direct_conv1d_quantize_channel, Ime2Backend, int8_t, int8_t, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(scalar_direct_conv1d_quantize_channel_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME2
