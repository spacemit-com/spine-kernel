// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"
#include "spe_kernel_cxx_v2.h"

static const std::vector<std::string> scalar_mmt4d_arg_names_tcm = {
    "M", "N", "K", "MB", "NB", "KB", "AInTCM", "BInTCM"
};

template <typename Backend, typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
void bench_mmt4d(benchmark::State & state) {
    int64_t M      = state.range(0);
    int64_t N      = state.range(1);
    int64_t K      = state.range(2);
    int64_t mb     = state.range(3);
    int64_t nb     = state.range(4);
    int64_t kb     = state.range(5);
    bool    AInTCM = state.range(6);
    bool    BInTCM = state.range(7);

    benchmark::DoNotOptimize(M);
    benchmark::DoNotOptimize(N);
    benchmark::DoNotOptimize(K);
    benchmark::DoNotOptimize(mb);
    benchmark::DoNotOptimize(nb);
    benchmark::DoNotOptimize(kb);
    benchmark::DoNotOptimize(AInTCM);
    benchmark::DoNotOptimize(BInTCM);

    int64_t lhs_datawidth = static_cast<int64_t>(sizeof(lhs_type));
    int64_t rhs_datawidth = static_cast<int64_t>(sizeof(rhs_type));
    int64_t out_datawidth = static_cast<int64_t>(sizeof(out_type));

    int64_t kc       = std::ceil(static_cast<double>(K) / kb);
    int64_t mc       = std::ceil(static_cast<double>(M) / mb);
    int64_t nc       = std::ceil(static_cast<double>(N) / nb);
    int64_t lhs_size = mc * mb * kc * kb;
    int64_t rhs_size = nc * nb * kc * kb;
    int64_t out_size = mc * mb * nc * nb;

    std::vector<lhs_type> lhs_tensor_values(lhs_size);
    std::vector<rhs_type> rhs_tensor_values(rhs_size);
    std::vector<out_type> out_tensor_values(out_size);

    using Bias = mlir::speir::spekernel::EpilogueBiasType<epilogue_type>;
    std::vector<Bias>                                    bias(nc * nb);
    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.AddBias.bias           = reinterpret_cast<float *>(bias.data());
    epilogue.parameters.AddBias.bias_stride_0  = nb * sizeof(Bias);
    epilogue.parameters.AddBias.bias_stride_1  = sizeof(Bias);
    epilogue.parameters.MinMaxClip.f_min_value = mlir::speir::numeric_limits_min<out_type>();
    epilogue.parameters.MinMaxClip.f_max_value = mlir::speir::numeric_limits_max<out_type>();

    std::array<int64_t, 2> lhs_stride = { kc * mb * kb * lhs_datawidth, mb * kb * lhs_datawidth };
    std::array<int64_t, 2> rhs_stride = { kc * nb * kb * rhs_datawidth, nb * kb * rhs_datawidth };
    std::array<int64_t, 2> out_stride = { mb * nc * nb * out_datawidth, nc * nb * out_datawidth };

    auto run = [&](void * plhs, void * prhs) {
        using Lhs      = mlir::speir::ConstPackedPtr<_spe_fp16_, mlir::speir::Tile2D<16, 8>>;
        using Rhs      = mlir::speir::ConstPackedPtr<_spe_fp16_, mlir::speir::Tile2D<32, 8>>;
        using Out      = mlir::speir::PackedPtr<_spe_fp16_, mlir::speir::Tile2D<1, 1>>;
        auto core_info = Backend::GetCoreInfo();
        auto self_func = (mb == 16 && nb == 32 && kb == 8) ?
                             mlir::speir::spekernel::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(core_info.arch_info.value,
                                                                                              epilogue_type) :
                             mlir::speir::spekernel::spe_mmt4d_function_def{};
        if (!self_func) {
            state.SkipWithError("mmt4d_f16f16 function is not registered for this benchmark case");
            return;
        }
        self_func(plhs, 0, lhs_stride, prhs, 0, rhs_stride, out_tensor_values.data(), 0, out_stride, M, N, K, 0, 0,
                  &epilogue);
        for (auto _ : state) {
            self_func(plhs, 0, lhs_stride, prhs, 0, rhs_stride, out_tensor_values.data(), 0, out_stride, M, N, K, 0, 0,
                      &epilogue);
        }
    };
    run_with_bench_inputs(state, { lhs_tensor_values, AInTCM }, { rhs_tensor_values, BInTCM }, run);
    double gops = M * N * K * 2;
    state.counters["GOPS"] =
        benchmark::Counter(uint64_t(state.iterations()) * gops / 1e09, benchmark::Counter::kIsRate);
}

static void scalar_mmt4d_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(scalar_mmt4d_arg_names_tcm);             // M, N, K, mb, nb, kb, AInTCM, BInTCM
    b->Args({ 8, 8, 128, 16, 32, 8, false, false });
    b->Args({ 784, 512, 128, 16, 32, 8, true, true });   // from resnet50/layer2/layer2.0/conv3/
    b->Args({ 208, 128, 1152, 16, 32, 8, true, true });  // from resnet50/layer2/layer2.0/conv2
    b->Args({ 1472, 64, 256, 16, 32, 8, true, true });   // from resnet50/layer1/layer1.1/conv1/Conv_token_37
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_mmt4d, ScalarBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
    ->Apply(scalar_mmt4d_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d, ScalarBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)
    ->Apply(scalar_mmt4d_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_mmt4d, Ime2Backend, _spe_fp16_, _spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
    ->Apply(scalar_mmt4d_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d, Ime2Backend, _spe_fp16_, _spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)
    ->Apply(scalar_mmt4d_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME2
