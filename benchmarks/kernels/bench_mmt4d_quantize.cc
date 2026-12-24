// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"
#include "spe_kernel_cxx_v2.h"

static const std::vector<std::string> scalar_mmt4d_quantize_arg_names_tcm = { "M",  "N",  "K",      "MB",
                                                                              "NB", "KB", "AInTCM", "BInTCM" };

template <typename Backend, typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
void bench_mmt4d_quantize_s8s8s8(benchmark::State & state) {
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

    std::vector<int32_t>  cols_sum(nb * nc, 0);
    std::vector<float>    scale(nb * nc, 0);
    std::vector<float>    bias(nb * nc, 0);
    std::vector<lhs_type> lhs_tensor_values(lhs_size, 0);
    std::vector<rhs_type> rhs_tensor_values(rhs_size, 0);
    std::vector<out_type> out_tensor_values(out_size, 0);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MMT4D.cols_sum          = cols_sum.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0 = nb * sizeof(int32_t);
    epilogue.parameters.MMT4D.cols_sum_stride_1 = sizeof(int8_t);

    epilogue.parameters.MMT4D.rows_sum          = nullptr;
    epilogue.parameters.MMT4D.rows_sum_stride_0 = 0;
    epilogue.parameters.MMT4D.rows_sum_stride_1 = 0;

    epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(float);

    epilogue.parameters.AddBias.bias          = bias.data();
    epilogue.parameters.AddBias.bias_stride_0 = nb * sizeof(float);
    epilogue.parameters.AddBias.bias_stride_1 = sizeof(float);

    epilogue.parameters.ReQuantAndDeQuant.zero_point = 0;

    epilogue.parameters.MinMaxClip.min_value = static_cast<int32_t>(mlir::speir::numeric_limits_min<int8_t>());
    epilogue.parameters.MinMaxClip.max_value = static_cast<int32_t>(mlir::speir::numeric_limits_max<int8_t>());

    std::array<int64_t, 2> lhs_stride = { kc * mb * kb * lhs_datawidth, mb * kb * lhs_datawidth };
    std::array<int64_t, 2> rhs_stride = { kc * nb * kb * rhs_datawidth, nb * kb * rhs_datawidth };
    std::array<int64_t, 2> out_stride = { mb * nc * nb * out_datawidth, nc * nb * out_datawidth };

    auto run = [&](void * plhs, void * prhs) {
        auto core_info = Backend::GetCoreInfo();
        using Out      = mlir::speir::PackedPtr<out_type, mlir::speir::Tile2D<1, 1>>;
        mlir::speir::spekernel::spe_mmt4d_quantize_function_def self_func;
        if (mb == 8 && nb == 16 && kb == 8) {
            self_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function_v2<
                mlir::speir::ConstPackedPtr<lhs_type, mlir::speir::Tile2D<8, 8>>,
                mlir::speir::ConstPackedPtr<rhs_type, mlir::speir::Tile2D<16, 8>>, Out>(core_info.arch_info.value,
                                                                                        epilogue_type);
        } else if (mb == 16 && nb == 32 && kb == 16) {
            self_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function_v2<
                mlir::speir::ConstPackedPtr<lhs_type, mlir::speir::Tile2D<16, 16>>,
                mlir::speir::ConstPackedPtr<rhs_type, mlir::speir::Tile2D<32, 16>>, Out>(core_info.arch_info.value,
                                                                                         epilogue_type);
        } else if (mb == 32 && nb == 32 && kb == 16) {
            self_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function_v2<
                mlir::speir::ConstPackedPtr<lhs_type, mlir::speir::Tile2D<32, 16>>,
                mlir::speir::ConstPackedPtr<rhs_type, mlir::speir::Tile2D<32, 16>>, Out>(core_info.arch_info.value,
                                                                                         epilogue_type);
        }
        if (!self_func) {
            state.SkipWithError("mmt4d_quantize function is not registered for this benchmark case");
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

static void bench_mmt4d_quantize_cases1(benchmark::internal::Benchmark * b) {
    b->ArgNames(scalar_mmt4d_quantize_arg_names_tcm);  // M, N, K, mb, nb, kb, AInTCM, BInTCM
    b->Args({ 64, 64, 1024, 8, 16, 8, false, false });
    b->Args({ 16, 64, 1024, 8, 16, 8, true, false });
    b->Args({ 16, 64, 1024, 8, 16, 8, false, true });
    b->Args({ 16, 64, 1024, 8, 16, 8, true, true });
    b->Args({ 784, 512, 128, 8, 16, 8, true, true });   // from resnet50/layer2/layer2.0/conv3/
    b->Args({ 784, 512, 128, 8, 16, 8, true, true });   // from resnet50/layer2/layer2.0/conv3/
    b->Args({ 208, 128, 1152, 8, 16, 8, true, true });  // from resnet50/layer2/layer2.0/conv2
    b->Args({ 1472, 64, 256, 8, 16, 8, true, true });   // from resnet50/layer1/layer1.1/conv1/Conv_token_37
}

static void bench_mmt4d_quantize_cases2(benchmark::internal::Benchmark * b) {
    b->ArgNames(scalar_mmt4d_quantize_arg_names_tcm);  // M, N, K, mb, nb, kb, AInTCM, BInTCM

    b->Args({ 16, 32, 32, 16, 32, 16, false, false });
    b->Args({ 64, 64, 32, 16, 32, 16, false, false });
    b->Args({ 128, 64, 32, 16, 32, 16, false, false });
    b->Args({ 256, 64, 32, 16, 32, 16, false, false });
    b->Args({ 81920, 64, 25, 16, 32, 16, false, false });  // [1,256,320,1]@[64,1,5,5]
    b->Args({ 8, 8, 128, 16, 32, 16, false, false });
    b->Args({ 784, 512, 128, 16, 32, 16, true, true });    // from resnet50/layer2/layer2.0/conv3/
    b->Args({ 208, 128, 1152, 16, 32, 16, true, true });   // from resnet50/layer2/layer2.0/conv2
    b->Args({ 1472, 64, 256, 16, 32, 16, true, true });    // from resnet50/layer1/layer1.1/conv1/Conv_token_37
}

static void bench_mmt4d_quantize_cases3(benchmark::internal::Benchmark * b) {
    b->ArgNames(scalar_mmt4d_quantize_arg_names_tcm);  // M, N, K, mb, nb, kb, AInTCM, BInTCM

    b->Args({ 32, 32, 32, 32, 32, 16, false, false });
    b->Args({ 64, 64, 32, 32, 32, 16, false, false });
    b->Args({ 81920, 64, 25, 32, 32, 16, false, false });  // [1,256,320,1] pad2, k5x5, oc64
    b->Args({ 81920, 64, 25, 32, 32, 16, false, true });   // [1,256,320,1] pad2, k5x5, oc64, B in TCM
    b->Args({ 81920, 64, 25, 32, 32, 16, true, true });    // [1,256,320,1] pad2, k5x5, oc64, TCM
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   ScalarBackend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases1)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   ScalarBackend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases1)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   ScalarBackend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases2)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_IME1)
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   Ime1Backend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases1)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   Ime1Backend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases1)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   Ime1Backend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases2)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME1
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   Ime2Backend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases1)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   Ime2Backend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases3)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_s8s8s8,
                   Ime2Backend,
                   int8_t,
                   int8_t,
                   int8_t,
                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(bench_mmt4d_quantize_cases2)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME2
