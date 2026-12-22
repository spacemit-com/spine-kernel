// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> unary_2d_arg_names = { "N", "C" };

template <typename Backend, typename in_type, typename out_type, mlir::speir::spekernel::spe_unary_op op>
void bench_unary_2d_quantize(benchmark::State & state) {
    int64_t n = state.range(0);
    int64_t c = state.range(1);

    float in_scale  = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 2, 1))[0];
    float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 2, 1))[0];

    in_type in_zero_point  = std::move(generateRandomNumbers((in_type) -3, (in_type) 3, 1))[0];
    in_type out_zero_point = std::move(generateRandomNumbers((in_type) -2, (in_type) 2, 1))[0];

    // Generate per-channel alpha for PReLU
    std::vector<float> alpha_values(c);
    for (int64_t i = 0; i < c; ++i) {
        alpha_values[i] = generateRandomNumbers((float) 0.0, (float) 0.3, 1)[0];
    }

    // Setup PReLU config
    mlir::speir::spekernel::spe_unary_config unary_cfg;
    unary_cfg.op                              = mlir::speir::spekernel::spe_unary_op::PReLU;
    unary_cfg.parameters.PReLU.alpha          = alpha_values.data();
    unary_cfg.parameters.PReLU.channel_offset = 0;

    // Generate input/output tensors
    std::vector<in_type>  in_tensor(n * c);
    std::vector<out_type> out_tensor(n * c);

    // Setup strides (dense layout)
    std::array<int64_t, 2> in_strides  = { c * sizeof(in_type), sizeof(in_type) };
    std::array<int64_t, 2> out_strides = { c * sizeof(out_type), sizeof(out_type) };

    auto core_info = Backend::GetCoreInfo();

    auto self_func = mlir::speir::spekernel::get_spe_unary_2d_quantize_function(core_info.arch_info.value,
                                                                                typeid(in_type), typeid(out_type), op);

    // Skip if function not available
    if (self_func == nullptr) {
        state.SkipWithError("Function not available for this configuration");
        return;
    }

    // Warmup
    self_func(in_tensor.data(), 0, in_strides, out_tensor.data(), 0, out_strides, n, c, &unary_cfg, in_scale,
              in_zero_point, out_scale, out_zero_point);

    for (auto _ : state) {
        self_func(in_tensor.data(), 0, in_strides, out_tensor.data(), 0, out_strides, n, c, &unary_cfg, in_scale,
                  in_zero_point, out_scale, out_zero_point);
    }

    double volume = n * c * sizeof(out_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void unary_2d_quantize_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(unary_2d_arg_names);
    // Small cases
    b->Args({ 1, 1 });
    b->Args({ 1, 8 });
    b->Args({ 1, 16 });
    b->Args({ 1, 32 });
    b->Args({ 1, 64 });
    b->Args({ 1, 128 });
    // Medium cases
    b->Args({ 4, 8 });
    b->Args({ 4, 16 });
    b->Args({ 4, 32 });
    b->Args({ 8, 16 });
    b->Args({ 8, 32 });
    b->Args({ 16, 16 });
    b->Args({ 16, 32 });
    b->Args({ 32, 32 });
    // Larger cases
    b->Args({ 64, 64 });
    b->Args({ 128, 128 });
    b->Args({ 256, 256 });
    b->Args({ 1024, 128 });
    b->Args({ 1024, 1024 });
    b->Args({ 8192, 128 });
    b->Args({ 8192, 8192 });
}

// PReLU benchmarks for int8_t -> int8_t

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_unary_2d_quantize, ScalarBackend, int8_t, int8_t, mlir::speir::spekernel::spe_unary_op::PReLU)
    ->Apply(unary_2d_quantize_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_unary_2d_quantize, RvvBackend, int8_t, int8_t, mlir::speir::spekernel::spe_unary_op::PReLU)
    ->Apply(unary_2d_quantize_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_RVV
