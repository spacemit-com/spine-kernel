// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"
#include <type_traits>

static const std::vector<std::string> unary_quantize_arg_names = { "out_size" };

template <typename Backend,
          typename in_type,
          mlir::speir::spekernel::spe_unary_op op,
          int64_t precision_mode = 0>
void bench_unary_quantize(benchmark::State & state) {
    int64_t in_offset = 0, in_stride_0, out_offset = 0, out_stride_0, size;
    float   in_scale  = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
    float   out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

    in_type in_zero_point  = 0;
    in_type out_zero_point = 0;

    size = state.range(0);
    benchmark::DoNotOptimize(size);

    in_stride_0  = sizeof(in_type);
    out_stride_0 = in_stride_0;

    std::vector<in_type> in_tensor_values(size);
    std::vector<in_type> out_tensor_values(size);
    for (int64_t i = 0; i < size; ++i) {
        if constexpr (std::is_signed_v<in_type>) {
            in_tensor_values[i] = static_cast<in_type>((i % 256) - 128);
        } else {
            in_tensor_values[i] = static_cast<in_type>(i % 256);
        }
    }

    mlir::speir::spekernel::spe_unary_config unary_cfg = {};
    unary_cfg.precision_mode = precision_mode;
    unary_cfg.parameters.Swish.alpha = 1.0f;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_unary_quantize_function(core_info.arch_info.value, typeid(in_type),
                                                                             typeid(in_type), op);
    self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0, size,
              &unary_cfg, in_scale, in_zero_point, out_scale, out_zero_point);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
                  size, &unary_cfg, in_scale, in_zero_point, out_scale, out_zero_point);
    }
    double volume = size * sizeof(int8_t);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void unary_quantize_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(unary_quantize_arg_names);
    b->Args({ 1 });
    b->Args({ 13 });
    b->Args({ 64 });
    b->Args({ 128 });
    b->Args({ 256 });
    b->Args({ 512 });
    b->Args({ 1024 });
    b->Args({ 1025 });
    b->Args({ 2048 });
    b->Args({ 4096 });
    b->Args({ 8192 });
    b->Args({ 16384 });
    b->Args({ 32768 });
    b->Args({ 65536 });
}

#define REGISTER_UNARY_QUANTIZE(BACKEND, TYPE)                                                               \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::Relu)               \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::LeakyRelu)          \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::Tanh)               \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::Sigmoid)            \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::Clip)               \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::HardSigmoid)        \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::Swish)              \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::HardSwish)          \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::Elu)                \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::GeluTanh)           \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();                                                                                     \
    BENCHMARK_TEMPLATE(bench_unary_quantize, BACKEND, TYPE, mlir::speir::spekernel::spe_unary_op::GeluErf)            \
        ->Apply(unary_quantize_cases)                                                                        \
        ->UseRealTime();

#if defined(BENCH_REGISTER_SCALAR)
REGISTER_UNARY_QUANTIZE(ScalarBackend, int8_t)
REGISTER_UNARY_QUANTIZE(ScalarBackend, uint8_t)
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
REGISTER_UNARY_QUANTIZE(RvvBackend, int8_t)
REGISTER_UNARY_QUANTIZE(RvvBackend, uint8_t)
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 0)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm0")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 1)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm1")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 2)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm2")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 20)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm20_pm2_one_gather_interp")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 21)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm21_pm2_no_gather_interp")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 22)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm22_pm2_one_gather_store")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 23)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm23_pm2_left_only")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary_quantize, RvvBackend, int8_t,
                   mlir::speir::spekernel::spe_unary_op::Swish, 10)
    ->Name("bench_unary_quantize/Rvv_s8s8_swish_pm10_pm1_no_gather")
    ->Apply(unary_quantize_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_RVV
