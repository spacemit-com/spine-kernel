// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

#include <chrono>

static const std::vector<std::string> bench_reduce_arg_names     = { "out_size" };
static const std::vector<std::string> bench_arg_reduce_arg_names = { "in_size" };

template <typename Backend, typename in_type, mlir::speir::spekernel::spe_reduce_op op>
void bench_reduce(benchmark::State & state) {
    int64_t in_offset = 0, in_stride_0, out_offset = 0, out_stride_0, insize;
    insize          = state.range(0);
    int64_t outsize = 1;
    if (op == mlir::speir::spekernel::spe_reduce_op::ReduceMinMax) {
        outsize = 2;
    }
    in_stride_0  = sizeof(in_type);
    out_stride_0 = in_stride_0;
    benchmark::DoNotOptimize(insize);

    std::vector<in_type> in_tensor_values(insize);
    std::vector<in_type> out_tensor_values(outsize);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_reduce_function(core_info.arch_info.value, typeid(in_type),
                                                                     typeid(in_type), op);
    self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
              insize);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
                  insize);
    }
    double volume = insize * sizeof(int8_t);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void bench_reduce_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_reduce_arg_names);
    b->Args({ 1 });
    b->Args({ 13 });
    b->Args({ 256 });
    b->Args({ 512 });
    b->Args({ 1024 });
    b->Args({ 1025 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMin)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMinMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceSum)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMean)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();

BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMin)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMinMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceSum)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMean)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMin)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMinMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceSum)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, float, mlir::speir::spekernel::spe_reduce_op::ReduceMean)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();

BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMin)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMinMax)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceSum)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ReduceMean)
    ->Apply(bench_reduce_cases)
    ->UseRealTime();

// ArgReduce benchmark (correctness validation belongs in unit tests)
template <typename Backend, typename in_type, mlir::speir::spekernel::spe_reduce_op op>
void bench_arg_reduce(benchmark::State & state) {
    int64_t in_offset = 0, out_offset = 0;
    int64_t insize       = state.range(0);
    int64_t in_stride_0  = sizeof(in_type);
    int64_t out_stride_0 = sizeof(int64_t);
    benchmark::DoNotOptimize(insize);

    std::vector<in_type> in_tensor_values(insize);
    for (int64_t i = 0; i < insize; ++i) {
        int64_t value       = (i * 37 + 11) % 127 - 63;
        in_tensor_values[i] = static_cast<in_type>(value);
    }
    std::vector<int64_t> out_values(1);

    if (insize > 1) {
        in_type target               = op == mlir::speir::spekernel::spe_reduce_op::ArgMax ? (in_type) 18 : (in_type) -18;
        in_tensor_values[1]          = target;
        in_tensor_values[insize - 1] = target;
    }

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_reduce_function(core_info.arch_info.value, typeid(in_type),
                                                                     typeid(int64_t), op);

    if (self_func == nullptr) {
        state.SkipWithError("Arg reduce function is not available for this backend");
        return;
    }

    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_values.data(), out_offset, out_stride_0, insize);
        benchmark::DoNotOptimize(out_values.data());
    }

    double bytes = static_cast<double>(insize) * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(state.iterations() * bytes / (1024.0 * 1024.0 * 1024.0), benchmark::Counter::kIsRate);
}

static void bench_arg_reduce_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_arg_reduce_arg_names);
    b->Args({ 1 });
    b->Args({ 8 });
    b->Args({ 9 });
    b->Args({ 16 });
    b->Args({ 17 });
    b->Args({ 32 });
    b->Args({ 33 });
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

BENCHMARK_TEMPLATE(bench_arg_reduce, RvvBackend, float, mlir::speir::spekernel::spe_reduce_op::ArgMax)
    ->Apply(bench_arg_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_arg_reduce, RvvBackend, float, mlir::speir::spekernel::spe_reduce_op::ArgMin)
    ->Apply(bench_arg_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_arg_reduce, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ArgMax)
    ->Apply(bench_arg_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_arg_reduce, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_reduce_op::ArgMin)
    ->Apply(bench_arg_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_arg_reduce, RvvBackend, int8_t, mlir::speir::spekernel::spe_reduce_op::ArgMax)
    ->Apply(bench_arg_reduce_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_arg_reduce, RvvBackend, int8_t, mlir::speir::spekernel::spe_reduce_op::ArgMin)
    ->Apply(bench_arg_reduce_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_RVV
