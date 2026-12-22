// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> unary_arg_names = { "out_size" };

template <typename Backend, typename in_type, mlir::speir::spekernel::spe_unary_op op>
void bench_unary(benchmark::State & state) {
    int64_t in_offset = 0, in_stride_0, out_offset = 0, out_stride_0, size;

    size = state.range(0);
    benchmark::DoNotOptimize(size);

    in_stride_0  = sizeof(in_type);
    out_stride_0 = in_stride_0;

    std::vector<in_type> in_tensor_values(size);
    std::vector<in_type> out_tensor_values(size);

    mlir::speir::spekernel::spe_unary_config unary_cfg;

    auto core_info = Backend::GetCoreInfo();
    auto self_func =
        mlir::speir::spekernel::get_spe_unary_function(core_info.arch_info.value, typeid(in_type), typeid(in_type), op);
    self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0, size,
              &unary_cfg);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
                  size, &unary_cfg);
    }
    double volume = size * sizeof(int8_t);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void unary_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(unary_arg_names);
    b->Args({ 1 });
    b->Args({ 13 });
    b->Args({ 256 });
    b->Args({ 512 });
    b->Args({ 1024 });
    b->Args({ 1025 });
}

#if defined(BENCH_REGISTER_SCALAR)

BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Relu)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::LeakyRelu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Tanh)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Sigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Clip)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::HardSigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Swish)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::HardSwish)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Elu)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::GeluTanh)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::GeluErf)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Exp)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Sqrt)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Reciprocal)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::RSqrt)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, float, mlir::speir::spekernel::spe_unary_op::Abs)->Apply(unary_cases)->UseRealTime();

BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Relu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::LeakyRelu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Tanh)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Sigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Clip)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::HardSigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Swish)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::HardSwish)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Elu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::GeluTanh)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::GeluErf)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Exp)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Sqrt)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Reciprocal)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::RSqrt)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, ScalarBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Abs)
    ->Apply(unary_cases)
    ->UseRealTime();

#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)

BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Relu)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::LeakyRelu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Tanh)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Sigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Clip)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::HardSigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Swish)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::HardSwish)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Elu)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::GeluTanh)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::GeluErf)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Exp)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Sqrt)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Reciprocal)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::RSqrt)->Apply(unary_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, float, mlir::speir::spekernel::spe_unary_op::Abs)->Apply(unary_cases)->UseRealTime();

BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Relu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::LeakyRelu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Tanh)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Sigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Clip)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::HardSigmoid)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Swish)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::HardSwish)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Elu)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::GeluTanh)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::GeluErf)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Exp)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Sqrt)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Reciprocal)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::RSqrt)
    ->Apply(unary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_unary, RvvBackend, _spe_fp16_, mlir::speir::spekernel::spe_unary_op::Abs)
    ->Apply(unary_cases)
    ->UseRealTime();

#endif // BENCH_REGISTER_RVV
