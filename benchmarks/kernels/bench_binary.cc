// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> binary_arg_names = { "lhs_size", "rhs_size" };

template <typename Backend, typename lhs_type, typename rhs_type, typename out_type,
          mlir::speir::spekernel::spe_binary_op op>
void bench_binary(benchmark::State & state) {
    int64_t lhs_offset = 0, lhs_stride_0, rhs_offset = 0, rhs_stride_0, out_offset = 0, out_stride_0, lhs_size,
            rhs_size, out_size;
    lhs_stride_0 = sizeof(lhs_type);
    rhs_stride_0 = sizeof(rhs_type);
    out_stride_0 = sizeof(out_type);

    if constexpr (std::is_same_v<Backend, RvvBackend>) {
        // RVV uses (out_size, whoisScalar) encoding to test both lhs-broadcast and rhs-broadcast
        volatile bool    IsScalar    = false;
        volatile int64_t whoisScalar = 0;
        out_size                     = state.range(0);
        whoisScalar                  = state.range(1);
        if (whoisScalar == 2) {
            rhs_size = 1;
            lhs_size = out_size;
            IsScalar = true;
        } else if (whoisScalar == 1) {
            lhs_size = 1;
            rhs_size = out_size;
            IsScalar = true;
        } else {
            lhs_size = out_size;
            rhs_size = out_size;
        }
    } else {
        // Scalar and other backends use (lhs_size, rhs_size) encoding
        lhs_size = state.range(0);
        rhs_size = state.range(1);
        out_size = lhs_size;
        if (lhs_size == 1) {
            out_size = rhs_size;
        }
    }

    benchmark::DoNotOptimize(lhs_size);
    benchmark::DoNotOptimize(rhs_size);
    benchmark::DoNotOptimize(out_size);

    std::vector<lhs_type> lhs_tensor_values(lhs_size);
    std::vector<rhs_type> rhs_tensor_values(rhs_size);
    std::vector<out_type> out_tensor_values(out_size);

    auto core_info = Backend::GetCoreInfo();
    if (rhs_size == 1 || lhs_size == 1) {
        auto self_func = mlir::speir::spekernel::get_spe_binary_function(
            core_info.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, true);
        self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                  sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size, out_size);
        for (auto _ : state) {
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                      out_size);
        }
    } else if (rhs_size == lhs_size) {
        auto self_func = mlir::speir::spekernel::get_spe_binary_function(
            core_info.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, false);
        self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                  sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size, out_size);
        for (auto _ : state) {
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                      out_size);
        }
    } else {
        return;
    }

    double volume = out_size * sizeof(int8_t);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void binary_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(binary_arg_names);
    b->Args({ 256, 1 });
    b->Args({ 256, 256 });
    b->Args({ 1024, 1 });
    b->Args({ 1024, 1024 });
    b->Args({ 8192, 1 });
    b->Args({ 8192, 8192 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::ADD)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::SUB)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::MUL)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::DIV)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::MUL_ADD)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::POW)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::PReLU)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, ScalarBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::PReLU)
    ->Apply(binary_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::ADD)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::SUB)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::MUL)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::DIV)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::MUL_ADD)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::POW)
    ->Apply(binary_cases)
    ->UseRealTime();

BENCHMARK_TEMPLATE(bench_binary, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::ADD)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::SUB)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::MUL)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::DIV)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::MUL_ADD)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::POW)
    ->Apply(binary_cases)
    ->UseRealTime();

BENCHMARK_TEMPLATE(bench_binary, RvvBackend, float, float, float, mlir::speir::spekernel::spe_binary_op::PReLU)
    ->Apply(binary_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, mlir::speir::spekernel::spe_binary_op::PReLU)
    ->Apply(binary_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_RVV
