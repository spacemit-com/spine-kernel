// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> binary_quantize_arg_names = { "lhs_size", "rhs_size" };

template <typename Backend, typename data_type, mlir::speir::spekernel::spe_binary_op op>
void bench_binary_quantize(benchmark::State & state) {
    int64_t lhs_offset = 0, lhs_stride_0, rhs_offset = 0, rhs_stride_0, out_offset = 0, out_stride_0, lhs_size,
            rhs_size, out_size;
    float     lhs_scale = 0.125f, rhs_scale = 0.03125f, out_scale = 0.0625f;
    data_type lhs_zero_point = 1, rhs_zero_point = 3, out_zero_point = 5;
    lhs_stride_0 = sizeof(data_type);
    rhs_stride_0 = sizeof(data_type);
    out_stride_0 = sizeof(data_type);

    lhs_size = state.range(0);
    rhs_size = state.range(1);
    out_size = lhs_size;
    if (lhs_size == 1) {
        out_size = rhs_size;
    }

    benchmark::DoNotOptimize(lhs_size);
    benchmark::DoNotOptimize(rhs_size);
    benchmark::DoNotOptimize(out_size);

    std::vector<data_type> lhs_tensor_values(lhs_size);
    std::vector<data_type> rhs_tensor_values(rhs_size);
    std::vector<data_type> out_tensor_values(out_size);
    if constexpr (op == mlir::speir::spekernel::spe_binary_op::PReLU) {
        for (int64_t i = 0; i < lhs_size; ++i) {
            lhs_tensor_values[i] = static_cast<data_type>(lhs_zero_point + (i % 2 == 0 ? -32 : 31));
        }
        for (int64_t i = 0; i < rhs_size; ++i) {
            rhs_tensor_values[i] = static_cast<data_type>(rhs_zero_point + 8);
        }
    }

    auto core_info = Backend::GetCoreInfo();
    if (rhs_size == 1) {
        auto self_func = mlir::speir::spekernel::get_spe_binary_quantize_function(
            core_info.arch_info.value, typeid(data_type), typeid(data_type), typeid(data_type), op, true);
        self_func(lhs_tensor_values.data(), lhs_offset, sizeof(data_type), rhs_tensor_values.data(), rhs_offset,
                  sizeof(data_type), out_tensor_values.data(), out_offset, sizeof(data_type), lhs_size, rhs_size,
                  out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
        for (auto _ : state) {
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(data_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(data_type), out_tensor_values.data(), out_offset, sizeof(data_type), lhs_size, rhs_size,
                      out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
        }
    } else if (rhs_size == lhs_size) {
        auto self_func = mlir::speir::spekernel::get_spe_binary_quantize_function(
            core_info.arch_info.value, typeid(data_type), typeid(data_type), typeid(data_type), op, false);
        self_func(lhs_tensor_values.data(), lhs_offset, sizeof(data_type), rhs_tensor_values.data(), rhs_offset,
                  sizeof(data_type), out_tensor_values.data(), out_offset, sizeof(data_type), lhs_size, rhs_size,
                  out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
        for (auto _ : state) {
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(data_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(data_type), out_tensor_values.data(), out_offset, sizeof(data_type), lhs_size, rhs_size,
                      out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
        }
    } else {
        return;
    }

    double volume = out_size * sizeof(data_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void binary_quantize_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(binary_quantize_arg_names);
    b->Args({ 256, 1 });
    b->Args({ 256, 256 });
    b->Args({ 257, 1 });
    b->Args({ 257, 257 });
    b->Args({ 1024, 1 });
    b->Args({ 1024, 1024 });
    b->Args({ 8192, 1 });
    b->Args({ 8192, 8192 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_binary_quantize, ScalarBackend, int8_t, mlir::speir::spekernel::spe_binary_op::ADD)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, ScalarBackend, int8_t, mlir::speir::spekernel::spe_binary_op::MUL)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, ScalarBackend, uint8_t, mlir::speir::spekernel::spe_binary_op::ADD)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, ScalarBackend, uint8_t, mlir::speir::spekernel::spe_binary_op::MUL)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, ScalarBackend, int8_t, mlir::speir::spekernel::spe_binary_op::PReLU)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_binary_quantize, RvvBackend, int8_t, mlir::speir::spekernel::spe_binary_op::ADD)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, RvvBackend, int8_t, mlir::speir::spekernel::spe_binary_op::MUL)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, RvvBackend, uint8_t, mlir::speir::spekernel::spe_binary_op::ADD)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, RvvBackend, uint8_t, mlir::speir::spekernel::spe_binary_op::MUL)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_quantize, RvvBackend, int8_t, mlir::speir::spekernel::spe_binary_op::PReLU)
    ->Apply(binary_quantize_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_RVV
