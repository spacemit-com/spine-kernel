// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

template <typename Backend, typename data_type> void bench_binary_2d_prelu(benchmark::State & state) {
    const int64_t n = state.range(0);
    const int64_t c = state.range(1);

    const std::array<int64_t, 2> lhs_stride = { c * sizeof(data_type), sizeof(data_type) };
    const std::array<int64_t, 1> rhs_stride = { sizeof(data_type) };
    const std::array<int64_t, 2> out_stride = { c * sizeof(data_type), sizeof(data_type) };

    std::vector<data_type> lhs_values(n * c);
    std::vector<data_type> rhs_values(c);
    std::vector<data_type> out_values(n * c);

    auto core_info = Backend::GetCoreInfo();
    auto func      = mlir::speir::spekernel::get_spe_binary_2d_function(core_info.arch_info.value, typeid(data_type),
                                                                        typeid(data_type), typeid(data_type),
                                                                        mlir::speir::spekernel::spe_binary_op::PReLU);
    if (func == nullptr) {
        state.SkipWithError("binary_2d PReLU is unavailable");
        return;
    }

    func(lhs_values.data(), 0, lhs_stride, rhs_values.data(), 0, rhs_stride, out_values.data(), 0, out_stride, n, c);
    for (auto _ : state) {
        func(lhs_values.data(), 0, lhs_stride, rhs_values.data(), 0, rhs_stride, out_values.data(), 0, out_stride, n,
             c);
        benchmark::DoNotOptimize(out_values.data());
    }

    const double bytes = static_cast<double>((2 * n * c + c) * sizeof(data_type));
    state.counters["GBS"] =
        benchmark::Counter(static_cast<double>(state.iterations()) * bytes / 1e9, benchmark::Counter::kIsRate);
}

static void binary_2d_prelu_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames({ "n", "c" });
    for (int64_t n : { 1, 8, 32, 64 }) {
        for (int64_t c : { 1, 16, 64, 256, 1024 }) {
            b->Args({ n, c });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_binary_2d_prelu, ScalarBackend, float)->Apply(binary_2d_prelu_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_2d_prelu, ScalarBackend, _spe_fp16_)->Apply(binary_2d_prelu_cases)->UseRealTime();
#endif

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_binary_2d_prelu, RvvBackend, float)->Apply(binary_2d_prelu_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_binary_2d_prelu, RvvBackend, _spe_fp16_)->Apply(binary_2d_prelu_cases)->UseRealTime();
#endif
