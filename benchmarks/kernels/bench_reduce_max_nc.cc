// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> reduce_max_nc_arg_names = { "c", "n" };

template <typename Backend, typename in_type> void bench_reduce_max_nc(benchmark::State & state) {
    const int64_t c = state.range(0);
    const int64_t n = state.range(1);

    std::array<int64_t, 2> in_stride  = { c * static_cast<int64_t>(sizeof(in_type)),
                                          static_cast<int64_t>(sizeof(in_type)) };
    std::array<int64_t, 2> out_stride = { static_cast<int64_t>(sizeof(in_type)),
                                          static_cast<int64_t>(sizeof(in_type)) };

    std::vector<in_type> in_tensor_values(c * n);
    std::vector<in_type> out_tensor_values(n);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_reduce_max_nc_function(core_info.arch_info.value, typeid(in_type),
                                                                            typeid(in_type), EPILOGUE_TYPE_NONE);
    self_func(in_tensor_values.data(), 0, in_stride, out_tensor_values.data(), 0, out_stride, c, n, 0, nullptr);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), 0, in_stride, out_tensor_values.data(), 0, out_stride, c, n, 0, nullptr);
    }
    double volume = c * n * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void reduce_max_nc_scalar_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 16, 17, 21, 32, 33, 53, 64, 128, 1024 };
    const std::vector<int64_t> TEST_DATA_REDUCE_ELEMENTS_RANGE = { 8, 9, 16, 17, 32, 33, 128, 256, 1024, 2048 };
    b->ArgNames(reduce_max_nc_arg_names);
    for (size_t ii = 0; ii < TEST_DATA_REDUCE_CHANNELS_RANGE.size(); ii++) {
        for (size_t jj = 0; jj < TEST_DATA_REDUCE_ELEMENTS_RANGE.size(); jj++) {
            b->Args({ TEST_DATA_REDUCE_CHANNELS_RANGE[ii], TEST_DATA_REDUCE_ELEMENTS_RANGE[jj] });
        }
    }
}

static void reduce_max_nc_rvv_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 1,  2,  4,  8,  16, 17,  21,  32,
                                                                   33, 53, 63, 64, 65, 128, 256, 1024 };
    const std::vector<int64_t> TEST_DATA_REDUCE_ELEMENTS_RANGE = {
        1, 2, 4, 8, 9, 16, 17, 32, 33, 128, 256, 1024, 2048
    };
    b->ArgNames(reduce_max_nc_arg_names);
    for (size_t ii = 0; ii < TEST_DATA_REDUCE_CHANNELS_RANGE.size(); ii++) {
        for (size_t jj = 0; jj < TEST_DATA_REDUCE_ELEMENTS_RANGE.size(); jj++) {
            b->Args({ TEST_DATA_REDUCE_CHANNELS_RANGE[ii], TEST_DATA_REDUCE_ELEMENTS_RANGE[jj] });
        }
    }
    const std::vector<int64_t> LARGE_N_RANGE = { 2048, 4096, 8192 };
    for (auto N : LARGE_N_RANGE) {
        b->Args({ 16, N });
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_reduce_max_nc, ScalarBackend, float)->Apply(reduce_max_nc_scalar_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce_max_nc, ScalarBackend, _spe_fp16_)->Apply(reduce_max_nc_scalar_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_reduce_max_nc, RvvBackend, float)->Apply(reduce_max_nc_rvv_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_reduce_max_nc, RvvBackend, _spe_fp16_)->Apply(reduce_max_nc_rvv_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
