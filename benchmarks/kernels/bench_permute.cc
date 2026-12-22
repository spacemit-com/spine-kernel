// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> permute_arg_names = { "pixels", "channels" };

template <typename Backend, typename datatype>
void bench_permute(benchmark::State & state) {
    int64_t in_offset = 0, out_offset = 0, m, n, size;
    m = state.range(0);
    n = state.range(1);

    size = m * n;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);
    std::vector<datatype> ref_tensor_values(size);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_permute_function(core_info.arch_info.value, sizeof(datatype));
    std::array<int64_t, 2> in_stride  = { n * (int64_t) sizeof(datatype), (int64_t) sizeof(datatype) };
    std::array<int64_t, 2> out_stride = { m * (int64_t) sizeof(datatype), (int64_t) sizeof(datatype) };
    std::array<int64_t, 2> in_size    = { m, n };
    self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride, in_size,
              nullptr);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride,
                  in_size, nullptr);
    }
    double volume = m * n * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void permute_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_PIXELS_RANGE   = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 16, 17, 32, 33, 64, 1024, 2048 };
    b->ArgNames(permute_arg_names);
    for (size_t kk = 0; kk < TEST_DATA_REDUCE_PIXELS_RANGE.size(); kk++) {
        for (size_t ii = 0; ii < TEST_DATA_REDUCE_CHANNELS_RANGE.size(); ii++) {
            b->Args({ TEST_DATA_REDUCE_PIXELS_RANGE[kk], TEST_DATA_REDUCE_CHANNELS_RANGE[ii] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_permute, ScalarBackend, float)->Apply(permute_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_permute, ScalarBackend, _spe_fp16_)->Apply(permute_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_permute, ScalarBackend, int8_t)->Apply(permute_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_permute, RvvBackend, float)->Apply(permute_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_permute, RvvBackend, _spe_fp16_)->Apply(permute_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_permute, RvvBackend, int8_t)->Apply(permute_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
