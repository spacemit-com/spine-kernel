// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_repack_arg_names = { "M", "N" };

template <typename Backend, size_t element_bytes, size_t MB, size_t NB>
void bench_repack_func(benchmark::State & state) {
    int64_t InSize0 = state.range(0);
    int64_t InSize1 = state.range(1);
    benchmark::DoNotOptimize(InSize0);
    benchmark::DoNotOptimize(InSize1);
    int64_t PadValue = 1;
    using data_type  = typename type_selector<element_bytes>::type;

    int64_t InStride0  = element_bytes * InSize1;
    int64_t InStride1  = element_bytes;
    int64_t OutSize0   = ceil((float) InSize0 / MB);
    int64_t OutSize1   = ceil((float) InSize1 / NB);
    int64_t OutSize2   = MB;
    int64_t OutSize3   = NB;
    int64_t OutStride0 = element_bytes * MB * NB * OutSize1;
    int64_t OutStride1 = element_bytes * MB * NB;

    std::vector<data_type> InputTensorValues(InSize0 * InSize1);
    std::vector<data_type> OutputTensorValues((OutSize0 + 1) * (OutSize1 + 1) * MB * NB);

    const std::array<int64_t, 2> InSizeArray    = { InSize0, InSize1 };
    const std::array<int64_t, 2> InStrideArray  = { InStride0, InStride1 };
    const std::array<int64_t, 4> OutSizeArray   = { OutSize0, OutSize1, OutSize2, OutSize3 };
    const std::array<int64_t, 2> OutStrideArray = { OutStride0, OutStride1 };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_repack_function(core_info.arch_info.value, element_bytes, MB, NB);
    if (self_func == nullptr) {
        state.SkipWithError("rvv repack kernel is not registered");
        return;
    }
    self_func(InputTensorValues.data(), 0, InStrideArray, OutputTensorValues.data(), 0, OutStrideArray, InSizeArray,
              OutSizeArray, &PadValue);
    for (auto _ : state) {
        self_func(InputTensorValues.data(), 0, InStrideArray, OutputTensorValues.data(), 0, OutStrideArray, InSizeArray,
                  OutSizeArray, &PadValue);
    }

    const double input_bytes  = static_cast<double>(InSize0) * InSize1 * element_bytes;
    const double output_bytes = static_cast<double>(OutSize0) * OutSize1 * MB * NB * element_bytes;
    state.counters["GBS"]     = benchmark::Counter(
        state.iterations() * (input_bytes + output_bytes) / (1024.0 * 1024.0 * 1024.0), benchmark::Counter::kIsRate);
}

static void bench_repack_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_M_RANGE = { 256, 259, 1024, 2048 };
    const std::vector<int64_t> TEST_DATA_N_RANGE = { 512, 1024, 2048, 4096 };
    b->ArgNames(bench_repack_arg_names);
    for (size_t mm = 0; mm < TEST_DATA_M_RANGE.size(); mm++) {
        for (size_t nn = 0; nn < TEST_DATA_N_RANGE.size(); nn++) {
            b->Args({ TEST_DATA_M_RANGE[mm], TEST_DATA_N_RANGE[nn] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_repack_func, ScalarBackend, 1, 32, 16)->Apply(bench_repack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_repack_func, ScalarBackend, 1, 16, 16)->Apply(bench_repack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_repack_func, ScalarBackend, 2, 16, 8)->Apply(bench_repack_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_repack_func, RvvBackend, 1, 32, 16)->Apply(bench_repack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_repack_func, RvvBackend, 1, 16, 16)->Apply(bench_repack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_repack_func, RvvBackend, 2, 16, 8)->Apply(bench_repack_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
