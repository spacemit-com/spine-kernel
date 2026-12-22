// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_unpack_arg_names = { "M", "N" };

template <typename Backend,
          size_t in_element_bytes,
          size_t out_element_bytes,
          size_t MB,
          size_t NB,
          bool   Perm_inner,
          bool   Perm_outer>
void bench_unpack_func(benchmark::State & state) {
    int64_t InSize0 = state.range(0);
    int64_t InSize1 = state.range(1);
    using in_type   = typename type_selector<in_element_bytes>::type;
    using out_type  = typename type_selector<out_element_bytes>::type;

    int64_t InStride0 = in_element_bytes * InSize1;
    int64_t InStride1 = in_element_bytes;
    int64_t OutSize0  = ceil((float) InSize0 / MB);
    int64_t OutSize1  = ceil((float) InSize1 / NB);
    int64_t OutSize2  = MB;
    int64_t OutSize3  = NB;
    if (Perm_outer) {
        OutSize0 = ceil((float) InSize1 / NB);
        OutSize1 = ceil((float) InSize0 / MB);
    }

    if (Perm_inner) {
        OutSize2 = NB;
        OutSize3 = MB;
    }
    OutSize0           = generateRandomNumbers<int64_t>(1, OutSize0 + 4, 1)[0];
    OutSize1           = generateRandomNumbers<int64_t>(1, OutSize1 + 4, 1)[0];
    int64_t OutStride0 = out_element_bytes * MB * NB * OutSize1;
    int64_t OutStride1 = out_element_bytes * MB * NB;

    // TODO: wrap the data type.
    std::vector<in_type>  OutputTensorValues(InSize0 * InSize1);
    std::vector<out_type> InputTensorValues((OutSize0 + 1) * (OutSize1 + 1) * MB * NB);

    const std::array<int64_t, 2> OutSizeArray   = { InSize0, InSize1 };
    const std::array<int64_t, 2> OutStrideArray = { InStride0, InStride1 };
    const std::array<int64_t, 4> InSizeArray    = { OutSize0, OutSize1, OutSize2, OutSize3 };
    const std::array<int64_t, 2> InStrideArray  = { OutStride0, OutStride1 };
    auto                         core_info      = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_unpack_function(core_info.arch_info.value, in_element_bytes,
                                                                     out_element_bytes, MB, NB, Perm_inner, Perm_outer);
    self_func(InputTensorValues.data(), (int64_t) 0, InStrideArray, OutputTensorValues.data(), (int64_t) 0,
              OutStrideArray, InSizeArray, OutSizeArray);
    for (auto _ : state) {
        self_func(InputTensorValues.data(), (int64_t) 0, InStrideArray, OutputTensorValues.data(), (int64_t) 0,
                  OutStrideArray, InSizeArray, OutSizeArray);
    }
    double volume = InSize0 * InSize1 * out_element_bytes;
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void bench_unpack_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_N_RANGE = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_C_RANGE = { 16, 17, 32, 33, 64, 1024, 2048 };
    b->ArgNames(bench_unpack_arg_names);
    for (int kk = 0; kk < TEST_DATA_N_RANGE.size(); kk++) {
        for (int ii = 0; ii < TEST_DATA_C_RANGE.size(); ii++) {
            b->Args({ TEST_DATA_N_RANGE[kk], TEST_DATA_C_RANGE[ii] });
        }
    }
}

#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_unpack_func, Ime2Backend, 1, 1, 32, 16, false, false)->Apply(bench_unpack_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME2
