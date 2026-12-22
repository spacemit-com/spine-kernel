// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_pack_dnn_arg_names = { "M", "N" };

template <typename Backend,
          size_t in_element_bytes,
          size_t out_element_bytes,
          size_t MB,
          size_t NB,
          bool   Perm_inner,
          bool   Perm_outer>
void bench_pack_dnn_func(benchmark::State & state) {
    int64_t InSize0 = state.range(0);
    int64_t InSize1 = state.range(1);
    benchmark::DoNotOptimize(InSize0);
    benchmark::DoNotOptimize(InSize1);
    int64_t PadValue = 1;
    using in_type    = typename type_selector<in_element_bytes>::type;
    using out_type   = typename type_selector<out_element_bytes>::type;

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
    int64_t OutStride0 = out_element_bytes * MB * NB * OutSize1;
    int64_t OutStride1 = out_element_bytes * MB * NB;

    std::vector<in_type>  InputTensorValues(InSize0 * InSize1);
    std::vector<out_type> OutputTensorValues((OutSize0 + 1) * (OutSize1 + 1) * MB * NB);

    const std::array<int64_t, 2> InSizeArray    = { InSize0, InSize1 };
    const std::array<int64_t, 2> InStrideArray  = { InStride0, InStride1 };
    const std::array<int64_t, 4> OutSizeArray   = { OutSize0, OutSize1, OutSize2, OutSize3 };
    const std::array<int64_t, 2> OutStrideArray = { OutStride0, OutStride1 };
    auto                         core_info      = Backend::GetCoreInfo();
    auto                         self_func      = mlir::speir::spekernel::get_spe_pack_dnn_32x8_function(
        core_info.arch_info.value, in_element_bytes, out_element_bytes, MB, NB, Perm_inner, Perm_outer);
    if (self_func == nullptr) {
        state.SkipWithError("ime2 pack_dnn kernel is not registered");
        return;
    }

    self_func(InputTensorValues.data(), (int64_t) 0, InStrideArray, OutputTensorValues.data(), (int64_t) 0,
              OutStrideArray, InSizeArray, OutSizeArray, (out_type *) &PadValue);
    for (auto _ : state) {
        self_func(InputTensorValues.data(), (int64_t) 0, InStrideArray, OutputTensorValues.data(), (int64_t) 0,
                  OutStrideArray, InSizeArray, OutSizeArray, (out_type *) &PadValue);
    }

    const double input_bytes  = static_cast<double>(InSize0) * InSize1 * in_element_bytes;
    const double output_bytes = static_cast<double>(OutSize0) * OutSize1 * MB * NB * out_element_bytes;
    state.counters["GBS"]     = benchmark::Counter(
        state.iterations() * (input_bytes + output_bytes) / (1024.0 * 1024.0 * 1024.0), benchmark::Counter::kIsRate);
}

static void bench_pack_dnn_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_M_RANGE = { 256, 259, 1024, 2048, 4096 };
    const std::vector<int64_t> TEST_DATA_N_RANGE = { 512, 1024, 2048, 4096 };
    b->ArgNames(bench_pack_dnn_arg_names);
    for (int mm = 0; mm < TEST_DATA_M_RANGE.size(); mm++) {
        for (int nn = 0; nn < TEST_DATA_N_RANGE.size(); nn++) {
            b->Args({ TEST_DATA_M_RANGE[mm], TEST_DATA_N_RANGE[nn] });
        }
    }
}

#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_pack_dnn_func, Ime2Backend, 2, 2, 32, 8, false, false)->Apply(bench_pack_dnn_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME2
