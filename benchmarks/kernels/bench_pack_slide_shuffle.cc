// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_pack_slide_shuffle_arg_names = { "M", "N" };

template <typename Backend> void bench_pack_slide_shuffle(benchmark::State & state) {
    int64_t InSize0 = state.range(0);
    int64_t InSize1 = state.range(1);
    benchmark::DoNotOptimize(InSize0);
    benchmark::DoNotOptimize(InSize1);
    int64_t PadValue = 1;

    int64_t InStride0  = InSize1;
    int64_t InStride1  = 1;
    int64_t InSlide0   = InSize0;
    int64_t InSlide1   = InSize1;
    int64_t Dilation   = 3;
    int64_t OutSize0   = (InSize0 + Dilation - 1) / Dilation;
    int64_t OutSize1   = InSize1;
    int64_t OutSize2   = 16;
    int64_t OutSize3   = 16;
    int64_t OutStride0 = OutSize1 * OutSize2 * OutSize3;
    int64_t OutStride1 = OutSize2 * OutSize3;

    std::vector<int8_t> InputTensorValues(InSize0 * InSize1);
    std::vector<int8_t> OutputTensorValues0(OutSize0 * OutSize1 * OutSize2 * OutSize3);
    std::vector<int8_t> OutputTensorValues1(OutSize0 * OutSize1 * OutSize2 * OutSize3);
    std::vector<int8_t> OutputTensorValues2(OutSize0 * OutSize1 * OutSize2 * OutSize3);

    const std::array<int64_t, 2>     InSizeArray   = { InSize0, InSize1 };
    const std::array<int64_t, 2>     InSlideArray  = { InSlide0, InSlide1 };
    const std::array<int64_t, 2>     InStrideArray = { InStride0, InStride1 };
    mlir::speir::spekernel::MemRef2D outs[3];
    std::array<int64_t, 4>           out_sizes[3];
    for (int i = 0; i < 3; ++i) {
        outs[i].ptr    = (i == 0) ? OutputTensorValues0.data() :
                         (i == 1) ? OutputTensorValues1.data() :
                                    OutputTensorValues2.data();
        outs[i].offset = 0;
        outs[i].stride = { OutStride0, OutStride1 };
        out_sizes[i]   = { OutSize0, OutSize1, OutSize2, OutSize3 };
    }

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_pack_slide_shuffle_function(core_info.arch_info.value, 1, 1, 16,
                                                                                 16, false, false);
    if (self_func == nullptr) {
        state.SkipWithError("scalar pack_slide_shuffle kernel is not registered");
        return;
    }

    self_func(InputTensorValues.data(), 0, InStrideArray, outs, InSizeArray, out_sizes, InSlideArray, Dilation,
              &PadValue);
    for (auto _ : state) {
        self_func(InputTensorValues.data(), 0, InStrideArray, outs, InSizeArray, out_sizes, InSlideArray, Dilation,
                  &PadValue);
    }

    const double input_bytes  = static_cast<double>(InSize0) * InSize1;
    const double output_bytes = static_cast<double>(OutSize0) * OutSize1 * OutSize2 * OutSize3 * 3;
    state.counters["GBS"]     = benchmark::Counter(
        state.iterations() * (input_bytes + output_bytes) / (1024.0 * 1024.0 * 1024.0), benchmark::Counter::kIsRate);
}

static void bench_pack_slide_shuffle_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_M_RANGE = { 48, 49, 96, 192, 256 };
    const std::vector<int64_t> TEST_DATA_N_RANGE = { 16, 32, 64, 128 };
    b->ArgNames(bench_pack_slide_shuffle_arg_names);
    for (size_t mm = 0; mm < TEST_DATA_M_RANGE.size(); mm++) {
        for (size_t nn = 0; nn < TEST_DATA_N_RANGE.size(); nn++) {
            b->Args({ TEST_DATA_M_RANGE[mm], TEST_DATA_N_RANGE[nn] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_pack_slide_shuffle, ScalarBackend)->Apply(bench_pack_slide_shuffle_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
