// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> pad_arg_names = { "in_h", "in_w", "out_h", "out_w" };

template <typename Backend, size_t element_bytes> void bench_pad_func(benchmark::State & state) {
    int64_t in_h  = state.range(0);
    int64_t in_w  = state.range(1);
    int64_t out_h = state.range(2);
    int64_t out_w = state.range(3);

    int64_t in_offset  = 0;
    int64_t out_offset = 0;

    std::vector<uint8_t> in_tensor_values(in_h * in_w * element_bytes);
    std::vector<uint8_t> out_tensor_values(out_h * out_w * element_bytes);
    std::vector<uint8_t> pad_values(element_bytes, 0);

    int64_t in_stride_0  = in_w * element_bytes;
    int64_t in_stride_1  = element_bytes;
    int64_t out_stride_0 = out_w * element_bytes;
    int64_t out_stride_1 = element_bytes;

    int64_t in_shape[2]  = { in_h, in_w };
    int64_t out_shape[2] = { out_h, out_w };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_pad_function(core_info.arch_info.value, element_bytes,
                                                                  mlir::speir::spekernel::SpinePadMode::Constant);
    self_func(in_tensor_values.data(), in_offset, in_stride_0, in_stride_1, out_tensor_values.data(), out_offset,
              out_stride_0, out_stride_1, in_shape, out_shape, pad_values.data());
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride_0, in_stride_1, out_tensor_values.data(), out_offset,
                  out_stride_0, out_stride_1, in_shape, out_shape, pad_values.data());
    }
    double volume = out_h * out_w * element_bytes;
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void pad_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(pad_arg_names);
    b->Args({ 56, 56, 58, 58 });
    b->Args({ 112, 112, 114, 114 });
    b->Args({ 224, 224, 230, 230 });
    b->Args({ 28, 28, 30, 30 });
    b->Args({ 14, 14, 16, 16 });
    b->Args({ 7, 7, 9, 9 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_pad_func, ScalarBackend, 1)->Apply(pad_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pad_func, ScalarBackend, 2)->Apply(pad_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pad_func, ScalarBackend, 4)->Apply(pad_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
