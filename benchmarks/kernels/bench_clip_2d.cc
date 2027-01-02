// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <benchmark/benchmark.h>
#include <vector>

namespace {
using namespace mlir::speir::spekernel;

// Fine length sweep for FP32 clip: locate the scalar/RVV crossover. A single
// row (x0 = 1) of `length` columns exercises the per-row vector tail handling.
void ClipShapes(benchmark::internal::Benchmark * b) {
    b->ArgNames({ "length" });
    for (int64_t length : { 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 }) {
        b->Args({ length });
    }
}

template <auto fn> void RunClip(benchmark::State & state) {
    const int64_t      length = state.range(0);
    const int64_t      bytes  = length * static_cast<int64_t>(sizeof(float));
    std::vector<float> input(length), output(length);
    for (int64_t i = 0; i < length; ++i) {
        input[i] = float(int(i % 31) - 15) * .25f;
    }
    for (auto _ : state) {
        fn(input.data(), 0, bytes, output.data(), 0, bytes, 1, length, -1.f, 1.f);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * length);
}

#ifdef BENCH_REGISTER_SCALAR
BENCHMARK_TEMPLATE(RunClip, scalar::spe_clip_2d<float>)->Name("scalar/spe_clip_2d/f32")->Apply(ClipShapes);
#endif
#ifdef BENCH_REGISTER_RVV
BENCHMARK_TEMPLATE(RunClip, rvv::spe_clip_2d<float>)->Name("rvv/spe_clip_2d/f32")->Apply(ClipShapes);
#endif
}  // namespace
