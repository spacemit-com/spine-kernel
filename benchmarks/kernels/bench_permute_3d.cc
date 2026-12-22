// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_permute_3d_arg_names = { "D0", "D1", "D2", "P0", "P1", "P2" };

template <typename Backend, size_t element_bytes> void bench_permute_3d_func(benchmark::State & state) {
    int64_t d0 = state.range(0);
    int64_t d1 = state.range(1);
    int64_t d2 = state.range(2);
    int     p0 = state.range(3);
    int     p1 = state.range(4);
    int     p2 = state.range(5);
    benchmark::DoNotOptimize(d0);
    benchmark::DoNotOptimize(d1);
    benchmark::DoNotOptimize(d2);

    int64_t size       = d0 * d1 * d2;
    int64_t in_offset  = 0;
    int64_t out_offset = 0;

    std::vector<int8_t> in_tensor_values(size * element_bytes);
    std::vector<int8_t> out_tensor_values(size * element_bytes);

    std::array<int64_t, 3> in_size       = { d0, d1, d2 };
    std::array<int64_t, 3> in_stride     = { d1 * d2 * (int64_t) element_bytes, d2 * (int64_t) element_bytes,
                                             (int64_t) element_bytes };
    std::array<int64_t, 3> out_size      = { in_size[p0], in_size[p1], in_size[p2] };
    std::array<int64_t, 3> out_stride    = { out_size[1] * out_size[2] * (int64_t) element_bytes,
                                             out_size[2] * (int64_t) element_bytes, (int64_t) element_bytes };
    std::array<int, 3>     permute_order = { p0, p1, p2 };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_permute_3d_function(core_info.arch_info.value, element_bytes);

    // warm-up
    self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride, in_size,
              out_size, permute_order);

    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride,
                  in_size, out_size, permute_order);
    }

    state.SetBytesProcessed(int64_t(state.iterations()) * size * element_bytes * 2);
}

static void bench_permute_3d_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_permute_3d_arg_names);
    const std::vector<std::tuple<int64_t, int64_t, int64_t, int, int, int>> configs = {
  // Old batch_permute equivalent: (B,M,N) -> (B,N,M)
        {512,   32, 2,  0, 2, 1},
        { 1024, 32, 2,  0, 2, 1},

 // Cross-batch: (B,M,N) -> (N,B,M)
        { 512,  32, 2,  2, 0, 1},

 // Others
        { 64,   32, 16, 1, 2, 0},
        { 128,  16, 8,  2, 1, 0},
    };
    for (const auto & [d0, d1, d2, p0, p1, p2] : configs) {
        b->Args({ d0, d1, d2, p0, p1, p2 });
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_permute_3d_func, ScalarBackend, 4)->Apply(bench_permute_3d_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_permute_3d_func, Ime2Backend, 4)->Apply(bench_permute_3d_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME2
