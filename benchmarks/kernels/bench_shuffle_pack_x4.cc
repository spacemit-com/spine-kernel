// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "bench_backend_traits.h"
#include "bench_util.h"

namespace {

constexpr int64_t kNb        = 32;
constexpr int64_t kKb        = 16;
constexpr int64_t kTileBytes = kNb * kKb / 2;

template <typename Backend> void bench_shuffle_pack_x4(benchmark::State & state) {
    const int64_t n = state.range(0);
    const int64_t k = state.range(1);

    const int64_t nc        = (n + kNb - 1) / kNb;
    const int64_t kc        = (k + kKb - 1) / kKb;
    const int64_t row_bytes = (k + 1) / 2;

    const std::array<int64_t, 2> in_stride  = { row_bytes, 1 };
    const std::array<int64_t, 2> out_stride = { kc * kTileBytes, kTileBytes };
    const std::array<int64_t, 2> in_size    = { n, k };
    const std::array<int64_t, 4> out_size   = { nc, kc, kNb / 2, kKb };

    std::vector<uint8_t> input(static_cast<size_t>(n * row_bytes), 0x87);
    std::vector<uint8_t> output(static_cast<size_t>(nc * kc * kTileBytes));

    const auto core_info = Backend::GetCoreInfo();
    const auto function = mlir::speir::spekernel::get_spe_shuffle_pack_x4_function(core_info.arch_info.value, kNb, kKb);
    if (function == nullptr) {
        state.SkipWithError("shuffle_pack_x4 kernel is not registered");
        return;
    }

    function(input.data(), 0, in_stride, output.data(), 0, out_stride, in_size, out_size);
    for (auto _ : state) {
        function(input.data(), 0, in_stride, output.data(), 0, out_stride, in_size, out_size);
    }

    // Effective traffic counts the packed input bytes read plus the padded
    // paired-N tile bytes written. This layout transform is memory-bound, so
    // bandwidth is a more meaningful metric than an implementation-dependent
    // count of bitwise operations.
    const double input_bytes  = static_cast<double>(n) * row_bytes;
    const double output_bytes = static_cast<double>(nc) * kc * kTileBytes;
    state.counters["GBS"] =
        benchmark::Counter(state.iterations() * (input_bytes + output_bytes) / 1.0e9, benchmark::Counter::kIsRate);
}

void shuffle_pack_x4_cases(benchmark::internal::Benchmark * benchmark) {
    benchmark->ArgNames({ "N", "K" });
    for (const auto & [n, k] : std::vector<std::pair<int64_t, int64_t>>{
             {32,     16   },
             { 31,    15   },
             { 33,    17   },
             { 256,   256  },
             { 259,   257  },
             { 1024,  1024 },
             { 4096,  4096 },
             { 4097,  4097 },
             { 11008, 4096 },
             { 4096,  11008}
    }) {
        benchmark->Args({ n, k });
    }
}

}  // namespace

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_shuffle_pack_x4, ScalarBackend)->Apply(shuffle_pack_x4_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_shuffle_pack_x4, Ime2Backend)->Apply(shuffle_pack_x4_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME2
