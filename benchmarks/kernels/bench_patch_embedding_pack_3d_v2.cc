// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__linux__)
#    include <sched.h>
#endif

namespace {

template <typename Backend> void bench_patch_embedding_pack_3d_v2_f16_c4(benchmark::State & state) {
    constexpr int64_t input_h         = 224;
    constexpr int64_t input_w         = 224;
    constexpr int64_t channels        = 4;
    constexpr int64_t kernel_h        = 16;
    constexpr int64_t kernel_w        = 16;
    constexpr int64_t mb              = 16;
    constexpr int64_t kb              = 8;
    constexpr int64_t kc              = 128;
    const int64_t     token_count     = state.range(0);
    const int64_t     view_count      = state.range(1);
    const int64_t     mc              = (token_count + mb - 1) / mb;
    const int64_t     input_elements  = input_h * input_w * channels;
    const int64_t     output_elements = mc * kc * mb * kb;

    std::vector<_spe_fp16_> input(input_elements);
    std::vector<_spe_fp16_> output(output_elements);
    std::vector<uint32_t>   token_offsets(token_count);
    _spe_fp16_              padding_value = static_cast<_spe_fp16_>(0);
    std::vector<int64_t>    view_tokens;

    if (view_count == 1) {
        view_tokens = { token_count };
    } else if (token_count == 196 && view_count == 4) {
        view_tokens = { 48, 48, 48, 52 };
    } else if (token_count == 196 && view_count == 7) {
        view_tokens = { 32, 32, 32, 32, 32, 32, 4 };
    } else if (token_count == 196 && view_count == 8) {
        view_tokens = { 32, 32, 32, 32, 32, 16, 16, 4 };
    } else {
        state.SkipWithError("unsupported patch_embedding_pack_3d_v2 view split");
        return;
    }

    const std::array<int64_t, 3> input_stride = {
        input_w * channels * static_cast<int64_t>(sizeof(_spe_fp16_)),
        channels * static_cast<int64_t>(sizeof(_spe_fp16_)),
        static_cast<int64_t>(sizeof(_spe_fp16_)),
    };
    const std::array<int64_t, 1> token_offsets_stride = { sizeof(uint32_t) };
    const std::array<int64_t, 4> output_stride        = {
        kc * mb * kb * static_cast<int64_t>(sizeof(_spe_fp16_)),
        mb * kb * static_cast<int64_t>(sizeof(_spe_fp16_)),
        kb * static_cast<int64_t>(sizeof(_spe_fp16_)),
        static_cast<int64_t>(sizeof(_spe_fp16_)),
    };

    for (int64_t token_i = 0; token_i < token_count; ++token_i) {
        const int64_t patch_y = token_i / 14;
        const int64_t patch_x = token_i % 14;
        token_offsets[token_i] =
            static_cast<uint32_t>(patch_y * kernel_h * input_stride[0] + patch_x * kernel_w * input_stride[1]);
    }

    const auto core_info = Backend::GetCoreInfo();
    auto       function  = mlir::speir::spekernel::get_spe_patch_embedding_pack_3d_v2_function(
        core_info.arch_info.value, sizeof(_spe_fp16_), sizeof(_spe_fp16_), mb, kb, channels, { kernel_h, kernel_w },
        { 1, 1 });
    if (!function) {
        state.SkipWithError("patch_embedding_pack_3d_v2 function is unavailable");
        return;
    }

    const auto run_views = [&]() {
        int64_t token_begin = 0;
        for (const int64_t count : view_tokens) {
            const int64_t token_offsets_offset = token_begin * token_offsets_stride[0];
            const int64_t output_offset        = (token_begin / mb) * output_stride[0];
            function(input.data(), 0, input_stride, token_offsets.data(), token_offsets_offset, token_offsets_stride,
                     output.data(), output_offset, output_stride, count, &padding_value);
            token_begin += count;
        }
    };

    run_views();

    for (auto _ : state) {
        run_views();
        benchmark::DoNotOptimize(output.data());
        benchmark::ClobberMemory();
    }

    const double valid_read_bytes =
        static_cast<double>(token_count) * kernel_h * kernel_w * channels * sizeof(_spe_fp16_);
    const double valid_write_bytes  = valid_read_bytes;
    const double offset_read_bytes  = static_cast<double>(token_count) * sizeof(uint32_t);
    const double packed_write_bytes = static_cast<double>(output_elements) * sizeof(_spe_fp16_);
    const double iterations         = static_cast<double>(state.iterations());
    state.counters["GBS"]           = benchmark::Counter(
        iterations * (valid_read_bytes + offset_read_bytes + packed_write_bytes) / 1.0e9, benchmark::Counter::kIsRate);
    state.counters["UsefulGBS"] =
        benchmark::Counter(iterations * (valid_read_bytes + valid_write_bytes) / 1.0e9, benchmark::Counter::kIsRate);
    state.counters["TokensPerSecond"] =
        benchmark::Counter(iterations * static_cast<double>(token_count), benchmark::Counter::kIsRate);
    state.counters["PadEfficiency"] = static_cast<double>(token_count) / static_cast<double>(mc * mb);
#if defined(__riscv_vector)
    state.counters["VLENB"] = static_cast<double>(__riscv_vlenb());
#endif
#if defined(__linux__)
    state.counters["CPU"] = static_cast<double>(sched_getcpu());
#endif
}

void apply_patch_embedding_pack_3d_v2_cases(benchmark::internal::Benchmark * benchmark) {
    benchmark->ArgNames({ "tokens", "views" });
    for (int64_t token_count : { 4, 8, 16, 24, 32, 40, 48, 52, 196 }) {
        benchmark->Args({ token_count, 1 });
    }
    benchmark->Args({ 196, 4 });
    benchmark->Args({ 196, 7 });
    benchmark->Args({ 196, 8 });
}

}  // namespace

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_patch_embedding_pack_3d_v2_f16_c4, ScalarBackend)
    ->Apply(apply_patch_embedding_pack_3d_v2_cases)
    ->UseRealTime();
#endif

#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_patch_embedding_pack_3d_v2_f16_c4, Ime2Backend)
    ->Apply(apply_patch_embedding_pack_3d_v2_cases)
    ->UseRealTime();
#endif
