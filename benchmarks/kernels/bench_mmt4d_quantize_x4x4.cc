// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"
#include "spe_kernel_cxx_v2.h"

namespace {

constexpr int64_t kMb = 16;
constexpr int64_t kNb = 16;
constexpr int64_t kKb = 32;

void initialize_packed_x4(std::vector<int8_t> & buffer, int64_t logical_rows, int64_t k, int64_t block_rows) {
    const int64_t row_bytes = kKb / 2;
    const int64_t kc        = (k + kKb - 1) / kKb;
    const int64_t blocks    = (logical_rows + block_rows - 1) / block_rows;

    for (int64_t block = 0; block < blocks; ++block) {
        const int64_t valid_rows = std::min<int64_t>(block_rows, logical_rows - block * block_rows);
        for (int64_t kci = 0; kci < kc; ++kci) {
            const int64_t valid_k = std::min<int64_t>(kKb, k - kci * kKb);
            for (int64_t row = 0; row < valid_rows; ++row) {
                auto * packed_row = buffer.data() + (block * kc + kci) * block_rows * row_bytes + row * row_bytes;
                std::fill_n(packed_row, valid_k / 2, static_cast<int8_t>(0x11));
                if (valid_k & 1) {
                    packed_row[valid_k / 2] = static_cast<int8_t>(0x01);
                }
            }
        }
    }
}

template <typename Backend, typename lhs_type, typename out_type>
void bench_mmt4d_quantize_x4x4(benchmark::State & state) {
    const int64_t m = state.range(0);
    const int64_t n = state.range(1);
    const int64_t k = state.range(2);

    const int64_t mc = (m + kMb - 1) / kMb;
    const int64_t nc = (n + kNb - 1) / kNb;
    const int64_t kc = (k + kKb - 1) / kKb;

    const int64_t packed_k_bytes = kKb / 2;
    const int64_t lhs_bytes      = mc * kMb * kc * packed_k_bytes;
    const int64_t rhs_bytes      = nc * kNb * kc * packed_k_bytes;
    const int64_t out_row_bytes  = (n + 1) / 2;
    const int64_t out_bytes      = m * out_row_bytes;

    std::vector<int8_t> lhs(lhs_bytes, 0);
    std::vector<int8_t> rhs(rhs_bytes, 0);
    std::vector<int8_t> out(out_bytes, 0);
    std::vector<float>  group_dequant_multiplier(nc * kc * kNb, 0.001f);
    std::vector<float>  bias(nc * kNb, 0.0f);

    initialize_packed_x4(lhs, m, k, kMb);
    initialize_packed_x4(rhs, n, k, kNb);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4DX4.group_dequant_multiplier = group_dequant_multiplier.data();
    epilogue.parameters.MMT4DX4.group_dequant_stride_0   = kc * kNb * sizeof(float);
    epilogue.parameters.MMT4DX4.group_dequant_stride_1   = kNb * sizeof(float);
    epilogue.parameters.MMT4DX4.rq_multiplier            = 1.0f;
    epilogue.parameters.MMT4DX4.output_zero_point        = 0;
    epilogue.parameters.MMT4D.cols_sum                   = nullptr;
    epilogue.parameters.AddBias.bias                     = bias.data();
    epilogue.parameters.AddBias.bias_stride_0            = kNb * sizeof(float);
    epilogue.parameters.AddBias.bias_stride_1            = sizeof(float);
    epilogue.parameters.MinMaxClip.f_min_value           = -8.0f;
    epilogue.parameters.MinMaxClip.f_max_value           = 7.0f;

    const std::array<int64_t, 2> lhs_stride = { kc * kMb * packed_k_bytes, kMb * packed_k_bytes };
    const std::array<int64_t, 2> rhs_stride = { kc * kNb * packed_k_bytes, kNb * packed_k_bytes };
    const std::array<int64_t, 2> out_stride = { kMb * out_row_bytes, out_row_bytes };

    const auto core_info = Backend::GetCoreInfo();
    using Lhs            = mlir::speir::ConstPackedPtr<lhs_type, mlir::speir::Tile2D<16, 16>>;
    using Rhs            = mlir::speir::ConstPackedPtr<int4x2_t, mlir::speir::Tile2D<16, 16>>;
    using Out            = mlir::speir::PackedPtr<out_type, mlir::speir::Tile2D<1, 1>>;
    const auto func      = mlir::speir::spekernel::get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(
        core_info.arch_info.value, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    if (!func) {
        state.SkipWithError("packed non-HP x4 mmt4d_quantize function is not registered");
        return;
    }

    func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, out.data(), 0, out_stride, m, n, k, 0, 0, &epilogue);
    benchmark::DoNotOptimize(out.data());

    for (auto _ : state) {
        func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, out.data(), 0, out_stride, m, n, k, 0, 0, &epilogue);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }

    const double logical_ops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    state.counters["GOPS"] =
        benchmark::Counter(static_cast<double>(state.iterations()) * logical_ops / 1.0e9, benchmark::Counter::kIsRate);
}

void mmt4d_quantize_x4x4_cases(benchmark::internal::Benchmark * benchmark) {
    benchmark->ArgNames({ "M", "N", "K" });
    for (const auto & shape : std::vector<std::array<int64_t, 3>>{
             { 1,    1,    1    },
             { 16,   16,   32   },
             { 15,   31,   31   },
             { 16,   32,   32   },
             { 17,   33,   33   },
             { 16,   32,   31   },
             { 16,   32,   33   },
             { 16,   32,   63   },
             { 16,   32,   65   },
             { 16,   32,   64   },
             { 16,   32,   128  },
             { 16,   32,   256  },
             { 16,   32,   512  },
             { 16,   32,   1024 },
             { 16,   32,   2048 },
             { 64,   64,   64   },
             { 64,   64,   1024 },
             { 32,   64,   1024 },
             { 64,   32,   1024 },
             { 64,   128,  1024 },
             { 128,  64,   1024 },
             { 128,  128,  1024 },
             { 256,  256,  1024 },
             { 784,  512,  128  },
             { 208,  128,  1152 },
             { 1472, 64,   256  },
             { 1,    4096, 4096 },
             { 128,  4096, 4096 },
    }) {
        benchmark->Args({ shape[0], shape[1], shape[2] });
    }
}

}  // namespace

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_x4x4, ScalarBackend, int4x2_t, int4x2_t)
    ->Apply(mmt4d_quantize_x4x4_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_x4x4, ScalarBackend, uint4x2_t, uint4x2_t)
    ->Apply(mmt4d_quantize_x4x4_cases)
    ->UseRealTime();
#endif

#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_x4x4, Ime2Backend, int4x2_t, int4x2_t)
    ->Apply(mmt4d_quantize_x4x4_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_mmt4d_quantize_x4x4, Ime2Backend, uint4x2_t, uint4x2_t)
    ->Apply(mmt4d_quantize_x4x4_cases)
    ->UseRealTime();
#endif
