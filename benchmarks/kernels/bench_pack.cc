// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"
#include "spe_kernel_cxx_v2.h"

static const std::vector<std::string> bench_pack_arg_names = { "M", "N" };

template <typename Backend,
          size_t in_element_bytes,
          size_t out_element_bytes,
          size_t MB,
          size_t NB,
          bool   Perm_inner,
          bool   Perm_outer>
void bench_pack_func(benchmark::State & state) {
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

    // TODO: wrap the data type.
    std::vector<in_type>  InputTensorValues(InSize0 * InSize1);
    std::vector<out_type> OutputTensorValues((OutSize0 + 1) * (OutSize1 + 1) * MB * NB);

    const std::array<int64_t, 2> InSizeArray    = { InSize0, InSize1 };
    const std::array<int64_t, 2> InStrideArray  = { InStride0, InStride1 };
    const std::array<int64_t, 4> OutSizeArray   = { OutSize0, OutSize1, OutSize2, OutSize3 };
    const std::array<int64_t, 2> OutStrideArray = { OutStride0, OutStride1 };

    using Tile     = std::conditional_t<Perm_inner, mlir::speir::Tile2D_T<MB, NB>, mlir::speir::Tile2D<MB, NB>>;
    using Outer    = std::conditional_t<Perm_outer, mlir::speir::ColMajor, mlir::speir::RowMajor>;
    using Src      = mlir::speir::ConstPackedPtr<in_type, mlir::speir::Tile2D<1, 1>>;
    using Out      = mlir::speir::PackedPtr<out_type, Tile, Outer>;
    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_pack_function_v2<Src, Out>(core_info.arch_info.value);
    if (!self_func) {
        state.SkipWithError("pack function is not registered for this benchmark case");
        return;
    }
    self_func(InputTensorValues.data(), (int64_t) 0, InStrideArray, OutputTensorValues.data(), (int64_t) 0,
              OutStrideArray, InSizeArray, OutSizeArray, (out_type *) &PadValue);
    for (auto _ : state) {
        self_func(InputTensorValues.data(), (int64_t) 0, InStrideArray, OutputTensorValues.data(), (int64_t) 0,
                  OutStrideArray, InSizeArray, OutSizeArray, (out_type *) &PadValue);
    }
}

static void bench_pack_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_N_RANGE = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_C_RANGE = { 16, 17, 32, 33, 64, 1024, 2048 };
    b->ArgNames(bench_pack_arg_names);
    for (int kk = 0; kk < TEST_DATA_N_RANGE.size(); kk++) {
        for (int ii = 0; ii < TEST_DATA_C_RANGE.size(); ii++) {
            b->Args({ TEST_DATA_N_RANGE[kk], TEST_DATA_C_RANGE[ii] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 1, 1, 8, 8, true, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 1, 1, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 1, 1, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 1, 1, 8, 8, false, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 1, 1, 16, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 2UL, 2UL, 8, 8, false, false)
    ->Apply(bench_pack_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 2UL, 2UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 2UL, 2UL, 8, 16, false, false)
    ->Apply(bench_pack_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 2UL, 2UL, 16, 16, true, false)
    ->Apply(bench_pack_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 4UL, 4UL, 8, 8, false, false)
    ->Apply(bench_pack_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 4UL, 4UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, ScalarBackend, 4UL, 4UL, 8, 16, false, true)
    ->Apply(bench_pack_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 1, 1, 8, 8, true, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 1, 1, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 1, 1, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 1, 1, 8, 8, false, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 1, 1, 16, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 2UL, 2UL, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 2UL, 2UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 2UL, 2UL, 8, 16, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 2UL, 2UL, 16, 16, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 4UL, 4UL, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 4UL, 4UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, RvvBackend, 4UL, 4UL, 8, 16, false, true)->Apply(bench_pack_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
#if defined(BENCH_REGISTER_IME1)
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 1, 1, 8, 8, true, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 1, 1, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 1, 1, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 1, 1, 8, 8, false, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 1, 1, 16, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 2UL, 2UL, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 2UL, 2UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 2UL, 2UL, 8, 16, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 2UL, 2UL, 16, 16, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 4UL, 4UL, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 4UL, 4UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime1Backend, 4UL, 4UL, 8, 16, false, true)->Apply(bench_pack_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME1
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 1, 1, 8, 8, true, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 1, 1, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 1, 1, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 1, 1, 8, 8, false, true)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 1, 1, 16, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 2UL, 2UL, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 2UL, 2UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 2UL, 2UL, 8, 16, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 2UL, 2UL, 16, 16, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 4UL, 4UL, 8, 8, false, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 4UL, 4UL, 8, 8, true, false)->Apply(bench_pack_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_pack_func, Ime2Backend, 4UL, 4UL, 8, 16, false, true)->Apply(bench_pack_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME2
