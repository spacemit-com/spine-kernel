<div align="center">

# spine-kernel

**Inference kernels for SpacemiT RISC-V**

[![Version 0.5.0](https://img.shields.io/badge/version-0.5.0-1D65A6.svg)](VERSION_NUMBER)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-1D65A6.svg)](CMakeLists.txt)
[![CMake 3.27+](https://img.shields.io/badge/CMake-3.27%2B-1D65A6.svg)](CMakeLists.txt)
[![SpacemiT IME1 / IME2](https://img.shields.io/badge/SpacemiT-IME1%20%2F%20IME2-007E83.svg)](doc/operators/INDEX.md#架构与选择)
[![RISC-V RVV](https://img.shields.io/badge/RISC--V-RVV-007E83.svg)](doc/operators/INDEX.md#架构与选择)

**[Quickstart](#quickstart)** &emsp;
**[Operators](doc/operators/INDEX.md)** &emsp;
**[Build guide](#build-guide)** &emsp;
**[RISC-V](#cross-compile-and-test-on-risc-v)** &emsp;
**[Tests & benchmarks](#unit-tests-and-benchmarks)** &emsp;
**[Limits](doc/operators/INDEX.md#已知限制)**

**English** · [简体中文](README_zh.md)

</div>

---

## About

`spine-kernel` runs inference operations directly on your application's buffers.
Use the same C++17 API to test scalar kernels on x86-64 Linux and run optimized
kernels on processors with RISC-V Vector (RVV), SpacemiT IME1 or IME2.

- **Memory layout.** Pass byte offsets and strides for supported views. Describe
  tiled matrices with [spine-tensor-types](https://github.com/spacemit-com/spine-tensor-types).
- **Runtime dispatch.** Select a kernel for the target core, data types and
  operation. Reuse it while those choices stay the same.
- **Fused operations.** Some INT8 matrix kernels apply compensation, bias,
  scaling and clipping before writing the result.

The [operator index](doc/operators/INDEX.md#专题导航) lists **79 kernel names**.
The counts below include each kernel for which a public factory lists the
backend as a candidate. A kernel can appear in more than one row.

| Backend | Kernel names | Example operation |
| :--- | ---: | :--- |
| **Scalar** | 77 | [Elementwise addition](doc/operators/pointwise.md#spe_binary) |
| **RVV** | 52 | [Row maximum](doc/operators/reduce.md#spe_reduce_max_nc) |
| **IME1** | 3 | [Quantized matrix multiplication](doc/operators/matrix.md#spe_mmt4d_quantize) |
| **IME2** | 26 | [Tile packing](doc/operators/pack.md#spe_pack_v2) |

## Quickstart

**1. [Get dependencies](#get-the-dependencies)** → **2. [Build](#build-and-install)** → **3. [Run](#run-your-first-kernel)**

On **x86-64 Linux**, use CMake 3.27+, Ninja, GCC with C++17 support, `curl`,
`tar` and `sha256sum`. Run the commands from the repository root.
The example needs no RISC-V hardware.

### Get the dependencies

The default configuration fetches the runtime from a private server.
These commands download public archives and verify them before extraction.

> **Note · Runtime SDK**
>
> The build only needs `include/spert_arch_info.h` from the
> [Spine Runtime SDK](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6).
> Use the SDK release below. GitHub's source archive omits this header.

```bash
(
  set -e
  mkdir -p build/deps/types build/deps/runtime
  cd build/deps
  base=https://github.com/spacemit-com
  rev=9984de2152bd3b69ebd297fa5ce853901e27ec58
  curl -fsSL --retry 3 -o types.tar.gz \
    "$base/spine-tensor-types/archive/$rev.tar.gz"
  curl -fsSL --retry 3 -o runtime.tar.gz \
    "$base/spine-runtime/releases/download/0.7.6/spine-runtime.x86_64.0.7.6.tar.gz"
  echo 'a4dd48016ef62e2cdc0108194a9fb4d5e1a4d04c07df203e0cf2640309a5aea7  types.tar.gz' | sha256sum -c -
  echo '7e1252af322088e34851391e6221f523468a6c417ea650148a769248ef8141ea  runtime.tar.gz' | sha256sum -c -
  tar -xzf types.tar.gz -C types --strip-components=1
  tar -xzf runtime.tar.gz -C runtime --strip-components=1
)
```

### Build and install

Choose a Linux target. Each build installs into its own directory.

| Target and compiler | Install directory |
| :--- | :--- |
| [x86-64 · Host GCC](#x86-64-linux) | `build/host/install` |
| [RV64 · SpacemiT GCC](#cross-compile-and-test-on-risc-v) | `build/rv64/install` |
| [RV64 · SpacemiT Clang](#cross-compile-and-test-on-risc-v) | `build/rv64-clang/install` |

#### x86-64 Linux

```bash
cmake -S . -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_SOURCE_DIR_SPINE-TENSOR-TYPES="$PWD/build/deps/types" \
  -DFETCHCONTENT_SOURCE_DIR_SPINE-RUNTIME="$PWD/build/deps/runtime" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/host/install" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/host --parallel 4
cmake --install build/host
```

### Run your first kernel

Save this program as `build/host/add.cc`. It looks up FP32 addition, adds two
vectors and checks every result.

```cpp
#include <spe_kernel_cxx_helper.h>
#include <cstdio>

int main() {
    using namespace mlir::speir::spekernel;
    float a[] = {1, 2, 3, 4}, b[] = {4, 3, 2, 1}, y[4]{};
    auto add = get_spe_binary_function(0, typeid(float), typeid(float),
                                       typeid(float), spe_binary_op::ADD, false);
    if (!add) return 1;
    add(a, 0, sizeof(float), b, 0, sizeof(float), y, 0, sizeof(float), 4, 4, 4);
    for (float v : y) if (v != 5) return 2;
    std::printf("[%g, %g, %g, %g]\n", y[0], y[1], y[2], y[3]);
    return 0;
}
```

Compile and run the program.

```bash
c++ -std=c++17 -O2 -Ibuild/host/install/include build/host/add.cc \
  build/host/install/lib/libspekernel.a -latomic -o build/host/add
./build/host/add
```

**Expected output**

```text
[5, 5, 5, 5]
```

- **Argument units.** Each buffer is followed by its byte offset and byte
  stride. The last three arguments count elements in the two inputs and the output.
- **Kernel selection.** Here `march=0` selects scalar FP32 addition. Inputs and
  output must be contiguous with stride `sizeof(float)`. On a device, pass the
  [actual core architecture](doc/operators/INDEX.md#架构与选择). Check the returned
  callable before use. Some combinations have no scalar fallback.

## Find an Operator

The operator index for `spine-kernel` [0.5.0](VERSION_NUMBER) is in Simplified Chinese.
It lists 79 kernel names across 9 topics and includes 13 complete C++17 examples.

[Operator index](doc/operators/INDEX.md#专题导航) · [Common tasks](doc/operators/INDEX.md#常用需求) · [Examples](doc/operators/INDEX.md#完整示例) · [Calling conventions](doc/operators/INDEX.md#调用约定)

## Build Guide

### Use the library in a CMake project

Place this checkout at `third_party/spine-kernel`. For an existing C++17
target named `app`, add these lines after `project()` and the target definition.

```cmake
add_subdirectory(third_party/spine-kernel)
target_link_libraries(app PRIVATE spekernel)
```

When configuring the parent project, pass the two `-DFETCHCONTENT_SOURCE_DIR_`
options from the [host build](#x86-64-linux). Use absolute paths to the extracted trees.
The `spekernel` target supplies the public headers and tensor types. Include
[`<spe_kernel_cxx_helper.h>`](inc/spe_kernel_cxx_helper.h) to use the factories.

### Cross-compile and test on RISC-V

On x86-64 Linux, [get the dependencies](#get-the-dependencies). You can skip
the host build. The x86-64 and RISC-V 0.7.6 SDKs supply the same architecture
header. The library does not link the SDK binaries.

#### Choose a toolchain

> **Important · Toolchain path**
>
> Replace `/path/to/spacemit-toolchain` with the absolute path to the SpacemiT
> Linux toolchain. Run the host commands from the repository root in the same shell.

```bash
export RISCV_ROOT_PATH=/path/to/spacemit-toolchain
```

Keep the compiler and its matching sysroot under the same toolchain root.
Both toolchain files look for `sysroot/` first, then `sysroots/rva22/`.

**Choose one configuration below.** Use a fresh build directory whenever
you change compilers or toolchain versions.

<details>
<summary><strong>GCC</strong> · SpacemiT 1.1.2 or 1.2.6</summary>

The [GCC toolchain file](cmake/linux_riscv64.toolchain.cmake) uses
`bin/riscv64-unknown-linux-gnu-g++`. Tested with SpacemiT 1.1.2 (GCC 14.3)
and 1.2.6 (GCC 15.2).

```bash
BUILD="$PWD/build/rv64"
TOOLCHAIN="$PWD/cmake/linux_riscv64.toolchain.cmake"
```

</details>

<details>
<summary><strong>Clang</strong> · SpacemiT 1.2.6</summary>

The [Clang toolchain file](cmake/linux_riscv64.clang.toolchain.cmake) uses
`bin/clang++`. Tested with SpacemiT 1.2.6 (Clang 21.1).

```bash
BUILD="$PWD/build/rv64-clang"
TOOLCHAIN="$PWD/cmake/linux_riscv64.clang.toolchain.cmake"
```

</details>

> **Warning · Clang 19.1**
>
> Clang 19.1 in SpacemiT 1.1.2 passes the CMake probes but rejects a `vsetvli`
> instruction in the [RVV depthwise convolution kernel](src/rvv/inner-kernel/spe_dwconv2d_nc_inner_kernel.h#L25).

#### Enable tests and benchmarks

For a library-only build, skip to [Build and install the RV64 library](#build-and-install-the-rv64-library).
Both options default to `OFF` and require a successful RVV probe.

> **Tip · One CMake configuration**
>
> Insert either or both sets of options after the `-DCMAKE_TOOLCHAIN_FILE` line
> in the `cmake -S` command below. Keep the trailing `\` on each line.

**[Unit tests](tests/CMakeLists.txt)**

CMake looks for GTest and downloads GoogleTest 1.15.0 from the configured
mirror if needed.

```text
-DSPINE_KERNEL_BUILD_TEST=ON \
```

**[Benchmarks](benchmarks/CMakeLists.txt)**

CMake looks for Google Benchmark and downloads version 1.8.5 from the configured
mirror if needed.

The `spine-tcm` repository requires authentication. This example uses a local
checkout of `spine-tcm` 3.0.2. Replace `/path/to/spine-tcm` with the absolute
path to the directory containing `include/spine_tcm.h`, `src/` and `vendor/`.

```text
-DSPINE_KERNEL_BUILD_BENCHMARKS=ON \
-DFETCHCONTENT_SOURCE_DIR_TCM="/path/to/spine-tcm" \
```

**For Clang 21.1 in SpacemiT 1.2.6**, also add this flag when building benchmarks.
The TCM C sources use the `pause` instruction from the `Zihintpause` extension.

```text
-DCMAKE_C_FLAGS=-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii \
```

<details>
<summary><strong>Optional · Build offline or without access to the mirror</strong></summary>

Keep the options above for each enabled target. Add the matching source
paths below, replacing the placeholders with absolute paths to existing
source trees.

```text
-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="/path/to/googletest" \
-DFETCHCONTENT_SOURCE_DIR_GOOGLE_BENCHMARK="/path/to/benchmark" \
```

To switch back to automatic downloads, use a fresh build directory so CMake
does not reuse cached source paths or `FETCHCONTENT_FULLY_DISCONNECTED=ON`.

</details>

#### Build and install the RV64 library

The default build installs the static library. If you
[enable tests or benchmarks](#enable-tests-and-benchmarks), the same commands
also install the selected executables in `$PREFIX/bin`.

```bash
PREFIX="$BUILD/install"
cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DFETCHCONTENT_SOURCE_DIR_SPINE-TENSOR-TYPES="$PWD/build/deps/types" \
  -DFETCHCONTENT_SOURCE_DIR_SPINE-RUNTIME="$PWD/build/deps/runtime" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$BUILD" --parallel 8
cmake --install "$BUILD"
```

Use `$PREFIX/include` for headers and `$PREFIX/lib/libspekernel.a` when
[linking the operator examples](doc/operators/INDEX.md#运行示例).

### Unit tests and benchmarks

On the host, [enable the options](#enable-tests-and-benchmarks) you need and
[install the RV64 build](#build-and-install-the-rv64-library). Copy the selected
executables to a writable directory on a compatible RISC-V device.
**On the device**, enter that directory before running the commands below.

#### Unit tests (GoogleTest)

**Host install path** `$PREFIX/bin/spine_test`

List and run one [FP32 row maximum test](tests/unit-tests/rvv/test_reduce_max_nc.cc)
for 128 rows of 64 channels, then run the [RVV packing tests](tests/unit-tests/rvv/test_pack_contract.cc).
GoogleTest uses wildcard filters.

```bash
ut_filter='*RvvReduceMaxNcf32f32_none*_C64_N128_*'
./spine_test --gtest_list_tests --gtest_filter="$ut_filter"
./spine_test --gtest_filter="$ut_filter" --gtest_output=xml:reduce-max.xml
./spine_test --gtest_filter='SpePackContract.*'
```

**Expected results.** The first filter matches one test and the run writes
`reduce-max.xml`. The packing suite runs seven tests.

List all cases with `./spine_test --gtest_list_tests`. Run the full suite with
`./spine_test` only on a core that supports every included backend.

#### Benchmarks (Google Benchmark)

**Host install path** `$PREFIX/bin/spine_bench_rvv`

Google Benchmark uses regular expressions. Check that the filter lists one
[FP32 row maximum benchmark](benchmarks/kernels/bench_reduce_max_nc.cc) for
the same shape as the unit test, then measure it three times.

```bash
bench_filter='^bench_reduce_max_nc<RvvBackend, float>/c:64/n:128/'
./spine_bench_rvv --benchmark_list_tests=true --benchmark_filter="$bench_filter"
./spine_bench_rvv --benchmark_filter="$bench_filter" --benchmark_repetitions=3 \
  --benchmark_out=reduce-max.json --benchmark_out_format=json
```

**Expected results.** In `reduce-max.json`, look for a record where
`aggregate_name` is `median`. Check `time_unit` before comparing `real_time`.
Keep the physical core, build options and input shape fixed. Use QEMU for
functional checks and target hardware for timing.

### Build options

The values below are the defaults. Pass `-DNAME=value` when configuring CMake to override them.

- **Optimized backends.** Each backend builds when its
  [instruction probes](src/CMakeLists.txt) succeed.
  - `SPINE_KERNEL_ENABLE_RVV=ON`
  - `SPINE_KERNEL_ENABLE_IME1=ON`
  - `SPINE_KERNEL_ENABLE_IME2=ON`
- **Shared library.** Enable this to build a shared library instead of the
  default static archive.<br>
  `SPINE_KERNEL_BUILD_SHARED_LIB=OFF`
- **Unit tests.** [GoogleTest targets](#unit-tests-googletest) require a
  successful RVV probe.<br>
  `SPINE_KERNEL_BUILD_TEST=OFF`
- **Benchmarks.** [Benchmark targets](#benchmarks-google-benchmark) require a
  successful RVV probe, Google Benchmark and the `spine-tcm` sources.<br>
  `SPINE_KERNEL_BUILD_BENCHMARKS=OFF`

The top-level `SPINE_KERNEL_ENABLE_AME` option currently has no active backend.
Set `CMAKE_BUILD_TYPE` explicitly when using Ninja.

## Validation and Limitations

The scalar backend builds by default. Optimized backends require both a compiler
that accepts the instructions and a CPU that implements them. A successful
lookup confirms a registered implementation. Check the [known limitations](doc/operators/INDEX.md#已知限制)
and [validation results](doc/operators/INDEX.md#构建与验证) for the exact configuration.
For example, [INT8 accumulation order](doc/operators/matrix.md#okf-008) can affect
some IME2 results. The [single-core timing notes](doc/operators/matrix.md#验证范围)
identify the two measured shapes and exclude factory lookup.

## Kernel Implementation Notes

<details>
<summary><strong>V2 API · Typed matrix and pack kernels</strong></summary>

**Types and headers**

Scalar storage types come from `spine-tensor-types`. Include
`spe_kernel_op_types.h` when using `IsBitSet` or `AnyBitSet`.
`numeric_limits_min` and `numeric_limits_max` remain in `spe_kernel_data_types.h`.

Include `spe_kernel_cxx_v2.h` to call MMT4D or pack directly or select a kernel
through a factory. The header `spe_kernel_func_types_v2.h` defines `spe_mmt4d_v2_function_def`,
`spe_pack_v2_function_def`, `spe_pack_slide_v2_function_def` and
`spe_im2col_pack_2d_v2_function_def` in `mlir::speir::spekernel`. The type of a
direct matrix kernel pointer is `spe_mmt4d_v2_function_def<Lhs, Rhs, Out> *`.

The v2 factories take the operand layouts as C++ types.
`get_spe_mmt4d_function_v2` selects ordinary or transposed-RHS MMT4D from
the RHS tile order. The output tile selects dense or blocked stores. The same
`spe_mmt4d_function_def` holds any registered matrix entry. Each pack family likewise returns its existing callable type.

**FP32 tile multiplication example**

Both `spe_mmt4d_v2` and `spe_mmt4d_quantize_v2` take each operand followed by
its two signed byte strides in a `const std::array<int64_t, 2>&`. This example
multiplies FP32 tiles with the RHS stored in K, N order. The last two offsets
address the epilogue data.

```cpp
#include "spe_kernel_cxx_v2.h"

using namespace mlir::speir;
namespace sk = mlir::speir::spekernel;
void multiply_tile(ConstPackedPtr<float, Tile2D<8, 8>> lhs,
                   ConstPackedPtr<float, TileLayout<C<8>, R<32>>> rhs,
                   PackedPtr<float, Tile2D<1, 1>> out) {
    sk::spe_mmt4d_v2<ConstPackedPtr<float, Tile2D<8, 8>>,
                     ConstPackedPtr<float, TileLayout<C<8>, R<32>>>,
                     PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>(
        lhs, {lhs.tile_bytes, lhs.tile_bytes}, rhs, {rhs.tile_bytes, rhs.tile_bytes},
        out, {8 * 32 * sizeof(float), 32 * sizeof(float)}, 8, 32, 8, 0, 0, nullptr);
}
```

**Matrix dispatch and strides**

The unqualified kernel in `spekernel` calls the compiled scalar instance.
The four template parameters of both matrix kernels specify the LHS view, RHS
view, output view and epilogue mask. A direct call needs a compiled combination of these
four. Folded layouts and stronger alignments map to the same physical tile.

Pass the same three view types to `get_spe_mmt4d_function_v2` for runtime architecture
selection. An unregistered combination returns an empty callable. The memref adapter
`spe_mmt4d_entry_v2` applies each signed byte offset and forwards the original stride arrays to the typed kernel.

For row-major output `C[M,N]` with byte row pitch `P >= N * sizeof(T)`,
pass `out_stride = {MB * P, P}`. Columns are contiguous. Packed LHS and RHS
use their own tile pitches. `m_start` and `n_start` address the epilogue metadata.

IME1 requant can process multiple N panels in one call using the RHS and
metadata pitches. Its dequant assembly takes one N panel at a time. The HP
requant path also uses single panels when bias is absent and its pitch is nonzero.

**Packing and im2col**

Direct pack, slide and im2col calls require a registered combination of view types
and, for im2col, kernel size, stride and dilation. Their factories return an
empty callable for an unknown combination. Pack and slide take two input
element extents and two physical output tile counts. Their memref adapters
accept the legacy four-dimensional output size. The two outer dimensions select
the destination grid, and the output view defines the inner tile.

For a row-major source `T[M,N]`, pack and slide accept input byte strides
`{P, sizeof(T)}` with `P >= N * sizeof(T)`. The registered RVV and IME2
row kernels pack the requested physical grid, filling extra tiles with the
supplied pad element. Each native specialization uses the alignment of its
actual loads and stores. Unaligned offsets or pitches use byte accesses or
the scalar implementation. Slide offsets are measured in input elements.

Im2col takes two spatial input and output extents and a window subrange.
For IME2 INT8 IC4 windows of 3×4, 6×8 and 7×8 at stride two, whole-row
assembly requires no padding and `in_stride[1] == 4`. The output width must
be at least MB and divisible by 16. The slice must span complete rows and
complete M tiles, with `out_stride[1]` equal to the tile size in bytes.
When enabled, vector intrinsics can also handle full M tiles starting within
a row or crossing row boundaries. The scalar kernel writes data and padding
within the declared bounds of a partial final M tile.

The RVV VLEN256 7×8 IC4 window accepts slices starting or ending inside a
row. It uses byte-vector copies when a source row or destination panel is
unaligned for the 64-bit scatter kernel.

</details>

<details>
<summary><strong>RVV · Fused INT8 im2col and pack</strong></summary>

The public MB8/KB8, 6x6, stride-two instance treats `in_stride[1] == 4` as
four tightly packed INT8 channels. It packs full same-row tiles using the
runtime vector length and honors byte pitches for input rows and both packed
output axes. Explicit padding, other pixel strides and incomplete or row-crossing
tiles use the scalar reference.

</details>

<details>
<summary><strong>RVV · Sigmoid and Swish numerical behavior</strong></summary>

RVV Sigmoid and Swish require contiguous input and output. Both FP16 and FP32
kernels use range reduction for the exponential and refine the reciprocal
estimate twice. The two ln2 terms share the same integer multiplier.

Swish computes `alpha*x` in FP32, promoting FP16 inputs first. QuickGelu uses
this path with `alpha=1.702f` when `GeluErf` receives `precision_mode=1` or a
null configuration.

The reference `x*sigmoid(RN_f32(alpha*x))` rounds the product to FP32 before
evaluating the sigmoid. Comparing against `x*sigmoid(alpha*x)` instead includes
the effect of product rounding in the measured error.

The repository omits the original K3 sample list. QEMU 9.0.50 runs at
VLEN256 and VLEN1024 reproduced the reported maxima under round-to-nearest,
ties-to-even. Both QuickGelu comparisons used `x = i / 4096` for every integer
`i` from `-43318` to `43318` inclusive.

| Operation and QEMU test conditions | Max. observed error |
| :--- | ---: |
| **FP16 Sigmoid and Swish** (`alpha=1`)<br>All 63,488 finite FP16 bit patterns | One FP16 step |
| **FP32 Sigmoid and Swish** (`alpha=1`)<br>`OrdinaryUnaryInputs()` | 3 ULP |
| **FP32 QuickGelu**<br>Product rounded to FP32 first | 3 ULP |
| **FP32 QuickGelu**<br>Product evaluated without prior FP32 rounding | 18 ULP |

With the unrounded product, 4,525 of 86,637 QuickGelu results exceeded 5 ULP.
These results apply only to the tested inputs, alpha values and rounding mode.
The unrounded-product comparison exceeds both the 4 and 5 ULP targets.

[`RvvUnaryPrecisionTest`](tests/unit-tests/rvv/test_unary.cc) covers the
numerical approximations, nonfinite inputs, FP16 saturation, tiny values
flushed to zero, zero lengths, vector tails, byte offsets and in-place operation.
Its QuickGelu regression uses a smaller sample and rounds the product first.
The kernels do not guarantee full IEEE special-value semantics or bitwise
agreement with scalar implementations.

</details>

<details>
<summary><strong>RVV · 8×8 pack contract</strong></summary>

The public `<2,2,8,8,false,false>` and `<4,4,8,8,false,false>` `spe_pack`
instances use dynamic VL and are registered without a fixed vector length.
The nine-argument interface takes both input byte strides, input and output
byte offsets, and both output block pitches. The kernel writes every declared
physical block, including padding beyond the logical M/K extents
and empty logical domains. Input, output and pad are element-aligned and
non-aliasing, and `pad_raw` must point to a valid element even for empty input.
Each 8×8 block is contiguous. Allocate space for all output blocks.

Integer loads and stores preserve signed zero and NaN payloads in inputs and pad.
K-tail loads use masks. Disabled lanes do not access memory. The kernel forms
`in + in_offset` even for empty input. For fully padded rows or blocks, it skips
source element address calculations and loads. The x16 and x32 specializations
share a private helper. The IME2 FP16 16x8 and 32x8 row kernels broadcast one
pad element when filling missing rows.

`SpePackContract.*` checks offsets, pitches, extra physical blocks, empty
domains, nonzero padding, bit patterns and all K tails against guard pages.
Run the RVV tests at VLEN256 and VLEN1024. The runtime-factory test identifies
the selected RVV function at both lengths. To test the scalar reference,
compile this test source with `SPINE_KERNEL_PACK_TEST_SCALAR`.

</details>

<details>
<summary><strong>IME1 · INT8 matrix DEQUANT to FP16</strong></summary>

The public `spe_mmt4d_quantize<int8_t,int8_t,_spe_fp16_,spe_kernel_block_m8n16k8,
false,EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>` tuple has scalar and IME1
implementations. Before using IME1, verify that the core has VLEN256.
The IME1 factory does not check vector length. Pack A as `[MC,KC,8,8]` and B
as `[NC,KC,16,8]`. The ordinary DEQUANT epilogue uses integer row and column
corrections and FP32 bias, scaling and clipping. It narrows to FP16 only
before storing valid lanes. This combination does not use HP arithmetic.

Offsets and strides are bytes. Packed A/B effective addresses and outer panel
pitches require four-byte alignment for the existing IME1 `vle32.v` loads.
FP32/INT32 epilogue storage requires four-byte alignment. FP16 output addresses
and pitches require two-byte alignment. Inner K panels are contiguous. Outer
panel pitches and output row pitches are independent. The kernel stores only
valid M and N positions.

- Allocate full physical panels for packed A and B. Zero-pad the K tail so
  the extra products leave the logical dot product unchanged.
- Supply 16 column corrections per N panel, even for the last partial panel.
  If you supply row corrections, provide 8 per M panel.
- Supply a scale for each valid column. Bias is optional. The kernel reads
  scales and bias only for valid columns. Omitted bias and row corrections
  remain null across tiles.
- Align `m_start` to 8 and `n_start` to 16. These offsets select epilogue
  panels independently of tensor base offsets.

With IME1 and [unit tests](#unit-tests-googletest) enabled, copy
`$PREFIX/bin/spine_test_ime1` to the device and run the
[focused tests](tests/unit-tests/ime1/test_mmt4d_quantize.cc) on a compatible
core from the directory containing the binary.

```bash
./spine_test_ime1 --gtest_filter='*Ime1Mmt4dQuantize*s8s8f16_m8n16k8*:*Ime1Mmt4dQuantize*F16Dequant*'
```

</details>

## License

MIT. See [LICENSE](LICENSE). Each source file carries an
[MIT](https://spdx.org/licenses/MIT.html) SPDX identifier. Check the license
notices in individual source files and the licenses included with each
dependency.
