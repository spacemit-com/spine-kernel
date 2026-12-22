<div align="center">

# spine-kernel

**面向 SpacemiT RISC-V 的推理算子库**

[![版本 0.5.0](https://img.shields.io/badge/version-0.5.0-1D65A6.svg)](VERSION_NUMBER)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-1D65A6.svg)](CMakeLists.txt)
[![CMake 3.27+](https://img.shields.io/badge/CMake-3.27%2B-1D65A6.svg)](CMakeLists.txt)
[![SpacemiT IME1 / IME2](https://img.shields.io/badge/SpacemiT-IME1%20%2F%20IME2-007E83.svg)](doc/operators/INDEX.md#架构与选择)
[![RISC-V RVV](https://img.shields.io/badge/RISC--V-RVV-007E83.svg)](doc/operators/INDEX.md#架构与选择)

**[快速开始](#快速开始)** &emsp;
**[算子索引](doc/operators/INDEX.md)** &emsp;
**[构建指南](#构建指南)** &emsp;
**[RISC-V](#交叉编译与-risc-v-设备测试)** &emsp;
**[单元测试与基准测试](#单元测试与基准测试)** &emsp;
**[已知限制](doc/operators/INDEX.md#已知限制)**

[English](README.md) · **简体中文**

</div>

---

## 项目简介

`spine-kernel` 直接在应用的缓冲区上执行推理算子。通过同一套 C++17 接口，你可以在 x86-64 Linux 上验证标量实现，也可以在支持 RISC-V 向量扩展（RVV）、SpacemiT IME1 或 IME2 的处理器上运行优化内核。

- **内存布局**　支持步长的视图可直接传入字节偏移和步长。分块矩阵的布局由 [spine-tensor-types](https://github.com/spacemit-com/spine-tensor-types) 描述。
- **内核分派**　工厂函数根据目标核、数据类型和操作选择内核。选择条件不变时，可复用返回的函数。
- **算子融合**　部分 INT8 矩阵乘内核可在写回结果前完成补偿、加偏置、缩放和裁剪。

[算子索引](doc/operators/INDEX.md#专题导航)收录了 **79 个内核名**。下表按公共工厂的候选后端计数，同一内核可计入多个后端。

| 后端 | 内核名数 | 算子示例 |
| :--- | ---: | :--- |
| **Scalar** | 77 | [逐元素加法](doc/operators/pointwise.md#spe_binary) |
| **RVV** | 52 | [按行求最大值](doc/operators/reduce.md#spe_reduce_max_nc) |
| **IME1** | 3 | [量化矩阵乘](doc/operators/matrix.md#spe_mmt4d_quantize) |
| **IME2** | 26 | [分块打包](doc/operators/pack.md#spe_pack_v2) |

## 快速开始

**1. [获取依赖](#获取依赖)** → **2. [构建与安装](#构建与安装)** → **3. [运行示例](#运行第一个内核)**

在 **x86-64 Linux** 上准备 CMake 3.27 或更高版本、Ninja、支持 C++17 的 GCC、`curl`、`tar` 和 `sha256sum`。从仓库根目录执行命令。运行示例无需 RISC-V 硬件。

### 获取依赖

默认配置从私有服务器获取运行时。以下命令下载公开发布的依赖包，并在解压前校验 SHA-256。

> **说明 · 运行时 SDK**
>
> 构建只需 [Spine Runtime SDK](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) 中的 `include/spert_arch_info.h`。请使用下方的 SDK 发布包，GitHub 自动生成的源码包不含该头文件。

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

### 构建与安装

选择一种 Linux 构建方式。三种方式的安装目录相互独立。

| 目标平台与编译器 | 安装目录 |
| :--- | :--- |
| [x86-64 · 主机 GCC](#x86-64-linux) | `build/host/install` |
| [RV64 · SpacemiT GCC](#交叉编译与-risc-v-设备测试) | `build/rv64/install` |
| [RV64 · SpacemiT Clang](#交叉编译与-risc-v-设备测试) | `build/rv64-clang/install` |

#### x86-64 Linux

```bash
cmake -S . -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_SOURCE_DIR_SPINE-TENSOR-TYPES="$PWD/build/deps/types" \
  -DFETCHCONTENT_SOURCE_DIR_SPINE-RUNTIME="$PWD/build/deps/runtime" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/host/install" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/host --parallel 4
cmake --install build/host
```

### 运行第一个内核

将以下程序保存为 `build/host/add.cc`。它通过工厂函数查找 FP32 加法内核，对两个向量逐元素相加，并检查每个输出值。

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

编译并运行程序。

```bash
c++ -std=c++17 -O2 -Ibuild/host/install/include build/host/add.cc \
  build/host/install/lib/libspekernel.a -latomic -o build/host/add
./build/host/add
```

**预期输出**

```text
[5, 5, 5, 5]
```

- **参数单位**　每个缓冲区指针后依次传入字节偏移和字节步长。最后三个参数分别表示两个输入和一个输出的元素个数。
- **内核选择**　本例中 `march=0` 选中标量 FP32 加法内核。输入和输出均须连续存储，步长为 `sizeof(float)`。在设备上请传入[目标核的实际架构信息](doc/operators/INDEX.md#架构与选择)。部分组合没有标量回退，调用前请检查工厂返回的函数是否为空。

## 查找算子

`spine-kernel` [0.5.0](VERSION_NUMBER) 的算子索引按 9 个专题收录了 79 个内核名，并提供 13 个完整的 C++17 示例。

[算子索引](doc/operators/INDEX.md#专题导航) · [常用需求](doc/operators/INDEX.md#常用需求) · [完整示例](doc/operators/INDEX.md#完整示例) · [调用约定](doc/operators/INDEX.md#调用约定)

## 构建指南

### 在 CMake 工程中接入

将本库源码放在 `third_party/spine-kernel` 下。如果已有名为 `app` 的 C++17 目标，请在 `project()` 和目标定义之后添加以下两行。

```cmake
add_subdirectory(third_party/spine-kernel)
target_link_libraries(app PRIVATE spekernel)
```

配置上层工程时，传入[主机端构建](#x86-64-linux)中的两个 `-DFETCHCONTENT_SOURCE_DIR_` 选项，并将两个依赖目录设为解压后的绝对路径。`spekernel` 目标会传递公开头文件路径和张量类型依赖。使用工厂函数时，请包含 [`<spe_kernel_cxx_helper.h>`](inc/spe_kernel_cxx_helper.h)。

### 交叉编译与 RISC-V 设备测试

在 x86-64 Linux 主机上[获取依赖](#获取依赖)后，可直接交叉编译，跳过主机库构建。0.7.6 版的 x86-64 和 RISC-V SDK 提供相同的架构头文件，构建本库无需链接 SDK 中的二进制库。

#### 选择工具链

> **重要 · 工具链路径**
>
> 将 `/path/to/spacemit-toolchain` 替换为 SpacemiT Linux 工具链的绝对路径。在同一终端、仓库根目录下运行后续主机命令。

```bash
export RISCV_ROOT_PATH=/path/to/spacemit-toolchain
```

编译器与配套的 sysroot 应位于同一工具链根目录。两个工具链文件都先查找 `sysroot/`，再查找 `sysroots/rva22/`。

**展开并执行其中一组配置。** 更换编译器或工具链版本时，请使用新的构建目录。

<details>
<summary><strong>GCC</strong> · SpacemiT 1.1.2 或 1.2.6</summary>

[GCC 工具链文件](cmake/linux_riscv64.toolchain.cmake)使用 `bin/riscv64-unknown-linux-gnu-g++`。已验证 SpacemiT 1.1.2（GCC 14.3）和 1.2.6（GCC 15.2）。

```bash
BUILD="$PWD/build/rv64"
TOOLCHAIN="$PWD/cmake/linux_riscv64.toolchain.cmake"
```

</details>

<details>
<summary><strong>Clang</strong> · SpacemiT 1.2.6</summary>

[Clang 工具链文件](cmake/linux_riscv64.clang.toolchain.cmake)使用 `bin/clang++`。已验证 SpacemiT 1.2.6（Clang 21.1）。

```bash
BUILD="$PWD/build/rv64-clang"
TOOLCHAIN="$PWD/cmake/linux_riscv64.clang.toolchain.cmake"
```

</details>

> **警告 · Clang 19.1**
>
> SpacemiT 1.1.2 中的 Clang 19.1 能通过 CMake 探测，但编译 [RVV 深度卷积内核](src/rvv/inner-kernel/spe_dwconv2d_nc_inner_kernel.h#L25)中的 `vsetvli` 指令时会报错。

#### 启用单元测试与基准测试

如只需静态库，可直接[构建并安装 RV64 库](#构建并安装-rv64-库)。两个选项默认均为 `OFF`，都要求 RVV 指令探测通过。

> **提示 · 一次配置即可**
>
> 两项可单独或同时启用。在下方 `cmake -S` 命令的 `-DCMAKE_TOOLCHAIN_FILE` 行后插入所选参数，保留行尾的 `\`。

**[单元测试（UT）](tests/CMakeLists.txt)**

CMake 先查找 GTest，未找到时会从配置的镜像自动下载 GoogleTest 1.15.0。

```text
-DSPINE_KERNEL_BUILD_TEST=ON \
```

**[基准测试](benchmarks/CMakeLists.txt)**

CMake 先查找 Google Benchmark，未找到时会从配置的镜像自动下载 1.8.5 版。

`spine-tcm` 仓库需要登录。以下示例使用本地 `spine-tcm` 3.0.2 源码。将 `/path/to/spine-tcm` 替换为包含 `include/spine_tcm.h`、`src/` 和 `vendor/` 的源码根目录绝对路径。

```text
-DSPINE_KERNEL_BUILD_BENCHMARKS=ON \
-DFETCHCONTENT_SOURCE_DIR_TCM="/path/to/spine-tcm" \
```

使用 **SpacemiT 1.2.6 中的 Clang 21.1** 构建基准测试时，还需追加以下参数。TCM 的 C 源码用到了 `Zihintpause` 扩展中的 `pause` 指令。

```text
-DCMAKE_C_FLAGS=-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii \
```

<details>
<summary><strong>可选 · 离线构建或无法访问镜像</strong></summary>

保留上面所选的编译选项，按需追加对应的源码路径参数。将占位路径替换为本地源码根目录的绝对路径。

```text
-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="/path/to/googletest" \
-DFETCHCONTENT_SOURCE_DIR_GOOGLE_BENCHMARK="/path/to/benchmark" \
```

切回自动下载时，请使用新的构建目录，避免沿用 CMake 缓存中的源码路径或 `FETCHCONTENT_FULLY_DISCONNECTED=ON` 设置。

</details>

#### 构建并安装 RV64 库

默认安装静态库。若已[启用单元测试或基准测试](#启用单元测试与基准测试)，以下命令会将所选程序一并安装到 `$PREFIX/bin`。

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

[编译算子示例](doc/operators/INDEX.md#运行示例)时，使用 `$PREFIX/include` 下的头文件并链接 `$PREFIX/lib/libspekernel.a`。

### 单元测试与基准测试

在主机上[启用所需选项](#启用单元测试与基准测试)并[完成安装](#构建并安装-rv64-库)后，将对应程序复制到支持相应指令的 RISC-V 设备。**在设备上**进入程序所在的可写目录，再运行以下命令。

#### 单元测试（GoogleTest）

**主机安装路径**　`$PREFIX/bin/spine_test`

先列出并运行一个 [FP32 逐行最大值用例](tests/unit-tests/rvv/test_reduce_max_nc.cc)，输入为 128 行、每行 64 个通道，再运行 [RVV 打包测试](tests/unit-tests/rvv/test_pack_contract.cc)。GoogleTest 使用通配符筛选。

```bash
ut_filter='*RvvReduceMaxNcf32f32_none*_C64_N128_*'
./spine_test --gtest_list_tests --gtest_filter="$ut_filter"
./spine_test --gtest_filter="$ut_filter" --gtest_output=xml:reduce-max.xml
./spine_test --gtest_filter='SpePackContract.*'
```

**预期结果**　首个筛选条件匹配 1 个用例，结果写入 `reduce-max.xml`。打包测试运行 7 个用例。

用 `./spine_test --gtest_list_tests` 查看全部用例。确认目标核支持涉及的所有后端后，可执行 `./spine_test` 运行完整测试集。

#### 基准测试（Google Benchmark）

**主机安装路径**　`$PREFIX/bin/spine_bench_rvv`

Google Benchmark 使用正则表达式筛选。先确认只列出 1 个与单元测试形状相同的 [FP32 逐行最大值用例](benchmarks/kernels/bench_reduce_max_nc.cc)，再重复测量 3 次。

```bash
bench_filter='^bench_reduce_max_nc<RvvBackend, float>/c:64/n:128/'
./spine_bench_rvv --benchmark_list_tests=true --benchmark_filter="$bench_filter"
./spine_bench_rvv --benchmark_filter="$bench_filter" --benchmark_repetitions=3 \
  --benchmark_out=reduce-max.json --benchmark_out_format=json
```

**预期结果**　`reduce-max.json` 中应有 `aggregate_name` 为 `median` 的记录。核对 `time_unit` 后比较 `real_time`，保持物理核、构建选项和输入形状一致。可用 QEMU 验证功能，计时请使用目标硬件。

### 构建选项

以下列出各选项的默认值。配置 CMake 时，用 `-DNAME=value` 指定新值。

- **优化后端**　各后端分别通过[对应的指令探测](src/CMakeLists.txt)后编入库中。
  - `SPINE_KERNEL_ENABLE_RVV=ON`
  - `SPINE_KERNEL_ENABLE_IME1=ON`
  - `SPINE_KERNEL_ENABLE_IME2=ON`
- **动态库**　默认生成静态库，开启后生成动态库。<br>
  `SPINE_KERNEL_BUILD_SHARED_LIB=OFF`
- **单元测试**　启用后，RVV 探测通过时会添加 [GoogleTest 测试目标](#单元测试googletest)。<br>
  `SPINE_KERNEL_BUILD_TEST=OFF`
- **基准测试**　启用后，RVV 探测通过时会添加[基准测试目标](#基准测试google-benchmark)。需要 Google Benchmark 和 `spine-tcm` 源码。<br>
  `SPINE_KERNEL_BUILD_BENCHMARKS=OFF`

顶层 CMake 声明了 `SPINE_KERNEL_ENABLE_AME` 选项，当前版本尚未接入 AME 后端。使用 Ninja 时，请显式设置 `CMAKE_BUILD_TYPE`。

## 验证范围与限制

标量后端默认编入库中。使用优化后端时，编译器必须能识别相应指令，目标处理器也必须支持这些指令。工厂查找成功表示找到了已注册的实现。请根据实际配置核对[已知限制](doc/operators/INDEX.md#已知限制)和[验证结果](doc/operators/INDEX.md#构建与验证)。

例如，部分 IME2 内核的结果会受到 [INT8 累加顺序](doc/operators/matrix.md#okf-008)的影响。[单核计时记录](doc/operators/matrix.md#验证范围)仅覆盖所列的两种形状，计时不含工厂查找。

## 内核实现说明

<details>
<summary><strong>V2 接口 · 类型化矩阵乘与打包</strong></summary>

**类型与头文件**

标量存储类型由 `spine-tensor-types` 提供。使用 `IsBitSet` 或 `AnyBitSet` 时需包含 `spe_kernel_op_types.h`。`numeric_limits_min` 和 `numeric_limits_max` 仍在 `spe_kernel_data_types.h` 中定义。

包含 `spe_kernel_cxx_v2.h` 后，可直接调用 MMT4D 和打包内核，也可通过工厂函数选择实现。`spe_kernel_func_types_v2.h` 在 `mlir::speir::spekernel` 命名空间中定义了 `spe_mmt4d_v2_function_def`、`spe_pack_v2_function_def`、`spe_pack_slide_v2_function_def` 和 `spe_im2col_pack_2d_v2_function_def`。直接调用矩阵乘内核时，函数指针类型为 `spe_mmt4d_v2_function_def<Lhs, Rhs, Out> *`。

V2 工厂通过 C++ 类型接收操作数布局。`get_spe_mmt4d_function_v2` 根据右矩阵的块内排列选择普通 MMT4D 或右矩阵转置的实现，根据输出块布局选择稠密写回或分块写回。已注册的矩阵乘入口共用 `spe_mmt4d_function_def`。各类打包工厂也沿用各自原有的可调用类型。

**FP32 分块矩阵乘示例**

`spe_mmt4d_v2` 和 `spe_mmt4d_quantize_v2` 的每个操作数后都跟着一组 `const std::array<int64_t, 2>&` 类型的有符号字节步长。下面的示例计算 FP32 矩阵块的乘积。右矩阵块内按 K、N 顺序存储，最后两个偏移量用于定位后处理数据。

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

**矩阵乘的分派与步长**

在 `spekernel` 命名空间直接调用未指定后端的矩阵乘内核时，会使用已编译的标量实例。两个矩阵乘内核的四个模板参数依次为左矩阵视图、右矩阵视图、输出视图和后处理掩码。直接调用要求库中已有对应组合的实例。物理等价的折叠布局和更严格的对齐声明可映射到同一个物理块。

要在运行时按架构选择实现，可将相同的三个视图类型传给 `get_spe_mmt4d_function_v2`。未注册的组合会返回空函数。内存引用适配器 `spe_mmt4d_entry_v2` 先应用各操作数的有符号字节偏移，再将原始步长数组传给类型化内核。

对于行优先的输出矩阵 `C[M,N]`，若字节行距 `P >= N * sizeof(T)`，则传入 `out_stride = {MB * P, P}`。同一行中的相邻元素连续存储。打包后的左右矩阵各自使用独立的块间距。`m_start` 和 `n_start` 用于定位后处理元数据。

IME1 重量化路径可根据右矩阵和元数据的面板间距，在一次调用中处理多个 N 面板。反量化汇编每次处理一个 N 面板。没有偏置且偏置间距非零时，HP 重量化路径也逐个处理 N 面板。

**打包与图像展开**

直接调用 Pack、Slide 和 Im2Col 时，输入输出视图类型的组合必须已注册。Im2Col 还要求窗口大小、步幅和膨胀率匹配。工厂找不到对应组合时返回空函数。

- **Pack 和 Slide** 直接接收输入的两维元素个数和输出的两维物理块数。工厂返回的适配器仍接收原有的四维输出尺寸，前两维确定目标网格，输出视图定义块内布局。
- **行优先输入** `T[M,N]` 的字节步长为 `{P, sizeof(T)}`，其中 `P >= N * sizeof(T)`。已注册的 RVV 和 IME2 行打包内核会写满请求的物理网格，并用传入的填充值补齐额外的块。各特化按实际读写指令确定对齐要求。若偏移或间距不满足要求，则采用字节访问或标量实现。Slide 的滑动位移按输入元素计。
- **Im2Col** 接收输入和输出各自的两维空间尺寸及窗口子区间。对于步幅为 2、输入通道数为 4 的 IME2 INT8 路径，3×4、6×8 和 7×8 窗口的整行汇编要求无填充且 `in_stride[1] == 4`。输出宽度须至少为 MB 且能被 16 整除。切片须覆盖完整的行和完整的 M 块，`out_stride[1]` 须等于一个块的字节数。启用向量内建函数后，还可处理从行内开始或跨行的完整 M 块。最后一个 M 块不足整块时，标量内核只在声明的块范围内写入数据和填充值。
- **RVV VLEN256** 的 V2 7×8 四通道窗口允许切片从行内开始或结束。源行或目标面板不满足 64 位分散存储的对齐要求时，使用字节向量复制。

</details>

<details>
<summary><strong>RVV · INT8 Im2Col 与打包融合</strong></summary>

公开的 MB8、KB8、6×6 窗口、步幅 2 特化将 `in_stride[1] == 4` 视为紧密排列的四个 INT8 通道。它根据运行时向量长度打包同一行内的完整块，遵循输入行的字节间距和打包输出两个维度的字节步长。显式填充、其他像素步长、非整块或跨行块均使用标量参考实现。

</details>

<details>
<summary><strong>RVV · Sigmoid 与 Swish 的数值行为</strong></summary>

RVV Sigmoid 和 Swish 要求输入和输出连续存储。FP16 和 FP32 内核计算指数函数时均采用区间缩减，并对倒数估计值做两次残差修正。两个 ln2 缩减项使用相同的整数因子。

Swish 先将 FP16 输入提升到 FP32，再以 FP32 计算 `alpha*x`。QuickGelu（`GeluErf` 设置 `precision_mode=1` 或传入空配置指针）沿用这条路径，取 `alpha=1.702f`。

以 `x*sigmoid(RN_f32(alpha*x))` 为参考时，先将乘积舍入到 FP32，再计算 Sigmoid。以 `x*sigmoid(alpha*x)` 为参考时，测得的误差还包括这一步舍入带来的影响。

仓库中未附原始 K3 测试的样本清单。在 QEMU 9.0.50 中，VLEN256 和 VLEN1024 两种配置均复现了历史记录中的最大误差。测试采用就近舍入、中点取偶。两组 QuickGelu 对比均取 `x = i / 4096`，其中 `i` 遍历 `-43318` 至 `43318` 的全部整数，含两端。

| 算子与 QEMU 测试条件 | 实测最大误差 |
| :--- | ---: |
| **FP16 Sigmoid 和 Swish**（`alpha=1`）<br>全部 63,488 个有限 FP16 位型 | 相邻 FP16 值的间隔 |
| **FP32 Sigmoid 和 Swish**（`alpha=1`）<br>`OrdinaryUnaryInputs()` | 3 ULP |
| **FP32 QuickGelu**<br>乘积先舍入到 FP32 | 3 ULP |
| **FP32 QuickGelu**<br>乘积不预先舍入到 FP32 | 18 ULP |

这些结果只适用于所测输入、`alpha` 和舍入模式。乘积不预先舍入时，QuickGelu 的最大误差超过了 4 ULP 和 5 ULP 两个目标，86,637 个结果中有 4,525 个超过 5 ULP。

[`RvvUnaryPrecisionTest`](tests/unit-tests/rvv/test_unary.cc) 覆盖数值近似、非有限输入、FP16 饱和、极小尾值清零、零长度、向量尾部、字节偏移和原位操作。其中的 QuickGelu 回归测试使用较小的样本集，参考值先将乘积舍入到 FP32。内核不保证完整的 IEEE 特殊值语义，也不保证与标量实现逐位一致。

</details>

<details>
<summary><strong>RVV · 8×8 打包的调用约定</strong></summary>

`spe_pack` 的 `<2,2,8,8,false,false>` 和 `<4,4,8,8,false,false>` 两个公开实例使用动态向量长度（VL），注册时未限定向量长度。它们保留九参数的字节寻址内存引用接口，使用输入的两维字节步长、输入输出偏移和输出的两维块间距。

每个声明的物理块都会被写入，包括超出逻辑 M、K 范围的填充区域。即使逻辑输入为空，也会写满声明的物理块。输入、输出和填充值须按元素对齐且互不重叠。即使输入为空，`pad_raw` 也必须指向一个有效元素。每个 8×8 块内部连续，调用方须为所有输出块分配足够的空间。

内核使用整数读写，以保留输入和填充值中零的符号位及 NaN 的载荷。加载 K 维尾部时使用掩码，关闭的向量通道不会访问内存。即使逻辑输入为空，内核也会计算输入基址 `in + in_offset`。对于全填充的行或块，内核跳过源元素地址计算和读取。现有的 x16 和 x32 特化共用内部辅助函数。IME2 FP16 的 16×8 和 32×8 行内核通过广播一个填充元素补齐缺失的行。

`SpePackContract.*` 检查偏移、间距、额外物理块、空输入、非零填充值和位模式，并使用内存保护页检测所有 K 维尾部的越界访问。请在 VLEN256 和 VLEN1024 下分别运行 RVV 测试。运行时工厂测试会核对两种向量长度下实际选中的公开 RVV 函数。单独编译该测试源文件时，可定义 `SPINE_KERNEL_PACK_TEST_SCALAR` 测试标量参考实现。

</details>

<details>
<summary><strong>IME1 · INT8 矩阵乘反量化为 FP16</strong></summary>

`spe_mmt4d_quantize<int8_t,int8_t,_spe_fp16_,spe_kernel_block_m8n16k8,false,EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>` 同时提供标量和 IME1 实现。IME1 工厂不检查向量长度。调用方须在使用前确认目标核的 VLEN 为 256 位。矩阵 A 和 B 的打包布局分别为 `[MC,KC,8,8]` 和 `[NC,KC,16,8]`。该组合使用普通 DEQUANT 后处理。行列补偿使用整数，偏置、缩放因子和裁剪使用 FP32，仅在最终写回有效向量元素前转换为 FP16。该组合不使用 HP 算术。

偏移和步长均以字节计。使用 IME1 的 `vle32.v` 加载时，打包后的 A、B 有效地址及外层面板间距须按 4 字节对齐。FP32 和 INT32 后处理数据按 4 字节对齐，FP16 输出地址及间距按 2 字节对齐。

内层 K 面板连续存储，外层面板间距与输出行距彼此独立。内核只写入有效 M、N 范围内的结果。

- 为打包后的 A、B 分配完整的物理面板。将 K 尾部补零，避免额外的乘积改变逻辑点积。
- 每个 N 面板须提供 16 个列补偿值，末尾不足 16 列时也一样。若提供行补偿，每个 M 面板须提供 8 个值。
- 每个有效列须提供一个缩放因子。偏置可选。内核只读取有效列的缩放因子和偏置。未提供的偏置和行补偿在遍历各块时保持为空。
- `m_start` 须为 8 的整数倍，`n_start` 须为 16 的整数倍。两者用于定位后处理面板，独立于张量基址偏移。

启用 IME1 和[单元测试](#单元测试googletest)后，将 `$PREFIX/bin/spine_test_ime1` 复制到设备，进入程序所在目录，在支持相应指令的处理器核上运行[专项测试](tests/unit-tests/ime1/test_mmt4d_quantize.cc)。

```bash
./spine_test_ime1 --gtest_filter='*Ime1Mmt4dQuantize*s8s8f16_m8n16k8*:*Ime1Mmt4dQuantize*F16Dequant*'
```

</details>

## 许可证

采用 MIT 许可证，见 [LICENSE](LICENSE)。各源文件均带有
[MIT](https://spdx.org/licenses/MIT.html) 的 SPDX 许可标识。请查阅各源文件的许可
声明和各依赖包随附的许可证文件。
