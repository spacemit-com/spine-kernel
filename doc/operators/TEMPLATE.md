# OKF 0.3 条目模板与复核方法

[接口索引](INDEX.md) · [编写与复核](#编写与复核) · [构建与链接](#构建与链接) · [数值与边界](#重测数值与边界) · [K3 复测程序](#k3-复测程序)

每个公开内核名有一个三级标题。相同名字的后端、重载和调用方式放在同一条目内。状态与证据必须能对应到特定查找条件，分类页可共享相同的头文件、版本和性能说明。

````markdown
### spe_xxxx

**Scope**　spekernel　**语义分类**　unary / binary / nn / cv / layout / utility
**状态与证据**　指定构建、入口、类型、布局、后处理组合以及状态。分开列出可调用条件、已知失败和未验证项。

**架构**　公开直调命名空间、CPU 特性、向量字节数、工厂顺序及未命中行为。
**模板参数**　说明编译期类型、分块、枚举、布尔位、几何参数和已注册组合。

**接口**
```cpp
// 列出直调声明、工厂签名和必要的返回可调用类型，保留默认值和重载约束。
```

**语义**　给出参考公式，注明累加精度、窄化、零点、舍入、饱和及边界。
**调用约束**　说明各输入输出的形状、布局、偏移和各维步长单位、连续性、对齐、有效范围、重叠及尾块。列出工作区和辅助指针的大小、所有权、生命周期、可空条件。
**特化与陷阱**　写明已注册参数、失败方式、回退条件，以及容易误用的反例。
**最小示例**　提供可编译的调用或工厂选择，给出预期返回、内存布局和适用配置。
**性能说明**　陈述有依据的实现特征，实测数字附环境和方法。
````

## 编写与复核

- 按[状态规则](INDEX.md#状态判定)标注组合。没有可运行实现时用失败诊断取代可用示例。
- 连续性使用 `contiguous`、`strided` 或 `restricted`。有 stride 参数仍需检查实现是否真正使用。
- 允许用等价布局或域合并展示相同组合。合并后不得形成查找表之外的笛卡尔积。
- 对于返回 `std::function` 的工厂，明确列出返回函数接收的参数。尤其要区分 V2 直调视图与工厂返回的原始指针接口。
- 在对应算子专题记录新增问题的编号、复现条件、受影响构建和规避方式，并更新[已知限制](INDEX.md#已知限制)。注明已合入的修复提交或当前未确认的事项。核对[验证维度](INDEX.md#怎样读每一格)和[复核方法](#复核方法)，不要根据工厂地址填充数值结论。
- 将布局图、容量计算和调用示例放在对应的算子专题。新增完整示例须用安装头编译链接并核对输出，再加入[示例目录](INDEX.md#完整示例)。
- 同步[接口索引](INDEX.md)、[需求导航](INDEX.md#常用需求)和[验证记录](INDEX.md#构建与验证)。修改参数表后，对照工厂实现逐项核实候选顺序、类型和形状条件。涉及注册或状态变化时保留旧记录的适用版本，重新采集证据，勿用旧证据证明新实现。

## 复核方法

### 构建与链接

按[构建说明](../../README.md#build-guide)配置独立构建目录。使用 `cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_INSTALL_PREFIX="$PREFIX"`。交叉构建还须设置 `RISCV_ROOT_PATH`，选择 `-DCMAKE_TOOLCHAIN_FILE=cmake/linux_riscv64.toolchain.cmake` 或 `-DCMAKE_TOOLCHAIN_FILE=cmake/linux_riscv64.clang.toolchain.cmake`，并设置 `-DSPINE_KERNEL_BUILD_TEST=ON`。执行 `cmake --build "$BUILD"` 和 `cmake --install "$BUILD"`。按[构建代号](INDEX.md#构建代号)选源码。`rvgcc117` 和 `rvclang117` 直接使用 `384b00c`，无需再应用 !117。其余历史构建使用 `4f59011`。

用对应的安装头和 `libspekernel.a` [编译运行示例](INDEX.md#运行示例)。依赖架构位的探针另加 `spine-runtime` 的公开 include 目录。对每个非模板工厂按重载的精确签名取函数指针并链接。用 `llvm-nm -g --defined-only` 按原始符号去重，只统计四个后端中函数名与索引完全相同的 T/W 定义，排除适配器、工厂和私有辅助函数。

### 核对接口与分派

1. 从[接口索引](INDEX.md)找到参数表，将类型、枚举、模板实参及参数顺序与[公共接口定义](../../inc/spe_kernel_func_types.h)及[工厂实现](../../src/spe_kernel_cxx_helper.cc)逐项对照。核实后端的编译条件、架构掩码、向量宽度与回退顺序。
2. 按 `compile_commands.json` 的编译参数预处理各后端，提取启用的表和直接分支。基线共 1,290 行表项，另有 5 个直接分支，来自两种 memcpy、两种 RVV Softmax NC 类型及 scalar Slide Shuffle。量化 MMT4D 的 V1、V2 标量表各有一行重复，按后端、参数元组和附加条件去重后为 1,293 个键。
3. 将同一组参数代入[查找示例](INDEX.md#工厂查找示例)。scalar 取 0，RVV 取 rvv 位和 32 字节，IME1 取 ime 位掩码 1，IME2 取掩码 2 和 128 字节。查找条件另有向量字节要求时优先用该值。对非 PIE 探针用 `std::function::target` 取真实函数指针并比对 `llvm-nm -gC --defined-only` 的地址。`spe_fill_n` 目标函数的值指针是 `const void*`。
4. 合成架构位只用于查找。七套成功构建共检查 7,955 次分派，即两套各 745 次、五套各 1,293 次。实际执行前核实 CPU 支持所选路径。从[调用示例](INDEX.md#完整示例)或 [K3 复测程序](#k3-复测程序)复制代码，分别核对返回值、数值和保护区。对比[已知问题](INDEX.md#已知限制)与[工作区容量](INDEX.md#工作区容量)。跨版本用完整的工厂名称和参数关联结果，旧编号只用于追溯当时的结论。

### K3 项目回归

在 K3 上确认目标核的实际向量长度，在匹配核簇运行对应二进制。按[项目回归](INDEX.md#项目回归)选择测试套件，各设 `GTEST_TOTAL_SHARDS=8`，`GTEST_SHARD_INDEX` 遍历 0 至 7，每片独立保存 XML。诊断复跑单列。

## 重测数值与边界

### 标量对照

历史测试选取 12 个算子的 171 个 `stable` 标量登记键，共 340 例。两套本机库各运行一次，五套交叉库分别在 QEMU、K3 X100、K3 A100 运行，共 5,780 次，数值和输出保护区全部通过。QEMU 只作补充。复测时按下表构造输入，按[调用示例](INDEX.md#完整示例)核对精确工厂参数，传 `march=0`，逐项比较独立参考值。偏移后仍须满足自然对齐。

给输出前后各留 8 个保护元素并预填 117。Unpack 的行间留白也填 117。分别核对有效输出、布局、填充值和保护区。

| 算子 | 键数 / 用例数 | 输入与参考判定 |
| --- | ---: | --- |
| Binary | 76 / 150 | 长度 32 和 17，单侧广播与逐元素，PReLU 广播只用右侧斜率。幂指数为 1 或 2。整数除法向零截断 |
| Cast | 18 / 36 | 长度 16 和 17，输入为 0 至 255 范围内的可精确表示整数 |
| Quantize、Dequantize | 12 / 24 | 两行各 16 或 17 个元素，空零点和逐行零点。检查最近偶数舍入、正负半整数、饱和及整数极值反量化。避免把浮点数形式的 INT32_MAX 转回 int32 |
| LayerNorm、RMSNorm | 4 / 8 | 长度 16 和 17，以 double 计算参考。逆标准差或逆均方根误差小于 1e−6，输出误差至多为 max(1, abs(ref)) 乘 FP16 的 1e−3 或 FP32 的 2e−6 |
| NC 规约 | 12 / 24 | L2、求和、平均、最大值。3 行，通道数为 16 或 17，行距多 3 个元素。按登记条件裁剪，核对目标类型存储值 |
| Pack、Unpack | 40 / 80 | 正反映射独立计算。含单块、跨块、双维尾块、额外行距与块排列。双转置 Unpack 仅测试完整块 |
| Im2Col | 9 / 18 | 秩 1 至 3，各维窗口宽度 3。完整展开与从位置 1 开始的切片，后者取 3 通道中的前 2 个，末维膨胀率 2 |

除归一化的显式容差外，其余用例比较目标精度下的精确存储值。上述小规模有限输入不涵盖任意形状、浮点环境或所有舍入边界。

### K3 专项

将下方[复测程序](#k3-复测程序)保存为当前目录的 `k3.cc`。对每套成功的交叉库单独编译，下面以 [SpacemiT Clang](INDEX.md#运行示例) 为例，`CXX`、目标参数和 sysroot 与构建库时一致。`PREFIX` 指向对应安装前缀，`RUNTIME_INCLUDE` 指向含 `spert_arch_info.h` 的目录。

```sh
SYSROOT="$RISCV_ROOT_PATH/sysroot"
if [ ! -d "$SYSROOT" ] && [ -d "$RISCV_ROOT_PATH/sysroots/rva22" ]; then
  SYSROOT="$RISCV_ROOT_PATH/sysroots/rva22"
fi
"$CXX" -O2 -std=c++17 --sysroot="$SYSROOT" \
  -march=rv64gcv_zfh_zvfh_zba_zicbop_xsmtvdotii -mabi=lp64d \
  -I"$PREFIX/include" -I"$RUNTIME_INCLUDE" k3.cc \
  "$PREFIX/lib/libspekernel.a" -latomic -o k3
```

部署到 K3 后，在已分配的匹配核簇分别执行。下面以 CPU 0 属于 X100、CPU 8 属于 A100 的设备为例。其他设备按实际 CPU 编号调整。分别记录构建、核簇和退出码。

```sh
taskset -c 0 ./k3 x100
taskset -c 8 ./k3 a100
```

X100 检查 `vlenb=32`，预期 52 条 ReLU 结果。A100 检查 `vlenb=128`，另有 8 条 Unpack 结果，共 60 条。以上数量都不含表头。程序核对工厂返回的函数指针，并分别报告数值和输出前后各 128 个保护元素的检查结果。退出码 0 表示本组通过，1 表示分派、数值或保护区检查失败，2 表示参数或向量长度不符。若结果缺行，先检查分派。

复测时分别对照 [RVV ReLU](pointwise.md#okf-001) 和 [IME2 Unpack](pack.md#okf-006) 的已知反例，记录基线和修复后的结果。

## K3 复测程序

<details><summary>展开用于核对 ReLU 和 Unpack 的 k3.cc</summary>

```cpp
// SPDX-License-Identifier: MIT
// K3 diagnostics. Pass x100 or a100 after binding to the matching cluster.
#include <riscv_vector.h>
#include <spe_kernel_cxx_helper.h>
#include <spert_arch_info.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace mlir::speir;
using namespace mlir::speir::spekernel;

namespace {
constexpr int    guard    = 128;
constexpr int8_t sentinel = -111;

bool report(int id, const char * name, const std::vector<int8_t> & y, int wrong) {
    const auto marked = [](int8_t v) {
        return v == sentinel;
    };
    const bool intact =
        std::all_of(y.begin(), y.begin() + guard, marked) && std::all_of(y.end() - guard, y.end(), marked);
    std::printf("%d\t%s\t%s\t%s\n", id, name, wrong ? "fail" : "pass", intact ? "pass" : "fail");
    if (wrong || !intact) {
        std::fprintf(stderr, "%d %s mismatches=%d guard_ok=%d\n", id, name, wrong, intact);
    }
    return wrong == 0 && intact;
}

bool relu(uint64_t march, bool vectorized) {
    using Fn            = decltype(&scalar::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Relu>);
    const auto fn       = get_spe_unary_quantize_function(march, typeid(int8_t), typeid(int8_t), spe_unary_op::Relu);
    const auto expected = vectorized ? &rvv::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Relu> :
                                       &scalar::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Relu>;
    if (!fn.target<Fn>() || *fn.target<Fn>() != expected) {
        return false;
    }
    bool ok = true;
    for (int ratio : { 1, 2 }) {
        const int iz = ratio == 1 ? 0 : -3, oz = ratio == 1 ? 0 : -2;
        for (int n : { 1, 7, 8, 15, 16, 31, 32, 33, 127, 128, 129, 256, 513 }) {
            std::vector<int8_t> x(n + 2 * guard), y(n + 2 * guard, sentinel);
            for (int i = 0; i < n; ++i) {
                x[guard + i] = static_cast<int8_t>((i * 73) % 256 - 128);
            }
            spe_unary_config cfg{};
            fn(x.data(), guard, 1, y.data(), guard, 1, n, &cfg, 1.0f, iz, 1.0f / ratio, oz);
            int wrong = 0;
            for (int i = 0; i < n; ++i) {
                const int value = std::max(0, int(x[guard + i]) - iz) * ratio + oz;
                wrong += y[guard + i] != std::clamp(value, -128, 127);
            }
            char label[64];
            std::snprintf(label, sizeof(label), "relu-r%d-n%d", ratio, n);
            ok &= report(vectorized ? 326 : 299, label, y, wrong);
        }
    }
    return ok;
}

bool unpack(uint64_t march, bool accelerated) {
    using Fn      = decltype(&scalar::spe_unpack<1, 1, 8, 8, false, false>);
    const auto fn = get_spe_unpack_function(march, 1, 1, 8, 8, false, false);
    const auto expected =
        accelerated ? &ime2::spe_unpack<1, 1, 8, 8, false, false> : &scalar::spe_unpack<1, 1, 8, 8, false, false>;
    if (!fn.target<Fn>() || *fn.target<Fn>() != expected) {
        return false;
    }
    bool ok = true;
    for (int n : { 8, 16, 32, 65 }) {
        const int  tiles  = (n + 7) / 8;
        const auto sample = [](int i, int j) {
            return int8_t((31 * i + 17 * j + 3 * (i / 8) + 5 * (j / 8) + i * j) % 251 - 125);
        };
        std::vector<int8_t> x(tiles * tiles * 64 + 2 * guard, -128), y(n * n + 2 * guard, sentinel);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                x[guard + ((i / 8) * tiles + j / 8) * 64 + (i % 8) * 8 + j % 8] = sample(i, j);
            }
        }
        fn(x.data(), guard, { tiles * 64, 64 }, y.data(), guard, { n, 1 }, { tiles, tiles, 8, 8 }, { n, n });
        int wrong = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                wrong += y[guard + i * n + j] != sample(i, j);
            }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "unpack-%dx%d", n, n);
        ok &= report(accelerated ? 816 : 797, label, y, wrong);
    }
    return ok;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    const bool ime2Core = std::strcmp(argv[1], "a100") == 0;
    if (!ime2Core && std::strcmp(argv[1], "x100") != 0) {
        return 2;
    }
    const auto vlenb = __riscv_vlenb();
    if (vlenb != (ime2Core ? 128 : 32)) {
        return 2;
    }
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = vlenb;
    arch.fields.core_ext_info.fields.rvv = 1;
    std::puts("id\tcase\tnumerical\tboundary");
    bool ok = relu(0, false);
    ok &= relu(arch.value, true);
    if (ime2Core) {
        arch.fields.core_ext_info.fields.ime = 2;
        ok &= unpack(0, false);
        ok &= unpack(arch.value, true);
    }
    return ok ? 0 : 1;
}
```

</details>
