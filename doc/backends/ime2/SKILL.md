---
name: ime2
description: 开发、调试和优化 spine-kernel 的 IME2 实现，核对指令支持、分块与寄存器复用，定位 HP 矩阵乘的分派、尾块和精度问题。
---

# IME2 后端开发

[使用指南](../../SKILL.md) · [算子索引](../../operators/INDEX.md)

## 确认目标路径

1. [构建条件](../../../src/CMakeLists.txt)要求 `SPINE_KERNEL_ENABLE_IME2=ON`，且 `smt.vmadot` 的 i8、i4 探测均通过。`smt.vmadot.hp` 和三操作数 `smt.vfwmadot` 单独探测。使用 Clang 21 且定义了 `__riscv_xsmtvdotii` 时，[兼容宏](../../../src/ime2/spe_kernel_helper.h#L7)为 `smt.vfwmadot`、`smt.vfwmadot1` 和 `smt.vfwmadot2` 补上默认的 `fp16`。CMake 探测时不包含这个头文件。
2. 从目标核簇读取[架构信息](../../operators/INDEX.md#架构与选择)，检查 `fields.core_ext_info.fields.ime & SPE_ARCH_IME2`。再查具体登记条件。例如 [Pack](../../../src/ime2/spe_pack.cc) 还要求 `vector_info=128` 字节，下面的量化矩阵乘工厂没有这项检查。
3. 以 [V1 量化矩阵乘](../../operators/matrix.md#spe_mmt4d_quantize)为例，[公共工厂](../../../src/spe_kernel_cxx_helper.cc)依次尝试 IME2、IME1、scalar。设输入和输出均为 `int8_t`，块为 `{32,32,16}`，`blockwise_output=false`，后处理为 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`。满足上述 IME2 条件时，工厂命中[IME2 特化](../../../src/ime2/spe_mmt4d_quantize.cc)（基线键 1062）。这个组合没有 IME1 特化，关闭 IME2 后回退到 scalar（键 1026）。

## 拆解 33×33×17 的 HP 矩阵乘

用上述键计算 `M=N=33, K=17`，所有偏移和起点取零。先在 [HP 特化](../../../src/ime2/spe_mmt4d_quantize_x8x8_hp.cc)核对指针，再进[内核](../../../src/ime2/inner-kernel/spe_mmt4d_quantize_x8x8_hp_inner_kernel.h)查看加载和写回。

- A 和 B 的逻辑形状分别为 M×K 和 N×K。连续打包后各为 `[2,2,32,16]`，每个 K 块占 512 字节，每个输入占 2048 字节，字节步长均为 `{1024,512}`。按完整块分配，K 尾部补零。稠密输出占 1089 字节，步长为 `{1056,33}`。其他形状见[矩阵乘容量](../../operators/matrix.md#矩阵乘容量)。
- `scale` 和可选的 `bias` 按列保存半精度值，各按两个完整的 32 列块准备。连续布局每块 64 字节，按 `n_start / 32` 选择起始块。不要根据参数结构里的 `float *` 推断存储宽度。
- `CountK=ceil(K/16)=2` 时，默认对前 32 列调用 `_k32_mloop` 路径，最后一列走通用路径。两条路径都要检查第二个 M 块只写一行。仅测 `K=32` 整块会漏掉 K 补齐问题。

## 核对 K32 快速路径的读取范围

V1 键 1062 和 [V2 键 976](../../../src/ime2/spe_mmt4d_quantize_v2.cc#L66) 共用这个 int8 特化。在 A100（`vlenb=128`）上，快速路径从块内第 [0、8、16、24 列](../../../src/ime2/inner-kernel/spe_mmt4d_quantize_x8x8_hp_inner_kernel.h#L239)分别加载 `scale` 和非空的 `bias`。按 [`e16,mf2` 的满长加载](../../../src/ime2/inner-kernel/spe_mmt4d_quantize_x8x8_hp_inner_kernel.h#L156)推算，每次读取 32 个半精度值。最后一次访问下标 24 至 55，超出单个 32 列块 24 项。

上例 N=33 的连续参数区各有 64 项，可覆盖首个整块的读取。若 N=32 且 `17 ≤ K ≤ 32`，每个非空参数区仅分配 32 项就有越界读取风险。复测时为每个数组保证至少 56 项可读，额外 24 项填零。该范围来自源码分析，尚未在板上做边界复测。

## 优化加载与点积

- 快速路径把 32 列拆成两组 16 列，每组将 RHS 的两个 8 列子块各加载两个 K 块，保存在 `v28–v31` 并跨 M 循环复用。LHS 依次装入 `v5`、`v2`、`v3`、`v4`。调整展开时，检查加载和后处理是否覆盖仍要复用的 RHS。
- 通用路径沿[汇编宏](../../../src/ime2/micro-kernel/spe_mmt4d_quantize_asm.h)追踪 `MMT4D_QUANTIZE_X8X8_HP_STAGE_COMPUTE`。核对 `smt.vmadot.hp` 使用的 `v0` 比例、立即数与列组的对应关系。交错安排下一块加载时，保留当前块最后一次读取，并检查最后一轮不会多读一个 K 块。
- 比较两条路径时，可在对照构建的 C++ 编译参数中加入 `-DSPE_MMT4D_DISABLE_K32_FASTPATH`。固定核簇、输入和编译选项，先核对结果与保护区，再分别计时整块和尾块。

## 复测与精度判断

启用 `SPINE_KERNEL_BUILD_TEST`，构建 [spine_test_ime2](../../../tests/CMakeLists.txt)。在支持该指令的目标核簇上（基线为 K3 A100）执行[上述形状的单测](../../../tests/unit-tests/ime2/test_mmt4d_quantize_hp.cc)。

```bash
./spine_test_ime2 --gtest_filter='*Ime2Mmt4dQuantizeHp_*bias_rq*_M33_N33_K17'
```

单测会随机填满打包区，[标量对照](../../../src/scalar/spe_mmt4d_quantize.cc)也按完整 K 块做点积。要核对逻辑 K=17，另将 A、B 每行末块的后 15 个元素清零，只用有效的 17 对元素独立计算参考值，再应用相同的后处理。逐项记录误差，避免[测试容差](../../../tests/include/test_utils.h)掩盖差异。

用 [OKF-008](../../operators/matrix.md#okf-008) 的固定输入复测两种 K 块顺序。键 1062 在正块集中于前时首元素为 7，完整整数点积参考为 1。记录全部输出的最大绝对差。该键仍为 `unverified`，要求与整数点积一致时选用已核实的 scalar 路径。
