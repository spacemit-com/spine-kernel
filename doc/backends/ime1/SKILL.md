---
name: ime1
description: 在 spine-kernel 中开发、优化或排查 IME1 量化矩阵乘和逐通道直卷积，核对 smt.vmadot 分块、补偿、尾块与工厂回退。
---

# IME1 后端开发

[使用指南](../../SKILL.md) · [算子索引](../../operators/INDEX.md)

## 确认实际后端

1. 检查[构建探测](../../../src/CMakeLists.txt)。`SPINE_KERNEL_ENABLE_IME1` 开启且三操作数 `smt.vmadot` 探测通过后，才会编入 [spine_kernel_ime1](../../../src/ime1/CMakeLists.txt)。
2. 用目标核的[架构信息](../../operators/INDEX.md#架构与选择)查找。`fields.core_ext_info.fields.ime` 的第 0 位对应 `SPE_ARCH_IME1`。当前三个[后端工厂](../../../src/ime1/spe_kernel_helper.h)都检查该位。[公共工厂](../../../src/spe_kernel_cxx_helper.cc)依次尝试 IME2、IME1、scalar。
3. 以[量化 MMT4D V2 最小示例](../../operators/matrix.md#spe_mmt4d_quantize_v2)为例。int8 输入、8×16×8 分块、int32 输出和 `EPILOGUE_TYPE_NONE` 对应的键在 IME2 没有登记。示例传入的 `march=0` 走 scalar。要复核 IME1，在支持它的核上改传真实 `arch_info.value`，核对目标地址和结果 `[39, 2]`。两条路径的[实测值](../../operators/matrix.md#验证范围)相同。

## 跟踪整数微内核

沿上面的 8×16×8 分块、int32 输出路径检查各层。修改一层后，核对下一层接收的单位和布局。

| 位置 | 重点检查 |
| --- | --- |
| [V2 工厂与适配](../../../src/ime1/spe_mmt4d_quantize_v2.cc) | 用三个视图的类型元组和后处理查表。此键复用旧版 `spe_mmt4d_quantize`。新增分块时分别核对[旧版登记](../../../src/ime1/spe_mmt4d_quantize.cc)和 V2 的 `func_table`。 |
| [分块循环](../../../src/ime1/spe_mmt4d_quantize_x8x8_requant.cc) | 搜索 `s8s8s32_m8n16k8`。A、B 的每个 K 块分别占 64、128 字节，面板内 K 块连续，尾块补零。外层按各自的 `stride[0]` 换面板。 |
| [内联汇编入口](../../../src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_requant_inner_kernel.h) | 即使选择 `NONE` 也先载入一整块 16 个 int32 列补偿，再点积、加可选行补偿、写回。无补偿时传有效参数和全零列补偿。 |
| [汇编宏](../../../src/ime1/micro-kernel/spe_mmt4d_quantize_x8x8_asm.h) | `GEMM_s8s8s8_M8N16_BODY` 使用有符号 `smt.vmadot`。调整加载和点积的交错顺序时，追踪累加器 `v16` 到 `v31` 以及 `SLIDE_M8x16` 的重排。 |

**K 方向出错时**，先看汇编约束 `[k] "r"(kc)`。这里传入的是块数 `kc=ceil(K/8)`。主循环按 4 块展开，尾循环处理 `kc % 4` 块。用 K=24、32、33 分别覆盖仅尾循环、整组、整组加一个补零块。改流水线时再测 K=64，覆盖连续两组。

**M 或 N 尾部越界时**，分别查补偿读取和输出写回。非空的[行补偿](../../../src/ime1/micro-kernel/spe_mmt4d_quantize_x8x8_asm.h#L1264)在不足 8 行时仍需备齐 8 个 int32。`M8N16K8_SAVE_E32_CODE` 用有效列数设置 `vl`，按有效行数停止写回，行间按 `out_stride[1]` 字节推进。给行尾和最后一行之后放哨兵值，验证只改写逻辑输出。

## 排查逐通道直卷积

- 对照[逐通道登记](../../operators/convolution.md#spe_direct_conv2d_quantize_channel)区分 `slide_h` 和卷积步幅。3×3 的 `slide_h=2`、8×8×8 特化用[步幅 1 实现](../../../src/ime1/spe_direct_conv2d_quantize_channel_x8x8_stride1.cc)，步幅 2 走[另一个实现](../../../src/ime1/spe_direct_conv2d_quantize_channel_x8x8_stride2.cc)。
- [IME1 工厂](../../../src/ime1/spe_direct_conv2d_quantize_channel.cc#L54)已按 `in_dtype_def == std::type_index(in_dtype)` 精确匹配输入类型；历史版本曾误与 `in_dtype_def` 自身比较，在旧基线上调用前需独立核对输入类型。
- 3×3 步幅 1 的 FP16 跨块写回见 [OKF-011](../../operators/convolution.md#okf-011)。该例 scalar 同样受影响，用逐列递增偏置独立检查第二块的起点。

## 验证与测量

开启 `SPINE_KERNEL_BUILD_TEST`，确认 RVV 和 IME1 探测通过，构建 [spine_test_ime1](../../../tests/CMakeLists.txt)。在支持 IME1 的目标核上（基线为 K3 X100，`vlenb=32`）运行[矩阵乘](../../../tests/unit-tests/ime1/test_mmt4d_quantize.cc)或[直卷积](../../../tests/unit-tests/ime1/test_direct_conv2d_quantize_channel_x8x8.cc)用例。

```bash
./spine_test_ime1 --gtest_filter='*Ime1Mmt4dQuantize*s8s8s32_m8n16k8*:*Ime1Mmt4dQuantize.V2*'
./spine_test_ime1 --gtest_filter='*Ime1DirectConv2dQuantizeChannel*'
```

第一条命令覆盖旧版 int32 参数化测试和 V2 重量化测试。V2 int32 工厂另用上面的最小示例验证。参数化测试会随机填满打包区，[`CheckValue`](../../../tests/include/test_utils.h)还允许一定误差。要验证精确结果，将 K 尾块的无效元素清零。用 int64 累加逻辑 K 范围内的点积，加上列补偿和可选的行补偿，在 int32 可表示范围内逐项比对。

[IME1 矩阵乘基准](../../../benchmarks/kernels/bench_mmt4d_quantize.cc)测的是 int8 输出。评估 int32 改动时用相同输出类型、分块、后处理和核簇单独计时。
