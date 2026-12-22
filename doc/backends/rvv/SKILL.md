---
name: rvv
description: 开发和调试 spine-kernel 的 RVV 向量内核，检查工厂回退、VLEN 与 LMUL、尾块、寄存器分组和向量化性能。
---

# RVV 后端开发

[使用指南](../../SKILL.md) · [算子索引](../../operators/INDEX.md)

## 从公共工厂追到向量循环

以 [NC 逐行最大值](../../operators/reduce.md#spe_reduce_max_nc)的 `float` 路径为例。

1. [公共工厂](../../../src/spe_kernel_cxx_helper.cc)的 `get_spe_reduce_max_nc_function` 先查 RVV，再查 scalar。若未命中 RVV，先确认[构建](../../../src/CMakeLists.txt)启用了 `SPINE_KERNEL_ENABLE_RVV` 并通过 `SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV` 探测。
2. [RVV 工厂与特化](../../../src/rvv/spe_reduce_max_nc.cc)检查 `rvv & 0xFF`，再匹配输入类型、输出类型和后处理。本例用 `float → float`、`EPILOGUE_TYPE_NONE`。外层按 `in_stride[0]` 字节换行，每行沿连续的 C 维规约，每行只写一个结果。
3. [一维规约](../../../src/rvv/spe_reduce.cc)的 `ReduceMax` 特化调用 [`_spe_reduce_f32_f32_max`](../../../src/rvv/inner-kernel/spe_reduce_inner_kernel.h)。多种规约共用此头文件，改动时先确认调用点和元素类型。

新增 RVV 路径时同时查[后端工厂声明](../../../src/rvv/spe_kernel_helper.h)和顶层候选。对照 [L2 NC](../../operators/reduce.md#okf-002)，仅能链接 RVV 直调实例时，公共工厂仍可能返回 scalar。

## 检查尾块和寄存器

该内核用 `e32,m8`。`VLMAX = VLEN × LMUL / SEW`，其中 VLEN 和 SEW 以位计。读取 `vlenb` 时先乘 8，因此本例每组最多处理 `2 × vlenb` 个 float。

| 阶段 | 需要保留的行为 |
| --- | --- |
| 初始化 | 以最大向量长度把累加器和归约初值设为负无穷。用全负输入检查误用零初值。 |
| 分段读取 | 每轮用剩余元素数设置 `vl`。按实际返回的 `t0` 扣减计数，`sh2add` 使输入前进 `4 × t0` 字节。 |
| 逐元素比较 | 当前输入占 `v0–v7`，累加器占 `v8–v15`。短向量迭代用 `tu` 保留累加器未参与本轮运算的位置。 |
| 水平归约 | 恢复最大向量长度，再用 `vfredmax.vs` 将累加器归约到 `v16[0]`。只按最后一轮的 `vl` 归约可能漏掉先前的最大值。 |

调整 LMUL 或展开次数时，重新标出同时存活的寄存器组。用目标工具链的 `objdump -dC` 检查最终指令、寄存器重叠和循环内的栈读写。此处初始化和水平归约使用 `vsetvli t0, zero` 有明确用途，不能和读取输入的循环合并。

## 复现与测量

启用 `SPINE_KERNEL_BUILD_TEST`，在支持该路径的目标核上运行[规约单测](../../../tests/unit-tests/rvv/test_reduce_max_nc.cc)。该测试将两次工厂调用的结果分别与逐行计算的最大值比较。另按[分派复核方法](../../operators/TEMPLATE.md#核对接口与分派)确认目标函数。

```bash
./spine_test_rvv --gtest_filter='*RvvReduceMaxNcf32f32_none*'
```

要单独检查尾块，可在测试中补两行输入，令 `L = VLMAX`、`C = 2L + 1`。第一行全为 −8，仅第 `L−1` 列为 −2。第二行全为 −9，仅末列为 −3。列号从零开始，预期输出为 `[−2, −3]`。第一行检查早期最大值是否保留，第二行检查尾部是否参与。`vlenb=32` 和 `128` 时分别取 `C=129` 和 `513`。

启用 `SPINE_KERNEL_BUILD_BENCHMARKS`，在同一核簇、构建选项和形状下运行[基准](../../../benchmarks/kernels/bench_reduce_max_nc.cc)。分别记录整块与带尾块的耗时，并注明实际 `vlenb`。

```bash
./spine_bench_rvv --benchmark_filter='bench_reduce_max_nc.*RvvBackend.*float'
```
