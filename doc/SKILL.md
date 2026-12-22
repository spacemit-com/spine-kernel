---
name: okf-helper
description: 查阅 spine-kernel 的公开 C++ 接口、布局和工厂分派。实现、调试或优化内核时，按实际后端进入 Scalar、RVV、IME1 或 IME2 开发指南。
---

# spine-kernel OKF 使用指南

## 定位与调用

1. 从[专题导航](operators/INDEX.md#专题导航)进入对应算子。区分公共工厂、后端直调模板和 V2 适配器。仅知道需求时，先核对形状、布局和归约方向。
2. 核对[架构位](operators/INDEX.md#架构与选择)与完整参数。专题的工厂查找表省略首参 `march`，同一行的后端和登记编号按顺序对应。结合候选顺序、编入的实现和回退条件判断实际目标。
3. 给出精确签名、类型、布局、字节步长、填充和后处理。生成代码时，按[工作区容量](operators/INDEX.md#工作区容量)计算各并发调用的独立空间，检查返回函数是否可调用，并说明预期输出和[运行方法](operators/INDEX.md#运行示例)。
4. 未收录时写明“当前 OKF 未记录该组合”。枚举存在不能证明已经登记。源码或版本变化时以目标版本的公开声明、注册和实际分派为准。

## 后端开发

已知目标后端时直接进入对应指南。若要排查“为什么没走加速路径”，先从[架构与选择](operators/INDEX.md#架构与选择)核对编译条件和运行时字段，再按[分派复核方法](operators/TEMPLATE.md#核对接口与分派)确认实际目标。

| 后端 | 开发与排障 |
| --- | --- |
| [Scalar](backends/scalar/SKILL.md) | 建立数值参考，区分标量回退、查找失败与算子本身的数值问题 |
| [RVV](backends/rvv/SKILL.md) | 选择向量配置，检查寄存器分组、尾块和跨向量长度的结果 |
| [IME1](backends/ime1/SKILL.md) | 核对整数点积的分块、打包顺序与微内核边界 |
| [IME2](backends/ime2/SKILL.md) | 核对矩阵指令、HP 累加、数据布局和流水线 |

### 新增或修改特化

1. 从[公开声明](operators/INDEX.md#入口与头文件)确认接口、类型和布局。在对应的 `src/<后端>/` 中核对模板实现、后端工厂的查找表或直接分支。
2. 检查[编译条件](../src/CMakeLists.txt)和[公共工厂](../src/spe_kernel_cxx_helper.cc)的候选顺序。新增直调特化后，分别验证直调链接、工厂命中和未命中时的回退或空返回。
3. 在目标核上分别核对结果、越界和耗时。[顶层构建](../CMakeLists.txt)在 RVV 探测通过后，才按 `SPINE_KERNEL_BUILD_TEST` 和 `SPINE_KERNEL_BUILD_BENCHMARKS` 加入[单测](../tests/CMakeLists.txt)和[基准](../benchmarks/CMakeLists.txt)。后端指南中的运行命令均从相应二进制所在目录执行。

公共参数、调用示例和验证结论维护在对应算子专题。跨算子复用的实现技巧与调试步骤放在后端指南。

## 验证与排障

- 对照[构建代号](operators/INDEX.md#构建代号)确认源码、补丁、编译器和核簇。登记编号仅在对应基线内有效。
- 分开报告[登记状态](operators/INDEX.md#状态判定)和[实测结果](operators/INDEX.md#怎样读每一格)。返回非空函数仅说明查找成功。未测的数值、边界和性能保留未知。
- 在算子专题中查找复现条件、影响范围和规避方式。区分基线结果、诊断副本上的改动和已合入的修复。
- 更新条目时使用[模板与复核方法](operators/TEMPLATE.md)。同步索引及相关示例，保留验证结论成立所需的构建和输入条件。
