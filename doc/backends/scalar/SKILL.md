---
name: scalar
description: 在 spine-kernel 中开发标量参考实现、核对公共工厂的 scalar 回退，或排查加速后端与标量结果不一致、对照双方实际调用同一实现的问题。
---

# Scalar 后端开发

[使用指南](../../SKILL.md) · [算子索引](../../operators/INDEX.md)

## 确认回退路径

从[公共工厂](../../../src/spe_kernel_cxx_helper.cc)找到对应的 `get_spe_…_function`，按源码顺序检查编入的候选。[分派宏](../../../src/spe_kernel_common_inner.h#L270)在第一个非空结果处返回。若执行到 `GENERIC_FUNC_INSTANCE`，再检查其中的 `scalar::get_spe_…_function` 能否匹配完整参数。

| 现象 | 核查方法 |
| --- | --- |
| 关闭加速后返回空函数 | 对照该算子的标量登记表。例如 [Reduce](../../../src/scalar/spe_reduce.cc#L87) 缺少 `int8_t → int8_t` 的 `ReduceMax`，仅 [RVV](../../../src/rvv/spe_reduce.cc#L247) 登记了这个键。调用前检查返回值。 |
| 传入 `march=0` 仍命中 RVV | 编入 RVV 时，[Col2Im 的 RVV 工厂](../../../src/rvv/spe_col2im_nwc.cc#L282) 不检查 `march`。`int32_t → int8_t`、rank 2、`EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` 会先命中 RVV。用[标量直调特化](../../../src/scalar/spe_col2im_nwc.cc#L203)或纯标量构建作对照。 |
| 两个架构值测得相同结果 | 先比对实际函数指针。[L2 NC 单测](../../../tests/unit-tests/rvv/test_reduce_L2_nc.cc) 两次调用的都是[只查 scalar 的公共工厂](../../../src/spe_kernel_cxx_helper.cc#L230)，即使测试通过，也不能据此确认执行了 RVV。 |

## 实现与登记

1. 按[普通](../../../inc/spe_kernel_cxx.h)或 [V2 直调声明](../../../inc/spe_kernel_cxx_v2.h)核对模板参数。在 `src/scalar/spe_*.cc` 中实现计算，并在对应工厂中登记完整查找条件和函数指针。新文件由 [CMake](../../../src/scalar/CMakeLists.txt) 自动收集。
2. 给已有算子增加首个标量实现时，补齐 `scalar` 命名空间下的直调声明、[内部工厂声明](../../../src/scalar/spe_kernel_helper.h)及公共工厂中的回退调用。验证支持的加速路径仍优先命中，再检查禁用加速后的标量回退和未登记键的返回行为。
3. 用小输入独立推导期望值，记录累加类型、舍入和裁剪次序。例如[量化一元运算](../../../src/scalar/spe_unary_quantize.cc#L28)先去零点、乘输入比例再计算，重量化时先用 `nearbyintf` 舍入再限幅。测试半整数、非零零点和饱和边界时记下浮点舍入模式。

## 复核标量参考

在[逐行 L2 范数示例](../../operators/reduce.md#逐行-l2-范数示例)中，紧接 `if (!l2)` 的检查块插入下列代码，再按[运行示例](../../operators/INDEX.md#运行示例)编译。返回 3 表示未确认目标为该标量特化。

```cpp
auto expected = &scalar::spe_reduce_L2_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>;
auto target = l2.target<decltype(expected)>();
if (!target || *target != expected) return 3;
```

[标量实现](../../../src/scalar/spe_reduce_L2_nc.cc)按字节行距跳过填充值 99，以 `double` 累加平方和并开方。两行结果为 5、13，裁剪到 `[0,10]` 后，含左右保护值的输出应为 `[-1,5,10,-1]`。若第二行错位，核对字节偏移和行距，`n_start` 在这里不移动指针。

对照双方使用独立输出区，写入不同的初值，逐项比对期望值并检查两端保护区。[逐通道量化平均](../../operators/reduce.md#okf-004)的标量工厂能命中，但[函数体为空](../../../src/scalar/spe_reduce_avg_nc_quantize.cc#L52)。两侧初值相同时，仅比较两份输出可能漏掉未写回的问题。
