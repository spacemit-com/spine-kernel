# 逐元素与量化

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[参数容量](#逐元素参数容量) · [单值广播](#spe_binary) · [PReLU 布局](#逐列斜率与量化) · [浮点与量化示例](#prelu-调用示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_binary](#spe_binary) · [spe_binary_2d](#spe_binary_2d) · [spe_binary_quantize](#spe_binary_quantize) · [spe_cast](#spe_cast) · [spe_dequantize](#spe_dequantize) · [spe_quantize](#spe_quantize) · [spe_quantize_with_scale_type](#spe_quantize_with_scale_type) · [spe_unary](#spe_unary) · [spe_unary_2d_quantize](#spe_unary_2d_quantize) · [spe_unary_quantize](#spe_unary_quantize)

`4f59011` 新增 `spe_binary_op` 枚举值 `GegluErf=8`、`GegluTanh=9`、`Swiglu=10`。Binary、Binary 2D 和 Binary Quantize 都没有登记这三种操作。对照已有类型及广播条件查询，工厂均返回空函数。

### spe_binary

**binary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对长度为 `out_size` 的一维向量逐点执行 `spe_binary_op`。`ADD`、`SUB`、`MUL`、`DIV`、`POW` 分别计算加、减、乘、除和幂。`MUL_ADD` 计算 `lhs × rhs + 旧 out`，调用者需要先写好累加初值。`PReLU` 计算 `lhs > 0 ? lhs : lhs × rhs`，左侧为数据，右侧为斜率。

**调用约束**　`contiguous`。偏移和步长按字节传，长度按元素传。各指针加偏移后应按对应类型对齐。两输入与输出的步长分别等于各自的 `sizeof(T)`，包括被广播的输入。scalar 按连续下标寻址，传较大步长不能跳过间隔。为兼容 scalar 对原输出的读取，即使是覆盖写也建议先将输出清零。输出与输入使用独立存储，尤其不能覆盖供后续迭代读取的广播值。

| 工厂最后一个参数 | 输入长度 | 元素选择 |
| --- | --- | --- |
| `false` | `lhs_size == rhs_size == out_size` | 两边都取下标 `i` |
| `true` | 一边为 1，另一边为 `out_size` | 长度为 1 的输入始终取下标 0。广播 PReLU 只用右侧单个斜率 |

**特化与陷阱**　两边输入必须同型。下表的六种普通操作包括 `ADD`、`SUB`、`MUL`、`DIV`、`MUL_ADD`、`POW`。每行按真实操作和广播标志判断，RVV 要求已编入并启用 RVV 架构位。

| 输入类型 → 输出类型 | scalar 注册 | RVV 注册 |
| --- | --- | --- |
| `float → float` 或 `_spe_fp16_ → _spe_fp16_` | 六种普通操作和 PReLU，均有两种广播标志 | 同左 |
| `float → _spe_fp16_` | 六种普通操作，两种标志 | 仅 `MUL` 且标志为 `true` |
| `_spe_fp16_ → float` | 六种普通操作，两种标志 | 无 |
| `int32_t → int32_t` 或 `int64_t → int64_t` | 六种普通操作，两种标志 | 无 |

scalar 以 `double` 计算，再转回输出类型。大整数可能损失精度，整数除法也经历浮点转换。除数应非零，幂的参数及结果应在有效域和目的类型可表示范围内。RVV 浮点运算不保证与 scalar 逐位相同。

**最小示例**　`march=0` 选择 scalar。换成带 RVV 的有效架构值时，广播乘法可选 RVV。若把标志改为 `false`，必须把右输入扩为 4 个元素并把 `rhs_size` 改为 4，此时相同类型的乘法回退 scalar。两种调用都可输出 `[2,4,6,8]`，单看输出判断不了实际后端。

```cpp
#include <spe_kernel_cxx_helper.h>

int main() {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    auto mul = get_spe_binary_function(0, typeid(float), typeid(float),
                                       typeid(_spe_fp16_), spe_binary_op::MUL, true);
    if (!mul) return 1;
    float lhs[] = {1, 2, 3, 4};
    float rhs[] = {2};
    _spe_fp16_ out[4];
    for (auto &v : out) v = static_cast<_spe_fp16_>(0.0f);
    mul(lhs, 0, sizeof(float), rhs, 0, sizeof(float),
        out, 0, sizeof(_spe_fp16_), 4, 1, 4);
    for (int i = 0; i < 4; ++i) {
        if (static_cast<float>(out[i]) != 2 * (i + 1)) return 2;
    }
    return 0;
}
```

<details><summary>接口与模板参数 · get_spe_binary_function</summary>

```cpp
// scalar, rvv
template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op, bool vector_scalar>
void spe_binary(void *lhs, int64_t lhs_offset, int64_t lhs_stride_0, void *rhs, int64_t rhs_offset,
                int64_t rhs_stride_0, void *out, int64_t out_offset, int64_t out_stride_0,
                int64_t lhs_size, int64_t rhs_size, int64_t out_size);

// mlir::speir::spekernel
spe_binary_function_def get_spe_binary_function(const uint64_t march, const std::type_info &lhs_type,
                                                const std::type_info &rhs_type,
                                                const std::type_info &out_type, const spe_binary_op op,
                                                const bool has_scalar);

// 工厂返回的可调用类型
using spe_binary_function_def =
    std::function<void(void *lhs, int64_t lhs_offset, int64_t lhs_stride_0, void *rhs,
                       int64_t rhs_offset, int64_t rhs_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, int64_t lhs_size, int64_t rhs_size, int64_t out_size)>;
```

</details>

<details><summary>工厂查找参数与状态（105 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, op, has_scalar`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::ADD, false` | scalar、rvv | `stable` | `#0`、`#76` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::SUB, false` | scalar、rvv | `stable` | `#1`、`#77` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::MUL, false` | scalar、rvv | `stable` | `#2`、`#78` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::DIV, false` | scalar、rvv | `stable` | `#3`、`#79` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::MUL_ADD, false` | scalar、rvv | `stable` | `#4`、`#80` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::POW, false` | scalar、rvv | `stable` | `#5`、`#81` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::ADD, true` | scalar、rvv | `stable` | `#6`、`#82` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::SUB, true` | scalar、rvv | `stable` | `#7`、`#83` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::MUL, true` | scalar、rvv | `stable` | `#8`、`#84` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::DIV, true` | scalar、rvv | `stable` | `#9`、`#85` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::MUL_ADD, true` | scalar、rvv | `stable` | `#10`、`#86` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::POW, true` | scalar、rvv | `stable` | `#11`、`#87` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::ADD, false` | scalar | `stable` | `#12` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::SUB, false` | scalar | `stable` | `#13` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::MUL, false` | scalar | `stable` | `#14` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::DIV, false` | scalar | `stable` | `#15` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::MUL_ADD, false` | scalar | `stable` | `#16` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::POW, false` | scalar | `stable` | `#17` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::ADD, true` | scalar | `stable` | `#18` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::SUB, true` | scalar | `stable` | `#19` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::MUL, true` | scalar、rvv | `stable` | `#20`、`#88` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::DIV, true` | scalar | `stable` | `#21` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::MUL_ADD, true` | scalar | `stable` | `#22` |
| `typeid(float), typeid(float), typeid(_spe_fp16_), spe_binary_op::POW, true` | scalar | `stable` | `#23` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::ADD, false` | scalar、rvv | `stable` | `#24`、`#89` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::SUB, false` | scalar、rvv | `stable` | `#25`、`#90` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL, false` | scalar、rvv | `stable` | `#26`、`#91` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::DIV, false` | scalar、rvv | `stable` | `#27`、`#92` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL_ADD, false` | scalar、rvv | `stable` | `#28`、`#93` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::POW, false` | scalar、rvv | `stable` | `#29`、`#94` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::ADD, true` | scalar、rvv | `stable` | `#30`、`#95` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::SUB, true` | scalar、rvv | `stable` | `#31`、`#96` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL, true` | scalar、rvv | `stable` | `#32`、`#97` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::DIV, true` | scalar、rvv | `stable` | `#33`、`#98` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::MUL_ADD, true` | scalar、rvv | `stable` | `#34`、`#99` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::POW, true` | scalar、rvv | `stable` | `#35`、`#100` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::ADD, false` | scalar | `stable` | `#36` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::SUB, false` | scalar | `stable` | `#37` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::MUL, false` | scalar | `stable` | `#38` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::DIV, false` | scalar | `stable` | `#39` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::MUL_ADD, false` | scalar | `stable` | `#40` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::POW, false` | scalar | `stable` | `#41` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::ADD, true` | scalar | `stable` | `#42` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::SUB, true` | scalar | `stable` | `#43` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::MUL, true` | scalar | `stable` | `#44` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::DIV, true` | scalar | `stable` | `#45` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::MUL_ADD, true` | scalar | `stable` | `#46` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(float), spe_binary_op::POW, true` | scalar | `stable` | `#47` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::ADD, false` | scalar | `stable` | `#48` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::SUB, false` | scalar | `stable` | `#49` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::MUL, false` | scalar | `stable` | `#50` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::DIV, false` | scalar | `stable` | `#51` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::MUL_ADD, false` | scalar | `stable` | `#52` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::POW, false` | scalar | `stable` | `#53` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::ADD, true` | scalar | `stable` | `#54` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::SUB, true` | scalar | `stable` | `#55` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::MUL, true` | scalar | `stable` | `#56` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::DIV, true` | scalar | `stable` | `#57` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::MUL_ADD, true` | scalar | `stable` | `#58` |
| `typeid(int64_t), typeid(int64_t), typeid(int64_t), spe_binary_op::POW, true` | scalar | `stable` | `#59` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::ADD, false` | scalar | `stable` | `#60` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::SUB, false` | scalar | `stable` | `#61` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::MUL, false` | scalar | `stable` | `#62` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::DIV, false` | scalar | `stable` | `#63` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::MUL_ADD, false` | scalar | `stable` | `#64` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::POW, false` | scalar | `stable` | `#65` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::ADD, true` | scalar | `stable` | `#66` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::SUB, true` | scalar | `stable` | `#67` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::MUL, true` | scalar | `stable` | `#68` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::DIV, true` | scalar | `stable` | `#69` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::MUL_ADD, true` | scalar | `stable` | `#70` |
| `typeid(int32_t), typeid(int32_t), typeid(int32_t), spe_binary_op::POW, true` | scalar | `stable` | `#71` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU, false` | scalar、rvv | `stable` | `#72`、`#101` |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU, true` | scalar、rvv | `stable` | `#73`、`#102` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::PReLU, false` | scalar、rvv | `stable` | `#74`、`#103` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::PReLU, true` | scalar、rvv | `stable` | `#75`、`#104` |

</details>

### spe_binary_2d

主库只登记逐列 PReLU。[EP 同名操作](INDEX.md#五个同名接口) · [浮点与量化对照调用](#逐列斜率与量化)

**binary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对 `[n,c]` 数据逐行执行 PReLU。所有行共享 `rhs[c]`，第 `j` 列使用 `rhs[j]` 作负半轴斜率。

**调用约束**　`restricted`。`n,c > 0`，输入和输出允许独立字节行距，行内和斜率必须连续。斜率需覆盖全部 `c` 项。三路偏移均为字节，标量路径沿用一维内核，建议输出先清零。

**特化与陷阱**　仅有三路同为 `float` 或同为 `_spe_fp16_` 的 PReLU。矩阵加法和单一斜率广播不由该工厂处理。查找示例为 `get_spe_binary_2d_function(0, typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU)`。

<details><summary>接口与模板参数 · get_spe_binary_2d_function</summary>

```cpp
// scalar, rvv
template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op>
void spe_binary_2d(void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
                   int64_t rhs_offset, const std::array<int64_t, 1> &rhs_stride, void *out,
                   int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c);

// mlir::speir::spekernel
spe_binary_2d_function_def get_spe_binary_2d_function(const uint64_t march,
                                                      const std::type_info &lhs_type,
                                                      const std::type_info &rhs_type,
                                                      const std::type_info &out_type,
                                                      const spe_binary_op op);

// 工厂返回的可调用类型
using spe_binary_2d_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 1> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, op`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU` | scalar、rvv | `stable` | `#105`、`#107` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), spe_binary_op::PReLU` | scalar、rvv | `stable` | `#106`、`#108` |

</details>

### spe_binary_quantize

**binary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　两个输入分别按 `(q − zero_point) × scale` 解码。scalar 以 `double` 执行二元运算，将 `结果 / out_scale + out_zero_point` 送入 `nearbyintf`，再钳制到目标整数范围。

**调用约束**　`contiguous`。三路均为单字节元素，步长传 1，偏移按字节。两向量等长时传 `false`，单值广播传 `true` 并把对应长度设为 1。PReLU 保持数据在左、斜率在右。各比例取有限正值。

**特化与陷阱**　同型 `int8_t` 支持 ADD、MUL 和 PReLU，同型 `uint8_t` 支持 ADD、MUL。不能按算法中出现的分支推断 SUB 或 DIV 已注册。查找示例为 `get_spe_binary_quantize_function(0, typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::ADD, false)`。

<details><summary>接口与模板参数 · get_spe_binary_quantize_function</summary>

```cpp
// scalar, rvv
template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op, bool vector_scalar>
void spe_binary_quantize(void *lhs, int64_t lhs_offset, int64_t lhs_stride_0, void *rhs,
                         int64_t rhs_offset, int64_t rhs_stride_0, void *out, int64_t out_offset,
                         int64_t out_stride_0, int64_t lhs_size, int64_t rhs_size, int64_t out_size,
                         float lhs_scale, int32_t lhs_zero_point, float rhs_scale,
                         int32_t rhs_zero_point, float out_scale, int32_t out_zero_point);

// mlir::speir::spekernel
spe_binary_quantize_function_def
get_spe_binary_quantize_function(const uint64_t march, const std::type_info &lhs_type,
                                 const std::type_info &rhs_type, const std::type_info &out_type,
                                 const spe_binary_op op, const bool vector_scalar);

// 工厂返回的可调用类型
using spe_binary_quantize_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, int64_t lhs_stride_0, void *rhs, int64_t rhs_offset,
    int64_t rhs_stride_0, void *out, int64_t out_offset, int64_t out_stride_0, int64_t lhs_size,
    int64_t rhs_size, int64_t out_size, float lhs_scale, int32_t lhs_zero_point, float rhs_scale,
    int32_t rhs_zero_point, float out_scale, int32_t out_zero_point)>;
```

</details>

<details><summary>工厂查找参数与状态（20 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, op, vector_scalar`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::ADD, false` | scalar、rvv | `stable` | `#109`、`#119` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::MUL, false` | scalar、rvv | `stable` | `#110`、`#120` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::PReLU, false` | scalar、rvv | `stable` | `#111`、`#121` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::ADD, true` | scalar、rvv | `stable` | `#112`、`#123` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::MUL, true` | scalar、rvv | `stable` | `#113`、`#124` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), spe_binary_op::PReLU, true` | scalar、rvv | `stable` | `#114`、`#122` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::ADD, false` | scalar、rvv | `stable` | `#115`、`#125` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::MUL, false` | scalar、rvv | `stable` | `#116`、`#126` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::ADD, true` | scalar、rvv | `stable` | `#117`、`#127` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), spe_binary_op::MUL, true` | scalar、rvv | `stable` | `#118`、`#128` |

</details>

### spe_cast

**unary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　scalar 对每一项执行 `static_cast<out_type>(input[i])`，无比例、零点或量化饱和。

**调用约束**　`contiguous`。`size` 按元素计，输入和输出偏移按字节计，步长分别传源和目标类型的字节宽度。变宽转换要为目标单独分配足够空间。浮点转整数时应保证有限且截断后可表示。

**特化与陷阱**　scalar 的 `uint8_t`、`int32_t`、`int64_t` 之间支持异型互转，也能转浮点。`float` 与 `_spe_fp16_` 可互转或转有符号 32/64 位整数。不要用此工厂做同型拷贝。查找示例为 `get_spe_cast_function(0, typeid(uint8_t), typeid(float))`。

<details><summary>接口与模板参数 · get_spe_cast_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type>
void spe_cast(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
              int64_t out_stride_0, int64_t size);

// mlir::speir::spekernel
spe_cast_function_def get_spe_cast_function(const uint64_t march, const std::type_info &in_type,
                                            const std::type_info &out_type);

// 工厂返回的可调用类型
using spe_cast_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, int64_t size)>;
```

</details>

<details><summary>工厂查找参数与状态（34 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(uint8_t), typeid(float)` | scalar、rvv | `stable` | `#129`、`#147` |
| `typeid(uint8_t), typeid(_spe_fp16_)` | scalar、rvv | `stable` | `#130`、`#148` |
| `typeid(uint8_t), typeid(int32_t)` | scalar、rvv | `stable` | `#131`、`#149` |
| `typeid(uint8_t), typeid(int64_t)` | scalar、rvv | `stable` | `#132`、`#150` |
| `typeid(int32_t), typeid(float)` | scalar、rvv | `stable` | `#133`、`#151` |
| `typeid(int32_t), typeid(_spe_fp16_)` | scalar | `stable` | `#134` |
| `typeid(int32_t), typeid(uint8_t)` | scalar、rvv | `stable` | `#135`、`#152` |
| `typeid(int32_t), typeid(int64_t)` | scalar、rvv | `stable` | `#136`、`#153` |
| `typeid(int64_t), typeid(float)` | scalar、rvv | `stable` | `#137`、`#154` |
| `typeid(int64_t), typeid(_spe_fp16_)` | scalar | `stable` | `#138` |
| `typeid(int64_t), typeid(uint8_t)` | scalar、rvv | `stable` | `#139`、`#155` |
| `typeid(int64_t), typeid(int32_t)` | scalar、rvv | `stable` | `#140`、`#156` |
| `typeid(float), typeid(_spe_fp16_)` | scalar、rvv | `stable` | `#141`、`#157` |
| `typeid(float), typeid(int32_t)` | scalar、rvv | `stable` | `#142`、`#158` |
| `typeid(float), typeid(int64_t)` | scalar、rvv | `stable` | `#143`、`#159` |
| `typeid(_spe_fp16_), typeid(float)` | scalar、rvv | `stable` | `#144`、`#160` |
| `typeid(_spe_fp16_), typeid(int32_t)` | scalar、rvv | `stable` | `#145`、`#161` |
| `typeid(_spe_fp16_), typeid(int64_t)` | scalar、rvv | `stable` | `#146`、`#162` |

</details>

### spe_dequantize

**unary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对 `[n,c]` 的第 `i` 行，scalar 以 float 计算 `(float(q[i,j]) − float(zp[i])) × float(scale[i])`，再转目标类型。

**调用约束**　`contiguous`。所有偏移按字节计。每行正好 `c` 项，行距传 `c × sizeof(T)`。每行一份比例和零点，均连续共 `n` 项。比例同输出类型，零点同输入类型。scalar 允许空 `zp` 表示全零，此时仍需填写正确的零点步长。跨后端使用时可显式传零数组。

**特化与陷阱**　`int8_t`、`uint8_t` 可转 `float` 或 `_spe_fp16_`，`int16_t`、`int32_t` 可转 `float`。行间有填充时应先整理或逐行调用。查找示例为 `get_spe_dequantize_function(0, typeid(int8_t), typeid(float))`。

<details><summary>接口与模板参数 · get_spe_dequantize_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type>
void spe_dequantize(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *scale,
                    int64_t scale_offset, const std::array<int64_t, 1> &scale_stride, void *zp,
                    int64_t zp_offset, const std::array<int64_t, 1> &zp_stride, void *out,
                    int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c);

// mlir::speir::spekernel
spe_dequantize_function_def get_spe_dequantize_function(const uint64_t march,
                                                        const std::type_info &in_type,
                                                        const std::type_info &outs_type);

// 工厂返回的可调用类型
using spe_dequantize_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *scale,
    int64_t scale_offset, const std::array<int64_t, 1> &scale_stride, void *zp, int64_t zp_offset,
    const std::array<int64_t, 1> &zp_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c)>;
```

</details>

<details><summary>工厂查找参数与状态（12 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, outs_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int16_t), typeid(float)` | scalar、rvv | `stable` | `#163`、`#169` |
| `typeid(int32_t), typeid(float)` | scalar、rvv | `stable` | `#164`、`#170` |
| `typeid(uint8_t), typeid(float)` | scalar、rvv | `stable` | `#165`、`#171` |
| `typeid(int8_t), typeid(float)` | scalar、rvv | `stable` | `#166`、`#172` |
| `typeid(uint8_t), typeid(_spe_fp16_)` | scalar、rvv | `stable` | `#167`、`#173` |
| `typeid(int8_t), typeid(_spe_fp16_)` | scalar、rvv | `stable` | `#168`、`#174` |

</details>

### spe_quantize

**unary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　scalar 对第 `i` 行先求 float 倒数 `r = 1 / scale[i]`，再执行 `nearbyintf(float(x) × r + zp[i])` 并钳制到目标范围。舍入遵循当前浮点环境。最近偶数模式下，`x=0.5, scale=1, zp=1` 得到 2，若先舍入再加零点则会得到 1。

**调用约束**　`contiguous`。输入输出各为紧密 `[n,c]`，不能靠外层步长跳过行尾填充。偏移按字节。`scale[n]` 与输入同型且有限正，`zp[n]` 与输出同型，各步长等于对应元素宽度。scalar 的 `zp=nullptr` 表示零，步长仍须有效。

**特化与陷阱**　`float` 可转 `int8_t`、`uint8_t`、`int16_t`、`int32_t`，`_spe_fp16_` 可转前两种。float 无法精确表示 `INT32_MAX`，接近 int32 上边界时不能依赖跨后端饱和一致。查找示例为 `get_spe_quantize_function(0, typeid(float), typeid(int8_t))`。

<details><summary>接口与模板参数 · get_spe_quantize_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type>
void spe_quantize(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *scale,
                  int64_t scale_offset, const std::array<int64_t, 1> &scale_stride, void *zp,
                  int64_t zp_offset, const std::array<int64_t, 1> &zp_stride, void *out,
                  int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c);

// mlir::speir::spekernel
spe_quantize_function_def get_spe_quantize_function(const uint64_t march, const std::type_info &in_type,
                                                    const std::type_info &outs_type);

// 工厂返回的可调用类型
using spe_quantize_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *scale,
    int64_t scale_offset, const std::array<int64_t, 1> &scale_stride, void *zp, int64_t zp_offset,
    const std::array<int64_t, 1> &zp_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c)>;
```

</details>

<details><summary>工厂查找参数与状态（12 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, outs_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(int16_t)` | scalar、rvv | `stable` | `#175`、`#181` |
| `typeid(float), typeid(int32_t)` | scalar、rvv | `stable` | `#176`、`#182` |
| `typeid(float), typeid(uint8_t)` | scalar、rvv | `stable` | `#177`、`#183` |
| `typeid(float), typeid(int8_t)` | scalar、rvv | `stable` | `#178`、`#184` |
| `typeid(_spe_fp16_), typeid(uint8_t)` | scalar、rvv | `stable` | `#179`、`#185` |
| `typeid(_spe_fp16_), typeid(int8_t)` | scalar、rvv | `stable` | `#180`、`#186` |

</details>

### spe_quantize_with_scale_type

**unary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　独立指定比例类型。scalar 对 FP16 数据用 FP32 比例的倒数做缩放，加零点后执行 `nearbyintf`，最后钳制为 8 位整数。

**调用约束**　`contiguous`。两矩阵紧密排列，形状均为 `[n,c]`。偏移和步长按字节，输入内步长 2、输出内步长 1。每行一项 `float` 比例，步长 4，零点同输出类型且步长 1。scalar 可省略零点数组，比例不可省略。

**特化与陷阱**　工厂按输入、比例、输出三种类型依次查找。当前为 `_spe_fp16_`、`float` 和 `int8_t` 或 `uint8_t`。把 FP32 比例传给普通 FP16 量化入口会按错误的元素宽度读取。查找示例为 `get_spe_quantize_with_scale_type_function(0, typeid(_spe_fp16_), typeid(float), typeid(int8_t))`。

<details><summary>接口与模板参数 · get_spe_quantize_with_scale_type_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename scale_type, typename out_type>
void spe_quantize_with_scale_type(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride,
                                  void *scale, int64_t scale_offset,
                                  const std::array<int64_t, 1> &scale_stride, void *zp,
                                  int64_t zp_offset, const std::array<int64_t, 1> &zp_stride, void *out,
                                  int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                                  int64_t n, int64_t c);

// mlir::speir::spekernel
spe_quantize_function_def get_spe_quantize_with_scale_type_function(const uint64_t march,
                                                                    const std::type_info &in_type,
                                                                    const std::type_info &scale_type,
                                                                    const std::type_info &outs_type);

// 工厂返回的可调用类型
using spe_quantize_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *scale,
    int64_t scale_offset, const std::array<int64_t, 1> &scale_stride, void *zp, int64_t zp_offset,
    const std::array<int64_t, 1> &zp_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, scale_type, outs_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(_spe_fp16_), typeid(float), typeid(uint8_t)` | scalar、rvv | `stable` | `#187`、`#189` |
| `typeid(_spe_fp16_), typeid(float), typeid(int8_t)` | scalar、rvv | `stable` | `#188`、`#190` |

</details>

### spe_unary

**unary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　按 `spe_unary_op` 对每项执行激活或数学函数，scalar 主要采用 `double` 中间值。例如 Relu 为 `max(0,x)`，Swish 为 `x/(1+exp(−alpha×x))`，HardSwish 为 `x × clamp(alpha×x+beta,0,1)`。

**调用约束**　`contiguous`。`size` 按元素计，偏移和步长按字节，步长须等于各自类型宽度。scalar 会读取旧输出，宜预先初始化。`config` 指向调用期间有效的 `spe_unary_config`。Clip 填 `minimum ≤ maximum`，LeakyRelu、Swish、Elu、Celu 填对应的 `alpha`，Selu 还需 `gamma`，HardSigmoid 和 HardSwish 使用 `parameters.HardSigmoid` 的 `alpha,beta`。无参数的 scalar Relu 可传空。

**特化与陷阱**　scalar 的 GeluErf 在配置为空或 `precision_mode == 1` 时使用 `x/(1+exp(−1.702x))`，其余模式使用 erf。类型与操作联合查找，不能由枚举推断任意输入输出配对。查找示例为 `get_spe_unary_function(0, typeid(float), typeid(float), spe_unary_op::Relu)`。

<details><summary>接口与模板参数 · get_spe_unary_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
               int64_t out_stride_0, int64_t size, void *config);

// mlir::speir::spekernel
spe_unary_function_def get_spe_unary_function(const uint64_t march, const std::type_info &in_type,
                                              const std::type_info &outs_type, const spe_unary_op op);

// 工厂返回的可调用类型
using spe_unary_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, int64_t size, void *config)>;
```

</details>

<details><summary>工厂查找参数与状态（106 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, outs_type, op`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), spe_unary_op::Relu` | scalar、rvv | `stable` | `#191`、`#252` |
| `typeid(float), typeid(float), spe_unary_op::LeakyRelu` | scalar、rvv | `stable` | `#192`、`#253` |
| `typeid(float), typeid(float), spe_unary_op::Sigmoid` | scalar、rvv | `stable` | `#193`、`#255` |
| `typeid(float), typeid(float), spe_unary_op::Clip` | scalar、rvv | `stable` | `#194`、`#256` |
| `typeid(float), typeid(float), spe_unary_op::HardSigmoid` | scalar、rvv | `stable` | `#195`、`#257` |
| `typeid(float), typeid(float), spe_unary_op::Swish` | scalar、rvv | `stable` | `#196`、`#258` |
| `typeid(float), typeid(float), spe_unary_op::HardSwish` | scalar、rvv | `stable` | `#197`、`#259` |
| `typeid(float), typeid(float), spe_unary_op::Elu` | scalar、rvv | `stable` | `#198`、`#260` |
| `typeid(float), typeid(float), spe_unary_op::Celu` | scalar | `stable` | `#199` |
| `typeid(float), typeid(float), spe_unary_op::Selu` | scalar、rvv | `stable` | `#200`、`#261` |
| `typeid(float), typeid(float), spe_unary_op::GeluTanh` | scalar、rvv | `stable` | `#201`、`#262` |
| `typeid(float), typeid(float), spe_unary_op::GeluErf` | scalar、rvv | `stable` | `#202`、`#263` |
| `typeid(float), typeid(float), spe_unary_op::Exp` | scalar、rvv | `stable` | `#203`、`#264` |
| `typeid(float), typeid(float), spe_unary_op::Sqrt` | scalar、rvv | `stable` | `#204`、`#265` |
| `typeid(float), typeid(float), spe_unary_op::Reciprocal` | scalar、rvv | `stable` | `#205`、`#266` |
| `typeid(float), typeid(float), spe_unary_op::RSqrt` | scalar、rvv | `stable` | `#206`、`#267` |
| `typeid(float), typeid(float), spe_unary_op::Abs` | scalar、rvv | `stable` | `#207`、`#268` |
| `typeid(float), typeid(float), spe_unary_op::Neg` | scalar、rvv | `stable` | `#208`、`#269` |
| `typeid(float), typeid(float), spe_unary_op::Log` | scalar、rvv | `stable` | `#209`、`#270` |
| `typeid(float), typeid(float), spe_unary_op::Erf` | scalar、rvv | `stable` | `#210`、`#273` |
| `typeid(float), typeid(float), spe_unary_op::Softplus` | scalar | `stable` | `#211` |
| `typeid(float), typeid(float), spe_unary_op::Softsign` | scalar | `stable` | `#212` |
| `typeid(float), typeid(float), spe_unary_op::Sin` | scalar、rvv | `stable` | `#213`、`#271` |
| `typeid(float), typeid(float), spe_unary_op::Cos` | scalar、rvv | `stable` | `#214`、`#272` |
| `typeid(float), typeid(float), spe_unary_op::Tan` | scalar | `stable` | `#215` |
| `typeid(float), typeid(float), spe_unary_op::Sinh` | scalar | `stable` | `#216` |
| `typeid(float), typeid(float), spe_unary_op::Cosh` | scalar | `stable` | `#217` |
| `typeid(float), typeid(float), spe_unary_op::Tanh` | scalar、rvv | `stable` | `#218`、`#254` |
| `typeid(float), typeid(float), spe_unary_op::Floor` | scalar | `stable` | `#219` |
| `typeid(float), typeid(float), spe_unary_op::Ceil` | scalar | `stable` | `#220` |
| `typeid(_spe_fp16_), typeid(float), spe_unary_op::Exp` | scalar、rvv | `stable` | `#221`、`#274` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Relu` | scalar、rvv | `stable` | `#222`、`#275` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::LeakyRelu` | scalar、rvv | `stable` | `#223`、`#276` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Tanh` | scalar、rvv | `stable` | `#224`、`#277` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sigmoid` | scalar、rvv | `stable` | `#225`、`#278` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Clip` | scalar、rvv | `stable` | `#226`、`#279` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::HardSigmoid` | scalar、rvv | `stable` | `#227`、`#280` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Swish` | scalar、rvv | `stable` | `#228`、`#281` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::HardSwish` | scalar、rvv | `stable` | `#229`、`#282` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Elu` | scalar、rvv | `stable` | `#230`、`#283` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Celu` | scalar | `stable` | `#231` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Selu` | scalar、rvv | `stable` | `#232`、`#284` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::GeluTanh` | scalar、rvv | `stable` | `#233`、`#285` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::GeluErf` | scalar、rvv | `stable` | `#234`、`#286` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Exp` | scalar、rvv | `stable` | `#235`、`#287` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sqrt` | scalar、rvv | `stable` | `#236`、`#288` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Reciprocal` | scalar、rvv | `stable` | `#237`、`#289` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::RSqrt` | scalar、rvv | `stable` | `#238`、`#290` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Abs` | scalar、rvv | `stable` | `#239`、`#291` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Neg` | scalar、rvv | `stable` | `#240`、`#292` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Log` | scalar、rvv | `stable` | `#241`、`#293` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Erf` | scalar、rvv | `stable` | `#242`、`#296` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Softplus` | scalar | `stable` | `#243` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Softsign` | scalar | `stable` | `#244` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sin` | scalar、rvv | `stable` | `#245`、`#294` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Cos` | scalar、rvv | `stable` | `#246`、`#295` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Tan` | scalar | `stable` | `#247` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Sinh` | scalar | `stable` | `#248` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Cosh` | scalar | `stable` | `#249` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Floor` | scalar | `stable` | `#250` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_unary_op::Ceil` | scalar | `stable` | `#251` |

</details>

### spe_unary_2d_quantize

主库只登记量化 PReLU。[EP 同名操作](INDEX.md#五个同名接口) · [斜率偏移与饱和示例](#逐列斜率与量化)

**unary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　`[n,c]` 上逐通道 PReLU。将输入按单一比例和零点解码，负半轴乘当前列的浮点斜率，然后按输出比例和零点经 `nearbyintf` 重量化并饱和。

**调用约束**　`restricted`。仅 `int8_t → int8_t`，偏移和行距用字节，内步长传 1。scalar 以步长作元素下标，当前单字节类型下与字节数相同。RVV 使用行距并连续访问列。`config` 使用 `spe_unary_config`，`parameters.PReLU.alpha` 加 `channel_offset` **字节**后要指向至少 `c` 个连续、对齐的 float。

**特化与陷阱**　scalar 在配置为空时用零斜率。RVV 路径要提供有效斜率数组，避免依赖空指针行为。查找示例为 `get_spe_unary_2d_quantize_function(0, typeid(int8_t), typeid(int8_t), spe_unary_op::PReLU)`。

<details><summary>接口与模板参数 · get_spe_unary_2d_quantize_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary_2d_quantize(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride,
                           void *out, int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                           int64_t n, int64_t c, void *config, float in_scale, int32_t in_zero_point,
                           float out_scale, int32_t out_zero_point);

// mlir::speir::spekernel
spe_unary_2d_quantize_function_def get_spe_unary_2d_quantize_function(const uint64_t march,
                                                                      const std::type_info &in_type,
                                                                      const std::type_info &outs_type,
                                                                      const spe_unary_op op);

// 工厂返回的可调用类型
using spe_unary_2d_quantize_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t n, int64_t c, void *config, float in_scale,
    int32_t in_zero_point, float out_scale, int32_t out_zero_point)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, outs_type, op`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::PReLU` | scalar、rvv | `stable` | `#297`、`#298` |

</details>

### spe_unary_quantize

[故障复盘 · RVV int8 ReLU 输出全为 127](#okf-001)

**unary**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`、`unverified`

> [`rvclang126` 和 `rvclang117`](INDEX.md#构建代号) 在 K3 两类核上调用 RVV `int8_t → int8_t` ReLU 均有错误。两组量化参数、14 个长度全部输出 127。scalar 对照和三套 GCC 构建通过。详见[回归记录](INDEX.md#项目回归)。

**语义**　先用 `(q − in_zero_point) × in_scale` 解码，再执行所选一元操作。整数输出按 `nearbyintf(y / out_scale + out_zero_point)` 舍入并钳制。scalar 对同型 8 位整数构造 256 项表，按输入值索引。

**调用约束**　`contiguous`。指针加字节偏移后顺序访问 `size` 个元素。整数步长传 1，float 输出传 4。配置需在整个调用期间有效，scalar 从 `parameters.HardSigmoid.alpha/beta` 所在位置读取参数，Clip 使用它们作上下界，未提供配置时两值均为 0。带参数激活应显式初始化。

**特化与陷阱**　同型有符号和无符号 8 位支持多种激活。scalar 的 `int8_t → float` Exp 返回实数结果，不执行输出重量化。查找示例为 `get_spe_unary_quantize_function(0, typeid(int8_t), typeid(int8_t), spe_unary_op::Relu)`。

<details><summary>接口与模板参数 · get_spe_unary_quantize_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary_quantize(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                        int64_t out_stride_0, int64_t size, void *config, float in_scale,
                        int32_t in_zero_point, float out_scale, int32_t out_zero_point);

// mlir::speir::spekernel
spe_unary_quantize_function_def get_spe_unary_quantize_function(const uint64_t march,
                                                                const std::type_info &in_type,
                                                                const std::type_info &outs_type,
                                                                const spe_unary_op op);

// 工厂返回的可调用类型
using spe_unary_quantize_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, int64_t size, void *config, float in_scale,
                       int32_t in_zero_point, float out_scale, int32_t out_zero_point)>;
```

</details>

<details><summary>工厂查找参数与状态（50 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, outs_type, op`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Relu` | scalar | `stable` | `#299` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Relu` | rvv | `unverified` | `#326` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::LeakyRelu` | scalar、rvv | `stable` | `#300`、`#327` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Tanh` | scalar、rvv | `stable` | `#301`、`#328` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Sigmoid` | scalar、rvv | `stable` | `#302`、`#329` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Clip` | scalar、rvv | `stable` | `#303`、`#330` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::HardSigmoid` | scalar、rvv | `stable` | `#304`、`#331` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Swish` | scalar、rvv | `stable` | `#305`、`#332` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::HardSwish` | scalar、rvv | `stable` | `#306`、`#333` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Elu` | scalar、rvv | `stable` | `#307`、`#334` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::GeluTanh` | scalar、rvv | `stable` | `#308`、`#335` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::GeluErf` | scalar、rvv | `stable` | `#309`、`#336` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Abs` | scalar | `stable` | `#310` |
| `typeid(int8_t), typeid(int8_t), spe_unary_op::Erf` | scalar | `stable` | `#311` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Relu` | scalar、rvv | `stable` | `#312`、`#337` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::LeakyRelu` | scalar、rvv | `stable` | `#313`、`#338` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Tanh` | scalar、rvv | `stable` | `#314`、`#339` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Sigmoid` | scalar、rvv | `stable` | `#315`、`#340` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Clip` | scalar、rvv | `stable` | `#316`、`#341` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::HardSigmoid` | scalar、rvv | `stable` | `#317`、`#342` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Swish` | scalar、rvv | `stable` | `#318`、`#343` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::HardSwish` | scalar、rvv | `stable` | `#319`、`#344` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Elu` | scalar、rvv | `stable` | `#320`、`#345` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::GeluTanh` | scalar、rvv | `stable` | `#321`、`#346` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::GeluErf` | scalar、rvv | `stable` | `#322`、`#347` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Abs` | scalar | `stable` | `#323` |
| `typeid(uint8_t), typeid(uint8_t), spe_unary_op::Erf` | scalar | `stable` | `#324` |
| `typeid(int8_t), typeid(float), spe_unary_op::Exp` | scalar、rvv | `stable` | `#325`、`#348` |

</details>

## 逐元素参数容量

| 入口 | 需要另核算的区域 |
| --- | --- |
| `spe_binary`、`spe_binary_quantize`、`spe_binary_2d` | 单值广播的一侧只需一个输入元素，输出仍为全长。二维 PReLU 斜率有 c 项。MUL_ADD 要先填好旧输出 |
| `spe_unary`、`spe_unary_quantize`、`spe_unary_2d_quantize`、`spe_cast` | 两端分别乘各自元素宽度。按操作准备配置，当前实现未使用 `spe_unary_config` 的 `tls_scratch_buffer` 字段。二维量化 PReLU 的 alpha 从基址算至少覆盖 `channel_offset+4*c` 字节，偏移单位为字节 |
| `spe_quantize`、`spe_dequantize`、`spe_quantize_with_scale_type` | 紧排 `[n,c]`，每行各一份比例、零点，建议各备 n 项。比例按浮点端类型，零点按量化端类型，最后一个入口的比例固定为 float |

## 逐列斜率与量化

[完整程序](#prelu-调用示例)每行 6 个输入槽中从下标 1 读取 4 个值，7 个输出槽中从下标 2 写入 4 个值。两行共检查 6 个输出保护位置。斜率依次为 0.25、0.5、0.75、1.5。浮点与量化两种调用都跳过斜率表的第一个 float。

| 主库入口 | 输入偏移和行距 | 输出偏移和行距 | 斜率偏移 |
| --- | --- | --- | --- |
| [Binary 2D](#spe_binary_2d) | 4、24 字节 | 8、28 字节 | 4 字节 |
| [Unary 2D Quantize](#spe_unary_2d_quantize) | 1、6 字节 | 2、7 字节 | 配置中 channel_offset 为 4 字节 |

输入量化参数为 `(scale,zp)=(0.5,−3)`，输出为 `(0.25,5)`。第二列的 −15 解码为 −6，乘 0.5 得 −3，编码成 −7。第二行最后两个实数输出为 40 和 −90，分别饱和为 127、−128。本例不涉及舍入中点。

### PReLU 调用示例

[浮点 PReLU](#spe_binary_2d) 与[量化 PReLU](#spe_unary_2d_quantize) · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <algorithm>
#include <cstdint>
#include <iterator>

int main() {
    using namespace mlir::speir::spekernel;
    auto prelu     = get_spe_binary_2d_function(0, typeid(float), typeid(float), typeid(float), spe_binary_op::PReLU);
    auto quantized = get_spe_unary_2d_quantize_function(0, typeid(int8_t), typeid(int8_t), spe_unary_op::PReLU);
    if (!prelu || !quantized) {
        return 1;
    }

    // In each physical row, read columns [1, 5) and write columns [2, 6).
    constexpr int N = 2, C = 4, guard = 99;
    float         x[N][6] = {
        {99,  -4, -6, -8, -10, 99},
        { 99, 2,  0,  40, -60, 99}
    };
    int8_t qx[N][6] = {
        {99,  -11, -15, -19, -23,  99},
        { 99, 1,   -3,  77,  -123, 99}
    };
    float  alpha[] = { 99, 0.25f, 0.5f, 0.75f, 1.5f };
    float  y[N][7];
    int8_t qy[N][7];
    for (int i = 0; i < N; ++i) {
        std::fill(std::begin(y[i]), std::end(y[i]), guard);
        std::fill(std::begin(qy[i]), std::end(qy[i]), guard);
    }

    constexpr int64_t f = sizeof(float);
    prelu(x, f, { sizeof(x[0]), f }, alpha, f, { f }, y, 2 * f, { sizeof(y[0]), f }, N, C);

    // qx decodes to exactly x. The slopes are still floats, so skip four bytes.
    spe_unary_config cfg{};
    cfg.op                              = spe_unary_op::PReLU;
    cfg.parameters.PReLU.alpha          = alpha;
    cfg.parameters.PReLU.channel_offset = sizeof(float);
    constexpr float   in_scale = 0.5f, out_scale = 0.25f;
    constexpr int32_t in_zero = -3, out_zero = 5;
    quantized(qx, 1, { sizeof(qx[0]), 1 }, qy, 2, { sizeof(qy[0]), 1 }, N, C, &cfg, in_scale, in_zero, out_scale,
              out_zero);

    // Hand-computed PReLU and clamp(y / 0.25 + 5, -128, 127). No rounding ties.
    const float expected[N][C] = {
        {-1, -3, -6, -15},
        { 2, 0,  40, -90}
    };
    const int8_t expected_q[N][C] = {
        {1,   -7, -19, -55 },
        { 13, 5,  127, -128}
    };
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < C; ++j) {
            if (y[i][j + 2] != expected[i][j] || qy[i][j + 2] != expected_q[i][j]) {
                return 2;
            }
        }
        for (int j : { 0, 1, 6 }) {
            if (y[i][j] != guard || qy[i][j] != guard) {
                return 2;
            }
        }
    }
    return 0;
}
```

## 验证范围

- [Binary](#spe_binary) 的 float 乘法转半精度在五套交叉库的 K3 测试中覆盖广播开关和 RVV 开关的四种组合。只有 RVV 开启且广播时选 RVV，四种输出均为 `[2,4,6,8]`。
- [PReLU](#prelu-调用示例) 的登记键 105、297 在七套成功构建中验证了斜率偏移、量化饱和和行尾保护值。另见 [Binary、Cast、量化与反量化的标量对照](TEMPLATE.md#标量对照)。
- 三个新增的 Binary 枚举未注册。固定其他参数只替换操作，每套 x86_64 构建 54 次、每套成功的 RISC-V 构建 87 次查询均返回空函数。

## 已知问题与复现

### OKF-001

**RVV int8 ReLU 连零也被截到上限。** [项目回归](INDEX.md#项目回归)中，[两套 Clang](INDEX.md#构建代号)（`rvclang126`、`rvclang117`）在 X100 和 A100 上各失败 14 次，共 56 次。把[量化 ReLU](#spe_unary_quantize)的输入、输出比例均设为 1，零点均设为 0，可复现下表结果。

| 输入 | scalar 键 299 与参考 | RVV 键 326 |
| --- | --- | --- |
| `[-5,-1,0,1,2,4,5,-2]` | `[0,0,0,1,2,4,5,0]` | `[127,127,127,127,127,127,127,127]` |

**定位**　两条路径的指针均正确，三套 GCC 在相同数据上通过。两套 Clang 的独立探针覆盖 14 个长度和两组量化参数，RVV 均输出 127。[汇编输入](../../src/rvv/inner-kernel/spe_unary_quantize_inner_kernel.h#L50)先把下限 −128 转成 `int16_t`，而 `vmax.vx` 以 32 位比较。反汇编显示比较时的值为 `0x0000ff80`，即 65408。抬高后的结果在窄化时饱和为 127。诊断副本给裁剪参数保留 32 位后，独立探针和各组 14 个单测均通过。

**规避与验收**　可用 `march=0` 的 scalar 路径或通过对照的 GCC 构建。另按[编译与绑核步骤](TEMPLATE.md#k3-专项)运行 [K3 复测程序](TEMPLATE.md#k3-复测程序)，用公式生成输入，测 13 种长度、两组量化参数。基线数值通过 416/520，两套 Clang 的 RVV 共 104 例均有差异。输出两端保护区通过 520/520。
