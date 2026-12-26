# 矩阵乘与量化

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[矩阵乘容量](#矩阵乘容量) · [点积与补偿](#mmt4d-的点积与补偿) · [INT4 配对方向](#int4-的配对方向) · [量化 V2 示例](#spe_mmt4d_quantize_v2)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。单核计时仅适用于文末列出的两种形状。

## 接口

[spe_mmt4d_quantize_v2](#spe_mmt4d_quantize_v2) · [spe_mmt4d](#spe_mmt4d) · [spe_mmt4d_quantize](#spe_mmt4d_quantize) · [spe_mmt4d_repack](#spe_mmt4d_repack) · [spe_mmt4d_repack_quantize](#spe_mmt4d_repack_quantize) · [spe_mmt4d_transb](#spe_mmt4d_transb) · [spe_mmt4d_v2](#spe_mmt4d_v2)

### spe_mmt4d_quantize_v2

[矩阵乘容量](#矩阵乘容量) · [点积与补偿图解](#mmt4d-的点积与补偿) · [INT4 配对方向](#int4-的配对方向)

[IME1 微内核与尾块](../backends/ime1/SKILL.md#跟踪整数微内核) · [IME2 K32 参数读取范围](../backends/ime2/SKILL.md#核对-k32-快速路径的读取范围) · [故障复盘 · K 块排列与 HP 累加误差](#okf-008)

**nn**　直调 `scalar、ime1、ime2`　工厂 `ime2 → ime1 → scalar`　`stable`、`unverified`

#### INT8 实数输出及残差

有符号 INT8×INT8 的普通 DEQUANT（138）和 HP DEQUANT（208）均可写 FP16 或 FP32。Scalar 支持下表全部布局。分块由编译方在打包前确定。

| 后端 | 普通 138 | HP 208 |
| --- | --- | --- |
| IME1 | 8×16×8 | 8×16×8 |
| IME2 | 16×32×16 | 32×32×16 |

普通 138 使用 FP32 scale、bias 和显式行列补偿。208 的 scale 和可选 bias 指向按列打包的半精度参数，步长按字节计，末块的 scale 和非空 bias 也须补齐 NB 项供整向量读取。调用方已把零点补偿折入 bias，内核不再加行列和。先完成整数点积，乘 scale 后缩窄为 FP16，再用 FP16 加偏置、裁剪。FP32 输出只在裁剪后扩宽。IME2 对一个 M32 分块分两次处理 16 行，保持原始 K 块间距，避免在 K 归约过程中重复舍入。

#### spe_mmt4d_add_quantize_v2

使用 `get_spe_mmt4d_add_quantize_function_v2<Lhs, Rhs, Out>(march, flags)` 查询，对应上述布局和标志。额外输入 `out_rhs` 与输出同类型，具有独立的字节偏移和行距。先将裁剪结果转换为输出类型，再与残差相加。无需提供残差量化参数或输出零点。允许残差与输出完全同址同布局，其他情况下两者不得重叠。IME2 按有效行从寄存器直接加残差并写回。Scalar 和 IME1 复用反量化计算，使用一个局部输出分块，最大分别为 4096 和 512 字节。测试见 [DEQUANT v2](../../tests/include/mmt4d_dequant_v2_test.h)。

> IME2 的 32×32×16 int8 输入输出在 HP 重量化及 HP 残差重量化下对 K 块顺序敏感。精确点积为零时，K3 实测普通路径输出 7（参考 1），带残差输出 10（参考 4）。此结论仅适用于下表对应的两个键。见[精度复核](INDEX.md#项目回归)。

**语义**　用类型化视图描述已分块的左矩阵 A 和右矩阵 B，计算各输出行、列对应的 K 维点积，经补偿和所选后处理写入稠密 C。这里 B 的逻辑形状是 N×K。`M、N、K` 都计逻辑元素。以下公式适用于常规有符号 int8、非 HP 的 scalar 路径，`i、j` 是当前 M、N 块内的行、列索引。

- 先按 int64 累加 `dot = Σ A[i,t] × B[j,t]`，再算 `corrected = dot + cols_sum[j] + (rows_sum ? rows_sum[i] : 0)`。补偿由调用者预先准备，传原始零点不能替代这两项。
- `EPILOGUE_TYPE_NONE` 将修正值转换成输出类型。使用 int32 输出时应保证结果可表示。`ADD_BIAS_MINMAXCLIP_DEQUANT` 先算 `x = float(corrected) × scale[j] + bias[j]`，截到浮点界限，再转成目标类型。缺省偏置为零。
- 常规 `ADD_BIAS_MINMAXCLIP_REQUANT` 先按当前舍入模式求 `nearbyintf(x)`，再加输出零点、按整数界限裁剪并限制在目标类型范围内。PReLU、Swish、残差相加和 HP 路径各自有独立的缩放与舍入顺序。`INPLACE_ADD` 会读取原输出，必须事先初始化它。

**调用约束**　`restricted`。对普通 int8 块 `(mb,nb,kb)`，A、B 的物理布局分别为 `[ceil(M/mb),ceil(K/kb),mb,kb]` 和 `[ceil(N/nb),ceil(K/kb),nb,kb]`。块内行优先，K 尾块填零并保留整块空间。A、B 的两个字节步长依次为外层面板间距和相邻 K 块间距。scalar 的普通 int8 路径使用两个步长，跨后端使用紧密排列的 K 块。C 的步长依次为相邻 M 块和相邻行的字节间距，列连续。输入、输出、补偿缓冲区分开分配。

直接调用接收视图和步长。工厂模板将三个视图规范化为 `spe_mmt4d_operands_t<A,B,C>`，再按这个类型和后处理查找。工厂返回的函数保留三个原始指针及各自的字节偏移。`m_start、n_start` 用于定位后处理数据，按逻辑行列传入并与 `mb、nb` 对齐，数据起点须另外用指针或字节偏移定位。

**后处理内存**　当 M、N 为正时，上述 int8 标量路径要求有效的 `spe_epilogue_params_t<float>` 和 `parameters.MMT4D.cols_sum`，即使选择 `NONE` 也要提供。每个 N 块准备 `nb` 个连续 int32 列补偿，无补偿时填零。每个 M 块可提供 `mb` 个 int32 行补偿。`*_stride_0` 是块间字节间距。反量化及常规再量化还要提供有效的按列 `scale`。各缓冲区在调用结束前保持有效。

**已注册组合**　表中形状是左右输入的 `Tile2D` 存储形状，输入用 `ConstPackedPtr`，输出用 `PackedPtr<T, Tile2D<1, 1>>`。每行都可选择 scalar，最后一列给出可加速的后端。后处理栏省略全局常量的 `EPILOGUE_TYPE_` 前缀。模板匹配后仍需检查工厂返回值。

| 左、右元素类型 | 左、右块 | 输出元素 | 后处理 | 额外后端 |
| --- | --- | --- | --- | --- |
| `int8_t`、`int8_t` | 8×8、16×8 或 16×8、8×8 | `int32_t` | `NONE` | IME1 |
| `int8_t`、`int8_t` | 8×8、16×8 | `float` 或 `_spe_fp16_` | `ADD_BIAS_MINMAXCLIP_DEQUANT` | IME1 |
| `uint8_t`、`uint8_t` | 8×8、16×8 | `float` | `ADD_BIAS_MINMAXCLIP_DEQUANT` | IME1 |
| `int8_t`、`int8_t` | 4×8、16×8 或 8×8、16×8 或 8×8、8×8 或 16×8、8×8 | `int8_t` | `ADD_BIAS_MINMAXCLIP_REQUANT`、`HP_ADD_BIAS_MINMAXCLIP_REQUANT` | IME1 |
| `uint8_t`、`uint8_t` | 4×8、16×8 或 8×8、16×8 或 8×8、8×8 或 16×8、8×8 | `uint8_t` | `ADD_BIAS_MINMAXCLIP_REQUANT` | IME1 |
| `int8_t`、`int8_t` | 8×8、16×8 | `int8_t` | `ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT`、`HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | IME1 |
| `int8_t`、`int8_t` | 16×16、32×16 | `int32_t` | `NONE` | IME2 |
| `int8_t`、`int8_t` | 16×16、32×16 | `float` 或 `_spe_fp16_` | `ADD_BIAS_MINMAXCLIP_DEQUANT` | IME2 |
| `int8_t`、`int8_t` | 16×16、32×16 | `int8_t` | `ADD_BIAS_MINMAXCLIP_REQUANT`、`ADD_BIAS_PRELU_MINMAXCLIP_REQUANT`、`ADD_BIAS_SWISH_MINMAXCLIP_REQUANT`、`ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | IME2 |
| `int8_t`、`int8_t` | 32×16、32×16 | `int8_t` | `HP_ADD_BIAS_MINMAXCLIP_REQUANT`、`HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | IME2 |
| `int4x2_t` 或 `uint4x2_t`、`int4x2_t` | 16×16、16×16 | 同左 | `ADD_BIAS_MINMAXCLIP_REQUANT` | IME2 |
| `int4x2_t` 或 `uint4x2_t`、`int4x2_t` | 32×16、32×16 | 同左 | `HP_ADD_BIAS_MINMAXCLIP_REQUANT` | IME2 |
| `int8_t`、`int4x2_t` | 16×16、16×16，右为 `Axis::R` | `int8_t` | `ADD_BIAS_MINMAXCLIP_REQUANT` | IME2 |
| `uint8_t`、`uint8_t` | 16×16、32×16 | `uint8_t` | `ADD_BIAS_MINMAXCLIP_REQUANT` | 无 |
| `int8_t`、`int8_t` | 32×32、32×32 | `_spe_fp16_` | `ADD_BIAS_MINMAXCLIP_REQUANT` | 无 |
| `int8_t`、`int8_t` | 32×16、32×16 | `_spe_fp16_` | `NONE` | 无 |

**特化与陷阱**　标记 `Axis::R` 的右输入按 N 配对，需显式传 `ConstPackedPtr<int4x2_t, Tile2D<16,16>, RowMajor, alignof(int4x2_t), Axis::R>`。两边均为 4 位时按 K 配对，块宽 16 字节容纳 32 个逻辑值，使用分组缩放。低位与 HP 参数见本页 `spe_mmt4d_quantize`。不要把常规 int8 的补偿公式套到这些特化上。

**最小示例**　M=1、N=2、K=3。两次点积为 32 和 5，加上列补偿 7 和 −3 后得到 `[39, 2]`。`march=0` 选 scalar。若仅启用 IME2，此键仍回退 scalar。启用 IME1 时命中 IME1。将此键后处理改为 `~size_t(0)` 得到空函数。

```cpp
#include <spe_kernel_cxx_helper.h>
#include <array>
#include <cstdint>

int main() {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    using A = ConstPackedPtr<int8_t, Tile2D<8, 8>>;
    using B = ConstPackedPtr<int8_t, Tile2D<16, 8>>;
    using C = PackedPtr<int32_t, Tile2D<1, 1>>;
    auto mul = get_spe_mmt4d_quantize_function_v2<A, B, C>(0, EPILOGUE_TYPE_NONE);
    if (!mul) return 1;

    std::array<int8_t, 64> a{1, 2, 3};
    std::array<int8_t, 128> b{4, 5, 6, 0, 0, 0, 0, 0, -1, 0, 2};
    std::array<int32_t, 16> cols{7, -3};
    std::array<int32_t, 2> c{};
    spe_epilogue_params_t<float> ep{};
    ep.parameters.MMT4D.cols_sum = cols.data();
    ep.parameters.MMT4D.cols_sum_stride_0 = 16 * sizeof(int32_t);
    ep.parameters.MMT4D.cols_sum_stride_1 = sizeof(int32_t);
    mul(a.data(), 0, {64, 64}, b.data(), 0, {128, 128},
        c.data(), 0, {64, 8}, 1, 2, 3, 0, 0, &ep);
    return c[0] == 39 && c[1] == 2 ? 0 : 2;
}
```

<details><summary>接口与模板参数 · get_spe_mmt4d_quantize_function_v2</summary>

```cpp
// scalar, ime1, ime2
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
[[gnu::used]]
typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::quantized::direct::type
spe_mmt4d_quantize_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
                      const std::array<int64_t, 2> &rhs_stride, out_type out,
                      const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
                      int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
inline typename spe_mmt4d_signature<lhs_type, rhs_type, out_type,
                                    epilogue_type>::quantized::equivalent::type
spe_mmt4d_quantize_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
                      const std::array<int64_t, 2> &rhs_stride, out_type out,
                      const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
                      int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);

// mlir::speir::spekernel
spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(const uint64_t march,
                                                                   std::type_index operands,
                                                                   size_t epilogue_type);
template <typename lhs_type, typename rhs_type, typename out_type>
spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(uint64_t march, size_t epilogue);

// 工厂返回的可调用类型
using spe_mmt4d_quantize_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,
    int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（69 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `operands, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(std::tuple<ConstPackedPtr<int4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>, PackedPtr<int4x2_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#912`、`#967` |
| `typeid(std::tuple<ConstPackedPtr<uint4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>, PackedPtr<uint4x2_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#913`、`#968` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>, RowMajor, alignof(int4x2_t), Axis::R>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#914`、`#969` |
| `typeid(std::tuple<ConstPackedPtr<int4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>, PackedPtr<int4x2_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#915`、`#970` |
| `typeid(std::tuple<ConstPackedPtr<uint4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>, PackedPtr<uint4x2_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#916`、`#971` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#917`、`#948` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#918`、`#949` |
| `typeid(std::tuple<ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#919`、`#955` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#920`、`#956` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#921`、`#950` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#922`、`#963` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar、ime1 | `stable` | `#923`、`#951` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar、ime1 | `stable` | `#924`、`#952` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#925`、`#959` |
| `typeid(std::tuple<ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>, PackedPtr<uint8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#926`、`#960` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#927`、`#961` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#928`、`#953` |
| `typeid(std::tuple<ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>, PackedPtr<uint8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#929`、`#954` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int32_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar ×2、ime1 | `stable` | `#930`、`#965` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#931`、`#962` |
| `typeid(std::tuple<ConstPackedPtr<uint8_t, Tile2D<16, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>, PackedPtr<uint8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#932`、`#964` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#933`、`#957` |
| `typeid(std::tuple<ConstPackedPtr<uint8_t, Tile2D<4, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>, PackedPtr<uint8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#934`、`#958` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#935`、`#972` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#936`、`#973` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar、ime2 | `stable` | `#937`、`#974` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#938`、`#975` |
| `typeid(std::tuple<ConstPackedPtr<uint8_t, Tile2D<16, 16>>, ConstPackedPtr<uint8_t, Tile2D<32, 16>>, PackedPtr<uint8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#939` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#940` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | ime2 | `unverified` | `#976` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar | `stable` | `#941` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int8_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | ime2 | `unverified` | `#977` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<32, 32>>, ConstPackedPtr<int8_t, Tile2D<32, 32>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#942` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int32_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar、ime2 | `stable` | `#943`、`#980` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>, PackedPtr<int32_t, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar、ime1 | `stable` | `#944`、`#966` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar | `stable` | `#945` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | `#946`、`#978` |
| `typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | `#947`、`#979` |

×2 表示同一查找键和同一目标在标量表重复登记，按一个键计数。

</details>

### spe_mmt4d

**nn**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　计算 A 的 M 行与 B 的 N 行之间的点积。scalar 以 float 累加，按选中的后处理加列偏置、加原输出或应用激活与裁剪，最后写为输出类型。`ADD_BIAS_MINMAXCLIP_INPLACE_ADD` 的标量顺序是加偏置、加原输出、裁剪。

**调用约束**　`restricted`。块参数 `{16,32,8}` 表示 `{mb,nb,kb}`。A 和 B 的最内两维分别为 `[mb,kb]` 和 `[nb,kb]`。K 块连续并补零到整块，`stride[0]` 给出相邻 M 或 N 面板的字节距离。标量路径按固定的块大小前进，不能用 `stride[1]` 在 K 块间插空。稠密输出的 `out_stride` 为 M 面板间距、行距，列连续。

**特化与陷阱**　scalar 只注册 `blockwise_output=false`。三者均为 `float` 时仅有 `ADD_BIAS` 和 `ADD_BIAS_MINMAXCLIP`，不能类推出 `NONE`。三者均为 `_spe_fp16_` 时还含 `NONE` 等特化。`NONE` 标量可传空后处理。使用偏置、激活或裁剪时传有效参数并设定上下界。偏置按 `n_start/nb` 选块，HP 偏置以半精度存储。选残差相加时预填独立的输出缓冲区。

**查找示例**　`get_spe_mmt4d_function(0, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_NONE)`。

<details><summary>接口与模板参数 · get_spe_mmt4d_function</summary>

```cpp
// scalar, ime2
template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,
          bool blockwise_output, size_t epilogue_type>
void spe_mmt4d(void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
               int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out,
               int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n,
               int64_t k, int64_t m_start, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_mmt4d_function_def get_spe_mmt4d_function(const uint64_t march, const std::type_info &lhs_type,
                                              const std::type_info &rhs_type,
                                              const std::type_info &out_type,
                                              std::array<int, 3> kernel_block, bool blockwise_output,
                                              size_t epilogue_type);

// 工厂返回的可调用类型
using spe_mmt4d_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,
    int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（17 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, kernel_block, blockwise_output, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#981`、`#991` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP` | scalar、ime2 | `stable` | `#982`、`#992` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP` | scalar、ime2 | `stable` | `#983`、`#993` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_NONE` | scalar、ime2 | `stable` | `#984`、`#995` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#985`、`#994` |
| `typeid(float), typeid(float), typeid(float), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#986` |
| `typeid(float), typeid(float), typeid(float), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS` | scalar | `stable` | `#987` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS` | scalar | `stable` | `#988` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD` | scalar、ime2 | `stable` | `#989`、`#996` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, false, EPILOGUE_TYPE_MULSCALAR` | scalar、ime2 | `stable` | `#990`、`#997` |

</details>

### spe_mmt4d_quantize

[IME2 K32 参数读取范围](../backends/ime2/SKILL.md#核对-k32-快速路径的读取范围) · [故障复盘 · K 块排列与 HP 累加误差](#okf-008)

**nn**　直调 `scalar、ime1、ime2`　工厂 `ime2 → ime1 → scalar`　`stable`、`unverified`

> IME2 的 32×32×16 int8 输入输出在 HP 重量化及 HP 残差重量化下对 K 块顺序敏感。精确点积为零时，K3 实测普通路径输出 7（参考 1），带残差输出 10（参考 4）。此结论仅适用于下表对应的两个键。见[精度复核](INDEX.md#项目回归)。

**语义**　常规 int8 标量路径按 int32 累加，点积与补偿应落在有效范围内。`NONE` 也会加列补偿和可选行补偿。普通再量化先将点积转为 float，加补偿后乘按列比例、加可选偏置，按当前浮点舍入模式调用 `nearbyintf`，再加零点并按整数上下界裁剪。反量化对浮点结果裁剪。HP 再量化使用半精度缩放及偏置，不能照搬普通再量化的补偿和零点规则。

**调用约束**　`restricted`。A、B 的块布局为 `[mc,kc,mb,kb]` 和 `[nc,kc,nb,kb]`，末尾 K 块补足。常规 int8 使用连续 K 块，外层面板间距以字节传入。稠密输出按 M 块、行给字节步长。传入有效 `epilogue`。普通 int8 的 `MMT4D.cols_sum` 必填，`rows_sum` 和偏置可选，`m_start/mb`、`n_start/nb` 定位参数块。未用的可选参数及其步长应清零。残差融合会读取原输出。

**特化与陷阱**　低位路径的块尺寸用逻辑元素计，4 位值成对存储在一个字节中。以下两种参数布局不能混用。

- A4W4 的 K32 分组使用 `MMT4DX4.group_dequant_multiplier`。普通 M16N16K32 以 float 保存 `[N块,K组,16]`，可加每组的行列补偿。HP M32N32K32 以半精度保存 `[N块,K组,32]`。输出低半字节对应偶数列。尾列会保留同一字节的另一半，预先初始化输出。
- A8W4 的 M16N32K16 权重沿 N 配对，低半字节是偶数列。每 16 列的参数先排偶数列再排奇数列。`ReQuantAndDeQuant.scale` 存逐列反量化乘数。两种低位路径的输出归一化乘数和零点均由 `MMT4DX4.rq_multiplier` 与 `MMT4DX4.output_zero_point` 提供。

**查找示例**　`get_spe_mmt4d_quantize_function(0, typeid(int8_t), typeid(int8_t), typeid(int32_t), {8, 16, 8}, false, EPILOGUE_TYPE_NONE)`。

<details><summary>接口与模板参数 · get_spe_mmt4d_quantize_function</summary>

```cpp
// scalar, ime1, ime2
template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,
          bool blockwise_output, size_t epilogue_type>
void spe_mmt4d_quantize(void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride,
                        void *rhs, int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride,
                        void *out, int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                        int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,
                        void *epilogue);

// mlir::speir::spekernel
spe_mmt4d_quantize_function_def
get_spe_mmt4d_quantize_function(const uint64_t march, const std::type_info &lhs_type,
                                const std::type_info &rhs_type, const std::type_info &out_type,
                                std::array<int, 3> kernel_block, bool blockwise_output,
                                size_t epilogue_type);

// 工厂返回的可调用类型
using spe_mmt4d_quantize_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,
    int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（69 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, kernel_block, blockwise_output, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int4x2_t), typeid(int4x2_t), typeid(int4x2_t), {16, 16, 32}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#998`、`#1053` |
| `typeid(uint4x2_t), typeid(int4x2_t), typeid(uint4x2_t), {16, 16, 32}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#999`、`#1054` |
| `typeid(int8_t), typeid(int4x2_t), typeid(int8_t), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1000`、`#1055` |
| `typeid(int4x2_t), typeid(int4x2_t), typeid(int4x2_t), {32, 32, 32}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1001`、`#1056` |
| `typeid(uint4x2_t), typeid(int4x2_t), typeid(uint4x2_t), {32, 32, 32}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1002`、`#1057` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1003`、`#1034` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1004`、`#1035` |
| `typeid(uint8_t), typeid(uint8_t), typeid(float), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1005`、`#1041` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {4, 16, 8}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1006`、`#1042` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1007`、`#1036` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 8, 8}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1008`、`#1049` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar、ime1 | `stable` | `#1009`、`#1037` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar、ime1 | `stable` | `#1010`、`#1038` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 8, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1011`、`#1045` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), {8, 8, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1012`、`#1046` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 8, 8}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1013`、`#1047` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1014`、`#1039` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1015`、`#1040` |
| `typeid(int8_t), typeid(int8_t), typeid(int32_t), {8, 16, 8}, false, EPILOGUE_TYPE_NONE` | scalar ×2、ime1 | `stable` | `#1016`、`#1051` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 8, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1017`、`#1048` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), {16, 8, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1018`、`#1050` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {4, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1019`、`#1043` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), {4, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1020`、`#1044` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1021`、`#1058` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1022`、`#1059` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar、ime2 | `stable` | `#1023`、`#1060` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1024`、`#1061` |
| `typeid(uint8_t), typeid(uint8_t), typeid(uint8_t), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#1025` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#1026` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | ime2 | `unverified` | `#1062` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar | `stable` | `#1027` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | ime2 | `unverified` | `#1063` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {32, 32, 32}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#1028` |
| `typeid(int8_t), typeid(int8_t), typeid(int32_t), {16, 32, 16}, false, EPILOGUE_TYPE_NONE` | scalar、ime2 | `stable` | `#1029`、`#1066` |
| `typeid(int8_t), typeid(int8_t), typeid(int32_t), {16, 8, 8}, false, EPILOGUE_TYPE_NONE` | scalar、ime1 | `stable` | `#1030`、`#1052` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {32, 32, 16}, false, EPILOGUE_TYPE_NONE` | scalar | `stable` | `#1031` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | `#1032`、`#1064` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 32, 16}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | `#1033`、`#1065` |

×2 表示同一查找键和同一目标在标量表重复登记，按一个键计数。

</details>

### spe_mmt4d_repack

**nn**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　先用 `{16,32,8}` 计算半精度输入的矩阵乘，scalar 使用 float 累加器。加可选浮点偏置和可选旧输出，再裁剪并转换为半精度，按 8×8 小块存储。

**调用约束**　`restricted`。A 和 B 依次为 `[mc,kc,16,8]` 和 `[nc,kc,32,8]`，K 块紧密排列且末块补零。输出为 `[ceil(M/8),ceil(N/8),8,8]`。两个输出字节步长分别跨一个小块行和一个小块列，块内行优先。标量会复制覆盖有效元素的完整小块，即使尾部只有一个有效元素，也要预留整块空间。尾部填充值未定义，传给下游前应按其要求另行处理。

**特化与陷阱**　传有效的 `spe_epilogue_params_t<float>` 和裁剪范围。注册 `ADD_BIAS_MINMAXCLIP` 及其 `INPLACE_ADD` 变体。后者会从同样的块布局读取旧值，需先初始化全部可读小块。输入与输出不得重叠。

**查找示例**　`get_spe_mmt4d_repack_function(0, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_mmt4d_repack_function</summary>

```cpp
// scalar, ime2
template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,
          size_t epilogue_type>
void spe_mmt4d_repack(void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride,
                      void *rhs, int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride,
                      void *out, int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                      int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,
                      void *epilogue);

// mlir::speir::spekernel
spe_mmt4d_repack_function_def
get_spe_mmt4d_repack_function(const uint64_t march, const std::type_info &lhs_type,
                              const std::type_info &rhs_type, const std::type_info &out_type,
                              std::array<int, 3> kernel_block, size_t epilogue_type);

// 工厂返回的可调用类型
using spe_mmt4d_repack_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,
    int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, kernel_block, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#1067`、`#1069` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD` | scalar、ime2 | `stable` | `#1068`、`#1070` |

</details>

### spe_mmt4d_repack_quantize

[故障复盘 · K 块排列与 HP 累加误差](#okf-008) · [FP16 重打包偏差](#okf-009) · [原位加验证范围](#okf-010) · [普通残差重量化](#普通-int8-残差重量化)

**nn**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`、`unverified`

> IME2 半精度 INPLACE_ADD 已核对整块输出。请为每个 32×32 块预留完整空间，尾块安全性尚未确认。

**语义**　把 int8 点积的量化后处理和小块重排合并。常规 M16N32K16 标量按 int32 累加，转 float 后加列补偿和可选行补偿，乘比例、加偏置。普通再量化对该值做 `nearbyintf`、加输出零点、按整数范围裁剪。反量化写 float，按浮点范围裁剪。

**调用约束**　`restricted`。普通路径输入 K 块连续，输出按 8×8 小块存储，`out_stride[0:2]` 依次跨小块行、小块列，单位为字节。尾部仍需整块空间。`epilogue` 必填，普通非 HP 路径需按列提供 `cols_sum` 和 `scale`。可选行补偿与偏置按 M、N 块推进。残差相加需要预填分块输出。

**特化与陷阱**　HP M32N32K16 使用半精度比例与偏置。IME2 还注册了输出为 `_spe_fp16_`、后处理为 `EPILOGUE_TYPE_INPLACE_ADD` 的单独组合。其输出地址每 32 行前进 `out_stride[0]`，每 32 列前进 `2 × out_stride[1]`，不适用上面的 8×8 约定，且无对应 scalar 回退。K3 A100 实测 `M=N=64、K=16`，以 `{4096,1024}` 字节为步长，半精度输出按 `[M/32,N/16,32,16]` 存储。逻辑坐标 `(m,n)` 落在 `[m/32,n/16,m%32,n%16]`（整除）。4,096 个值与独立参考完全一致，前后保护区未变。此处只核对了整块。

**量化裁剪**　16×32×16 的 int8 `ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` 路径中，scalar 读 `f_min_value/f_max_value`，IME2 读 `min_value/max_value`。两组字段都要初始化为相同且可表示的边界。两组都设为 `[−8,7]` 时，每个后端的 92 例都通过。仅修改其中一组为 `[−128,127]` 时，92 例的后端结果均出现差异。

**HP 累加**　IME2 的 32×32×16 块有三个查找键对 K 块顺序敏感。K3 实测 32×32×256 的精确点积为零，重排相互抵消的 K 块后，int8 普通重量化、int8 残差重量化和半精度输出重量化与整数点积参考的最大绝对差分别为 6、8 和 7。scalar 对照全部通过。这三项与上面的半精度 `INPLACE_ADD` 为不同的查找键。

**查找示例**　`get_spe_mmt4d_repack_quantize_function(0, typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)`。

<details><summary>接口与模板参数 · get_spe_mmt4d_repack_quantize_function</summary>

```cpp
// scalar, ime2
template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,
          size_t epilogue_type>
void spe_mmt4d_repack_quantize(void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride,
                               void *rhs, int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride,
                               void *out, int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                               int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,
                               void *epilogue);

// mlir::speir::spekernel
spe_mmt4d_repack_quantize_function_def
get_spe_mmt4d_repack_quantize_function(const uint64_t march, const std::type_info &lhs_type,
                                       const std::type_info &rhs_type, const std::type_info &out_type,
                                       std::array<int, 3> kernel_block, size_t epilogue_type);

// 工厂返回的可调用类型
using spe_mmt4d_repack_quantize_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,
    int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（13 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, kernel_block, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#1071` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | ime2 | `unverified` | `#1077` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar | `stable` | `#1072` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {32, 32, 16}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | ime2 | `unverified` | `#1078` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1073`、`#1080` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT` | scalar、ime2 | `stable` | `#1074`、`#1079` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {32, 32, 16}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#1075` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {32, 32, 16}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | ime2 | `unverified` | `#1081` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 32, 16}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | `#1076`、`#1083` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {32, 32, 16}, EPILOGUE_TYPE_INPLACE_ADD` | ime2 | `unverified` | `#1082` |

</details>

### spe_mmt4d_transb

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　计算 `C[i,j] = Σ A[i,t] × B[j,t]`。每个 B 块按 `[kb,nb]` 存放，访问偏移为 `t × nb + j` 个元素。scalar 在乘加时将 B 元素提升为 double，每步写回 float 累加器，最后转换为输出类型。

**调用约束**　`restricted`。A 为 `[mc,kc,mb,kb]`，B 为 `[nc,kc,kb,nb]`。K 块紧排，尾块补零。输入 `stride[0]` 跨面板。`blockwise_output=false` 时输出两步长按 M 块、行给出，`true` 时改为 M 块、N 块的字节距离，块内按 `[mb,nb]` 行优先存放。偏置由 `n_start/nb` 定位。`NONE` 的 scalar 入口可传空后处理，其余按所选后处理传偏置、乘数或激活参数。

**特化与陷阱**　RVV 匹配时还要检查以字节计的 `vector_info`。用行优先的 `[nb,kb]` 右块直接调用本接口会改变取数顺序。工厂只看类型、块参数和后处理等字段，无法发现缓冲区打包方向错误。

**查找示例**　`get_spe_mmt4d_transb_function(0, typeid(float), typeid(float), typeid(float), {8, 16, 8}, false, EPILOGUE_TYPE_NONE)`。

<details><summary>接口与模板参数 · get_spe_mmt4d_transb_function</summary>

```cpp
// scalar, rvv
template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,
          bool blockwise_output, size_t epilogue_type>
void spe_mmt4d_transb(void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride,
                      void *rhs, int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride,
                      void *out, int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                      int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,
                      void *epilogue);

// mlir::speir::spekernel
spe_mmt4d_transb_function_def
get_spe_mmt4d_transb_function(const uint64_t march, const std::type_info &lhs_type,
                              const std::type_info &rhs_type, const std::type_info &out_type,
                              std::array<int, 3> kernel_block, bool blockwise_output,
                              size_t epilogue_type);

// 工厂返回的可调用类型
using spe_mmt4d_transb_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,
    int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（38 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `lhs_type, rhs_type, out_type, kernel_block, blockwise_output, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {8, 16, 8}, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1084`、`#1105` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {8, 16, 8}, false, EPILOGUE_TYPE_MULSCALAR` | scalar、rvv (32 B) | `stable` | `#1085`、`#1110` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {8, 16, 8}, true, EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1086`、`#1106` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1087`、`#1108` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {8, 16, 8}, false, EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1088`、`#1109` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {4, 16, 8}, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1089`、`#1107` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {4, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1090`、`#1111` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU` | scalar | `stable` | `#1091` |
| `typeid(float), typeid(float), typeid(float), {8, 16, 8}, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1092`、`#1112` |
| `typeid(float), typeid(float), typeid(float), {8, 16, 8}, true, EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1093`、`#1113` |
| `typeid(float), typeid(float), typeid(float), {8, 16, 8}, false, EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1094`、`#1116` |
| `typeid(float), typeid(float), typeid(float), {8, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1095`、`#1115` |
| `typeid(float), typeid(float), typeid(float), {8, 16, 8}, false, EPILOGUE_TYPE_MULSCALAR` | scalar、rvv (32 B) | `stable` | `#1096`、`#1117` |
| `typeid(float), typeid(float), typeid(float), {4, 16, 8}, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1097`、`#1114` |
| `typeid(float), typeid(float), typeid(float), {4, 16, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1098`、`#1118` |
| `typeid(float), typeid(float), typeid(float), {16, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#1099` |
| `typeid(float), typeid(float), typeid(float), {16, 32, 8}, false, EPILOGUE_TYPE_NONE` | scalar | `stable` | `#1100` |
| `typeid(float), typeid(float), typeid(float), {8, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (128 B) | `stable` | `#1101`、`#1119` |
| `typeid(float), typeid(float), typeid(float), {8, 32, 8}, false, EPILOGUE_TYPE_NONE` | scalar、rvv (128 B) | `stable` | `#1102`、`#1120` |
| `typeid(float), typeid(float), typeid(float), {8, 32, 8}, false, EPILOGUE_TYPE_MULSCALAR` | scalar、rvv (128 B) | `stable` | `#1103`、`#1121` |
| `typeid(float), typeid(float), typeid(float), {8, 32, 8}, false, EPILOGUE_TYPE_ADD_BIAS` | scalar | `stable` | `#1104` |

</details>

### spe_mmt4d_v2

**nn**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　等类型的浮点矩阵乘。`ConstPackedPtr<T, Tile2D<nb,kb>>` 右块的元素索引为 `j × kb + t`，`Tile2D_T<nb,kb>` 则为 `t × nb + j`。scalar 使用 float 累加器，转置分支在乘加中使用 double 中间值，普通 float 分支可用 FMA。跨平台逐位一致性未确认。

**调用约束**　`restricted`。A 的内块为 `Tile2D<mb,kb>`，A、B 和可写 C 的外布局均为 `RowMajor`。C 使用 `Tile2D<1,1>` 时传 M 面板间距和行距，使用 `Tile2D<mb,nb>` 时传 M、N 块间距，均为字节。scalar 可用不同的 K 块间距，IME2、RVV 应给连续 K 块并填零尾部。`NONE` 可不提供后处理，带乘数、偏置、激活或裁剪时应提供与特化匹配的参数。残差相加会读取已有输出。

**特化与陷阱**　用模板工厂传三个完整视图类型，运行时重载用规范化后的 `typeid(spe_mmt4d_operands_t<A,B,C>)`。下表所有组合均有 scalar。`T` 列的“均可”指三者同为 `float` 或同为 `_spe_fp16_`。右块为“转置”时用 `Tile2D_T`。后处理省略 `EPILOGUE_TYPE_` 前缀，RVV 数字是 `vector_info` 的字节值。

| T | mb×nb×kb | 右块 | C | 后处理 | 额外后端 |
| --- | --- | --- | --- | --- | --- |
| `_spe_fp16_` | 16×32×8 | 普通 | 稠密 | `NONE`、`MULSCALAR`、`ADD_BIAS_MINMAXCLIP`、`HP_ADD_BIAS_MINMAXCLIP`、`ADD_BIAS_PRELU_MINMAXCLIP`、`ADD_BIAS_LEAKYRELU_MINMAXCLIP`、`ADD_BIAS_MINMAXCLIP_INPLACE_ADD` | IME2 |
| `_spe_fp16_` | 16×32×8 | 普通 | 稠密 | `ADD_BIAS` | 无 |
| `float` | 16×32×8 | 普通 | 稠密 | `ADD_BIAS`、`ADD_BIAS_MINMAXCLIP` | 无 |
| 均可 | 8×16×8 | 转置 | 稠密或分块 | `NONE`、`ADD_BIAS_MINMAXCLIP` | RVV 32 |
| 均可 | 8×16×8 | 转置 | 稠密 | `MULSCALAR` | RVV 32 |
| 均可 | 4×16×8 | 转置 | 稠密或分块 | `ADD_BIAS_MINMAXCLIP` | RVV 32 |
| `_spe_fp16_` | 8×16×8 | 转置 | 稠密 | `ADD_BIAS_LEAKYRELU` | 无 |
| `float` | 16×32×8 | 转置 | 稠密 | `NONE`、`ADD_BIAS_MINMAXCLIP` | 无 |
| `float` | 8×32×8 | 转置 | 稠密 | `NONE`、`MULSCALAR`、`ADD_BIAS_MINMAXCLIP` | RVV 128 |
| `float` | 8×32×8 | 转置 | 稠密 | `ADD_BIAS` | 无 |

**查找示例**　`get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>(0, EPILOGUE_TYPE_NONE)`。

<details><summary>接口与模板参数 · get_spe_mmt4d_function_v2</summary>

```cpp
// scalar
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
[[gnu::used]]
typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::floating::direct::type
spe_mmt4d_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
             const std::array<int64_t, 2> &rhs_stride, out_type out,
             const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
             int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
inline typename spe_mmt4d_signature<lhs_type, rhs_type, out_type,
                                    epilogue_type>::floating::equivalent::type
spe_mmt4d_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
             const std::array<int64_t, 2> &rhs_stride, out_type out,
             const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
             int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);

// rvv
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
[[gnu::used]]
typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::transposed::direct::type
spe_mmt4d_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
             const std::array<int64_t, 2> &rhs_stride, out_type out,
             const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
             int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
inline typename spe_mmt4d_signature<lhs_type, rhs_type, out_type,
                                    epilogue_type>::transposed::equivalent::type
spe_mmt4d_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
             const std::array<int64_t, 2> &rhs_stride, out_type out,
             const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
             int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);

// ime2
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
[[gnu::used]]
typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::normal::direct::type
spe_mmt4d_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
             const std::array<int64_t, 2> &rhs_stride, out_type out,
             const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
             int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
inline
    typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::normal::equivalent::type
    spe_mmt4d_v2(lhs_type lhs, const std::array<int64_t, 2> &lhs_stride, rhs_type rhs,
                 const std::array<int64_t, 2> &rhs_stride, out_type out,
                 const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k,
                 int64_t epilogue_m_offset, int64_t epilogue_n_offset, void *epilogue);

// mlir::speir::spekernel
spe_mmt4d_function_def get_spe_mmt4d_function_v2(const uint64_t march, std::type_index operands,
                                                 size_t epilogue_type);
template <typename lhs_type, typename rhs_type, typename out_type>
spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, size_t epilogue);

// 工厂返回的可调用类型
using spe_mmt4d_function_def = std::function<void(
    void *lhs, int64_t lhs_offset, const std::array<int64_t, 2> &lhs_stride, void *rhs,
    int64_t rhs_offset, const std::array<int64_t, 2> &rhs_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,
    int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（55 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `operands, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#1122`、`#1170` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP` | scalar、ime2 | `stable` | `#1123`、`#1171` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP` | scalar、ime2 | `stable` | `#1124`、`#1172` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar、ime2 | `stable` | `#1125`、`#1174` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#1126`、`#1173` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#1127` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS` | scalar | `stable` | `#1128` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS` | scalar | `stable` | `#1129` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD` | scalar、ime2 | `stable` | `#1130`、`#1175` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_MULSCALAR` | scalar、ime2 | `stable` | `#1131`、`#1176` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<8, 16>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1132`、`#1153` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_MULSCALAR` | scalar、rvv (32 B) | `stable` | `#1133`、`#1158` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<8, 16>>>), EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1134`、`#1154` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1135`、`#1156` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1136`、`#1157` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<4, 16>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1137`、`#1155` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1138`、`#1159` |
| `typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU` | scalar | `stable` | `#1139` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<8, 16>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1140`、`#1160` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<8, 16>>>), EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1141`、`#1161` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar、rvv (32 B) | `stable` | `#1142`、`#1164` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1143`、`#1163` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_MULSCALAR` | scalar、rvv (32 B) | `stable` | `#1144`、`#1165` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<4, 16>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1145`、`#1162` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (32 B) | `stable` | `#1146`、`#1166` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#1147` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar | `stable` | `#1148` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv (128 B) | `stable` | `#1149`、`#1167` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_NONE` | scalar、rvv (128 B) | `stable` | `#1150`、`#1168` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_MULSCALAR` | scalar、rvv (128 B) | `stable` | `#1151`、`#1169` |
| `typeid(std::tuple<ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>), EPILOGUE_TYPE_ADD_BIAS` | scalar | `stable` | `#1152` |

</details>

## 矩阵乘容量

用 `q(x,b)=ceil(x/b)` 表示向上取整的块数。令 `mc=q(M,mb)`、`nc=q(N,nb)`、`kc=q(K,kb)`。普通非压缩、紧排的两块输入分别占 `mc*kc*mb*kb*sizeof(A)` 与 `nc*kc*nb*kb*sizeof(B)` 字节，这里 A、B 表示左右元素类型。K 尾块补零，右矩阵逻辑形状为 N×K。

- [`spe_mmt4d`](#spe_mmt4d)、[`spe_mmt4d_v2`](#spe_mmt4d_v2)、[`spe_mmt4d_transb`](#spe_mmt4d_transb) 的稠密输出用 M×N 个输出元素，步长跨 M 块和行。支持分块输出且选中该布局时按 `mc*nc*mb*nb` 个元素预留，步长跨 M、N 块。TransB 右块按 `[kb,nb]` 存放。残差相加会先读旧输出。
- [`spe_mmt4d_quantize`](#spe_mmt4d_quantize)、[`spe_mmt4d_quantize_v2`](#spe_mmt4d_quantize_v2) 的[普通 int8 标量路径](../../src/scalar/spe_mmt4d_quantize_v2.cc#L39)即使选 NONE 也需 int32_t 列补偿，无补偿时填零。起点为零时建议按整块给 `nc*nb` 项，非空行补偿给 `mc*mb` 项。常规反量化或再量化另备逐列 float 比例和可选偏置。若从参数表基址起传入块对齐的 `n_start`，每个列数组按 `(n_start/nb+nc-1)*stride_0+nb*sizeof(元素)` 字节覆盖，行数组同理。不要同时用 `Advance` 和起点重复移动指针。
- [`spe_mmt4d_repack`](#spe_mmt4d_repack)、[`spe_mmt4d_repack_quantize`](#spe_mmt4d_repack_quantize) 常规输出为 `q(M,8)*q(N,8)*64` 个元素，保留完整小块。IME2 半精度输出的独立 INPLACE_ADD 键实测为 32×16 布局，尾块要求仍未知。4 位存储需按实际配对轴计算，HP、K32 分组乘数等见[量化参数布局](#spe_mmt4d_quantize)，不能从 int8 比例数组大小推断。

[量化 V2 程序](#spe_mmt4d_quantize_v2)取 `M=1,N=2,K=3`，块形状 8×16×8。int8 左右输入分别 64、128 字节，int32_t 稠密输出 8 字节，16 个列补偿占 64 字节，四区共 264 字节。补偿是需初始化的参数，未计入线程临时区。

## MMT4D 的点积与补偿

[量化 V2 完整程序](#spe_mmt4d_quantize_v2)中，A 用 INT8 的 8×8 块，B 用 INT8 的 16×8 块。各行按 8 字节存放，未列出的行和 K 尾部都填零。B 的一行对应 C 的一列。

```text
A[0]   1  2  3  0  0  0  0  0
                                   点积       列补偿      INT32 输出
B[0]   4  5  6  0  0  0  0  0    4+10+18 = 32     +7       39
B[1]  -1  0  2  0  0  0  0  0   -1+ 0+ 6 =  5     −3        2
```

`EPILOGUE_TYPE_NONE` 也要传有效的 `MMT4D.cols_sum`，本例为 16 个 int32，前两项为 7、−3，其余填零。未用行补偿。若改为常规有符号 INT8 的 scalar V2 再量化，需重新选用注册了 `ADD_BIAS_MINMAXCLIP_REQUANT` 的输出组合。其计算顺序为

```text
点积 → 加列补偿和可选行补偿 → 转 float → 乘列比例 → 加可选偏置
     → nearbyintf → 加输出零点 → 按整数上下界裁剪 → 限制到输出类型范围
```

以第一列为例，比例 0.5、偏置 1、零点 2、最近偶数舍入、裁剪范围 [−8, 20] 时，`39 × 0.5 + 1 = 20.5`，舍入为 20，加 2 得 22，最后输出 20。HP、残差及低位路径分别查对应条目。

## INT4 的配对方向

以有符号的 B 矩阵左上角为例。两种路径都用 `int4x2_t` 保存两个 4 位值。偶数下标放低半字节，奇数下标放高半字节。−3 的四位补码为 `D`。

```text
             k=0   k=1       沿 K 配对 (Axis::C)
        n=0    1    −3        0xD1  在块内字节 0
        n=1    2     4        0x42  在块内字节 16

沿 N 配对     0x21  0x4D
(Axis::R)    字节 0  字节 1
```

| 常规路径 | B 的逻辑块 | B 的存储块 | 块内字节下标 | 缩放参数 |
| --- | --- | --- | --- | --- |
| A4W4 | N16×K32 | 16×16 字节 | `16*n + floor(k/2)` | 按 K32 分组 |
| A8W4 | N32×K16 | 16×16 字节 | `16*floor(n/2) + k` | 每 16 列先偶后奇 |

两种存储块都是 256 字节。A8W4 须在右视图显式指定 `Axis::R`，量化参数顺序见[低位特化](#spe_mmt4d_quantize)。

## 验证范围

五套成功的交叉构建均在 K3 上核对了[量化 MMT4D V2](#spe_mmt4d_quantize_v2) 的工厂与直调结果。

- **int32 输出**　X100 的 `M×N×K` 为 1×2×3、8×16×16、11×19×23。IME 掩码 0/2 选 scalar，1/3 选 IME1。结果均符合独立参考，首例为 `[39,2]`，另测的未登记组合返回空函数。
- **浮点输出**　A100 的形状为 16×32×32 和带偏移及尾块的 21×37×35。核对列补偿、偏置、比例及裁剪区间 `[−5.5,6.25]`，scalar 与 IME2 的最大绝对误差均为 0，阈值为 1e−6。
- **单核计时**　仅测 `rvgcc` 的键 978。A100 的 CPU 8 对上述两个浮点用例各先验算一次，再用 `steady_clock` 连续计时 250 次已取到的 IME2 函数，平均每次分别为 0.670 和 1.992 微秒。不含工厂查找，结果限于这两种形状及该构建。

## 已知问题与复现

### OKF-008

**IME2 HP 矩阵乘的点积为零，输出随 K 块顺序变化。** [项目回归](INDEX.md#项目回归)中，HP 重打包共失败 100 次，其中 int8 残差输出 1 次，[FP16 输出](#okf-009) 99 次。独立对照扩展到 V1、V2 和重打包，[五套交叉库](INDEX.md#构建代号)在 A100 上均有偏差。六个 int8 键和一个 FP16 键的最大绝对差为 8。

用 `M=N=32,K=256` 和块 `32×32×16`，A 全为 63，B 的每个 K16 块所有列填同一常数。列补偿和零点为 0，半精度比例为 1/128，偏置为 1。原位相加时将旧输出设为 3，两个残差比例均设为 1。

| 入口 | 键 | 完整整数点积参考 | IME2 首元素 |
| --- | --- | ---: | ---: |
| [V2](#spe_mmt4d_quantize_v2)、[V1](#spe_mmt4d_quantize)、[重打包](#spe_mmt4d_repack_quantize) 的 int8 输出 | 976、1062、1077 | 1 | 7 |
| 同上，加原位残差 | 977、1063、1078 | 4 | 10 |

每个数组给出 16 个 K 块的常数。第一组用于 int8 输出，第二组用于 FP16 输出。

```text
[56,42,42,59,42,46,52,54,-42,-42,-42,-54,-52,-46,-56,-59]
[56,50,44,51,40,62,55,56,-56,-44,-40,-55,-56,-51,-62,-50]
```

对每组先按原顺序运行，再把前八个正数逐一展开为 `x,−x` 的交错顺序。两次使用相同的一组常数，精确点积均为 `63×16×各块常数之和 = 0`，缩放并加偏置后为 1。以[键 1062 的量化 V1](#spe_mmt4d_quantize)为例，A、B 都是 `[1,16,32,16]` 的 int8 数组。B 的第 t 块连续 512 字节，填入当前顺序的第 t 个常数。输出采用稠密布局，传入字节步长 `{1024,32}`。保持其他参数和后处理不变。

**定位**　正负成对抵消的对照通过。把正块排在负块前，六个 int8 键每例 1,024 个元素均与参考不同。检查 [scalar 整数累加](../../src/scalar/spe_mmt4d_quantize.cc#L94) 和 [IME2 的 smt.vmadot.hp](../../src/ime2/micro-kernel/spe_mmt4d_quantize_asm.h#L112)。独立诊断中部分结果符合逐块半精度舍入模型，这一观察只用于解释顺序敏感性。

**规避与验收**　要求与完整整数点积一致时，使用经核实的 scalar 路径。复测两种顺序，分别核对全部输出、最大绝对差和尾部保护区。原位相加每轮先重置旧输出。表中偏差仅限所列输入和 HP 组合，不能用其他顺序的一次通过推断精度上限。

### OKF-009

**IME2 HP 重打包输出 FP16 时出现偏差。** [重打包](#spe_mmt4d_repack_quantize)键 1081 使用 [OKF-008 的第二组输入](#okf-008)，首元素的完整整数点积参考为 1，实测为 8，最大绝对差为 7。按两种块顺序复测，用完整整数点积作独立参考，核对目标形状的最大误差。精度敏感时使用已验证的 scalar 路径。

### OKF-010

**IME2 半精度原位加只验证了整块。** [重打包](#spe_mmt4d_repack_quantize)键 1082 的 `INPLACE_ADD` 在 64×64×16 上，布局 `[2,4,32,16]`、字节步长 `[4096,1024]`，4,096 个元素和尾部保护区通过。换步长或出现尾块时重新核对容量、读写范围和数值。

### 普通 int8 残差重量化

IME2 的[普通重打包](#spe_mmt4d_repack_quantize)在[项目回归](INDEX.md#项目回归)中失败 184 次，两套 Clang 各 92 次。[原测试](../../tests/unit-tests/ime2/test_mmt4d_repack_quantize.cc#L122)把超出 int32 范围的浮点极值转为整数。诊断副本改用可表示的输出类型边界后，每套 92 例均通过。固定数据的独立对照确认 scalar 读浮点边界，IME2 读整数边界。跨后端使用时须同时设置两组一致的边界。该问题与 [HP 累加顺序](#okf-008)分开统计。
