# 归一化与旋转位置编码

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围)

[Softmax 工作区](#softmax) · [两种归约方向](#两种归约方向) · [统计输出与旋转缓存](#归一化) · [LayerNorm 示例](#紧排归一化) · [RMSNorm 示例](#单向量-rmsnorm-示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_layernorm](#spe_layernorm) · [spe_layernorm_cn](#spe_layernorm_cn) · [spe_layernorm_nc](#spe_layernorm_nc) · [spe_rotary_embedding_hd](#spe_rotary_embedding_hd) · [spe_skip_layernorm](#spe_skip_layernorm) · [spe_skip_layernorm_nc](#spe_skip_layernorm_nc) · [spe_softmax_cn](#spe_softmax_cn) · [spe_softmax_cn_quantize_single](#spe_softmax_cn_quantize_single) · [spe_softmax_nc](#spe_softmax_nc) · [spe_softmax_nc_quantize_single](#spe_softmax_nc_quantize_single)

### spe_layernorm

[统计输出容量](#归一化) · [RMSNorm 示例](#单向量-rmsnorm-示例)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对一条长度为 `size` 的向量计算 `μ = mean(x)`、`q = mean(x²)`。普通模式输出 `(x-μ) × gamma / sqrt(q-μ²+epsilon) + beta`。`simplified=true` 为 RMSNorm，输出 `x × gamma / sqrt(q+epsilon)`，忽略 beta。scalar 用 float 累加并转回输入类型。

**调用约束**　`contiguous`。输入、输出、gamma 和非空 beta 各有 `size` 个同型元素，各自偏移按字节。`size > 0`，建议使用正 epsilon。beta 为空时普通模式按零处理。两个可选统计指针各指向一个 float，后者保存归一化的乘数。

**特化与陷阱**　工厂的布尔值决定是否去均值。scalar 的简化路径仍可写出实际均值，不能用该值判断输出是否减均值。大偏置、小方差输入要检查 `q-μ²` 的相消误差。

**查找示例**　`get_spe_layernorm_function(0, typeid(float), true)` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_layernorm_function</summary>

```cpp
// scalar, rvv
template <typename in_type, bool simplified>
void spe_layernorm(void *in, int64_t in_offset, void *gamma, int64_t gamma_offset, void *beta,
                   int64_t beta_offset, void *out, int64_t out_offset, int64_t size, float epsilon,
                   float *mean_out, float *inv_mean_square_out);

// mlir::speir::spekernel
spe_layernorm_function_def
get_spe_layernorm_function(const uint64_t march, const std::type_info &datatype, const bool simplified);

// 工厂返回的可调用类型
using spe_layernorm_function_def =
    std::function<void(void *in, int64_t in_offset, void *gamma, int64_t gamma_offset, void *beta,
                       int64_t beta_offset, void *out, int64_t out_offset, int64_t size, float epsilon,
                       float *mean_out, float *inv_mean_square_out)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype, simplified`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), true` | scalar、rvv | `stable` | `#498`、`#502` |
| `typeid(float), false` | scalar、rvv | `stable` | `#499`、`#503` |
| `typeid(_spe_fp16_), true` | scalar、rvv | `stable` | `#500`、`#504` |
| `typeid(_spe_fp16_), false` | scalar、rvv | `stable` | `#501`、`#505` |

</details>

### spe_layernorm_cn

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　存储为 `[C,N]`，对每个固定的 N 下标跨 C 求均值和方差，再用各通道的 gamma 和可选 beta 仿射变换。scalar 按 N 分块，float 累加后转回输入类型。

**调用约束**　`restricted`。参数顺序仍为 `n,c`。N 维连续，输入和输出的 stride 是相邻通道行之间的字节距离，常用 `n × sizeof(T)`。gamma 和可选 beta 各有 c 个连续元素。要求 n、c 正，epsilon 取正。

**特化与陷阱**　只提供普通 LayerNorm，无简化标志、均值或逆标准差输出。把 NC 内存仅交换形状参数会沿错误的轴计算。

**查找示例**　`get_spe_layernorm_cn_function(0, typeid(float))` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_layernorm_cn_function</summary>

```cpp
// scalar, rvv
template <typename in_type>
void spe_layernorm_cn(void *in, int64_t in_offset, int64_t in_stride, void *gamma, int64_t gamma_offset,
                      void *beta, int64_t beta_offset, void *out, int64_t out_offset,
                      int64_t out_stride, int64_t n, int64_t c, float epsilon);

// mlir::speir::spekernel
spe_layernorm_cn_function_def get_spe_layernorm_cn_function(const uint64_t march,
                                                            const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_layernorm_cn_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride, void *gamma,
                       int64_t gamma_offset, void *beta, int64_t beta_offset, void *out,
                       int64_t out_offset, int64_t out_stride, int64_t n, int64_t c, float epsilon)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float)` | scalar、rvv | `stable` | `#506`、`#508` |
| `typeid(_spe_fp16_)` | scalar、rvv | `stable` | `#507`、`#509` |

</details>

### spe_layernorm_nc

主库要求紧排，EP 同名入口有独立步长。[同名对照](INDEX.md#五个同名接口) · [整理输入与统计输出](#紧排归一化) · [容量](#归一化)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对紧密排列的 `[N,C]` 逐行执行普通 LayerNorm 或 RMSNorm。gamma 和 beta 在各行复用。普通模式用均值与二阶矩构造方差，简化模式使用均方值且忽略 beta。

**调用约束**　`contiguous`。输入和输出各 `n × c` 个 T，行距固定为 `c × sizeof(T)`。gamma 必需，beta 可空，均为 c 个 T。两个统计数组非空时各分配 n 个 float。行数、通道数须为正，各偏移按字节传入。

**特化与陷阱**　不能传带行尾空隙的视图。scalar 对简化模式仍计算并可写出每行均值。需要跨后端依赖这一副输出时，先验证选中的特化。

**查找示例**　`get_spe_layernorm_nc_function(0, typeid(float), true)` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_layernorm_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, bool simplified>
void spe_layernorm_nc(void *in, int64_t in_offset, void *gamma, int64_t gamma_offset, void *beta,
                      int64_t beta_offset, void *out, int64_t out_offset, int64_t n, int64_t c,
                      float epsilon, float *mean_out, float *inv_mean_square_out);

// mlir::speir::spekernel
spe_layernorm_nc_function_def get_spe_layernorm_nc_function(const uint64_t march,
                                                            const std::type_info &datatype,
                                                            const bool simplified);

// 工厂返回的可调用类型
using spe_layernorm_nc_function_def =
    std::function<void(void *in, int64_t in_offset, void *gamma, int64_t gamma_offset, void *beta,
                       int64_t beta_offset, void *out, int64_t out_offset, int64_t n, int64_t c,
                       float epsilon, float *mean_out, float *inv_mean_square_out)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype, simplified`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), true` | scalar、rvv | `stable` | `#510`、`#514` |
| `typeid(float), false` | scalar、rvv | `stable` | `#511`、`#515` |
| `typeid(_spe_fp16_), true` | scalar、rvv | `stable` | `#512`、`#516` |
| `typeid(_spe_fp16_), false` | scalar、rvv | `stable` | `#513`、`#517` |

</details>

### spe_rotary_embedding_hd

**nn**　直调 `scalar`　工厂 `scalar`　`stable`

**语义**　对 `[batch,sequence,head,dim]` 的最后一维旋转。设 `r` 为旋转长度，`interleaved=true` 配对 `(2i,2i+1)`，否则配对 `(i,i+r/2)`。每对以 float 计算 `(x0×cos-x1×sin, x0×sin+x1×cos)`，转回数据类型。剩余维原样复制。

**调用约束**　`strided`。四维数据与二维缓存的偏移及各维步长均按字节。cos 和 sin 至少覆盖 `[sequence_length,r/2]`，同一序列位置由所有 batch 和 head 共用。各维为正，旋转长度非正时取 `head_dim`，最终 r 必须是正偶数且不超过 `head_dim`。

**特化与陷阱**　按数据类型、缓存类型和配对方式查找。没有独立位置索引参数。增量解码时，调用者应将缓存的起始偏移调到所需位置。不要把缓存第 0 维当成 head。

**查找示例**　`get_spe_rotary_embedding_hd_function(0, typeid(float), typeid(float), false)` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_rotary_embedding_hd_function</summary>

```cpp
// scalar
template <typename data_type, typename cache_type, bool interleaved>
void spe_rotary_embedding_hd(void *input, int64_t input_offset,
                             const std::array<int64_t, 4> &input_stride, void *cos_cache,
                             int64_t cos_cache_offset, const std::array<int64_t, 2> &cos_cache_stride,
                             void *sin_cache, int64_t sin_cache_offset,
                             const std::array<int64_t, 2> &sin_cache_stride, void *output,
                             int64_t output_offset, const std::array<int64_t, 4> &output_stride,
                             int64_t batch_size, int64_t sequence_length, int64_t num_heads,
                             int64_t head_dim, int64_t rotary_embedding_dim);

// mlir::speir::spekernel
spe_rotary_embedding_hd_function_def
get_spe_rotary_embedding_hd_function(const uint64_t march, const std::type_info &data_type,
                                     const std::type_info &cache_type, const bool interleaved);

// 工厂返回的可调用类型
using spe_rotary_embedding_hd_function_def = std::function<void(
    void *input, int64_t input_offset, const std::array<int64_t, 4> &input_stride, void *cos_cache,
    int64_t cos_cache_offset, const std::array<int64_t, 2> &cos_cache_stride, void *sin_cache,
    int64_t sin_cache_offset, const std::array<int64_t, 2> &sin_cache_stride, void *output,
    int64_t output_offset, const std::array<int64_t, 4> &output_stride, int64_t batch_size,
    int64_t sequence_length, int64_t num_heads, int64_t head_dim, int64_t rotary_embedding_dim)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `data_type, cache_type, interleaved`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), false` | scalar | `stable` | `#518` |
| `typeid(float), typeid(float), true` | scalar | `stable` | `#519` |
| `typeid(float), typeid(_spe_fp16_), false` | scalar | `stable` | `#520` |
| `typeid(float), typeid(_spe_fp16_), true` | scalar | `stable` | `#521` |
| `typeid(_spe_fp16_), typeid(float), false` | scalar | `stable` | `#522` |
| `typeid(_spe_fp16_), typeid(float), true` | scalar | `stable` | `#523` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), false` | scalar | `stable` | `#524` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), true` | scalar | `stable` | `#525` |

</details>

### spe_skip_layernorm

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　先逐元素形成 `z = in + skip_in + bias`，然后对 z 应用对应的 LayerNorm 或 RMSNorm。bias 参与统计，beta 在普通模式归一化后加入。scalar 以 float 累加平方，临时和写回 T 后再参与输出计算。

**调用约束**　`contiguous`。两路输入、gamma、输出和非空的 bias、beta、skip_out 各有 size 个 T，偏移按字节。`skip_out` 为空时以 out 暂存 z，否则可保留残差和。独立保存时两个输出不可重叠。均值与逆归一化因子各为可选的一个 float。

**特化与陷阱**　简化模式不减均值，不叠加 beta，scalar 的 `mean_out` 此时写 0。不能把 bias 与 beta 互换，也不能将保留残差的缓冲区当作只读输入。

**查找示例**　`get_spe_skip_layernorm_function(0, typeid(float), true)` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_skip_layernorm_function</summary>

```cpp
// scalar, rvv
template <typename in_type, bool simplified>
void spe_skip_layernorm(void *in, int64_t in_offset, void *skip_in, int64_t skip_in_offset, void *gamma,
                        int64_t gamma_offset, void *beta, int64_t beta_offset, void *bias,
                        int64_t bias_offset, void *out, int64_t out_offset, void *skip_out,
                        int64_t skip_out_offset, int64_t size, float epsilon, float *mean_out,
                        float *inv_mean_square_out);

// mlir::speir::spekernel
spe_skip_layernorm_function_def get_spe_skip_layernorm_function(const uint64_t march,
                                                                const std::type_info &datatype,
                                                                const bool simplified);

// 工厂返回的可调用类型
using spe_skip_layernorm_function_def = std::function<void(
    void *in, int64_t in_offset, void *skip_in, int64_t skip_in_offset, void *gamma,
    int64_t gamma_offset, void *beta, int64_t beta_offset, void *bias, int64_t bias_offset, void *out,
    int64_t out_offset, void *skip_out, int64_t skip_out_offset, int64_t size, float epsilon,
    float *mean_out, float *inv_mean_square_out)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype, simplified`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), true` | scalar、rvv | `stable` | `#526`、`#530` |
| `typeid(float), false` | scalar、rvv | `stable` | `#527`、`#531` |
| `typeid(_spe_fp16_), true` | scalar、rvv | `stable` | `#528`、`#532` |
| `typeid(_spe_fp16_), false` | scalar、rvv | `stable` | `#529`、`#533` |

</details>

### spe_skip_layernorm_nc

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　将带可选偏置的两路相加与按行归一化融合。简化模式归一化均方根，普通模式归一化中心化后的向量。scalar 统计使用相加后的 float 值，写入临时数组时转为 T。

**调用约束**　`contiguous`。`in`、`skip_in`、`out` 及可选 `skip_out` 均为紧密的 `[N,C]`。gamma、可选 beta 和可选 bias 各有 C 个元素。可选统计输出为两个长度 N 的 float 数组，各行写一个值。n 和 c 须为正。张量各有独立的字节偏移，统计数组不带偏移参数，从传入地址起写。

**特化与陷阱**　省略 skip_out 时可复用 out 作临时区，仍须给 out 分配完整矩阵。保留残差和时使用独立缓冲。简化模式的 mean_out 在 scalar 下写零，不能用它恢复原始均值。

**查找示例**　`get_spe_skip_layernorm_nc_function(0, typeid(float), true)` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_skip_layernorm_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, bool simplified>
void spe_skip_layernorm_nc(void *in, int64_t in_offset, void *skip_in, int64_t skip_in_offset,
                           void *gamma, int64_t gamma_offset, void *beta, int64_t beta_offset,
                           void *bias, int64_t bias_offset, void *out, int64_t out_offset,
                           void *skip_out, int64_t skip_out_offset, int64_t n, int64_t c, float epsilon,
                           float *mean_out, float *inv_mean_square_out);

// mlir::speir::spekernel
spe_skip_layernorm_nc_function_def get_spe_skip_layernorm_nc_function(const uint64_t march,
                                                                      const std::type_info &datatype,
                                                                      const bool simplified);

// 工厂返回的可调用类型
using spe_skip_layernorm_nc_function_def = std::function<void(
    void *in, int64_t in_offset, void *skip_in, int64_t skip_in_offset, void *gamma,
    int64_t gamma_offset, void *beta, int64_t beta_offset, void *bias, int64_t bias_offset, void *out,
    int64_t out_offset, void *skip_out, int64_t skip_out_offset, int64_t n, int64_t c, float epsilon,
    float *mean_out, float *inv_mean_square_out)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype, simplified`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), true` | scalar、rvv | `stable` | `#534`、`#538` |
| `typeid(float), false` | scalar、rvv | `stable` | `#535`、`#539` |
| `typeid(_spe_fp16_), true` | scalar、rvv | `stable` | `#536`、`#540` |
| `typeid(_spe_fp16_), false` | scalar、rvv | `stable` | `#537`、`#541` |

</details>

### spe_softmax_cn

主库 CN 按列，EP 同名入口按行。[同名对照](INDEX.md#看归约轴) · [带行距的调用](#两种归约方向) · [工作区](#softmax)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　固定列 j，计算 `exp(x[i,j]) / Σk exp(x[k,j])`。scalar 直接计算指数，没有先减列最大值。大正值易溢出，大负值可能造成分母为零。RVV 浮点路径先按列减最大值再近似求指数，工作区开头预留的 n 个 float 不参与计算。

**调用约束**　`restricted`。物理形状 `[C,N]`，各行 N 个 T 连续，行距按字节。n、c 为正。提供独立、按 float 对齐的 `(c+1) × n` 个 float 的可写工作区。紧密路径将前 n 个槽和后面 `c × n` 个指数分开使用。标量的非紧密路径按列处理。

**特化与陷阱**　工厂只检查数据类型和后端能力，不核对工作区。不要沿用 NC 的单行临时区容量。输入的数值范围较大时应先验证有限性和每列概率和。

**查找示例**　`get_spe_softmax_cn_function(0, typeid(float))` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_softmax_cn_function</summary>

```cpp
// scalar, rvv
template <typename T>
void spe_softmax_cn(void *input, int64_t input_offset, int64_t input_stride, void *output,
                    int64_t output_offset, int64_t output_stride, int64_t n, int64_t c,
                    void *softmax_buffer);

// mlir::speir::spekernel
spe_softmax_function_def get_spe_softmax_cn_function(const uint64_t march,
                                                     const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_softmax_function_def = std::function<void(
    void *input, int64_t input_offset, int64_t input_stride, void *output, int64_t output_offset,
    int64_t output_stride, int64_t n, int64_t c, void *softmax_buffer)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float)` | scalar、rvv | `stable` | `#542`、`#544` |
| `typeid(_spe_fp16_)` | scalar、rvv | `stable` | `#543`、`#545` |

</details>

### spe_softmax_cn_quantize_single

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　int8 标量路径以 `exp((q-input_zero_point) × input_scale)` 生成 float 指数，按列求和并归一化，乘 `output_scale`，用 `nearbyintf` 舍入后加输出零点并转为 int8。

**调用约束**　`contiguous`。按 `[C,N]` 紧密存储，输入输出行距均传 n 字节。偏移按字节。工作区至少 `(c+1) × n` 个 float，前 n 个用于缩放，后段用于指数。只在 n、c 正且结果可表示时使用。

**特化与陷阱**　scalar 和 RVV 均以连续索引遍历整块数据，未用到 input_stride、output_stride 或 precision_mode。不能只改 stride 来表示补齐的行。输出比例是乘数，标量最终转换前无通用饱和保证。`precision_mode` 不能当成单独的布局开关。

**查找示例**　`get_spe_softmax_cn_quantize_single_function(0, typeid(int8_t))` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_softmax_cn_quantize_single_function</summary>

```cpp
// scalar, rvv
template <typename T>
void spe_softmax_cn_quantize_single(void *input, int64_t input_offset, int64_t input_stride,
                                    void *output, int64_t output_offset, int64_t output_stride,
                                    int64_t n, int64_t c, void *softmax_buffer, float input_scale,
                                    int32_t input_zero_point, float output_scale,
                                    int32_t output_zero_point, int64_t precision_mode);

// mlir::speir::spekernel
spe_softmax_quantize_single_function_def
get_spe_softmax_cn_quantize_single_function(const uint64_t march, const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_softmax_quantize_single_function_def = std::function<void(
    void *input, int64_t input_offset, int64_t input_stride, void *output, int64_t output_offset,
    int64_t output_stride, int64_t n, int64_t c, void *softmax_buffer, float input_scale,
    int32_t input_zero_point, float output_scale, int32_t output_zero_point, int64_t precision_mode)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t)` | scalar、rvv | `stable` | `#546`、`#547` |

</details>

### spe_softmax_nc

主库 NC 按行，EP 同名入口按列。[同名对照](INDEX.md#看归约轴) · [两种归约方向](#两种归约方向) · [工作区](#softmax)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对 `[N,C]` 的每一行沿 C 归一化。scalar 先减行最大值，再求指数和并乘倒数。半精度路径把差写回半精度，再以 float 暂存指数和累加。

**调用约束**　`restricted`。行内 C 个元素连续，首地址加字节偏移后按输入输出各自的行距移动。n、c 为正。scalar 每行复用 c 个 float。RVV 半精度路径一次处理 8 行时还要在行缓冲尾部写 8 个 32 位槽。可统一提供 `c+8` 个对齐的 float。

**特化与陷阱**　工作区须与输入输出分离。标量实现会把输出作为临时区使用，建议初始化。行数接近 8 的倍数时既要验证整组，也要验证尾行。不能将该布局直接传给 CN 接口。

**查找示例**　`get_spe_softmax_nc_function(0, typeid(float))` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_softmax_nc_function</summary>

```cpp
// scalar, rvv
template <typename T>
void spe_softmax_nc(void *input, int64_t input_offset, int64_t input_stride, void *output,
                    int64_t output_offset, int64_t output_stride, int64_t n, int64_t c,
                    void *softmax_buffer);

// mlir::speir::spekernel
spe_softmax_function_def get_spe_softmax_nc_function(const uint64_t march,
                                                     const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_softmax_function_def = std::function<void(
    void *input, int64_t input_offset, int64_t input_stride, void *output, int64_t output_offset,
    int64_t output_stride, int64_t n, int64_t c, void *softmax_buffer)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float)` | scalar、rvv | `stable` | `#548`、`#550` |
| `typeid(_spe_fp16_)` | scalar、rvv | `stable` | `#549`、`#551` |

</details>

### spe_softmax_nc_quantize_single

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　按行将 int8 数据转换为 float 指数，归一化后乘输出比例并加输出零点。scalar 将 `-input_zero_point` 传给内部的减零点操作，实际指数输入为 `(q+input_zero_point) × input_scale`。公共加数在精确实数归一化时抵消，有限精度下仍可能影响溢出和下溢。

**调用约束**　`restricted`。形状 `[N,C]`，行内 int8 连续。普通路径按字节行距处理，至少需要 c 个 float。建议采用紧密矩阵。LUT64 专用路径把同一缓冲区按字节使用并逐行复用。统一分配 c 个对齐的 float 即可。标量用 `nearbyintf` 舍入后加零点，调用方需保证结果可表示。

**特化与陷阱**　RVV 在 `precision_mode == 1`、`n × c >= 512`、`c <= 256` 且实际向量长度为 128 字节时走专用分支。该分支先减行最大值再查表，未使用输入零点。要求 input_scale 是有限正数，需单独验证精度。

**查找示例**　`get_spe_softmax_nc_quantize_single_function(0, typeid(int8_t))` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_softmax_nc_quantize_single_function</summary>

```cpp
// scalar, rvv
template <typename T>
void spe_softmax_nc_quantize_single(void *input, int64_t input_offset, int64_t input_stride,
                                    void *output, int64_t output_offset, int64_t output_stride,
                                    int64_t n, int64_t c, void *softmax_buffer, float input_scale,
                                    int32_t input_zero_point, float output_scale,
                                    int32_t output_zero_point, int64_t precision_mode);

// mlir::speir::spekernel
spe_softmax_quantize_single_function_def
get_spe_softmax_nc_quantize_single_function(const uint64_t march, const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_softmax_quantize_single_function_def = std::function<void(
    void *input, int64_t input_offset, int64_t input_stride, void *output, int64_t output_offset,
    int64_t output_stride, int64_t n, int64_t c, void *softmax_buffer, float input_scale,
    int32_t input_zero_point, float output_scale, int32_t output_zero_point, int64_t precision_mode)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t)` | scalar、rvv | `stable` | `#552`、`#553` |

</details>

## Softmax

`B=sizeof(T)` 表示单个输入元素的字节数。四个入口中，N 是归约组数，C 是归一化轴长度。参数顺序均为 `n,c`。输入、输出各 `N*C` 个同型元素（紧排）。[softmax_buffer](../../inc/spe_kernel_func_types.h#L620) 单独传可写的 float 对齐地址，接口没有长度参数。

| 入口 | 物理形状与紧排行距 | 每次调用建议的 float 槽数 | 字节数 |
| --- | --- | ---: | ---: |
| [`spe_softmax_nc`](#spe_softmax_nc) | FP16 或 float，`[N,C]`，`C*B` | `C+8` | `4*(C+8)` |
| [`spe_softmax_nc_quantize_single`](#spe_softmax_nc_quantize_single) | int8，`[N,C]`，`C` | `C` | `4*C` |
| [`spe_softmax_cn`](#spe_softmax_cn) | FP16 或 float，`[C,N]`，`N*B` | `N+N*C` | `4*N*(C+1)` |
| [`spe_softmax_cn_quantize_single`](#spe_softmax_cn_quantize_single) | int8，`[C,N]`，两端都用 `N` | `N+N*C` | `4*N*(C+1)` |

[标量 NC](../../src/scalar/spe_softmax_nc.cc) 逐行复用 C 个 float，浮点版本还会暂用输出。[RVV FP16](../../src/rvv/spe_softmax_nc.cc#L44) 在至少 8 行时把 8 个行最大值写在下标 C 到 C+7 的槽中。推荐量保留这 32 字节，即使示例只有两行。[RVV 量化 NC](../../src/rvv/spe_softmax_nc_quantize_single.cc#L28) 的 LUT64 分支会按字节复用临时区，普通路径仍需要 C 个 float。

[紧排 CN](../../src/scalar/spe_softmax_cn.cc#L23) 和[量化 CN](../../src/rvv/spe_softmax_cn_quantize_single.cc#L28) 在开头留 N 个槽，再放 `N*C` 个指数。[RVV 浮点 CN](../../src/rvv/spe_softmax_cn.cc#L24) 也先跳过 N 个 float 再写指数。例取 `N=8,C=13`，FP16 输入输出各 208 字节，NC 临时区 84 字节，CN 临时区 448 字节。改用 int8，输入输出各 104 字节，NC 临时区 52 字节，CN 仍为 448 字节。

## 两种归约方向

[完整程序](#softmax-调用示例)使用矩阵 `[[1,2,3],[3,2,1]]`。下图中首项 H 是跳过的 4 字节头部，点号表示留白。输入的一行占 4 个 float，输出的一行占 5 个。第一行开头距基址 4 字节，第二行在输入中距基址 20 字节，在输出中距基址 24 字节。

```text
输入                  NC 逐行                         CN 逐列
H | 1 2 3 · |        H | .0900 .2447 .6652 · · |    H | .1192 .5000 .8808 · · |
  | 3 2 1 · |          | .6652 .2447 .0900 · · |      | .8808 .5000 .1192 · · |
```

- [NC](#spe_softmax_nc) 的 `n=2,c=3`，每行概率和为 1。工作区预留 11 个 float，共 44 字节。
- [CN](#spe_softmax_cn) 的 `n=3,c=2`，每列概率和为 1。工作区为 9 个 float，共 36 字节。另以紧排输入行距 12 字节复验。两种布局均核对每项与 double 参考的绝对误差小于 1e−6。

换到 EP 扩展时，逐行归一化要选 CN，逐列要选 NC。完整的维度与步长对照见[同名接口](INDEX.md#看归约轴)。

### Softmax 调用示例

[Softmax NC](#spe_softmax_nc) 与 [Softmax CN](#spe_softmax_cn) · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
// SPDX-License-Identifier: MIT
// One physical matrix. NC normalizes its rows, CN its columns in spekernel.
#include <spe_kernel_cxx_helper.h>

#include <array>
#include <cmath>

namespace {
constexpr int   rows = 2, cols = 3, out_pitch = 5;
constexpr float guard         = -1234.0f;
constexpr float x[rows][cols] = {
    {1,  2, 3},
    { 3, 2, 1}
};

template <bool by_row, int in_pitch> int check() {
    using namespace mlir::speir::spekernel;
    auto fn = by_row ? get_spe_softmax_nc_function(0, typeid(float)) : get_spe_softmax_cn_function(0, typeid(float));
    if (!fn) {
        return 1;
    }
    // Pitch is in elements here. The kernel receives offsets and strides in bytes.
    constexpr int                               n = by_row ? rows : cols, c = by_row ? cols : rows;
    constexpr int                               scratch_count = by_row ? c + 8 : (c + 1) * n;
    std::array<float, 1 + rows * in_pitch + 1>  input{};
    std::array<float, 1 + rows * out_pitch + 1> out{};
    std::array<float, scratch_count + 2>        scratch{};
    input.fill(guard);
    out.fill(guard);
    scratch.fill(guard);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < cols; ++j) {
            input[1 + r * in_pitch + j] = x[r][j];
        }
    }
    fn(input.data(), sizeof(float), in_pitch * sizeof(float), out.data(), sizeof(float), out_pitch * sizeof(float), n,
       c, scratch.data() + 1);

    if (scratch.front() != guard || scratch.back() != guard || out.front() != guard || out.back() != guard) {
        return 2;
    }
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < out_pitch; ++j) {
            const float actual = out[1 + r * out_pitch + j];
            if (j >= cols) {
                if (actual != guard) {
                    return 2;
                }
                continue;
            }
            double sum = 0;
            for (int k = 0; k < c; ++k) {
                sum += std::exp(double(by_row ? x[r][k] : x[k][j]));
            }
            const double expected = std::exp(double(x[r][j])) / sum;
            if (!(std::abs(actual - expected) < 1e-6)) {
                return 2;
            }
        }
    }
    return 0;
}
}  // namespace

int main() {
    // Exercise both the tight and padded CN inputs with the same expected output.
    for (int rc : { check<true, 4>(), check<false, cols>(), check<false, 4>() }) {
        if (rc) {
            return rc;
        }
    }
    return 0;
}
```

## 归一化

`mean_out` 和 `inv_mean_square_out` 是两个可独立省略的 float 输出。保留时给每个指针单独分配，从传入地址起写，统计数组没有额外的偏移参数。第二项保存归一化乘数。[简化模式](#spe_skip_layernorm_nc)下不能统一把第一项当成原始均值。

| 入口 | 每个统计输出 | 主数据与参数 |
| --- | --- | --- |
| [`spe_layernorm`](#spe_layernorm)、[`spe_skip_layernorm`](#spe_skip_layernorm) | 1 个 float，4 字节 | 输入、输出、gamma 各 `size` 个 T，非空 beta、bias 同长 |
| [`spe_layernorm_nc`](#spe_layernorm_nc)、[`spe_skip_layernorm_nc`](#spe_skip_layernorm_nc) | [每行一项](../../src/scalar/spe_layernorm_nc.cc#L155)，各 `4*N` 字节 | 输入输出各紧排 `N*C` 个 T，gamma、非空 beta、bias 各 C 个 T |
| [`spe_layernorm_cn`](#spe_layernorm_cn) | 无统计指针 | `[C,N]`，行内 N 个 T 连续，gamma 和非空 beta 各 C 个 T |

仅 Skip 入口有 bias、`skip_in` 和 `skip_out`。残差输入和可选残差输出各与主数据等大。若省略 `skip_out`，[实现会暂用 out](../../src/rvv/spe_layernorm_nc.cc#L130)，仍要给 out 完整容量。例如 FP16 的 `N=2,C=13`，主输出和保留的残差输出各需 52 字节，两份统计共 16 字节，合计 120 字节，不含输入和权重。

### 旋转位置编码的缓存

[`spe_rotary_embedding_hd`](#spe_rotary_embedding_hd) 的 cos、sin 是两张只读表。每张至少覆盖 `[sequence_length,r/2]`，按缓存类型的字节数、偏移和两维步长计。旋转长度参数非正时取 head_dim，有效旋转长度 r 为正偶数且不超过 head_dim，表在 batch 和 head 间复用。

## 紧排归一化

[完整程序](#layernorm-双模式示例)先从每行偏移 4 字节处复制 4 个 float，将输入行距从 24 字节整理为 16 字节。[主库 LayerNorm NC](#spe_layernorm_nc)没有行距参数。调用者为紧排副本分配 32 字节，另为两个统计输出各留 8 字节。将这些容量与程序用于检查的额外保护元素分开计算。

两行有效输入为 `[1,2,3,4]`、`[−4,−2,0,2]`。普通模式减去均值 2.5 和 −1，使用方差 1.25 和 5。简化模式保留原值，使用均方 7.5 和 6。两次都传入非零 beta，简化模式应忽略它。两种模式都检查输出、均值和归一化乘数。简化模式写出均值是本例所测 scalar 的行为。

### LayerNorm 双模式示例

[LayerNorm NC](#spe_layernorm_nc) 的普通模式与简化模式 · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <algorithm>
#include <array>
#include <cmath>

int main() {
    using namespace mlir::speir::spekernel;
    constexpr int N = 2, C = 4;
    const float   source[N][6] = {
        {99,  1,  2,  3, 4, 99},
        { 99, -4, -2, 0, 2, 99}
    };
    float gamma[C] = { 0.5f, 1, -1, 2 }, beta[C] = { 1, -1, 2, 0.25f };

    // NC takes dense rows only. This caller-owned copy is the only workspace needed.
    float dense[N * C];
    for (int i = 0; i < N; ++i) {
        std::copy_n(source[i] + 1, C, dense + i * C);
    }

    constexpr float epsilon = 1.0e-5f, guard = 99;
    for (bool simplified : { false, true }) {
        auto norm = get_spe_layernorm_nc_function(0, typeid(float), simplified);
        if (!norm) {
            return 1;
        }
        std::array<float, N * C + 2> y;
        std::array<float, N + 2>     mean, inv;
        y.fill(guard);
        mean.fill(guard);
        inv.fill(guard);

        // Output offset in bytes. Each optional statistic takes N contiguous floats.
        // Pass nonzero beta to both modes to check that RMSNorm ignores it.
        norm(dense, 0, gamma, 0, beta, 0, y.data(), sizeof(float), N, C, epsilon, mean.data() + 1, inv.data() + 1);
        if (y.front() != guard || y.back() != guard || mean.front() != guard || mean.back() != guard ||
            inv.front() != guard || inv.back() != guard) {
            return 2;
        }

        // Independent two-pass reference from the original padded rows.
        for (int i = 0; i < N; ++i) {
            const float * row = source[i] + 1;
            double        sum = 0;
            for (int j = 0; j < C; ++j) {
                sum += row[j];
            }
            const double mu      = sum / C;
            const double center  = simplified ? 0 : mu;
            double       squares = 0;
            for (int j = 0; j < C; ++j) {
                const double v = row[j] - center;
                squares += v * v;
            }
            const double scale = 1.0 / std::sqrt(squares / C + epsilon);
            // The scalar NC implementation reports the row mean even in RMSNorm.
            if (!(std::abs(mean[i + 1] - mu) < 1e-6 && std::abs(inv[i + 1] - scale) < 1e-6)) {
                return 2;
            }
            for (int j = 0; j < C; ++j) {
                const double expected = (row[j] - center) * scale * gamma[j] + (simplified ? 0 : beta[j]);
                if (!(std::abs(y[1 + i * C + j] - expected) < 1e-6)) {
                    return 2;
                }
            }
        }
    }
    return 0;
}
```

## 单向量 RMSNorm 示例

[单向量 RMSNorm](#spe_layernorm) 的归一化乘数与输出 · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <cmath>

int main() {
    using namespace mlir::speir::spekernel;
    auto norm = get_spe_layernorm_function(0, typeid(float), true);
    if (!norm) {
        return 1;
    }

    // simplified=true selects RMSNorm. No beta or mean output is required.
    float           x[] = { 1, -2, 3, 4 }, gamma[] = { 0.5f, 1, -1, 2 }, y[4]{};
    constexpr float epsilon = 1.0e-5f;
    float           inv_rms = 0;
    norm(x, 0, gamma, 0, nullptr, 0, y, 0, 4, epsilon, nullptr, &inv_rms);

    const double scale = 1.0 / std::sqrt(30.0 / 4 + epsilon);
    if (!(std::abs(inv_rms - scale) < 1e-6)) {
        return 2;
    }
    for (int i = 0; i < 4; ++i) {
        const double expected = x[i] * gamma[i] * scale;
        if (!(std::abs(y[i] - expected) < 1e-6)) {
            return 2;
        }
    }
    return 0;
}
```

## 验证范围

[七套成功构建](INDEX.md#布局与调用示例)均通过以下 scalar 对照。结果限于主库，EP 的同名接口见[归约轴对照](INDEX.md#看归约轴)。

- [Softmax](#softmax-调用示例) 的键 542、548 对同一张 2×3 矩阵分别按列和按行归一化，逐项核对概率、输出行尾和工作区两端。
- [LayerNorm NC](#layernorm-双模式示例) 的键 510、511 先整理带填充的行，再核对两种模式的输出、两项统计量及保护区。[单向量 RMSNorm](#单向量-rmsnorm-示例) 另核对乘数和四个输出。更长的向量见[标量对照](TEMPLATE.md#标量对照)。
