# 规约

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[输出与参数容量](#规约输出容量) · [逐行 L2 范数示例](#逐行-l2-范数示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_reduce](#spe_reduce) · [spe_reduce_L2_cn](#spe_reduce_l2_cn) · [spe_reduce_L2_nc](#spe_reduce_l2_nc) · [spe_reduce_avg_cn](#spe_reduce_avg_cn) · [spe_reduce_avg_cn_quantize_single](#spe_reduce_avg_cn_quantize_single) · [spe_reduce_avg_nc](#spe_reduce_avg_nc) · [spe_reduce_avg_nc_quantize_channel](#spe_reduce_avg_nc_quantize_channel) · [spe_reduce_avg_nc_quantize_single](#spe_reduce_avg_nc_quantize_single) · [spe_reduce_max_cn](#spe_reduce_max_cn) · [spe_reduce_max_nc](#spe_reduce_max_nc) · [spe_reduce_sum_cn](#spe_reduce_sum_cn) · [spe_reduce_sum_cn_quantize_single](#spe_reduce_sum_cn_quantize_single) · [spe_reduce_sum_nc](#spe_reduce_sum_nc) · [spe_reduce_sum_nc_quantize_single](#spe_reduce_sum_nc_quantize_single)

### spe_reduce

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　将一维向量归约到一个输出，`ReduceMinMax` 例外，按最小值、最大值顺序写两个相邻输出。scalar 从首元素初始化，以 double 求和、均值、极值或平方和的平方根。`ArgMax`、`ArgMin` 返回从 0 开始的 int64 索引，scalar 严格比较，相同最优值保留最早下标。

**调用约束**　`contiguous`。`in_size > 0`，偏移和步长按字节，步长各取对应元素宽度。`ReduceMinMax` 必须分配两个输出元素。整数求平均后转换回整数，分数部分向零截断。超过 double 精确表示范围的整数或含 NaN 的输入不保证跨后端一致。

**特化与陷阱**　scalar 同型 `float`、`_spe_fp16_` 可查 Max、Min、MinMax、Sum、Mean、L2。`int32_t` 和 `int64_t` 同型支持 Max、Min、Sum、Mean。浮点及 int8 输入可查输出为 `int64_t` 的两个 Arg 操作。另有 RVV 专用的 `int8_t → int8_t` ReduceMax，禁用 RVV 时该键无标量回退。查找示例为 `get_spe_reduce_function(0, typeid(float), typeid(float), spe_reduce_op::ReduceMinMax)`。

<details><summary>接口与模板参数 · get_spe_reduce_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, spe_reduce_op op>
void spe_reduce(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                int64_t out_stride_0, int64_t in_size);

// mlir::speir::spekernel
spe_reduce_function_def get_spe_reduce_function(const uint64_t march, const std::type_info &in_type,
                                                const std::type_info &out_type, const spe_reduce_op op);

// 工厂返回的可调用类型
using spe_reduce_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, int64_t in_size)>;
```

</details>

<details><summary>工厂查找参数与状态（43 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, op`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), spe_reduce_op::ReduceMax` | scalar、rvv | `stable` | `#399`、`#425` |
| `typeid(float), typeid(float), spe_reduce_op::ReduceMin` | scalar、rvv | `stable` | `#400`、`#426` |
| `typeid(float), typeid(float), spe_reduce_op::ReduceMinMax` | scalar、rvv | `stable` | `#401`、`#427` |
| `typeid(float), typeid(float), spe_reduce_op::ReduceSum` | scalar、rvv | `stable` | `#402`、`#428` |
| `typeid(float), typeid(float), spe_reduce_op::ReduceMean` | scalar、rvv | `stable` | `#403`、`#429` |
| `typeid(float), typeid(float), spe_reduce_op::ReduceL2` | scalar | `stable` | `#404` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMax` | scalar、rvv | `stable` | `#405`、`#430` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMin` | scalar、rvv | `stable` | `#406`、`#431` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMinMax` | scalar、rvv | `stable` | `#407`、`#432` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceSum` | scalar、rvv | `stable` | `#408`、`#433` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceMean` | scalar、rvv | `stable` | `#409`、`#434` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), spe_reduce_op::ReduceL2` | scalar | `stable` | `#410` |
| `typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceMax` | scalar | `stable` | `#411` |
| `typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceMin` | scalar | `stable` | `#412` |
| `typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceSum` | scalar | `stable` | `#413` |
| `typeid(int32_t), typeid(int32_t), spe_reduce_op::ReduceMean` | scalar | `stable` | `#414` |
| `typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceMax` | scalar | `stable` | `#415` |
| `typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceMin` | scalar | `stable` | `#416` |
| `typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceSum` | scalar | `stable` | `#417` |
| `typeid(int64_t), typeid(int64_t), spe_reduce_op::ReduceMean` | scalar | `stable` | `#418` |
| `typeid(float), typeid(int64_t), spe_reduce_op::ArgMax` | scalar、rvv | `stable` | `#419`、`#435` |
| `typeid(float), typeid(int64_t), spe_reduce_op::ArgMin` | scalar、rvv | `stable` | `#420`、`#436` |
| `typeid(_spe_fp16_), typeid(int64_t), spe_reduce_op::ArgMax` | scalar、rvv | `stable` | `#421`、`#437` |
| `typeid(_spe_fp16_), typeid(int64_t), spe_reduce_op::ArgMin` | scalar、rvv | `stable` | `#422`、`#438` |
| `typeid(int8_t), typeid(int64_t), spe_reduce_op::ArgMax` | scalar、rvv | `stable` | `#423`、`#440` |
| `typeid(int8_t), typeid(int64_t), spe_reduce_op::ArgMin` | scalar、rvv | `stable` | `#424`、`#441` |
| `typeid(int8_t), typeid(int8_t), spe_reduce_op::ReduceMax` | rvv | `stable` | `#439` |

</details>

### spe_reduce_L2_cn

**nn**　直调 `scalar`　工厂 `scalar`　`stable`

**语义**　对输入 `[c,n]` 的每列，scalar 以 double 累加该列 `c` 个值的平方，开方后转回原类型，得到 `n` 个输出。

**调用约束**　`restricted`。此入口的尺寸顺序为 **先 n 后 c**，均为正数。偏移和输入行距用字节，行内 `n` 项连续。输出按下标连续写，建议 `output_stride=sizeof(T)`。当前 scalar 忽略 `output_stride` 和 `buffer`，后者可传空。

**特化与陷阱**　仅以单个数据类型查表，支持 `float` 和 `_spe_fp16_`。没有后处理参数，不能传入 NC 入口的两维步长数组。查找示例为 `get_spe_reduce_L2_cn_function(0, typeid(float))`。

<details><summary>接口与模板参数 · get_spe_reduce_L2_cn_function</summary>

```cpp
// scalar
template <typename T>
void spe_reduce_L2_cn(void *input, int64_t input_offset, int64_t input_stride, void *output,
                      int64_t output_offset, int64_t output_stride, int64_t n, int64_t c, void *buffer);

// mlir::speir::spekernel
spe_reduce_L2_cn_function_def get_spe_reduce_L2_cn_function(const uint64_t march,
                                                            const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_reduce_L2_cn_function_def = std::function<void(
    void *input, int64_t input_offset, int64_t input_stride, void *output, int64_t output_offset,
    int64_t output_stride, int64_t n, int64_t c, void *buffer)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float)` | scalar | `stable` | `#442` |
| `typeid(_spe_fp16_)` | scalar | `stable` | `#443` |

</details>

### spe_reduce_L2_nc

[输出容量](#规约输出容量) · [L2 范数与裁剪示例](#逐行-l2-范数示例) · [工厂与 RVV 直调](#okf-002)

**nn**　直调 `scalar、rvv`　工厂 `scalar`　`stable`、`experimental`

> RVV 直调实例存在，公共工厂只选 scalar。

**语义**　对 `[n,c]` 每行计算平方和的平方根。scalar 用 double 累加与开方，按所选后处理裁剪，再写 `n` 个同型输出。

**调用约束**　`restricted`。尺寸顺序为 `c,n,n_start`，`c,n > 0`。偏移和行距按字节，`in_stride[1]` 与 `out_stride[0]` 各取元素宽度。`n_start` 不调整地址，分块要修改偏移。`EPILOGUE_TYPE_NONE` 可传空，`EPILOGUE_TYPE_MINMAXCLIP` 使用 `spe_epilogue_params_t<float>` 的 `parameters.MinMaxClip.f_min_value/f_max_value`，空时使用类型范围。

**特化与陷阱**　公共工厂只选 scalar，支持同型 `float`、`_spe_fp16_`。RVV 直调声明和独立链接验证不能证明公共工厂会选择 RVV。查找示例为 `get_spe_reduce_L2_nc_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_NONE)`。

<details><summary>接口与模板参数 · get_spe_reduce_L2_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_L2_nc(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                      int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t c,
                      int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_L2_nc_function_def get_spe_reduce_L2_nc_function(const uint64_t march,
                                                            const std::type_info &in_type,
                                                            const std::type_info &out_type,
                                                            const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_L2_nc_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#444` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#445` |
| `typeid(float), typeid(float), EPILOGUE_TYPE_NONE` | scalar | `stable` | `#446` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE` | scalar | `stable` | `#447` |
| `typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP` | rvv → scalar | `experimental` | `#448` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP` | rvv → scalar | `experimental` | `#449` |
| `typeid(float), typeid(float), EPILOGUE_TYPE_NONE` | rvv → scalar | `experimental` | `#450` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE` | rvv → scalar | `experimental` | `#451` |

RVV 行描述后端局部表和可直调的实例。公共工厂只选 scalar。

</details>

### spe_reduce_avg_cn

[int64 的默认裁剪范围](#okf-003)

**nn**　直调 `scalar`　工厂 `scalar`　`stable`、`unverified`

> int64_t + MINMAXCLIP 空后处理结果异常。

**语义**　输入 `[c,n]`，输出 `[n]`。逐列以 double 累加 `c` 个值并除以 `c`，裁剪后转换到输出类型。整数均值转换会向零截断。

**调用约束**　`restricted`。`c,n > 0`。输入行距为 `in_stride[0]` 字节，`in_stride[1]` 和 `out_stride[0]` 为相应元素宽度。偏移均为字节。`n_start` 在当前实现中不参与寻址。`spe_epilogue_params_t<float>` 的 `parameters.MinMaxClip` 使用浮点上下界。

**特化与陷阱**　只注册同型 `float`、`_spe_fp16_`、`int32_t`、`int64_t` 的 `EPILOGUE_TYPE_MINMAXCLIP`。`int64_t` 加空后处理的组合为 `unverified`。默认界限窄化到 int32，实测 `[1,3]`、`c=2,n=1` 得 −1，数学均值为 2。应提供有效且可表示的显式上下界并复核。查找示例为 `get_spe_reduce_avg_cn_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_avg_cn_function</summary>

```cpp
// scalar
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t c,
                       int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_avg_cn_function_def get_spe_reduce_avg_cn_function(const uint64_t march,
                                                              const std::type_info &in_type,
                                                              const std::type_info &out_type,
                                                              const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_avg_cn_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#452` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#453` |
| `typeid(int32_t), typeid(int32_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#454` |
| `typeid(int64_t), typeid(int64_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `unverified` | `#455` |

</details>

### spe_reduce_avg_cn_quantize_single

**nn**　直调 `scalar`　工厂 `scalar`　`stable`

**语义**　对 `[c,n]` 的每列用 float 累加原始量化值，计算 `(sum + cols_sum[0]) × (scale[0] / c) + zero_point`，先裁剪再 `nearbyintf`。若要补偿共同输入零点，`cols_sum[0]` 应为 `−c × 输入零点`。

**调用约束**　`restricted`。`c,n > 0`，每行 `n` 个单字节元素连续，偏移及行距用字节，`out_stride[0]=1`。`n_start` 不移动指针。`epilogue` 必须指向有效 `spe_epilogue_params_t<float>`，其中 `parameters.MMT4D.cols_sum` 和 `parameters.ReQuantAndDeQuant.scale` 各至少一项，同时填写后者的 `zero_point` 和 `parameters.MinMaxClip.min_value/max_value`。

**特化与陷阱**　同型 `int8_t` 或 `uint8_t`，裁剪界限须在相应类型范围内。内核已除以 `c`，比例中不要重复引入平均因子。查找示例为 `get_spe_reduce_avg_cn_quantize_single_function(0, typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_avg_cn_quantize_single_function</summary>

```cpp
// scalar
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn_quantize_single(void *in, int64_t in_offset,
                                       const std::array<int64_t, 2> &in_stride, void *out,
                                       int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                                       int64_t c, int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_avg_cn_quantize_single_function_def
get_spe_reduce_avg_cn_quantize_single_function(const uint64_t march, const std::type_info &in_type,
                                               const std::type_info &out_type,
                                               const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_avg_cn_quantize_single_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#456` |
| `typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#457` |

</details>

### spe_reduce_avg_nc

[int64 的默认裁剪范围](#okf-003)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`、`unverified`

> int64_t + MINMAXCLIP 空后处理结果异常。

**语义**　输入 `[n,c]`，每行 `c` 个值求平均后裁剪，输出 `n` 项。scalar 以 double 累加，RVV FP16 路径会先将均值写成 FP16，再转 float 应用裁剪。

**调用约束**　`restricted`。尺寸按 `c,n,n_start` 传，`c,n > 0`。偏移和行距按字节，`in_stride[1]=sizeof(in_type)`，`out_stride[0]=sizeof(out_type)`。输出按行编号写入，`n_start` 不偏移数据。非空后处理需提供 `spe_epilogue_params_t<float>` 的 `parameters.MinMaxClip.f_min_value/f_max_value`。

**特化与陷阱**　浮点同型可选 RVV，`int32_t`、`int64_t` 同型走 scalar，工厂要求 `EPILOGUE_TYPE_MINMAXCLIP`。`int64_t` 加空后处理标为 `unverified`，实测 `[1,3]`、`c=2,n=1` 得 −1，不能依赖默认裁剪范围。查找示例为 `get_spe_reduce_avg_nc_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_avg_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t c,
                       int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_avg_nc_function_def get_spe_reduce_avg_nc_function(const uint64_t march,
                                                              const std::type_info &in_type,
                                                              const std::type_info &out_type,
                                                              const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_avg_nc_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（6 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#458`、`#462` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#459`、`#463` |
| `typeid(int32_t), typeid(int32_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#460` |
| `typeid(int64_t), typeid(int64_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `unverified` | `#461` |

</details>

### spe_reduce_avg_nc_quantize_channel

[复现探针 · 工厂非空但没有写回](#okf-004)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`unverified`

> 工厂返回非空，但调用后输出不变。

**语义与状态**　`unverified`。当前 scalar 和 RVV 的逐通道量化平均函数体均为空，调用不写输出。不能直接承诺可用。

**调用约束**　签名保留了 `channels`、`kernel_elements`、`channel_start` 和 `epilogue`。两后端均未执行实际索引、逐通道缩放或舍入，无法确认逐通道参数布局。只有所有通道确实共用量化参数时才可改用 `spe_reduce_avg_nc_quantize_single`。

**特化与陷阱**　同型 `int8_t` 与 `uint8_t` 配 `EPILOGUE_TYPE_MINMAXCLIP` 均能得到非空函数。验证输入 `[[2,4],[4,6]]`，比例全 1、补偿和零点均 0、裁剪区间 `[0,127]` 时，输出仍保留初值 `[111,112]`。相同数据由单比例版本得到 `[3,5]`。恢复可用状态前需要逐通道实现、非均匀比例用例和输出写入检查。

<details><summary>接口与模板参数 · get_spe_reduce_avg_nc_quantize_channel_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc_quantize_channel(void *in, int64_t in_offset,
                                        const std::array<int64_t, 2> &in_stride, void *out,
                                        int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                                        int64_t channels, int64_t kernel_elements,
                                        int64_t channel_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_avg_nc_quantize_channel_function_def
get_spe_reduce_avg_nc_quantize_channel_function(const uint64_t march, const std::type_info &in_type,
                                                const std::type_info &out_type,
                                                const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_avg_nc_quantize_channel_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `unverified` | `#464`、`#466` |
| `typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `unverified` | `#465`、`#467` |

</details>

### spe_reduce_avg_nc_quantize_single

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　输入形状为 `[kernel_elements,channels]`，沿第一维求均值，输出 `channels` 项。scalar 按每个通道累加原始量化值，用 float 计算 `(sum + cols_sum[0]) × (scale[0] / kernel_elements) + zero_point`，裁剪后执行 `nearbyintf`。

**调用约束**　`restricted`。先传 `channels` 再传 `kernel_elements`，二者均为正数。输入行距用 `in_stride[0]` 字节，偏移按字节，行内与输出都按单字节连续推进。`channel_start` 不移动地址。非空 `spe_epilogue_params_t<float>` 需提供 `parameters.MMT4D.cols_sum[0]`、`parameters.ReQuantAndDeQuant.scale[0]`、该结构的 `zero_point` 及 `parameters.MinMaxClip.min_value/max_value`。

**特化与陷阱**　同型 `int8_t` 或 `uint8_t`。与普通 NC 平均的归约轴不同。每次调用均重新累加，分块结果不会自动合并。查找示例为 `get_spe_reduce_avg_nc_quantize_single_function(0, typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_avg_nc_quantize_single_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc_quantize_single(void *in, int64_t in_offset,
                                       const std::array<int64_t, 2> &in_stride, void *out,
                                       int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                                       int64_t channels, int64_t kernel_elements, int64_t channel_start,
                                       void *epilogue);

// mlir::speir::spekernel
spe_reduce_avg_nc_quantize_single_function_def
get_spe_reduce_avg_nc_quantize_single_function(const uint64_t march, const std::type_info &in_type,
                                               const std::type_info &out_type,
                                               const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_avg_nc_quantize_single_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#468`、`#470` |
| `typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#469`、`#471` |

</details>

### spe_reduce_max_cn

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对 `[c,n]` 各列求最大值，写入 `n` 个同型元素。scalar 从目标类型的有限下界开始比较，含 NaN 或全为负无穷的列不能按一般数学最大值推断。

**调用约束**　`restricted`。`c,n > 0`，每行 `n` 个连续数据。输入输出偏移与行距按字节，`in_stride[1]` 和 `out_stride[0]` 为元素宽度。`n_start` 不移动地址，`epilogue` 可传空。

**特化与陷阱**　同型 `float`、`_spe_fp16_` 可选 RVV，`int8_t`、`uint8_t` 走 scalar。只注册 `EPILOGUE_TYPE_NONE`，直接比较整数编码时所有被比较项应共享同一量化域。查找示例为 `get_spe_reduce_max_cn_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_NONE)`。

<details><summary>接口与模板参数 · get_spe_reduce_max_cn_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_cn(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t c,
                       int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_max_cn_function_def get_spe_reduce_max_cn_function(const uint64_t march,
                                                              const std::type_info &in_type,
                                                              const std::type_info &out_type,
                                                              const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_max_cn_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（6 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), EPILOGUE_TYPE_NONE` | scalar、rvv | `stable` | `#472`、`#476` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE` | scalar、rvv | `stable` | `#473`、`#477` |
| `typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_NONE` | scalar | `stable` | `#474` |
| `typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_NONE` | scalar | `stable` | `#475` |

</details>

### spe_reduce_max_nc

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　输入 `[n,c]`，逐行对 `c` 项求最大值，输出 `[n]`。scalar 从有限下界开始，RVV 逐行调用向量归约，特殊浮点值需单独验证。

**调用约束**　`restricted`。先传正的 `c` 再传正的 `n`。偏移和 `in_stride[0]` 为字节，行内和输出连续，`out_stride[0]` 为目标元素宽度。`n_start` 与 `epilogue` 均未使用，可分别传 0 和空指针。

**特化与陷阱**　仅同型 `float`、`_spe_fp16_` 配 `EPILOGUE_TYPE_NONE`。CN 的 8 位支持不能沿用到该入口。查找示例为 `get_spe_reduce_max_nc_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_NONE)`。

<details><summary>接口与模板参数 · get_spe_reduce_max_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_nc(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t c,
                       int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_max_nc_function_def get_spe_reduce_max_nc_function(const uint64_t march,
                                                              const std::type_info &in_type,
                                                              const std::type_info &out_type,
                                                              const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_max_nc_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), EPILOGUE_TYPE_NONE` | scalar、rvv | `stable` | `#478`、`#480` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE` | scalar、rvv | `stable` | `#479`、`#481` |

</details>

### spe_reduce_sum_cn

[int64 的默认裁剪范围](#okf-003)

**nn**　直调 `scalar`　工厂 `scalar`　`stable`、`unverified`

> int64_t + MINMAXCLIP 空后处理结果异常。

**语义**　对 `[c,n]` 的每列以 double 求和，裁剪后写入 `n` 个同型结果，不除以归约长度。

**调用约束**　`restricted`。`c,n > 0`，偏移和输入行距为字节，行内及输出连续。`in_stride[1]` 与 `out_stride[0]` 分别传元素宽度。`n_start` 不表示累加起点。使用 `spe_epilogue_params_t<float>` 的 `parameters.MinMaxClip.f_min_value/f_max_value` 控制范围。

**特化与陷阱**　只注册 `EPILOGUE_TYPE_MINMAXCLIP`，可查同型 `float`、`_spe_fp16_`、`int32_t` 和 `int64_t`。`int64_t` 加空后处理标为 `unverified`，实测 `[1,3]`、`c=2,n=1` 得 −1，数学和为 4。查找示例为 `get_spe_reduce_sum_cn_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_sum_cn_function</summary>

```cpp
// scalar
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_cn(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t c,
                       int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_sum_cn_function_def get_spe_reduce_sum_cn_function(const uint64_t march,
                                                              const std::type_info &in_type,
                                                              const std::type_info &out_type,
                                                              const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_sum_cn_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#482` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#483` |
| `typeid(int32_t), typeid(int32_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#484` |
| `typeid(int64_t), typeid(int64_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `unverified` | `#485` |

</details>

### spe_reduce_sum_cn_quantize_single

**nn**　直调 `scalar`　工厂 `scalar`　`stable`

**语义**　对 `[c,n]` 每列累加 `c` 个原始编码，以 float 计算 `(sum + cols_sum[0]) × scale[0] + zero_point`，夹到输出整数区间后执行 `nearbyintf`。

**调用约束**　`restricted`。`c,n > 0`，输入行距和偏移用字节，内步长和输出步长 `out_stride[0]` 均传 1。`n_start` 不调整指针。需提供 `spe_epilogue_params_t<float>`，在 `parameters` 下设置 `MMT4D.cols_sum[0]`、`ReQuantAndDeQuant.scale[0]`、`ReQuantAndDeQuant.zero_point` 和 `MinMaxClip.min_value/max_value`。

**特化与陷阱**　同型 `int8_t` 或 `uint8_t`。补偿项在整列求和后只加一次。若各输入共享同一零点，补偿通常为 `−c × 输入零点`。查找示例为 `get_spe_reduce_sum_cn_quantize_single_function(0, typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_sum_cn_quantize_single_function</summary>

```cpp
// scalar
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_cn_quantize_single(void *in, int64_t in_offset,
                                       const std::array<int64_t, 2> &in_stride, void *out,
                                       int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                                       int64_t c, int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_sum_cn_quantize_single_function_def
get_spe_reduce_sum_cn_quantize_single_function(const uint64_t march, const std::type_info &in_type,
                                               const std::type_info &out_type,
                                               const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_sum_cn_quantize_single_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#486` |
| `typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#487` |

</details>

### spe_reduce_sum_nc

[int64 的默认裁剪范围](#okf-003)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`、`unverified`

> int64_t + MINMAXCLIP 空后处理结果异常。

**语义**　对 `[n,c]` 逐行求和并裁剪，输出 `n` 项。scalar 使用 double 累加后裁剪，RVV 浮点路径先按一维归约结果类型保存部分结果，低精度结果可能存在差异。

**调用约束**　`restricted`。`c,n > 0`，输入行距和偏移按字节，行内和输出均连续。`out_stride[0]` 取元素宽度。`n_start` 不触发分段累加。显式裁剪使用 `spe_epilogue_params_t<float>` 的 `parameters.MinMaxClip.f_min_value/f_max_value`。

**特化与陷阱**　同型 `float` 或 `_spe_fp16_` 可选 RVV，同型 `int32_t` 或 `int64_t` 回退 scalar。只注册 `EPILOGUE_TYPE_MINMAXCLIP`。`int64_t` 加空后处理标为 `unverified`，实测 `[1,3]`、`c=2,n=1` 得 −1，不能依赖默认上下界。查找示例为 `get_spe_reduce_sum_nc_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_sum_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_nc(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride, int64_t c,
                       int64_t n, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_reduce_sum_nc_function_def get_spe_reduce_sum_nc_function(const uint64_t march,
                                                              const std::type_info &in_type,
                                                              const std::type_info &out_type,
                                                              const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_sum_nc_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（6 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#488`、`#492` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#489`、`#493` |
| `typeid(int32_t), typeid(int32_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `stable` | `#490` |
| `typeid(int64_t), typeid(int64_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar | `unverified` | `#491` |

</details>

### spe_reduce_sum_nc_quantize_single

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对 `[kernel_elements,channels]` 每列求和。scalar 按通道计算 `(sum + cols_sum[0]) × scale[0] + zero_point`，再按整数上下界裁剪、`nearbyintf` 舍入，输出 `channels` 项。

**调用约束**　`restricted`。尺寸顺序为 `channels,kernel_elements,channel_start`，前两项取正数。偏移和 `in_stride[0]` 是字节。通道连续，输出按单字节连续写，`channel_start` 不移动数据。`epilogue` 不可为空，使用 `spe_epilogue_params_t<float>` 的 `parameters.MMT4D.cols_sum[0]`、`parameters.ReQuantAndDeQuant.scale[0]`、对应 `zero_point` 和 `parameters.MinMaxClip.min_value/max_value`。

**特化与陷阱**　同型 `int8_t` 或 `uint8_t`。每列只使用第 0 个比例和补偿。比例不除以 `kernel_elements`，不能按量化均值的公式设置。查找示例为 `get_spe_reduce_sum_nc_quantize_single_function(0, typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_reduce_sum_nc_quantize_single_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_nc_quantize_single(void *in, int64_t in_offset,
                                       const std::array<int64_t, 2> &in_stride, void *out,
                                       int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                                       int64_t channels, int64_t kernel_elements, int64_t channel_start,
                                       void *epilogue);

// mlir::speir::spekernel
spe_reduce_sum_nc_quantize_single_function_def
get_spe_reduce_sum_nc_quantize_single_function(const uint64_t march, const std::type_info &in_type,
                                               const std::type_info &out_type,
                                               const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_reduce_sum_nc_quantize_single_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, int64_t c, int64_t n, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#494`、`#496` |
| `typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#495`、`#497` |

</details>

## 规约输出容量

| 入口 | 需要另核算的区域 |
| --- | --- |
| `spe_reduce` | 通常一个输出。ReduceMinMax 写两个相邻元素，ArgMax 和 ArgMin 各写一个 int64_t |
| `spe_reduce_L2_cn`、`spe_reduce_L2_nc`、`spe_reduce_avg_cn`、`spe_reduce_avg_nc`、`spe_reduce_sum_cn`、`spe_reduce_sum_nc`、`spe_reduce_max_cn`、`spe_reduce_max_nc` | 物理 CN 为 `[c,n]`、NC 为 `[n,c]`，各输出 n 项。[L2 CN](../../src/scalar/spe_reduce_L2_cn.cc#L21) 的 scalar 忽略 buffer，可传空。它按 n、c 传参，其余核对 c、n 顺序 |
| `spe_reduce_avg_cn_quantize_single`、`spe_reduce_sum_cn_quantize_single`、`spe_reduce_avg_nc_quantize_single`、`spe_reduce_sum_nc_quantize_single` | CN 输出 n 项，NC 的输入为 `[kernel_elements,channels]`，输出 channels 项。各备一项 int32_t 列补偿和一项 float 比例 |
| [`spe_reduce_avg_nc_quantize_channel`](#spe_reduce_avg_nc_quantize_channel) | scalar 和 RVV 都未写输出，逐通道参数布局未知 |

## 逐行 L2 范数示例

[L2 NC](#spe_reduce_l2_nc) 的两行结果为 5、13，裁剪后为 5、10 · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <cstdint>

int main() {
    using namespace mlir::speir::spekernel;
    auto l2 = get_spe_reduce_L2_nc_function(0, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP);
    if (!l2) {
        return 1;
    }

    // Two rows with two active channels each. Skip a padding element after each row.
    float                        input[]  = { 3, 4, 99, 5, 12, 99 };
    float                        output[] = { -1, -1, -1, -1 };
    constexpr int64_t            bytes    = sizeof(float);
    spe_epilogue_params_t<float> ep{};
    ep.parameters.MinMaxClip.f_min_value = 0;
    ep.parameters.MinMaxClip.f_max_value = 10;
    l2(input, 0, { 3 * bytes, bytes }, output, bytes, { bytes, bytes }, 2, 2, 0, &ep);

    // The norms are 5 and 13. Only the second value is clipped.
    if (output[1] != 5 || output[2] != 10) {
        return 2;
    }
    if (output[0] != -1 || output[3] != -1) {
        return 2;
    }
    return 0;
}
```

## 验证范围

[逐行 L2 示例](#逐行-l2-范数示例)在七套成功构建中通过，核对了行距、上限裁剪和首尾保护值。[标量专项](TEMPLATE.md#标量对照)另覆盖 NC 的 L2、求和、平均与最大值共 12 个键、24 例。工厂返回非空时仍要检查实际后端和输出是否写回。

## 已知问题与复现

### OKF-002

**L2 NC 的工厂返回 scalar。** [L2 NC](#spe_reduce_l2_nc) 的键 448–451 标为 `experimental`。float 和 FP16 输入 `[3,4]`，无后处理时得 5，上限为 4 时得 4。RVV 直调与工厂数值一致，工厂指针指向 scalar。允许 scalar 时可直接用工厂。必须使用 RVV 时先核对 CPU 能力和直调实例的链接结果。

### OKF-003

**int64 归约的空后处理返回 −1。** 输入 `[1,3]` 时，平均的 [CN](#spe_reduce_avg_cn) 和 [NC](#spe_reduce_avg_nc)（键 455、461）、求和的 [CN](#spe_reduce_sum_cn) 和 [NC](#spe_reduce_sum_nc)（键 485、491）均复现。显式填写可表示且符合业务范围的 `f_min_value`、`f_max_value`。用 `[−16,16]` 对照，平均得 2，求和得 4。需要完整 int64 范围时另行实现。

### OKF-004

**[逐通道量化平均](#spe_reduce_avg_nc_quantize_channel)的工厂返回非空，调用后仍是初值。** 两套本机库与五套交叉库的 scalar 键 464、465，以及五套交叉库的 RVV 键 466、467 均复现。输入两行 `[2,4]`、`[4,6]`，比例全 1，补偿和零点全 0。两列平均为 `[3,5]`，实际为 `[111,112]`。

以下 C++17 探针用 `march=0` 复现 int8 情况。返回 1 表示查找失败，2 表示未通过数值对照。把 `T` 改为 `uint8_t` 可测另一种类型。

```cpp
#include <spe_kernel_cxx_helper.h>
#include <cstdint>
#include <cstdio>

int main() {
    using namespace mlir::speir::spekernel;
    using T = int8_t;
    auto fn = get_spe_reduce_avg_nc_quantize_channel_function(
        0, typeid(T), typeid(T), EPILOGUE_TYPE_MINMAXCLIP);
    if (!fn) return 1;
    T x[] = {2, 4, 4, 6}, y[] = {111, 112};
    float scale[] = {1, 1};
    int32_t sum[] = {0, 0};
    spe_epilogue_params_t<float> ep{};
    ep.parameters.ReQuantAndDeQuant.scale = scale;
    ep.parameters.MMT4D.cols_sum = sum;
    ep.parameters.MinMaxClip.max_value = 127;
    fn(x, 0, {2, 1}, y, 0, {2, 1}, 2, 2, 0, &ep);
    std::printf("%d %d\n", int(y[0]), int(y[1]));
    return y[0] == 3 && y[1] == 5 ? 0 : 2;
}
```

将代码保存为 `avg_probe.cc`，从匹配安装前缀链接后运行。两套本机 GCC、Clang 安装库分别试验 int8 和 uint8，四次均打印 `111 112` 并返回 2。此探针是已知故障的复现程序，单独记录，不计入正常调用示例通过数。

```sh
out=$(mktemp -d)
"${CXX:-c++}" -std=c++17 -O2 -I"$PREFIX/include" avg_probe.cc \
    "$PREFIX/lib/libspekernel.a" -latomic -o "$out/avg_probe" &&
    "$out/avg_probe"
```

**定位与规避**　[scalar](../../src/scalar/spe_reduce_avg_nc_quantize.cc#L52) 和 [RVV](../../src/rvv/spe_reduce_avg_nc_quantize_channel.cc#L9) 的函数体都只有 `TODO`。回退 scalar 同样无写回。所有通道共用参数时，将工厂改为 [get_spe_reduce_avg_nc_quantize_single_function](#spe_reduce_avg_nc_quantize_single)，本例得到 `[3,5]`。比例不同须另行实现，当前空函数无法证明逐通道参数布局。

**验收**　先检查两种类型都写出 `[3,5]`，再按实现定义的布局用不同通道比例做独立对照，另测输出保护区。当前数值为失败，边界为 `unknown`。
