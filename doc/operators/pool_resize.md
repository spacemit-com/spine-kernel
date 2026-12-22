# 池化与插值

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围)

[池化与插值工作区](#池化与插值工作区) · [平均池化示例](#平均池化示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_avgpool_nc](#spe_avgpool_nc) · [spe_avgpool_nc_quantize_single](#spe_avgpool_nc_quantize_single) · [spe_maxpool_nc](#spe_maxpool_nc) · [spe_resize_linear_nc](#spe_resize_linear_nc) · [spe_resize_nearest_nc](#spe_resize_nearest_nc)

### spe_avgpool_nc

[工作区容量](#池化与插值工作区) · [掩码和裁剪示例](#平均池化示例)

**cv**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　对每个输出像素的窗口逐通道求平均并裁剪。设 `K = kernel_elements > 0`，`B = 9 × ceil(K / 9)`。窗口按 9 个位置一组处理，最后一组补齐到 9 个位置。输出像素 `p` 的第 `j` 个真实位置仅在 `0 ≤ in_mask[j] + p × input_increment < mask_max` 时有效。记有效个数为 `V`。每个窗口均须有 `V > 0`。

**调用约束**　`restricted`。`in` 是至少含 `K` 个有效起始指针的数组，`in_mask` 至少含 `K` 个 int64。第 `p` 个窗口读取地址为 `in[j] + in_offset + p × in_stride_0 × input_increment`，写入地址为 `out + out_offset + p × out_stride_0 × output_increment`，以上加法按字节。各像素的 `channels` 个值紧密排列并按元素对齐，`channel_start` 不自动调整地址。输入和输出、填充区及临时区分别使用独立存储。

**填充与精度**　无效位置和尾组补位均读取 `pad_val` 所指的整组通道，分母只计 `V`。若希望排除无效位置，提供至少 `channels` 个同型零值。非零填充会使分子额外增加 `(B − V) × pad_val[c]`。FP16 标量实现每次加法及倒数都会窄化。`epilogue` 必须指向 `spe_epilogue_params_t<T>`，`T` 与数据同型。填好 `parameters.MinMaxClip.f_min_value/f_max_value`，`tls_scratch_buffer` 至少分配 `channels × sizeof(T)` 字节并填写大小，单组也应提供。

**特化与陷阱**　仅同型 `float` 和 `_spe_fp16_` 配 `EPILOGUE_TYPE_MINMAXCLIP`。工厂优先匹配 `kb=9`，第二次查找忽略 `kb`，得到的仍是 9 路实现。`K` 应按真实窗口传入。例如单通道数据 `[2,4,6,8]`、掩码 `[0,1,2,-1]`、`mask_max=3`、填充全零，首窗裁剪前结果为 `12 / 3 = 4`。查找示例为 `get_spe_avgpool_nc_function(0, typeid(float), typeid(float), 9, EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_avgpool_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
void spe_avgpool_nc(const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask,
                    int64_t mask_max, void *pad_val, void *out, int64_t out_offset,
                    int64_t out_stride_0, int64_t output_pixels, int64_t channels,
                    int64_t kernel_elements, int64_t input_increment, int64_t output_increment,
                    int64_t channel_start, void *epilogue);

// mlir::speir::spekernel
spe_avgpool_nc_function_def get_spe_avgpool_nc_function(const uint64_t march,
                                                        const std::type_info &in_type,
                                                        const std::type_info &out_type, const size_t kb,
                                                        const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_avgpool_nc_function_def = std::function<void(
    const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask, int64_t mask_max,
    void *pad_val, void *out, int64_t out_offset, int64_t out_stride_0, int64_t output_pixels,
    int64_t channels, int64_t kernel_elements, int64_t input_increment, int64_t output_increment,
    int64_t channel_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, kb, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#554`、`#556` |
| `typeid(float), typeid(float), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#555`、`#557` |

</details>

### spe_avgpool_nc_quantize_single

**cv**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　每个窗口按 9 路分组。令 `B = 9 × ceil(kernel_elements / 9)`，`V` 为有效位置数。scalar 逐通道用 float 加总补齐后的原始编码 `S`，计算 `nearbyintf((S + cols_sum[0]) × (scale[0] / V) + zero_point)`，再裁剪到指定整数区间。每窗至少有一个有效位置。

**调用约束**　`restricted`。`in` 和 `in_mask` 各有 `kernel_elements` 项。像素 `p` 的掩码为 `in_mask[j] + p × input_increment`，有效范围为 `[0,mask_max)`。输入从各指针加 `in_offset` 开始，输出从 `out_offset` 开始，各自每步推进 `stride_0 × increment` 字节。通道连续，`channel_start` 不参与地址计算。无效位置与补位都读 `pad_val`，至少准备 `channels` 个同型值。

**后处理**　必须传 `spe_epilogue_params_t<float>`。`tls_scratch_buffer` 至少有 `channels` 个对齐的 float，设置对应字节数并保持独占。`parameters.MMT4D.cols_sum` 与 `parameters.ReQuantAndDeQuant.scale` 均指向至少一项有效数据，同时初始化 `ReQuantAndDeQuant.zero_point` 及 `MinMaxClip.min_value/max_value`。若填充和尾组均使用输入零点 `z`，要抵消所有填充值及有效样本的零点，令 `cols_sum[0] = −B × z`。分母仍用 `V`，比例中不要再除以窗口长度。

**特化与陷阱**　同型 `int8_t`、`uint8_t`，工厂接受 `EPILOGUE_TYPE_MINMAXCLIP`，按 `kb=9` 查找。其他 `kb` 也可能命中同一个 9 路目标。补偿值每次调用只读第 0 项，不会按通道或有效数自动更新。查找示例为 `get_spe_avgpool_nc_quantize_single_function(0, typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_avgpool_nc_quantize_single_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
void spe_avgpool_nc_quantize_single(const void **in, int64_t in_offset, int64_t in_stride_0,
                                    const int64_t *in_mask, int64_t mask_max, void *pad_val, void *out,
                                    int64_t out_offset, int64_t out_stride_0, int64_t output_pixels,
                                    int64_t channels, int64_t kernel_elements, int64_t input_increment,
                                    int64_t output_increment, int64_t channel_start, void *epilogue);

// mlir::speir::spekernel
spe_avgpool_nc_quantize_single_function_def
get_spe_avgpool_nc_quantize_single_function(const uint64_t march, const std::type_info &in_type,
                                            const std::type_info &out_type, const size_t kb,
                                            const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_avgpool_nc_quantize_single_function_def = std::function<void(
    const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask, int64_t mask_max,
    void *pad_val, void *out, int64_t out_offset, int64_t out_stride_0, int64_t output_pixels,
    int64_t channels, int64_t kernel_elements, int64_t input_increment, int64_t output_increment,
    int64_t channel_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, kb, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#558`、`#560` |
| `typeid(uint8_t), typeid(uint8_t), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#559`、`#561` |

</details>

### spe_maxpool_nc

**cv**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　每次在 9 个位置间逐通道取最大值，多组通过输出缓冲合并。尾组缺位重复本组首位置。真实位置的掩码无效时，改用 `pad_val` 对应通道的值。为排除填充的影响，填充值应不大于所有合法输入。负数输入不能一律填零。

**调用约束**　`restricted`。`kernel_elements > 0`，输入指针与 int64 掩码各至少 `kernel_elements` 项。像素 `p` 仅在 `0 ≤ in_mask[j] + p × input_increment < mask_max` 时使用第 `j` 个输入。两端偏移和步长为字节，每像素推进相应的 `stride_0 × increment`。通道紧密，`channel_start` 不移动指针。填充至少提供 `channels` 个同型值，输出不能与输入重叠。无需平均池化的求和临时区。

**后处理**　`epilogue` 不可空。浮点输入使用同类型的 `spe_epilogue_params_t<T>` 和浮点裁剪上下界。整数输入使用 `spe_epilogue_params_t<float>` 的整数裁剪上下界、`MMT4D.cols_sum[0]`、`ReQuantAndDeQuant.scale[0]` 与 `zero_point`。令 `M` 为最大编码，`B = 9 × ceil(kernel_elements / 9)`，scalar 计算 `(M + cols_sum[0] / B) × scale[0] + zero_point`，浮点除法后按该表达式完成缩放和移位，裁剪再 `nearbyintf`。补偿的除数是 `B`，即使部分掩码无效也不改变。

**特化与陷阱**　同型 `int8_t`、`uint8_t`、`_spe_fp16_`、`float` 配 `EPILOGUE_TYPE_MINMAXCLIP`。传 `kb=9`，未匹配时工厂还会忽略 `kb` 重查。例如 `K=4`、`M=6`、`cols_sum[0]=−9`、比例 1、输出零点 0，裁剪范围充分时结果为 5。查找示例为 `get_spe_maxpool_nc_function(0, typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_maxpool_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
void spe_maxpool_nc(const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask,
                    int64_t mask_max, void *pad_val, void *out, int64_t out_offset,
                    int64_t out_stride_0, int64_t output_pixels, int64_t channels,
                    int64_t kernel_elements, int64_t input_increment, int64_t output_increment,
                    int64_t channel_start, void *epilogue);

// mlir::speir::spekernel
spe_maxpool_nc_function_def get_spe_maxpool_nc_function(const uint64_t march,
                                                        const std::type_info &in_type,
                                                        const std::type_info &out_type, const size_t kb,
                                                        const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_maxpool_nc_function_def = std::function<void(
    const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask, int64_t mask_max,
    void *pad_val, void *out, int64_t out_offset, int64_t out_stride_0, int64_t output_pixels,
    int64_t channels, int64_t kernel_elements, int64_t input_increment, int64_t output_increment,
    int64_t channel_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, kb, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#562`、`#566` |
| `typeid(uint8_t), typeid(uint8_t), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#563`、`#567` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#564`、`#568` |
| `typeid(float), typeid(float), 9, EPILOGUE_TYPE_MINMAXCLIP` | scalar、rvv | `stable` | `#565`、`#569` |

</details>

### spe_resize_linear_nc

**cv**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　`rank=1` 对 `[W]` 做线性插值，`rank=2` 对 `[H,W]` 先沿宽度再沿高度做双线性插值。各轴独立映射。设输入长度 `I`、输出长度 `O`、输出下标 `u`、缩放比 `s=O/I`。坐标映射后夹到 `[0,I−1]`，取下整位置和紧邻右侧位置，最后一项重复边界值。

| `spe_resize_op_coordinate_mode` | 输入坐标 |
| --- | --- |
| `COORDINATE_MODE_ASYMMETRIC` | `u/s` |
| `COORDINATE_MODE_HALF_PIXEL` | `(u+0.5)/s−0.5` |
| `COORDINATE_MODE_ALIGN_CORNERS` | `u × (I−1)/(O−1)`，每个输出空间维度必须大于 1，当前实现未单独处理分母为零 |

**调用约束**　`restricted`。形状数组只包含正的空间维度。每像素 `channels` 个连续同型元素，偏移和相邻像素步长按字节，没有独立行距。`resize_mask` 未使用，可为空。`output_start` 和 `output_count` 以输出像素计，区间须落在完整输出内。二维时 `output + output_offset` 应指向起始像素所在行的**行首**，内核自行加起始列的字节偏移。一维则指向整个输出的起点。例如二维输出宽 4、每像素 4 字节，`output_start=9` 时应将行首偏移设为 32，第一个写入地址的偏移为 36。

**特化与陷阱**　支持 `float`、`_spe_fp16_` 与 `int8_t`。scalar 插值以 float 计算，每次一维插值都转回原类型。整数使用 `std::round`，半整数远离零，二维会对两行横向结果各舍入一次，再对纵向结果舍入。查找示例为 `get_spe_resize_linear_nc_function(0, typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2)`。

<details><summary>接口与模板参数 · get_spe_resize_linear_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, spe_resize_op_coordinate_mode coordinate_mode, size_t RANK>
void spe_resize_linear_nc(void *input, int64_t input_offset, int64_t input_stride_0, void *output,
                          int64_t output_offset, int64_t output_stride_0, void *resize_mask,
                          int64_t channels, const int64_t *input_shape, const int64_t *output_shape,
                          int64_t output_start, int64_t output_count);

// mlir::speir::spekernel
spe_resize_linear_nc_function_def
get_spe_resize_linear_nc_function(const uint64_t march, const std::type_info &datatype,
                                  const spe_resize_op_coordinate_mode coordinate_mode,
                                  const size_t rank);

// 工厂返回的可调用类型
using spe_resize_linear_nc_function_def = std::function<void(
    void *input, int64_t input_offset, int64_t input_stride_0, void *output, int64_t output_offset,
    int64_t output_stride_0, void *resize_mask, int64_t channels, const int64_t *input_shape,
    const int64_t *output_shape, int64_t output_start, int64_t output_count)>;
```

</details>

<details><summary>工厂查找参数与状态（36 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype, coordinate_mode, rank`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2` | scalar、rvv | `stable` | `#570`、`#588` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2` | scalar、rvv | `stable` | `#571`、`#589` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2` | scalar、rvv | `stable` | `#572`、`#590` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1` | scalar、rvv | `stable` | `#573`、`#591` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1` | scalar、rvv | `stable` | `#574`、`#592` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1` | scalar、rvv | `stable` | `#575`、`#593` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2` | scalar、rvv | `stable` | `#576`、`#594` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2` | scalar、rvv | `stable` | `#577`、`#595` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2` | scalar、rvv | `stable` | `#578`、`#596` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1` | scalar、rvv | `stable` | `#579`、`#597` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1` | scalar、rvv | `stable` | `#580`、`#598` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1` | scalar、rvv | `stable` | `#581`、`#599` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2` | scalar、rvv | `stable` | `#582`、`#600` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2` | scalar、rvv | `stable` | `#583`、`#601` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2` | scalar、rvv | `stable` | `#584`、`#602` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1` | scalar、rvv | `stable` | `#585`、`#603` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1` | scalar、rvv | `stable` | `#586`、`#604` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1` | scalar、rvv | `stable` | `#587`、`#605` |

</details>

### spe_resize_nearest_nc

**cv**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　按输出像素定位源像素，逐通道原样复制。一般比例下，设 `s=输出长度/输入长度`，非对称模式取 `u/s`，半像素模式取 `(u+0.5)/s−0.5`，浮点坐标转整数时向零截断。各空间轴恰好同时放大 2 倍或 4 倍时，走专用复制路径，两种模式都将输入直接重复成整块。

**调用约束**　`restricted`。`rank=1` 的形状为 `[W]`，`rank=2` 为 `[H,W]`，各维为正。`channels` 个元素在像素内连续，偏移和像素步长按字节，没有单独的行距。输入输出应分离，`resize_mask` 可传空。`output_start` 和 `output_count` 是全图输出像素序号与数量。二维输出指针加偏移后应指向起始行首，一维应指向完整输出起点。

**特化与陷阱**　支持 `float`、`_spe_fp16_`、`int8_t`，仅注册非对称及半像素模式。放大倍数 `k=2` 或 `4` 时，一维一次写 `k` 个像素，二维一次写 `k × k` 个像素。分片时一维起点和长度均按 `k` 对齐，二维建议起点和长度都按 `k × 输出宽度` 的完整行组对齐。尾块不会按剩余的 `output_count` 截断，任意切片可能写出本片。查找示例为 `get_spe_resize_nearest_nc_function(0, typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2)`。

<details><summary>接口与模板参数 · get_spe_resize_nearest_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, spe_resize_op_coordinate_mode coordinate_mode, size_t RANK>
void spe_resize_nearest_nc(void *input, int64_t input_offset, int64_t input_stride_0, void *output,
                           int64_t output_offset, int64_t output_stride_0, void *resize_mask,
                           int64_t channels, const int64_t *input_shape, const int64_t *output_shape,
                           int64_t output_start, int64_t output_count);

// mlir::speir::spekernel
spe_resize_nearest_nc_function_def
get_spe_resize_nearest_nc_function(const uint64_t march, const std::type_info &datatype,
                                   const spe_resize_op_coordinate_mode coordinate_mode,
                                   const size_t rank);

// 工厂返回的可调用类型
using spe_resize_nearest_nc_function_def = std::function<void(
    void *input, int64_t input_offset, int64_t input_stride_0, void *output, int64_t output_offset,
    int64_t output_stride_0, void *resize_mask, int64_t channels, const int64_t *input_shape,
    const int64_t *output_shape, int64_t output_start, int64_t output_count)>;
```

</details>

<details><summary>工厂查找参数与状态（24 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype, coordinate_mode, rank`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2` | scalar、rvv | `stable` | `#606`、`#618` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2` | scalar、rvv | `stable` | `#607`、`#619` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2` | scalar、rvv | `stable` | `#608`、`#620` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1` | scalar、rvv | `stable` | `#609`、`#621` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1` | scalar、rvv | `stable` | `#610`、`#622` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1` | scalar、rvv | `stable` | `#611`、`#623` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2` | scalar、rvv | `stable` | `#612`、`#624` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2` | scalar、rvv | `stable` | `#613`、`#625` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2` | scalar、rvv | `stable` | `#614`、`#626` |
| `typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1` | scalar、rvv | `stable` | `#615`、`#627` |
| `typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1` | scalar、rvv | `stable` | `#616`、`#628` |
| `typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1` | scalar、rvv | `stable` | `#617`、`#629` |

</details>

## 池化与插值工作区

在[后处理参数](INDEX.md#后处理)中填写 `tls_scratch_buffer` 的地址、`tls_scratch_buffer_size` 的实际字节数以及所需的裁剪和零点字段。可对照[池化程序](#平均池化示例)。

设 `C=channels`，`K=kernel_elements`。以下的 pad 指 `pad_val`，须事先按输入类型逐项填好。

| 入口 | 每线程临时区 | 另备输入和参数 |
| --- | --- | --- |
| [`spe_avgpool_nc`](#spe_avgpool_nc) | C 个同型元素，FP16 用 `2*C`，float 用 `4*C` 字节 | C 个 pad，后处理模板与数据同型 |
| [`spe_avgpool_nc_quantize_single`](#spe_avgpool_nc_quantize_single) | C 个 float，`4*C` 字节 | C 个 int8 或 uint8 pad，列补偿和比例各至少一项 |
| [`spe_maxpool_nc`](#spe_maxpool_nc) | 无求和临时区 | C 个 pad，仍需后处理结构，整数路径还读列补偿和比例首项 |

- 三个池化入口各备 K 个有效输入指针和 K 个 int64_t 掩码。输入、输出每像素分别推进 `stride_0*increment` 字节，像素内通道连续。池化不按 `channel_start` 移动地址。即使只处理一组也给平均池化备好[同型求和数组](../../src/scalar/spe_avgpool_nc.cc#L213)或[量化求和数组](../../src/rvv/spe_avgpool_nc_quantize_single.cc#L33)，并保证每窗有效数大于 0。
- [`spe_resize_linear_nc`](#spe_resize_linear_nc)、[`spe_resize_nearest_nc`](#spe_resize_nearest_nc) 的 `resize_mask` 当前未用，可空。二维切片让输出指针加偏移落在起始行首，内核再加起始列。一维从完整输出起点定位。仅分配 `output_count` 个像素可能漏掉前缀。

## 平均池化示例

[平均池化](#spe_avgpool_nc)跳过一个位置，两通道均值为 9、18，裁剪后为 9、10 · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <cstdint>

int main() {
    using namespace mlir::speir::spekernel;
    auto pool = get_spe_avgpool_nc_function(0, typeid(float), typeid(float), 9, EPILOGUE_TYPE_MINMAXCLIP);
    if (!pool) {
        return 1;
    }

    // One 3x3 window. The first position is masked out.
    float pixels[9][2] = {
        {99,  99},
        { 2,  4 },
        { 4,  8 },
        { 6,  12},
        { 8,  16},
        { 10, 20},
        { 12, 24},
        { 14, 28},
        { 16, 32}
    };
    const void * input[9];
    for (int i = 0; i < 9; ++i) {
        input[i] = pixels[i];
    }
    const int64_t mask[] = { -1, 0, 1, 2, 3, 4, 5, 6, 7 };
    float         pad[2]{}, scratch[2]{}, out[2]{};

    spe_epilogue_params_t<float> ep{};
    ep.tls_scratch_buffer                = scratch;
    ep.tls_scratch_buffer_size           = sizeof(scratch);
    ep.parameters.MinMaxClip.f_min_value = 0;
    ep.parameters.MinMaxClip.f_max_value = 10;
    pool(input, 0, sizeof(pixels[0]), mask, 8, pad, out, 0, sizeof(out), 1, 2, 9, 1, 1, 0, &ep);

    // The masked pixel adds zero. The remaining eight average to 9 and 18.
    if (out[0] != 9 || out[1] != 10) {
        return 2;
    }
    return 0;
}
```

## 验证范围

[平均池化示例](#平均池化示例)在[七套成功构建](INDEX.md#布局与调用示例)中用 `march=0` 选择 scalar。3×3 窗口排除一项后，两通道均值为 9 和 18，裁剪后输出 9 和 10。最大池化、插值和 RVV 路径须单独核对。
