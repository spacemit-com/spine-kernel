# 访存与重排

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[访存与缓存容量](#访存与缓存容量) · [二维转置示例](#二维转置示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_concat](#spe_concat) · [spe_concat_quantize](#spe_concat_quantize) · [spe_fill_n](#spe_fill_n) · [spe_memcpy](#spe_memcpy) · [spe_memcpy2d](#spe_memcpy2d) · [spe_memcpy2d_quantize](#spe_memcpy2d_quantize) · [spe_memcpy_quantize](#spe_memcpy_quantize) · [spe_pad](#spe_pad) · [spe_permute](#spe_permute) · [spe_permute_3d](#spe_permute_3d) · [spe_split](#spe_split)

### spe_concat

**utility**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　将 `num_inputs` 个同样行数的二维矩阵依次拼到列方向。第 `i` 个矩阵的输出起始列是前面所有 `concat_sizes` 的和。各宽度之和须等于 `output_shape[1]`。

**调用约束**　`restricted`。当前按 1 字节元素注册，`num_inputs > 0`。指针、偏移、步长和列数数组各需覆盖全部输入。输入输出分离，偏移和两维步长均按字节传。跨后端使用紧密矩阵，输入步长取 `{concat_sizes[i],1}`，输出步长取 `{output_shape[1],1}`。

**特化与陷阱**　IME2 对 3 或 4 个各 32 列的紧密输入按 4 行一组处理。其通用路径和剩余行用**输入行距**决定拷贝字节数和下一块位置。带行填充会多拷贝并挤占后续空间。scalar 可按两维步长逐项复制。查找示例为 `get_spe_concat_function(0, 1)`。

<details><summary>接口与模板参数 · get_spe_concat_function</summary>

```cpp
// scalar, ime2
template <size_t element_bytes>
void spe_concat(void **inputs, const int64_t *input_offsets,
                const std::array<int64_t, 2> *input_strides, void *output, int64_t output_offset,
                const std::array<int64_t, 2> &output_stride, int64_t num_inputs,
                const int64_t *concat_sizes, const std::array<int64_t, 2> &output_shape);

// mlir::speir::spekernel
spe_concat_function_def get_spe_concat_function(const uint64_t march, const size_t element_bytes);

// 工厂返回的可调用类型
using spe_concat_function_def = std::function<void(
    void **inputs, const int64_t *input_offsets, const std::array<int64_t, 2> *input_strides,
    void *output, int64_t output_offset, const std::array<int64_t, 2> &output_stride,
    int64_t num_inputs, const int64_t *concat_sizes, const std::array<int64_t, 2> &output_shape)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(int8_t)` | scalar | `stable` | `#349` |
| `1` | ime2 | `stable` | `#350` |

</details>

### spe_concat_quantize

**utility**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　先按各输入自己的零点和比例解码，再映射到共同输出量化域并沿列拼接。scalar 对第 `i` 个输入计算 `(q − input_zero_points[i]) × input_scales[i] / output_scale + output_zero_point`，先夹到 `[-128,127]`，再 `nearbyintf`。

**调用约束**　`restricted`。当前为有符号 8 位。`num_inputs > 0`，每路提供同样行数和各自列数。偏移、行距按字节，行内步长传 1，输出宽度等于各路列数之和。输入指针、偏移、两维步长、宽度、比例及零点数组均不可省略，每项对应一路输入。输出比例取有限正值。

**特化与陷阱**　IME2 每次处理一个输入及其输出列区间，只把行距传给内核。比例数组按输入编号索引，不能当成逐列比例。查找示例为 `get_spe_concat_quantize_function(0, 1)`。

<details><summary>接口与模板参数 · get_spe_concat_quantize_function</summary>

```cpp
// scalar, ime2
template <size_t element_bytes>
void spe_concat_quantize(void **inputs, const int64_t *input_offsets,
                         const std::array<int64_t, 2> *input_strides, void *output,
                         int64_t output_offset, const std::array<int64_t, 2> &output_stride,
                         const float *input_scales, const int32_t *input_zero_points,
                         float output_scale, int32_t output_zero_point, int64_t num_inputs,
                         const int64_t *concat_sizes, const std::array<int64_t, 2> &output_shape);

// mlir::speir::spekernel
spe_concat_quantize_function_def get_spe_concat_quantize_function(const uint64_t march,
                                                                  const size_t element_bytes);

// 工厂返回的可调用类型
using spe_concat_quantize_function_def = std::function<void(
    void **inputs, const int64_t *input_offsets, const std::array<int64_t, 2> *input_strides,
    void *output, int64_t output_offset, const std::array<int64_t, 2> &output_stride,
    const float *input_scales, const int32_t *input_zero_points, float output_scale,
    int32_t output_zero_point, int64_t num_inputs, const int64_t *concat_sizes,
    const std::array<int64_t, 2> &output_shape)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(int8_t)` | scalar | `stable` | `#351` |
| `1` | ime2 | `stable` | `#352` |

</details>

### spe_fill_n

**utility**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　从 `val_ptr` 读取一个完整元素，连续写入 `size` 个相同元素。scalar 返回填充区间末尾的下一位置。

**调用约束**　`contiguous`。`element_bytes` 取 1、2、4、8，`size` 是非负元素个数，目标至少有 `size × element_bytes` 字节。填充值和目标地址应按对应宽度对齐。即使元素个数为 0，也应提供有效的填充值地址，scalar 在填充前已读取该值。

**特化与陷阱**　按宽度复制位模式。传入 4 字节整数 1 时，每 4 字节重复一个整数 1。查找示例为 `get_spe_fill_n_function(0, 4)`。

<details><summary>接口与模板参数 · get_spe_fill_n_function</summary>

```cpp
// scalar, rvv
template <size_t element_bytes>
void *spe_fill_n(void *dst, const int64_t size, const void *);

// mlir::speir::spekernel
spe_fill_n_function_def get_spe_fill_n_function(const uint64_t march, const size_t element_bytes);

// 工厂返回的可调用类型
using spe_fill_n_function_def = std::function<void *(void *dst, const int64_t size, void *)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(int8_t)` | scalar | `stable` | `#353` |
| `sizeof(int16_t)` | scalar | `stable` | `#354` |
| `sizeof(int32_t)` | scalar | `stable` | `#355` |
| `sizeof(int64_t)` | scalar | `stable` | `#356` |
| `1` | rvv | `stable` | `#357` |
| `2` | rvv | `stable` | `#358` |
| `4` | rvv | `stable` | `#359` |
| `8` | rvv | `stable` | `#360` |

</details>

### spe_memcpy

**utility**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　从 `src` 拷贝 `size` 个字节至 `dst`，不做类型转换。函数的第一个参数是目标指针。

**调用约束**　`contiguous`。直接传起始地址，无偏移和步长参数。源、目标均应有效且区间不得重叠。`size` 不能为负，scalar 会把它转成无符号长度。

**特化与陷阱**　工厂只有 `march` 参数。复制 4 个 float 要传 `4 * sizeof(float)`。按行复制且有填充时使用 `spe_memcpy2d`。查找示例为 `get_spe_memcpy_function(0)`。

<details><summary>接口与模板参数 · get_spe_memcpy_function</summary>

```cpp
// scalar, rvv
void spe_memcpy(void *dst, const void *src, int64_t size);

// mlir::speir::spekernel
spe_memcpy_function_def get_spe_memcpy_function(const uint64_t march);

// 工厂返回的可调用类型
using spe_memcpy_function_def = std::function<void(void *dst, const void *src, int64_t size)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `无其他参数`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `仅 march` | scalar、rvv | `stable` | `#361`、`#362` |

</details>

### spe_memcpy2d

**utility**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　逐行拷贝 `n` 行，每行复制 `c × element_bytes` 字节。第一个数据指针是输入。行末的额外填充不在拷贝范围内。

**调用约束**　`restricted`。`n,c` 分别是行数和列元素数。起始偏移与输入、输出行距均为字节，行内连续。独立矩阵的行距应至少覆盖一行有效字节，两块存储不重叠。

**特化与陷阱**　1、2、4、8 字节均有实例。复制 `[3,5]` 的 2 字节元素时，紧密行距为 10，`c` 传 5。查找示例为 `get_spe_memcpy2d_function(0, 2)`。

<details><summary>接口与模板参数 · get_spe_memcpy2d_function</summary>

```cpp
// scalar, rvv
template <size_t element_bytes>
void spe_memcpy2d(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                  int64_t out_stride_0, int64_t n, int64_t c);

// mlir::speir::spekernel
spe_memcpy2d_function_def get_spe_memcpy2d_function(const uint64_t march, const size_t element_bytes);

// 工厂返回的可调用类型
using spe_memcpy2d_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, int64_t n, int64_t c)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1` | scalar、rvv | `stable` | `#363`、`#367` |
| `2` | scalar、rvv | `stable` | `#364`、`#368` |
| `4` | scalar、rvv | `stable` | `#365`、`#369` |
| `8` | scalar、rvv | `stable` | `#366`、`#370` |

</details>

### spe_memcpy2d_quantize

**utility**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　逐行按单一比例和零点转换量化域。scalar 先以 float 求 `r = in_scale / out_scale`，再计算 `clamp(nearbyintf((q − in_zero_point) × r) + out_zero_point)`，夹到目标整数范围。

**调用约束**　`restricted`。`n` 行、每行 `c` 个连续元素，偏移和行距均以字节为单位，行距应覆盖所有列。输入输出同为 `int8_t` 或同为 `uint8_t`，分别使用该类型范围内的零点，比例取有限正值。

**特化与陷阱**　接口中的单个 stride 表示行距。scalar 在舍入后加输出零点，遇到半整数时结果可能与先加零点再舍入的量化入口不同。查找示例为 `get_spe_memcpy2d_quantize_function(0, typeid(uint8_t))`。

<details><summary>接口与模板参数 · get_spe_memcpy2d_quantize_function</summary>

```cpp
// scalar, rvv
template <typename in_type>
void spe_memcpy2d_quantize(void *in, int64_t in_offset, int64_t in_stride_0, void *out,
                           int64_t out_offset, int64_t out_stride_0, float in_scale,
                           int32_t in_zero_point, float out_scale, int32_t out_zero_point, int64_t n,
                           int64_t c);

// mlir::speir::spekernel
spe_memcpy2d_quantize_function_def get_spe_memcpy2d_quantize_function(const uint64_t march,
                                                                      const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_memcpy2d_quantize_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, float in_scale, int32_t in_zero_point, float out_scale,
                       int32_t out_zero_point, int64_t n, int64_t c)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(uint8_t)` | scalar、rvv | `stable` | `#371`、`#373` |
| `typeid(int8_t)` | scalar、rvv | `stable` | `#372`、`#374` |

</details>

### spe_memcpy_quantize

**utility**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　将连续向量转换到新的量化域。scalar 先计算 `nearbyintf((q − in_zero_point) × (in_scale / out_scale))`，加输出零点后饱和到有符号 8 位。

**调用约束**　`contiguous`。`size` 个 `int8_t`，偏移用字节，输入输出步长均传 1。遍历直接递增指针。比例取有限正值，零点须在 `[-128,127]`，RVV 会将其窄化为 int8。

**特化与陷阱**　该一维工厂只有 `int8_t`。`uint8_t` 可查二维入口并把行数设为 1。查找示例为 `get_spe_memcpy_quantize_function(0, typeid(int8_t))`。

<details><summary>接口与模板参数 · get_spe_memcpy_quantize_function</summary>

```cpp
// scalar, rvv
template <typename in_type>
void spe_memcpy_quantize(void *in, int64_t in_offset, int64_t in_stride_0, void *out,
                         int64_t out_offset, int64_t out_stride_0, float in_scale,
                         int32_t in_zero_point, float out_scale, int32_t out_zero_point, int64_t size);

// mlir::speir::spekernel
spe_memcpy_quantize_function_def get_spe_memcpy_quantize_function(const uint64_t march,
                                                                  const std::type_info &datatype);

// 工厂返回的可调用类型
using spe_memcpy_quantize_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, void *out, int64_t out_offset,
                       int64_t out_stride_0, float in_scale, int32_t in_zero_point, float out_scale,
                       int32_t out_zero_point, int64_t size)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `datatype`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t)` | scalar、rvv | `stable` | `#375`、`#376` |

</details>

### spe_pad

[RVV 直调链接失败](#okf-016)

**utility**　直调 `scalar、rvv`　工厂 `scalar`　`stable`、`unverified`

> RVV 直调声明缺少匹配定义，工厂只选 scalar。

**语义**　二维矩阵右侧常量填充。对输出坐标 `[h,w]`，当 `w < in_shape[1]` 时拷贝输入相同坐标，否则写入 `pad` 所指的一个元素的字节。输出宽度较小时只保留左侧列。

**调用约束**　`strided`。两个 shape 各含高、宽两个元素数。两维步长和偏移均为字节。每个目标位置应能容纳完整元素，`pad` 至少指向 `element_bytes` 字节。建议保持输入输出等高，输入与输出分离。

**特化与陷阱**　仅注册 `SpinePadMode::Constant` 及 1、2、4 字节元素。实现只检查列，若扩大高度且存在输入列，可能越界读取。禁止把它当作下侧补行入口。工厂只选 scalar，`rvv::spe_pad<1, SpinePadMode::Constant>` 在[五套交叉构建](#okf-016)中均链接失败。查找示例为 `get_spe_pad_function(0, 1, SpinePadMode::Constant)`。

<details><summary>接口与模板参数 · get_spe_pad_function</summary>

```cpp
// scalar, rvv
template <size_t element_bytes, mlir::speir::spekernel::SpinePadMode mode>
void spe_pad(void *in, int64_t in_offset, int64_t in_stride_0, int64_t in_stride_1, void *out,
             int64_t out_offset, int64_t out_stride_0, int64_t out_stride_1, const int64_t *in_shape,
             const int64_t *out_shape, const void *pad);

// mlir::speir::spekernel
spe_pad_function_def get_spe_pad_function(const uint64_t march, const size_t element_bytes,
                                          const mlir::speir::spekernel::SpinePadMode mode);

// 工厂返回的可调用类型
using spe_pad_function_def =
    std::function<void(void *in, int64_t in_offset, int64_t in_stride_0, int64_t in_stride_1, void *out,
                       int64_t out_offset, int64_t out_stride_0, int64_t out_stride_1,
                       const int64_t *in_shape, const int64_t *out_shape, const void *pad)>;
```

</details>

<details><summary>工厂查找参数与状态（3 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes, mode`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(int8_t), SpinePadMode::Constant` | scalar | `stable` | `#377` |
| `sizeof(_spe_fp16_), SpinePadMode::Constant` | scalar | `stable` | `#378` |
| `sizeof(float), SpinePadMode::Constant` | scalar | `stable` | `#379` |

</details>

### spe_permute

[IME2 缓存容量](#访存与缓存容量) · [二维转置示例](#二维转置示例)

**utility**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　二维转置，`out[j,i] = in[i,j]`。输入 `[m,n]`，输出 `[n,m]`，只搬运原元素位模式。

**调用约束**　`restricted`。两边偏移和步长按字节，行内连续、按元素宽度对齐，输入和输出分离。scalar 直接按连续列读，RVV 两边仅使用行距。IME2 部分固定形状路径也省略行距，跨后端优先使用紧密布局，尤其是单字节的 4×640 和 4×224。

**特化与陷阱**　scalar 和 RVV 允许 `cache_buffer=nullptr`。IME2 对紧密的 128×128×1 字节、64×64×2 字节、32×32×4 字节矩阵可使用独立连续缓存，分别至少需要 16384、8192、4096 字节，调用期间不可复用。上述方阵传空时转入 RVV。8 字节元素可查 scalar 或 RVV。查找示例为 `get_spe_permute_function(0, 4)`。

<details><summary>接口与模板参数 · get_spe_permute_function</summary>

```cpp
// scalar, rvv, ime2
template <size_t element_bytes>
void spe_permute(void *in, int64_t in_offset, const std::array<int64_t, 2UL> &in_stride, void *out,
                 int64_t out_offset, const std::array<int64_t, 2UL> &out_stride,
                 const std::array<int64_t, 2UL> &in_size, void *cache_buffer);

// mlir::speir::spekernel
spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes);

// 工厂返回的可调用类型
using spe_permute_function_def =
    std::function<void(void *in, int64_t in_offset, const std::array<int64_t, 2UL> &in_stride,
                       void *out, int64_t out_offset, const std::array<int64_t, 2UL> &out_stride,
                       const std::array<int64_t, 2UL> &in_size, void *cache_buffer)>;
```

</details>

<details><summary>工厂查找参数与状态（11 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1` | scalar、rvv、ime2 | `stable` | `#380`、`#384`、`#388` |
| `2` | scalar、rvv、ime2 | `stable` | `#381`、`#385`、`#389` |
| `4` | scalar、rvv、ime2 | `stable` | `#382`、`#386`、`#390` |
| `8` | scalar、rvv | `stable` | `#383`、`#387` |

</details>

### spe_permute_3d

**utility**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　`permute_order[d]` 表示输出第 `d` 维来自哪一条输入轴。令 `in_idx[permute_order[d]] = out_idx[d]`，复制对应元素。例如 `{2,0,1}` 把 `[B,32,2]` 变成 `[2,B,32]`。

**调用约束**　`strided`。输入输出需分离。两端偏移和三维步长均按字节传递，元素宽度为 1、2 或 4。轴数组必须是 `{0,1,2}` 的一个排列，逐维满足 `out_size[d] == in_size[permute_order[d]]`。不能依赖越界时的跳过逻辑修复非法排列。

**特化与陷阱**　IME2 为上述形状与逆向排列 `{1,2,0}` 提供专用路径，需要 `B` 为正的 8 的倍数并满足相应步长，建议使用紧密张量。其他形状仍需提供完整的输出形状及步长。查找示例为 `get_spe_permute_3d_function(0, 1)`。

<details><summary>接口与模板参数 · get_spe_permute_3d_function</summary>

```cpp
// scalar, ime2
template <size_t element_bytes>
void spe_permute_3d(void *in, int64_t in_offset, const std::array<int64_t, 3> &in_stride, void *out,
                    int64_t out_offset, const std::array<int64_t, 3> &out_stride,
                    const std::array<int64_t, 3UL> &in_size, const std::array<int64_t, 3UL> &out_size,
                    const std::array<int, 3UL> &permute_order);

// mlir::speir::spekernel
spe_permute_3d_function_def get_spe_permute_3d_function(const uint64_t march,
                                                        const size_t element_bytes);

// 工厂返回的可调用类型
using spe_permute_3d_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 3UL> &in_stride, void *out,
    int64_t out_offset, const std::array<int64_t, 3UL> &out_stride,
    const std::array<int64_t, 3UL> &in_size, const std::array<int64_t, 3UL> &out_size,
    const std::array<int, 3UL> &permute_order)>;
```

</details>

<details><summary>工厂查找参数与状态（6 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1` | scalar、ime2 | `stable` | `#391`、`#394` |
| `2` | scalar、ime2 | `stable` | `#392`、`#395` |
| `4` | scalar、ime2 | `stable` | `#393`、`#396` |

</details>

### spe_split

**utility**　直调 `ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　将 `[rows,cols]` 沿指定轴拆到 `num_outputs` 个独立输出。scalar 接受 0、1 以及对应负轴 −2、−1。`split_sizes` 非空时按各段长度拆分，调用者保证长度之和等于该轴大小。传空时要求能被输出个数整除。

**调用约束**　`restricted`。仅单字节元素。`num_outputs > 0`，输入偏移和两边步长用字节。`outputs` 必须含所有目标起始地址，输出间不重叠且共用同一组步长。即使分段宽度不同，也要为最宽分段保留足够行距。

**特化与陷阱**　工厂只用架构与宽度选择，拿到 IME2 入口后必须 `axis=1`、`num_outputs=2` 且列数为偶数。它忽略 `split_sizes` 并总是等分。列数为 32 且行数为 32 的倍数，或列数为 64 且行数为 16 的倍数时，专用路径要求紧密输入输出。按行或不等分须通过工厂选 scalar，公开头未提供 scalar 直调。查找示例为 `get_spe_split_function(0, 1)`。

<details><summary>接口与模板参数 · get_spe_split_function</summary>

```cpp
// ime2
template <size_t element_bytes>
void spe_split(void *input, int64_t input_offset, const std::array<int64_t, 2> &input_stride,
               void **outputs, const std::array<int64_t, 2> &output_stride_common,
               const int64_t *split_sizes, int64_t axis, int64_t num_outputs,
               const std::array<int64_t, 2> &input_shape);

// mlir::speir::spekernel
spe_split_function_def get_spe_split_function(const uint64_t march, const size_t element_bytes);

// 工厂返回的可调用类型
using spe_split_function_def = std::function<void(
    void *input, int64_t input_offset, const std::array<int64_t, 2> &input_stride, void **outputs,
    const std::array<int64_t, 2> &output_stride_common, const int64_t *split_sizes, int64_t axis,
    int64_t num_outputs, const std::array<int64_t, 2> &input_shape)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(int8_t)` | scalar | `stable` | `#397` |
| `1` | ime2 | `stable` | `#398` |

</details>

## 访存与缓存容量

| 入口 | 需要另核算的区域 |
| --- | --- |
| `spe_fill_n`、`spe_pad` | 另备一个完整填充值。Fill 的 size 计元素。Pad 为二维右侧填充，输出按 out_shape 和实际步长分配，建议与输入等高 |
| `spe_memcpy`、`spe_memcpy_quantize`、`spe_memcpy2d`、`spe_memcpy2d_quantize` | 普通一维 size 计字节，量化一维计 int8 元素。二维按 n 行、每行 c 个元素分别核算两端行距 |
| `spe_concat`、`spe_concat_quantize`、`spe_split` | 拼接的指针、偏移、步长、宽度和量化版的比例、零点各 num_inputs 项。拆分的输出指针、非空 split_sizes 各 num_outputs 项，公共行距覆盖最宽分段 |

[`spe_permute`](#spe_permute) 的 `cache_buffer` 在 scalar、RVV 可空。[IME2](../../src/ime2/spe_permute.cc#L17) 对紧排方阵可使用独立连续缓存。单字节 128×128 需 16384 字节，双字节 64×64 需 8192 字节，四字节 32×32 需 4096 字节。上述形状传空转入 RVV。另备同容量的输入、输出各一份。[`spe_permute_3d`](#spe_permute_3d) 按轴置换后的三维形状和字节步长计算输出，无此缓存参数。

## 二维转置示例

[转置](#spe_permute)后按行读取，预期为 `[1,4,2,5,3,6]` · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <cstdint>

int main() {
    using namespace mlir::speir::spekernel;
    auto transpose = get_spe_permute_function(0, sizeof(int32_t));
    if (!transpose) {
        return 1;
    }

    // Transpose a 2x3 matrix after a one-element header into a dense 3x2 matrix.
    int32_t           input[] = { 99, 1, 2, 3, 4, 5, 6 }, output[6]{};
    constexpr int64_t bytes   = sizeof(int32_t);
    transpose(input, bytes, { 3 * bytes, bytes }, output, 0, { 2 * bytes, bytes }, { 2, 3 }, nullptr);

    const int32_t expected[] = { 1, 4, 2, 5, 3, 6 };
    for (int i = 0; i < 6; ++i) {
        if (output[i] != expected[i]) {
            return 2;
        }
    }
    return 0;
}
```

## 验证范围

[二维转置示例](#二维转置示例)在[七套成功构建](INDEX.md#布局与调用示例)中用 `march=0` 选择 scalar，跳过 4 字节头部后将 2×3 矩阵转为 `[1,4,2,5,3,6]`。这项验证不覆盖 IME2 缓存或三维换轴。

## 已知问题与复现

### OKF-016

**RVV 常量填充缺少链接符号。** [五套交叉库](INDEX.md#构建代号)中引用 [Pad](#spe_pad) 的 `rvv::spe_pad<1, SpinePadMode::Constant>` 地址均链接失败。该直调符号无登记编号，也没有运行结果。可查相应的 scalar 工厂组合并检查返回值。其他特化须分别核对符号。
