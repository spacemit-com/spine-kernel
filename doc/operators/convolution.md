# 直接卷积与深度卷积

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[深度卷积工作区](#深度卷积工作区) · [直接卷积容量](#直接卷积的物理容量) · [IME2 额外预读](#ime2-步幅-2-的额外预读) · [布局与步长](#直卷积的空间与字节步长) · [FP16 示例](#fp16-直接卷积示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_direct_conv2d](#spe_direct_conv2d) · [spe_direct_conv2d_quantize_channel](#spe_direct_conv2d_quantize_channel) · [spe_direct_conv2d_quantize_single](#spe_direct_conv2d_quantize_single) · [spe_dwconv2d_nc](#spe_dwconv2d_nc) · [spe_dwconv_nc](#spe_dwconv_nc) · [spe_dwconv_nc_quantize_channel](#spe_dwconv_nc_quantize_channel)

### spe_direct_conv2d

[故障复盘 · 步幅 2 的输入行数](#fp16-conv2d) · [布局与字节步长](#直卷积的空间与字节步长)

**nn**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　对输出坐标 `(y,x)`，左上采样点为 `(y × stride_h, x × stride_w)`。在 3×3 窗口与输入通道上做点积。scalar 使用 float 累加。普通偏置路径先加 float 偏置再窄化到半精度，HP 偏置路径先窄化点积，再加半精度偏置。两者均按转换后的浮点上下界裁剪。

**调用约束**　`restricted`。`b,h,m,n,k` 表示批次数、输出高度、输出宽度、输出通道和输入通道。`kc=ceil(k/8)`。特征为 `[b,输入高度,宽度块,kc,16,8]`，权重为 `[输出通道块,kc,3,3,32,8]`，输出为 `[b,h,m,n]`。特征前三个字节步长分别跨批次、行、宽度块，权重第一个跨输出通道块。块内按上述顺序连续存储。输出三个步长跨批次、行、像素。输入高度至少为 `(h−1) × stride_h + 3`，输入宽度至少为 `(m−1) × stride_w + 3`。预留完整打包块并补齐 K 尾块。IME2 的 3×3 步幅 2 路径需覆盖[下一宽度块的预读](#ime2-步幅-2-的额外预读)，建议每行至少 `ceil(m/8)+1` 块。输出不得覆盖输入。

**特化与陷阱**　三种元素类型均为 `_spe_fp16_`，块为 `{16,32,8}`，`slide_h=1`，扩张率均为 1。步幅 `{1,1}` 可配普通或 HP 偏置裁剪，`{2,2}` 只注册普通偏置裁剪。传有效后处理结构和浮点界限，偏置可省略，非空时按 `n_start/32` 选块。几何步幅按像素计，内存步长按字节计。

**查找示例**　`get_spe_direct_conv2d_function(0, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_direct_conv2d_function</summary>

```cpp
// scalar, ime2
template <typename feature_type, typename weight_type, typename out_type, typename kernel_block,
          size_t slide_h, size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w,
          size_t dilation_h, size_t dilation_w, size_t epilogue_type>
void spe_direct_conv2d(void *feature, int64_t feature_offset,
                       const std::array<int64_t, 4> &feature_stride, void *weight,
                       int64_t weight_offset, const std::array<int64_t, 4> &weight_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 3> &out_stride, int64_t b,
                       int64_t h, int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,
                       void *epilogue);

// mlir::speir::spekernel
spe_direct_conv2d_function_def
get_spe_direct_conv2d_function(const uint64_t march, const std::type_info &in_dtype,
                               const std::type_info &weight_dtype, const std::type_info &out_dtype,
                               std::array<int, 3> kernel_block, int slide_h,
                               std::array<int, 2> kernel_shape, std::array<int, 2> strides,
                               std::array<int, 2> dilations, size_t epilogue_type);

// 工厂返回的可调用类型
using spe_direct_conv2d_function_def = std::function<void(
    void *feature, int64_t feature_offset, const std::array<int64_t, 4> &feature_stride, void *weight,
    int64_t weight_offset, const std::array<int64_t, 4> &weight_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 3> &out_stride, int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（6 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_dtype, weight_dtype, out_dtype, kernel_block, slide_h, kernel_shape, strides, dilations, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#1183`、`#1186` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#1184`、`#1187` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), {16, 32, 8}, 1, {3, 3}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、ime2 | `stable` | `#1185`、`#1188` |

</details>

### spe_direct_conv2d_quantize_channel

[IME1 输入类型与步幅检查](../backends/ime1/SKILL.md#排查逐通道直卷积) · [IME2 物理宽度与逐列参数容量](#ime2-量化直卷积) · [FP16 输出跨块覆盖](#okf-011)

**nn**　直调 `scalar、ime1、ime2`　工厂 `ime2 → ime1 → scalar`　`stable`、`unverified`

> scalar 和 IME1 的 HP 8×16×8 半精度输出在跨 N 块时写回重叠。

**语义**　特征与权重为 `int8_t`。scalar 的常规路径先用 int32 做卷积点积并加入 `MMT4D.cols_sum`（反量化路径允许为 `nullptr`），再转 float，以输出通道对应的 `scale` 缩放并加可选偏置。反量化路径按浮点上下界裁剪后输出 `float` 或窄化为 `_spe_fp16_`。再量化路径用 `nearbyintf` 取整，加 `ReQuantAndDeQuant.zero_point` 后按整数上下界裁剪。HP 路径按半精度读取缩放及偏置，单独计算，不能假设沿用普通路径的列补偿和零点。

**调用约束**　`restricted`。令 `kc=ceil(k/kb)`，特征按 `[b,输入高度,宽度块,kc,mb,kb]`、权重按 `[输出通道块,kc,kh,kw,nb,kb]`、输出按 `[b,h,m,n]` 存储。特征前三个字节步长跨批次、行、宽度块，权重第一个跨输出通道块。内部 K 块、核位置及块内通道连续。三个输出步长跨批次、行和像素。准备完整输入窗口和 K 尾块。`epilogue` 必填。普通路径的比例和列补偿不可空，按 `n_start/nb` 加块内通道索引读取。`slide_h` 参与选择实现，`strides` 决定采样距离。

**已注册组合**　下表所有键都要求 `dilations={1,1}`，均有 scalar 路径。常规路径中，`int8_t` 输出对应 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`，`float` 和 `_spe_fp16_` 输出对应 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT`；IME1 的 `8×16×8、3×3、步幅 1` 另保留历史 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`（`_spe_fp16_`）。

| mb×nb×kb | slide_h | 核高×核宽 | 高、宽步幅 | 输出 | 额外后端 |
| --- | ---: | --- | --- | --- | --- |
| 8×16×8 | 1 | 1×3、1×5、1×7、1×11 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 8×16×8 | 1 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_`（DEQUANT / HP_REQUANT） | IME1 |
| 8×16×8 | 1 | 3×3 | 2、2 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 8×8×8 | 2 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 16×4×8 或 16×8×8 | 1 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 16×32×16 | 1 | 1×N（N≥2） | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 16×32×16 | 1 | 3×3 | 1、1 或 2、2 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 16×32×16 | 1 | 5×5 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 16×32×16 | 1 | 7×7 | 2、2 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 8×32×16 | 2 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |

**特化与陷阱**　工厂参数没有运行时的 `k` 和 `m`，因此命中后还要校验尺寸。IME2 的 7×7 特化要求 `k≤16`。IME2 的 5×5 特化在 `k=1` 时要求 `m` 是 16 的倍数，且 `feature_stride[2]=256`、`weight_stride[0]=12800`、`out_stride[2]≥n×sizeof(out_type)`，单位为字节。

**查找示例**　`get_spe_direct_conv2d_quantize_channel_function(0, typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, 1, {1, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)`。

**跨块限制**　scalar 和 IME1 的 8×16×8、3×3、步长 1、HP 半精度输出路径按字节推进输出通道索引，写回使用半精度元素。K3 实测 8 行、零输入和权重、偏置为 1 至 N。N=16 时结果符合参考，N=17 时错 16/136 项，N=32 时错 192/256 项。第二块从第 9 个半精度元素写起。避免使用跨块输出，单块结论只适用于实测参数。

<details><summary>接口与模板参数 · get_spe_direct_conv2d_quantize_channel_function</summary>

```cpp
// scalar, ime1, ime2
template <typename feature_type, typename weight_type, typename out_type, typename kernel_block,
          size_t slide_h, size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w,
          size_t dilation_h, size_t dilation_w, size_t epilogue_type>
void spe_direct_conv2d_quantize_channel(void *feature, int64_t feature_offset,
                                        const std::array<int64_t, 4> &feature_stride, void *weight,
                                        int64_t weight_offset,
                                        const std::array<int64_t, 4> &weight_stride, void *out,
                                        int64_t out_offset, const std::array<int64_t, 3> &out_stride,
                                        int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,
                                        int64_t m_start, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_direct_conv2d_quantize_channel_function_def get_spe_direct_conv2d_quantize_channel_function(
    const uint64_t march, const std::type_info &in_dtype, const std::type_info &weight_dtype,
    const std::type_info &out_dtype, std::array<int, 3> kernel_block, int slide_h,
    std::array<int, 2> kernel_shape, std::array<int, 2> strides, std::array<int, 2> dilations,
    size_t epilogue_type);

// 工厂返回的可调用类型
using spe_direct_conv2d_quantize_channel_function_def = std::function<void(
    void *feature, int64_t feature_offset, const std::array<int64_t, 4> &feature_stride, void *weight,
    int64_t weight_offset, const std::array<int64_t, 4> &weight_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 3> &out_stride, int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（86 组后端条件 + 3 组动态 1×N）</summary>

省略首参 `march`。其余参数依次为 `in_dtype, weight_dtype, out_dtype, kernel_block, slide_h, kernel_shape, strides, dilations, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, 1, {1, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1189`、`#1211` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 16, 8}, 1, {1, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1190`、`#1212` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, 1, {1, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, 1, {1, 5}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1191`、`#1213` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 16, 8}, 1, {1, 5}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1192`、`#1214` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, 1, {1, 5}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, 1, {1, 7}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1193`、`#1215` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 16, 8}, 1, {1, 7}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1194`、`#1216` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, 1, {1, 7}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, 1, {1, 11}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1195`、`#1217` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 16, 8}, 1, {1, 11}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1196`、`#1218` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, 1, {1, 11}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 8, 8}, 2, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1197`、`#1219` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 8, 8}, 2, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1198`、`#1220` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 8, 8}, 2, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 4, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1199`、`#1221` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 4, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 4, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 8, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1200`、`#1222` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 8, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 8, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, 1, {3, 3}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1201`、`#1223` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 16, 8}, 1, {3, 3}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1202`、`#1224` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, 1, {3, 3}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 16, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `stable` | `#1203`、`#1225` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 16, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | `#1204`、`#1226` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime1 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 16, 8}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime1 | `unverified` | `#1205`、`#1227` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, 1, {1, N} (N>=2), {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | 动态 `kernel_w` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 32, 16}, 1, {1, N} (N>=2), {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 动态 `kernel_w` |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 32, 16}, 1, {1, N} (N>=2), {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 动态 `kernel_w` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, 1, {5, 5}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1206`、`#1229` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 32, 16}, 1, {5, 5}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 32, 16}, 1, {5, 5}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, 1, {7, 7}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1207`、`#1228` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 32, 16}, 1, {7, 7}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 32, 16}, 1, {7, 7}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {8, 32, 16}, 2, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1208`、`#1230` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {8, 32, 16}, 2, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {8, 32, 16}, 2, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1209`、`#1231` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 32, 16}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 32, 16}, 1, {3, 3}, {1, 1}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), {16, 32, 16}, 1, {3, 3}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、ime2 | `stable` | `#1210`、`#1232` |
| `typeid(int8_t), typeid(int8_t), typeid(float), {16, 32, 16}, 1, {3, 3}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |
| `typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), {16, 32, 16}, 1, {3, 3}, {2, 2}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、ime2 | `stable` | 新增 |

</details>

### spe_direct_conv2d_quantize_single

[工厂链接失败](#okf-015)

**nn**　直调 `scalar、ime1`　工厂 `缺少工厂定义`　`unverified`

> 只有声明，当前库引用工厂会链接失败。

**状态与语义**　`unverified`。公开接口预留了特征、权重、输出、块参数、窗口几何及后处理字段。当前缺少可据以确定单比例量化公式、零点修正、舍入顺序及饱和规则的实现。

**调用约束**　现有声明无法确认布局、尾块、指针对齐及后处理可空性。不得套用逐通道版本的参数或示例。

**特化与陷阱**　当前 RISC-V 静态库没有与 scalar 或 IME1 直调声明匹配的定义。[本轮验证](INDEX.md#构建与验证)中，x86 和 RISC-V 的七套成功构建均在引用公共工厂时链接失败，无法进入运行时回退。待目标库提供定义后，先从公开头编译链接，再检查注册键和数值。当前不提供可运行示例。

<details><summary>接口与模板参数 · get_spe_direct_conv2d_quantize_single_function</summary>

```cpp
// scalar, ime1
template <typename feature_type, typename weight_type, typename out_type, typename kernel_block,
          size_t slide_h, size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w,
          size_t dilation_h, size_t dilation_w, size_t epilogue_type>
void spe_direct_conv2d_quantize_single(void *feature, int64_t feature_offset,
                                       const std::array<int64_t, 4> &feature_stride, void *weight,
                                       int64_t weight_offset,
                                       const std::array<int64_t, 4> &weight_stride, void *out,
                                       int64_t out_offset, const std::array<int64_t, 3> &out_stride,
                                       int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,
                                       int64_t m_start, int64_t n_start, void *epilogue);

// mlir::speir::spekernel
spe_direct_conv2d_quantize_single_function_def get_spe_direct_conv2d_quantize_single_function(
    const uint64_t march, const std::type_info &in_dtype, const std::type_info &weight_dtype,
    const std::type_info &out_dtype, std::array<int, 3> kernel_block, int slide_h,
    std::array<int, 2> kernel_shape, std::array<int, 2> strides, std::array<int, 2> dilations,
    size_t epilogue_type);

// 工厂返回的可调用类型
using spe_direct_conv2d_quantize_single_function_def = std::function<void(
    void *feature, int64_t feature_offset, const std::array<int64_t, 4> &feature_stride, void *weight,
    int64_t weight_offset, const std::array<int64_t, 4> &weight_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 3> &out_stride, int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,
    int64_t m_start, int64_t n_start, void *epilogue)>;
```

</details>

### spe_dwconv2d_nc

[整行工作区容量](#深度卷积工作区) · [标量实现的初始化告警](#okf-012)

**nn**　直调 `scalar`　工厂 `rvv → scalar`　`stable`、`unverified`

> scalar 路径存在未初始化读取风险，先复核再用。

**语义**　以通道为最内维，在已填充的输入平面上逐通道卷积。无额外边界填充。要求 `ih≥kh`、`iw≥kw`，输出高宽分别为 `floor((ih-kh)/stride_h)+1` 和 `floor((iw-kw)/stride_w)+1`。半精度输入使用 float 累加及所选偏置裁剪。int8 路径按通道加入列补偿、缩放和可选偏置，再量化输出。

**调用约束**　`restricted`。输入、权重、输出的两项步长都按字节计，分别跨行和列。输入与权重的通道在各自像素内连续。`group>0`，`cin` 和 `cout` 必须能按组整分，每组输入通道数为正。输出指针每处理一个输入通道前进 `ratio=(cout/group)/(cin/group)` 个输出元素，要求比值为正整数。`ratio>1` 时单次调用只写每组间隔中的一个位置，其他位置须由调用者安排，不能假定自动生成所有倍增通道。

**特化与陷阱**　公共头仅声明 scalar 直调。RVV 通过工厂选择，其半精度路径需要支持相应的向量半精度指令。`epilogue` 即使在 `NONE` 下也应为有效结构。`channel_start` 定位偏置及量化参数，输入、权重和输出的起点分别由自身字节偏移指定。RVV 部分大核半精度实现使用临时行缓冲，保守做法是每个工作线程提供能存放 `ow × cin` 个 float 的对齐空间，填写其字节数。scalar 的通道循环中存在局部索引自初始化问题，输出实际按 `ratio` 推进。Clang 对 25 个 scalar 实例都报告 `co` 自初始化。当前 Release 每个实例实测 54 个输出，合计 1,350 项和保护区均符合独立参考。保留静态风险，不能据此推断其他优化级别的行为。

**查找示例**　`get_spe_dwconv2d_nc_function(0, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_dwconv2d_nc_function</summary>

```cpp
// scalar
template <typename in_type, typename weight_type, typename out_type, size_t kh, size_t kw,
          size_t stride_h, size_t stride_w, size_t epilogue_type>
void spe_dwconv2d_nc(void *in, int64_t in_offset, std::array<int64_t, 2> in_stride, void *weight,
                     int64_t weight_offset, std::array<int64_t, 2> weight_stride, void *out,
                     int64_t out_offset, std::array<int64_t, 2> out_stride, int64_t ih, int64_t iw,
                     int64_t cin, int64_t cout, int64_t group, int64_t channel_start, void *epilogue);

// mlir::speir::spekernel
spe_dwconv2d_nc_function_def
get_spe_dwconv2d_nc_function(const uint64_t march, const std::type_info &in_type,
                             const std::type_info &weight_type, const std::type_info &out_type,
                             const size_t kh, const size_t kw, const size_t stride_h,
                             const size_t stride_w, const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_dwconv2d_nc_function_def = std::function<void(
    void *in, int64_t in_offset, std::array<int64_t, 2> in_stride, void *weight, int64_t weight_offset,
    std::array<int64_t, 2> weight_stride, void *out, int64_t out_offset,
    std::array<int64_t, 2> out_stride, int64_t ih, int64_t iw, int64_t cin, int64_t cout, int64_t group,
    int64_t channel_start, void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（48 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, weight_type, out_type, kh, kw, stride_h, stride_w, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1233` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1234` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1235` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1236` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1237` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1238` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1239` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1240` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `unverified` | `#1241` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1242` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 2, 2, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1243` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 1, 1, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1244` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 2, 2, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1245` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 1, 1, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1246` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 2, 2, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1247` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 1, 1, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1248` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 2, 2, EPILOGUE_TYPE_NONE` | scalar | `unverified` | `#1249` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1250` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1251` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1252` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1253` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1254` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1255` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 11, 11, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1256` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 11, 11, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `unverified` | `#1257` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1258` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1259` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1260` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1261` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1262` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1263` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1264` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1265` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | rvv | `stable` | `#1266` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 1, 1, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1267` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 3, 3, 2, 2, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1268` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 1, 1, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1269` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 5, 5, 2, 2, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1270` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 1, 1, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1271` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 7, 7, 2, 2, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1272` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 1, 1, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1273` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), 11, 11, 2, 2, EPILOGUE_TYPE_NONE` | rvv | `stable` | `#1274` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `stable` | `#1275` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `stable` | `#1276` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `stable` | `#1277` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `stable` | `#1278` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `stable` | `#1279` |
| `typeid(int8_t), typeid(int8_t), typeid(int8_t), 7, 7, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `stable` | `#1280` |

</details>

### spe_dwconv_nc

[通道起点与工作区容量](#深度卷积工作区)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

**语义**　调用者提供窗口内各位置的输入、权重指针数组和初始掩码。每个输出像素沿 `kernel_elements` 个位置逐通道累加，加入可选的 float 偏置后按浮点界限裁剪。掩码小于 0 或不小于 `mask_max` 时读取 `pad_val`。处理下一个像素时每个掩码增加 `input_increment`。

**调用约束**　`restricted`。`in`、`kernel` 和 `in_mask` 均至少有 `kernel_elements` 项，元素数为正。即使位置被掩码挡住，仍须提供合法的指针条目。每个输入和权重指针分别加统一字节偏移，通道连续。`kernel_stride_0` 不承担逐核取址，权重位置由 `kernel[j]` 给出。相邻输出像素使输入地址前进 `in_stride_0 × input_increment` 字节，输出前进 `out_stride_0 × output_increment` 字节。`channel_start` 以元素计，用于索引填充值数组和偏置，二者非空时需覆盖到 `channel_start+channels`。

**特化与陷阱**　`epilogue` 和 `pad_val` 必填。工厂为同类型 float 或半精度输入输出注册 `kb=9`。精确匹配失败后会忽略 `kb` 再查，因此请求 25 也可能得到按 9 个核位置分段累加的函数。请核对返回目标，传入实际 `kernel_elements`。工作区按线程分配，跨 scalar 和 RVV 复用时至少提供 `(channel_start+channels) × sizeof(float)` 字节，按 float 对齐。标量工作区从首元素开始，RVV 另加 `channel_start`。

**查找示例**　`get_spe_dwconv_nc_function(0, typeid(float), typeid(float), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)`。

<details><summary>接口与模板参数 · get_spe_dwconv_nc_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
void spe_dwconv_nc(const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask,
                   int64_t mask_max, void *pad_val, const void **kernel, int64_t kernel_offset,
                   int64_t kernel_stride_0, void *out, int64_t out_offset, int64_t out_stride_0,
                   int64_t output_pixels, int64_t channels, int64_t kernel_elements,
                   int64_t input_increment, int64_t output_increment, int64_t channel_start,
                   void *epilogue);

// mlir::speir::spekernel
spe_dwconv_nc_function_def get_spe_dwconv_nc_function(const uint64_t march,
                                                      const std::type_info &in_type,
                                                      const std::type_info &out_type, const size_t kb,
                                                      const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_dwconv_nc_function_def = std::function<void(
    const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask, int64_t mask_max,
    void *pad_val, const void **kernel, int64_t kernel_offset, int64_t kernel_stride_0, void *out,
    int64_t out_offset, int64_t out_stride_0, int64_t output_pixels, int64_t channels,
    int64_t kernel_elements, int64_t input_increment, int64_t output_increment, int64_t channel_start,
    void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, kb, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv | `stable` | `#1281`、`#1283` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar、rvv | `stable` | `#1282`、`#1284` |

</details>

### spe_dwconv_nc_quantize_channel

[量化参数与工作区容量](#深度卷积工作区) · [25 路裁剪](#okf-013) · [49 路通道起点](#okf-014)

**nn**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`、`unverified`

> RVV 的 25、49 路 int8 特化未应用自定义裁剪上限，舍入顺序与 scalar 不同。49 路另有非零通道起点的偏置和填充问题。

**语义**　按窗口指针数组做 int8 逐通道点积和 int32 累加。scalar 先加 `MMT4D.cols_sum`，再乘 `ReQuantAndDeQuant.scale` 并加可选 float 偏置。int8 输出执行 `nearbyintf`、加零点和整数裁剪。float 输出直接存储缩放加偏置的结果，标量路径未执行浮点裁剪。

**调用约束**　`restricted`。`in`、`kernel`、`in_mask` 各提供 `kernel_elements` 项。每个指针对应连续的通道数据，输入、权重和输出使用各自的字节偏移。与 `spe_dwconv_nc` 一样，输入和输出分别按字节步长乘像素增量推进，掩码按 `input_increment` 推进。权重按指针数组定位。提供有效的填充值数组、后处理结构、逐通道缩放和列补偿。`channel_start` 以元素计。分配对齐且线程独占的 int32 工作区。

**特化与陷阱**

- int8 输出注册 `kb=9、25、49`，float 输出注册 `kb=9`，两类工厂均可能忽略未命中的 `kb` 回退到 9。传入实际窗口大小。RVV 的 25、49 特化使用固定数组，`kernel_elements` 必须等于对应 `kb`。
- RVV 的 25、49 路径按 `tls_scratch_buffer_size / sizeof(int32_t) / channels` 计算每块像素数。要求 `channels>0` 且工作区及所报字节数至少为 `channels × sizeof(int32_t)`，否则可能除零或使循环不能前进。两条路径在转整数前加零点，窄化时饱和到 int8，不能依赖自定义窄裁剪区间。
- RVV 的 49 特化按 `channel_start` 推进缩放及列补偿，填充值和偏置从所传首元素开始。跨后端优先使用 `channel_start=0`，切片时统一调整数据、填充值和各参数的基址。非零起点须额外验证。

**查找示例**　`get_spe_dwconv_nc_quantize_channel_function(0, typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)`。

**裁剪限制**　RVV 的 25 路和 49 路 int8 输出在转整数前加零点，饱和窄化不等于应用任意给定的 MinMaxClip 区间。K3 实测全 1 点积，上限为 3 时仍输出 25 和 49。点积为 1、比例为 0.5、输出零点为 1 时，scalar 得 1，RVV 得 2。49 路传 `channel_start=1`，分别用偏置和填充值区分通道，两组均得到 `[49,50,51]`，参考为 `[50,51,52]`。

<details><summary>接口与模板参数 · get_spe_dwconv_nc_quantize_channel_function</summary>

```cpp
// scalar, rvv
template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
void spe_dwconv_nc_quantize_channel(const void **in, int64_t in_offset, int64_t in_stride_0,
                                    const int64_t *in_mask, int64_t mask_max, void *pad_val,
                                    const void **kernel, int64_t kernel_offset, int64_t kernel_stride_0,
                                    void *out, int64_t out_offset, int64_t out_stride_0,
                                    int64_t output_pixels, int64_t channels, int64_t kernel_elements,
                                    int64_t input_increment, int64_t output_increment,
                                    int64_t channel_start, void *epilogue);

// mlir::speir::spekernel
spe_dwconv_nc_quantize_channel_function_def
get_spe_dwconv_nc_quantize_channel_function(const uint64_t march, const std::type_info &in_type,
                                            const std::type_info &out_type, const size_t kb,
                                            const size_t epilogue_type);

// 工厂返回的可调用类型
using spe_dwconv_nc_quantize_channel_function_def = std::function<void(
    const void **in, int64_t in_offset, int64_t in_stride_0, const int64_t *in_mask, int64_t mask_max,
    void *pad_val, const void **kernel, int64_t kernel_offset, int64_t kernel_stride_0, void *out,
    int64_t out_offset, int64_t out_stride_0, int64_t output_pixels, int64_t channels,
    int64_t kernel_elements, int64_t input_increment, int64_t output_increment, int64_t channel_start,
    void *epilogue)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, kb, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar、rvv | `stable` | `#1285`、`#1289` |
| `typeid(int8_t), typeid(int8_t), 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#1286` |
| `typeid(int8_t), typeid(int8_t), 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#1287` |
| `typeid(int8_t), typeid(float), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar、rvv | `stable` | `#1288`、`#1292` |
| `typeid(int8_t), typeid(int8_t), 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `unverified` | `#1290` |
| `typeid(int8_t), typeid(int8_t), 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | rvv | `unverified` | `#1291` |

</details>

## 深度卷积工作区

在[后处理参数](INDEX.md#后处理)中填写 `tls_scratch_buffer` 的地址、`tls_scratch_buffer_size` 的实际字节数以及所需的裁剪和零点字段。

设 `C=channels`，`S=channel_start` 以元素计，`K=kernel_elements`。以下的 pad 指 `pad_val`，须事先按输入类型逐项填好。

| 入口 | 每线程临时区 | 另备输入和参数 |
| --- | --- | --- |
| [`spe_dwconv_nc`](#spe_dwconv_nc) | FP16 和 float 均建议 `S+C` 个 float，`4*(S+C)` 字节 | pad 和可选 float 偏置各覆盖 `S+C` 项 |
| [`spe_dwconv_nc_quantize_channel`](#spe_dwconv_nc_quantize_channel) | int8 或 float 输出均按至少 C 个 int32_t 分配，`4*C` 字节 | int8 pad、逐通道比例、列补偿和可选偏置各覆盖 `S+C` 项，见下方起点限制 |
| [`spe_dwconv2d_nc`](#spe_dwconv2d_nc) | 保守上界为 `ow*cin` 个 float，`4*ow*cin` 字节 | 预填充的输入平面，无窗口指针表。偏置和逐通道参数按起点另算 |

- 两种窗口式深度卷积各备 K 个输入指针、K 个权重指针和 K 个 int64_t 掩码。输入、输出每像素分别推进 `stride_0*increment` 字节，像素内通道连续。
- 浮点窗口深度卷积的 [scalar](../../src/scalar/spe_dwconv_nc.cc#L34) 从第 0 槽开始，[RVV](../../src/rvv/spe_dwconv_nc_f16_k9.cc#L41) 另加 S。量化版本从第 0 槽开始。[RVV 的 25 路](../../src/rvv/spe_dwconv_nc_quantize_channel.cc#L389)和[49 路](../../src/rvv/spe_dwconv_nc_quantize_channel.cc#L619)用 `size/4/C` 整除得到每批像素数。C 必须为正，少于一组会使步长为零。C=13 时 52 字节一组，208 字节四组。按实际分配如实填写。两条路径要求 K 等于实际特化核数，均有已知数值问题。49 路的 pad 和偏置从首项读，比例和列补偿加 S。跨后端建议 S=0 并统一移动各数组基址。
- 二维深度卷积要求 `iw>=kw`，`ow=floor((iw-kw)/stride_w)+1`。[RVV 大核 FP16](../../src/rvv/spe_dwconv2d_nc.cc#L303) 在列间按一个向量通道块的 float 数推进，分行和通道块复用。块长至多 cin，所以用整行预算。此值是选路前的建议量，不代表每个 int8 或小核实现都要用到整行。

## 直接卷积的物理容量

令 `q(x,b)=ceil(x/b)`。输入通道块数 `kc=q(k,kb)`，输出通道块数 `nc=q(n,nb)`。

[`spe_direct_conv2d`](#spe_direct_conv2d) 和 [`spe_direct_conv2d_quantize_channel`](#spe_direct_conv2d_quantize_channel) 按实际窗口预留输入平面。对膨胀 1 的连续布局，输入高宽至少为 `H=(h-1)*stride_h+kh`、`W=(m-1)*stride_w+kw`，令物理宽度块数 G 至少为 `q(W,mb)`，再核对具体实现的预读范围。特征按 `[b,H,G,kc,mb,kb]`、权重按 `[nc,kc,kh,kw,nb,kb]` 预留，分别乘对应元素字节数。另备输出、偏置和所选量化参数，参见[直接卷积程序](#fp16-直接卷积示例)。[`spe_direct_conv2d_quantize_single`](#spe_direct_conv2d_quantize_single) 的工厂缺定义，工作区和参数布局均未知。

### IME2 步幅 2 的额外预读

主库 FP16 3×3 步幅 2、块 `{16,32,8}` 的 [IME2 循环](../../src/ime2/spe_direct_conv2d_f16f16.cc#L219)每次处理 8 个输出列。尾块同样将 [a3 设为当前宽度块地址加一个块步长](../../src/ime2/inner-kernel/spe_direct_conv2d_f16f16_inner_kernel.h#L399)，再[读取下一块](../../src/ime2/micro-kernel/spe_direct_conv2d_f16f16_asm.h#L11)。该路径建议每行至少给 `G=q(m,8)+1` 个完整的 16 列块。补齐多余列和 K 尾部，按物理宽度重算行和批次步长。

以 `h=m=k=7` 为例，逻辑输入为 15×15。此时 G 为 2、kc 为 1，按 32 列分配，每行 `2*1*16*8*2=512` 字节，15 行共 7,680 字节。这个容量是按源码核算的建议量。[故障复测](#fp16-conv2d)实际用了 48 列。对[另一个 7×17 输出示例](#直卷积的空间与字节步长)，若切换到 IME2，建议按 4 块共 64 列预留，原程序的 3 块适用于所测 scalar 路径。

### IME2 量化直卷积

宽度块数还要覆盖内核主动读入的下一块。以下是预留建议，按整块初始化尾部并按实际物理布局填写步长。

- 1×N（N≥2、步幅 1、块 `{16,32,16}`）的通用滑窗内核每次最多跨 `ceil((N-1)/16)` 个后续宽度块，仅在剩余有效核宽需要下一块时才读取；每行需按 `q(m + N - 1, 16)`（不少于 `q(m, 16) + ceil((N - 1) / 16)`）块准备，每块 `kc*16*16` 字节，且支持任意非零 `out_stride[2]`（如扩张卷积跨步写回）。
- 2D 的 [7×7、步幅 2](../../src/ime2/inner-kernel/spe_direct_conv2d_quantize_channel_x8x8_inner_kernel.h#L1969) 和 [8 列块、slide_h=2](../../src/ime2/inner-kernel/spe_direct_conv2d_quantize_channel_x8x8_inner_kernel.h#L1396) 都有跨块读取，分别见[加载 a3](../../src/ime2/micro-kernel/spe_direct_conv2d_quantize_channel_x8x8_asm.h#L1094)和[加载 a2](../../src/ime2/micro-kernel/spe_direct_conv2d_quantize_channel_x8x8_asm.h#L785)。每行建议保留 `max(q(W,mb),q(m,8)+1)` 块，mb 分别为 16 和 8。另核对[注册组合及尺寸限制](#spe_direct_conv2d_quantize_channel)。
- 逐列比例、补偿和启用的偏置按完整输出通道块准备，起点为 0 且紧排时每数组 `nc*nb` 项。例如 7×7 会[加载整向量比例](../../src/ime2/inner-kernel/spe_direct_conv2d_quantize_channel_x8x8_inner_kernel.h#L1992)，不能只按最后一块的有效列数准备。

## 直卷积的空间与字节步长

一个样本，3×3 核，步幅为 2，无填充，扩张率为 1。期望输出高 7、宽 17、通道数 33。最后一个窗口左上角在输入的 `(12,32)`，右下角为 `(14,34)`。因此输入至少要有 `(7−1)×2+3 = 15` 行、`(17−1)×2+3 = 35` 列。输入通道数为 9。这张表只对应程序选择的 scalar 路径。若改用 IME2，先核对[额外预读](#ime2-步幅-2-的额外预读)，调整物理宽度、容量和步长。

| 缓冲区 | 物理形状，省略单批次维 | 传给函数的字节步长 |
| --- | --- | --- |
| FP16 特征 | `[15,3,2,16,8]` | `[23040,1536,512,256]` |
| FP16 权重 | `[2,2,3,3,32,8]` | `[9216,4608,1536,512]` |
| FP16 输出 | `[7,17,33]` | `[7854,1122,66]` |
| float 偏置 | `[2,32]` | `bias_stride_0 = 128` |

用 `sizeof` 从各层数组推导字节步长。特征和权重分块后，未填充的尾部为零。参考路径直接使用逻辑坐标计算整数点积，不读取打包数据。每项绝对值至多为 6，每个点积有 81 项，加偏置后绝对值至多为 490。这些整数可用 FP16 精确表示，因此本例可以逐值精确比较。换成任意浮点输入后需另设误差标准。

### FP16 直接卷积示例

[FP16 直接卷积](#spe_direct_conv2d)的步幅、尾块与裁剪 · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <algorithm>
#include <array>
#include <cstdint>

int main() {
    using namespace mlir::speir::spekernel;
    using T = _spe_fp16_;

    // One batch. M, N and K all end in a partial tile.
    constexpr int H = 7, M = 17, N = 33, K = 9;
    constexpr int MB = 16, NB = 32, KB = 8;
    constexpr int S = 2, R = 3;
    constexpr int IH = (H - 1) * S + R, IW = (M - 1) * S + R;
    constexpr int KC = (K + KB - 1) / KB, NC = (N + NB - 1) / NB;
    constexpr int WC = (IW + MB - 1) / MB;

    auto conv = get_spe_direct_conv2d_function(0, typeid(T), typeid(T), typeid(T), { MB, NB, KB }, 1, { R, R },
                                               { S, S }, { 1, 1 }, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    if (!conv) {
        return 1;
    }

    // Generate logical HWC and OHWI data. Pack the valid entries, leaving all tails zero.
    auto pixel = [](int y, int x, int k) {
        return (5 * y + 2 * x + k) % 7 - 3;
    };
    auto tap = [](int n, int dy, int dx, int k) {
        return (n + 3 * dy + dx + k) % 5 - 2;
    };

    static T feature[IH][WC][KC][MB][KB];
    static T weight[NC][KC][R][R][NB][KB];
    static T out[H][M][N];
    float    bias[NC * NB]{};
    for (int y = 0; y < IH; ++y) {
        for (int x = 0; x < IW; ++x) {
            for (int k = 0; k < K; ++k) {
                feature[y][x / MB][k / KB][x % MB][k % KB] = T(pixel(y, x, k));
            }
        }
    }

    for (int n = 0; n < N; ++n) {
        bias[n] = float(n % 9 - 4);
        for (int dy = 0; dy < R; ++dy) {
            for (int dx = 0; dx < R; ++dx) {
                for (int k = 0; k < K; ++k) {
                    weight[n / NB][k / KB][dy][dx][n % NB][k % KB] = T(tap(n, dy, dx, k));
                }
            }
        }
    }

    // Physical strides are bytes. The factory's S above is measured in pixels.
    const std::array<int64_t, 4> fs{ sizeof(feature), sizeof(feature[0]), sizeof(feature[0][0]),
                                     sizeof(feature[0][0][0]) };
    const std::array<int64_t, 4> ws{ sizeof(weight[0]), sizeof(weight[0][0]), sizeof(weight[0][0][0]),
                                     sizeof(weight[0][0][0][0]) };
    const std::array<int64_t, 3> os{ sizeof(out), sizeof(out[0]), sizeof(out[0][0]) };

    spe_epilogue_params_t<float> ep{};
    ep.parameters.AddBias.bias           = bias;
    ep.parameters.AddBias.bias_stride_0  = NB * sizeof(float);
    ep.parameters.MinMaxClip.f_min_value = -12;
    ep.parameters.MinMaxClip.f_max_value = 12;
    conv(feature, 0, fs, weight, 0, ws, out, 0, os, 1, H, M, N, K, 0, 0, &ep);

    // Independent, unpacked integer convolution. All partial sums fit exactly in FP16.
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < M; ++x) {
            for (int n = 0; n < N; ++n) {
                int sum = 0;
                for (int dy = 0; dy < R; ++dy) {
                    for (int dx = 0; dx < R; ++dx) {
                        for (int k = 0; k < K; ++k) {
                            sum += pixel(y * S + dy, x * S + dx, k) * tap(n, dy, dx, k);
                        }
                    }
                }
                if (float(out[y][x][n]) != std::clamp(sum + bias[n], -12.0f, 12.0f)) {
                    return 2;
                }
            }
        }
    }
    return 0;
}
```

## 验证范围

[FP16 直接卷积示例](#fp16-直接卷积示例)在[七套成功构建](INDEX.md#布局与调用示例)中以 scalar 路径逐项核对了 7×17×33 个输出。切换到 IME2 需重新计算[物理宽度与预读范围](#ime2-步幅-2-的额外预读)。A100 的独立对照和原单测的输入问题见[步幅 2 复测](#fp16-conv2d)。

## 已知问题与复现

### OKF-011

**量化直卷积的 FP16 输出跨块覆盖。** [逐通道量化直卷积](#spe_direct_conv2d_quantize_channel)的 scalar 键 1205、IME1 键 1227 均受影响。选 8×16×8 特化、3×3 核、步幅 1，输入和权重为零、比例为 1、偏置从 1 递增至 N。N=17、32 时第二块从第 9 个元素开始覆盖。避开跨块输出，N=16 仅在此对照中通过。步幅 2 的浮点卷积另见 [FP16-Conv2D](#fp16-conv2d)。

### OKF-012

**scalar DWConv2D 存在自初始化告警。** [DWConv2D](#spe_dwconv2d_nc) 的键 1233–1257 均有 [`co` 自初始化](../../src/scalar/spe_dwconv2d_nc.cc#L81)告警。输出空间 2×3、3 个输入通道，倍率 1 和 2，每个实例共 54 个输出及保护区在 Release 下通过。保留源码风险。更换编译器或优化选项时，用非零偏移和独立参考复测。

### OKF-013

**RVV 25 路量化深度卷积的裁剪和舍入有偏差。** [量化深度卷积](#spe_dwconv_nc_quantize_channel)键 1290 的全 1 点积设上限 3 仍得 25。点积 1、比例 0.5、输出零点 1 时 scalar 得 1，RVV 得 2。需要窄裁剪或与 scalar 一致的舍入时用已验证的 scalar 实现。另核对[工作区](#深度卷积工作区)。

### OKF-014

**RVV 49 路量化深度卷积还受通道起点影响。** [量化深度卷积](#spe_dwconv_nc_quantize_channel)键 1291 同样未应用上限 3，舍入与 scalar 不同。通道起点为 1 时，递增偏置和填充值两组均得 `[49,50,51]`，期望 `[50,51,52]`。只将起点改为 0 仍有裁剪和舍入差异。上述场景选已核实的 scalar 路径。

### OKF-015

**单比例量化直卷积缺少工厂符号。** [七套库](INDEX.md#构建代号)中引用[单比例量化直卷积](#spe_direct_conv2d_quantize_single)的 `get_spe_direct_conv2d_quantize_single_function` 地址均链接失败。该工厂无登记编号，也没有运行结果。避免引用此工厂。确认精度、比例和后处理兼容后，再独立验证[逐通道入口](#spe_direct_conv2d_quantize_channel)。

### FP16-Conv2D

**步幅 2 的直卷积单测少分配了输入。** K3 A100 的[项目回归](INDEX.md#项目回归)有 13 次失败。对照键 1185（scalar）和 1188（IME2）时，两个函数共用[同一份测试缓冲区](../../tests/unit-tests/ime2/test_direct_conv2d_f16f16.cc#L74)。两者都可能读到未分配的数据，直接比较输出无法判断是哪条计算路径有误。

**定位**　以 `B=1,H=7,M=7,N=32,K=7` 为例，H、M 是输出高宽。3×3 核、步幅 2、扩张率 1、无填充时，[IME2 行起点](../../src/ime2/spe_direct_conv2d_f16f16.cc#L259)为 `2*h_index`。最后一个窗口读取第 12 至 14 行（从 0 起），原测试的 `H+2` 只有 9 行。宽度同理，测试中的 `M=32` 需要 65 列，原计算 `(ceil(M/16)+1)*16` 只有 48 列。

**更正测试与验收**　先算逻辑输入高宽 `(H-1)*2+3`、`(M-1)*2+3`，再按[分块布局](#spe_direct_conv2d)准备完整宽度块和 K 尾块，同时更新行、批次的字节步长。IME2 在步幅 2 的尾部也会读下一宽度块，按[预读范围](#ime2-步幅-2-的额外预读)给每行至少 `ceil(M/8)+1` 块。M=7 时仅按 15 列取整得到一块，无法覆盖这次读取。独立对照用 15 行、物理行宽 48、7 个输入通道，在五套交叉库分别开关偏置，两后端每例 7×7×32 个输出（1,568 个）均与参考一致，末尾 128 个保护元素未变。诊断副本补足容量后每套 32 个对应单测均通过。

另一个带尾块的 [scalar 示例](#fp16-直接卷积示例)核对 7×17×33 个输出。在 A100 上复跑已补足输入的测试副本时，可用以下命令。

```sh

./spine_test_ime2 --gtest_filter='*Ime2DirectConv2d_f16f16f16_m16n32_slide1_k3x3_s2x2*'
```
