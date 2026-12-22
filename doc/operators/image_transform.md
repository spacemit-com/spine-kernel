# 图像展开与还原

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[图像展开容量](#图像展开容量) · [窗口顺序](#im2col-的窗口顺序) · [Im2Col 切片](#im2col-切片) · [完整示例](#im2col-切片示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_col2im_nwc](#spe_col2im_nwc) · [spe_im2col](#spe_im2col) · [spe_im2col_pack_2d](#spe_im2col_pack_2d) · [spe_im2col_pack_2d_v2](#spe_im2col_pack_2d_v2) · [spe_patch_embedding_pack_3d](#spe_patch_embedding_pack_3d) · [spe_patch_embedding_pack_3d_v2](#spe_patch_embedding_pack_3d_v2)

### spe_col2im_nwc

**cv**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`

> 量化 rank 2 的特定组合在 march 为 0 时仍可能选 RVV。

**语义**　按输出空间位置收集重叠窗口的贡献，每个通道单独累加。每个空间轴的有效窗口长为 `D=(kernel-1)*dilation+1`，输入窗口位置数为 `floor((output+pad_begin+pad_end-D)/stride)+1`。对输出坐标 `x`，遍历满足 `u*stride+t=x+pad_begin`、`0<=t<D` 的有效窗口索引 `u` 与窗口内下标 `t`，二维按两个轴的组合取值。scalar 对重叠贡献用 float 累加。若窗口与步长正好相等可直接取单项。

**调用约束**　`restricted`。秩为 1 或 2，`pad` 按左右或上、左、下、右排列。步幅及膨胀按空间坐标计，必须为正。`data_col_raw` 按窗口位置、**有效窗口内位置**、`group_channels` 紧排。膨胀大于 1 时按包含空隙的窗口宽度寻址，不能直接复用只含实际采样点的列缓冲区。`output_start` 是全局空间起点，`data_im_raw` 须指向本次写入起点，每个位置前进 `output_channels` 个元素，只写当前组。缓冲区分离，`rank_cur` 不替代模板秩。当前实现没有用 `padding_value_raw` 替换缺失贡献。

**后处理**　非空 `spe_epilogue_params_t<float>` 需初始化。两种整数输入路径均使用逐通道 `scale` 和可空的逐通道 `bias`，先乘后加。`int32_t→int8_t` 的 `REQUANT` 参考顺序为 `nearbyintf`、加零点、按整数上下界限幅。`int32_t→float` 的 `DEQUANT` 直接按浮点上下界限幅。float 和 `_spe_fp16_` 的同类型 scalar 路径只做可选偏置与浮点限幅，最后转为输出类型。

**特化与陷阱**　示例为 `get_spe_col2im_nwc_function(0, typeid(float), typeid(float), 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)`。scalar 在两个秩上均有上述四种组合。已编入 RVV 时，二维 `int32_t→int8_t` 加 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` 的 RVV 查表不检查 `march` 的 RVV 位。该组合即使 `march=0` 也可能选到 RVV，运行前确认设备支持。

<details><summary>接口与模板参数 · get_spe_col2im_nwc_function</summary>

```cpp
// scalar, rvv
template <typename in_dtype, typename out_dtype, size_t RANK, size_t epilogue_type>
void spe_col2im_nwc(const void *data_col_raw, int64_t group_channels, int64_t output_channels,
                    const int64_t *output_shape, const int64_t *kernel_shape, const int64_t *stride,
                    const int64_t *dilation, const int64_t *pad, int64_t rank_cur, int64_t output_start,
                    int64_t output_count, void *data_im_raw, const void *padding_value_raw,
                    void *epilogue_raw);

// mlir::speir::spekernel
spe_col2im_nwc_function_def get_spe_col2im_nwc_function(const uint64_t march,
                                                        const std::type_info &in_type,
                                                        const std::type_info &out_type,
                                                        const size_t rank, size_t epilogue_type);

// 工厂返回的可调用类型
using spe_col2im_nwc_function_def = std::function<void(
    const void *data_col_raw, int64_t group_channels, int64_t output_channels,
    const int64_t *output_shape, const int64_t *kernel_shape, const int64_t *stride,
    const int64_t *dilation, const int64_t *pad, int64_t rank_cur, int64_t output_start,
    int64_t output_count, void *data_im_raw, const void *padding_value_raw, void *epilogue_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（9 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_type, out_type, rank, epilogue_type`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(int32_t), typeid(int8_t), 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar¹、rvv | `stable` | `#817`、`#825` |
| `typeid(int32_t), typeid(float), 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar | `stable` | `#818` |
| `typeid(float), typeid(float), 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#819` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#820` |
| `typeid(int32_t), typeid(int8_t), 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | scalar | `stable` | `#821` |
| `typeid(int32_t), typeid(float), 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | scalar | `stable` | `#822` |
| `typeid(float), typeid(float), 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#823` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | scalar | `stable` | `#824` |

¹ 此处 scalar 标的是局部登记。该键在标量库中选 scalar，在编入 RVV 的构建中即使 `march=0` 也会命中 RVV。

</details>

### spe_im2col

[展开容量](#图像展开容量) · [窗口顺序](#im2col-的窗口顺序) · [跨行切片示例](#im2col-切片示例) · [rank 0 未写回](#okf-007)

**cv**　直调 `scalar、rvv`　工厂 `rvv → scalar`　`stable`、`unverified`

> rank 为 0 时不能依赖查表结果执行展开。

**语义**　把单个样本的连续空间窗口展开为 `[output_count, product(kernel_shape)*group_channels]`。对第 `t` 行，先将 `output_start+t` 按 `output_shape` 展开为输出空间坐标 `o`，每轴输入坐标为 `o*stride + kernel_index*dilation - pad_begin`。遍历顺序为窗口深度、高、宽，再到组内通道。空间越界时把整组通道写成 `padding_value_raw` 指向的值。

**调用约束**　`contiguous`。空间秩 1、2、3 对应 WC、HWC、DHWC，通道最内层。`input_shape`、`output_shape`、`kernel_shape`、`stride` 和 `dilation` 只含空间轴，步幅和膨胀单位为坐标。`pad` 前半部分给每轴起始填充，末端填充影响输出形状。输入指针先定位到组的首通道，相邻像素间隔为 `input_channels` 个元素。`0<group_channels<=input_channels`。输出从给定指针开始顺序写入，不再加 `output_start`。保持输入、输出分离，按元素对齐，始终提供非空等宽填充值。

**特化与陷阱**　`get_spe_im2col_function(0, 1, 2)` 选择单字节二维展开。scalar 和 RVV 都登记了 1、2、4 字节。`dilation_w=1` 且通道不分组时可批量复制横向连续区段。两张表还登记了 rank 0，但实现没有处理该秩的计算分支，标为 `unverified`。在 K3 上，6 个 rank 0 组合即使给足二维形状与填充缓冲区，传 `rank_cur=0` 或 `2` 都保留 48 个输出哨兵。rank 2 对照逐项正确。

<details><summary>接口与模板参数 · get_spe_im2col_function</summary>

```cpp
// scalar, rvv
template <size_t element_bytes, size_t RANK>
void spe_im2col(const void *data_im_raw, int64_t group_channels, int64_t input_channels,
                const int64_t *input_shape, const int64_t *output_shape, const int64_t *kernel_shape,
                const int64_t *stride, const int64_t *dilation, const int64_t *pad, int64_t rank_cur,
                int64_t output_start, int64_t output_count, void *data_col_raw,
                const void *padding_value_raw);

// mlir::speir::spekernel
spe_im2col_function_def get_spe_im2col_function(const uint64_t march, const size_t element_bytes,
                                                const size_t rank);

// 工厂返回的可调用类型
using spe_im2col_function_def = std::function<void(
    const void *data_im_raw, int64_t group_channels, int64_t input_channels, const int64_t *input_shape,
    const int64_t *output_shape, const int64_t *kernel_shape, const int64_t *stride,
    const int64_t *dilation, const int64_t *pad, int64_t rank_cur, int64_t output_start,
    int64_t output_count, void *data_col_raw, const void *padding_value_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（24 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `element_bytes, rank`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1, 0` | scalar、rvv | `unverified` | `#826`、`#838` |
| `1, 1` | scalar、rvv | `stable` | `#827`、`#839` |
| `1, 2` | scalar、rvv | `stable` | `#828`、`#840` |
| `1, 3` | scalar、rvv | `stable` | `#829`、`#841` |
| `2, 0` | scalar、rvv | `unverified` | `#830`、`#842` |
| `2, 1` | scalar、rvv | `stable` | `#831`、`#843` |
| `2, 2` | scalar、rvv | `stable` | `#832`、`#844` |
| `2, 3` | scalar、rvv | `stable` | `#833`、`#845` |
| `4, 0` | scalar、rvv | `unverified` | `#834`、`#846` |
| `4, 1` | scalar、rvv | `stable` | `#835`、`#847` |
| `4, 2` | scalar、rvv | `stable` | `#836`、`#848` |
| `4, 3` | scalar、rvv | `stable` | `#837`、`#849` |

</details>

### spe_im2col_pack_2d

**cv**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　把 HWC 窗口直接写成 `[ceil(output_count/mb),ceil(K/kb),mb,kb]`，无需中间列矩阵。设元素宽度为 `B`，`C=in_stride[1]/B`，`K=kernel_h*kernel_w*C`。第 `m` 个局部位置对应全局输出位置 `output_start+m`，沿宽度优先展开。第 `k` 列按 `(kh,kw,channel)` 解码，读取 `(oh*stride_h+kh*dilation_h-pad_top, ow*stride_w+kw*dilation_w-pad_left, channel)`。空间越界、M 尾行和 K 尾列都写入填充值。

**调用约束**　`restricted`。`input_shape`、`output_shape` 均是空间高宽。输入步长为行距和整像素字节数，像素内部通道连续且像素间无额外间隙。输出步长为相邻 M 块和 K 块的字节距离。跨后端按块紧排，偏移与步长保持元素对齐。输入输出分离，`pad_raw` 指向一个可读输出元素。填充参数的顺序是左、右、上、下，均非负。每轴先求 `D=(kernel-1)*dilation+1`，填充后长度小于 `D` 时输出长度为 0，否则为 `floor((padded-D)/stride)+1`。切片须在输出空间内，输出地址已指向本次起点。

**工厂键**　`get_spe_im2col_pack_2d_function(0, 1, 1, 16, 16, {3, 3}, {2, 2}, {1, 1})` 可查到单字节 3×3 窗口。下列键在 V1、V2 工厂中均按输入输出等宽、膨胀 1×1 匹配。scalar 支持表中各行，额外候选受编译及架构位限制。

| 字节数 | M×K 块 | 窗口 | 步幅 | 额外候选 |
| --- | --- | --- | --- | --- |
| 1 | 8×8 | 3×4、6×6、7×8 | 2×2 | RVV |
| 1 | 16×16 | 3×3、3×4、6×8、7×8 | 2×2 | IME2，`vector_info=128` |
| 1 | 32×16 | 3×4、6×8、7×8 | 2×2 | IME2，`vector_info=128` |
| 2 | 16×8 | 3×3、3×4 | 2×2 | 仅 3×3 有 IME2，`vector_info=128` |
| 2 | 8×8 | 3×4 | 2×2 | 无 |
| 4 | 16×8 | 8×8、16×16 | 等于窗口 | RVV |

**特化与陷阱**　表中几何键不检查运行时通道数和切片。V1 的 IME2 单字节 3×4、6×8、7×8 无填充路径按 4 通道处理，使用完整输出行和整 M 块。RVV 单字节 7×8 在 256 位向量、无填充时按整行计算起始和行数，也应限定为 4 通道和整行区间。任意起点、部分行或尾块优先使用 V2 或已核实的 scalar 路径。V1 的 RVV 四字节工厂指向专用实现，不能据此推定同名模板直调可链接。

<details><summary>接口与模板参数 · get_spe_im2col_pack_2d_function</summary>

```cpp
// scalar, rvv, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb, size_t kernel_h,
          size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w>
void spe_im2col_pack_2d(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                        int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                        const int64_t *input_shape, const int64_t *output_shape, int64_t pad_left,
                        int64_t pad_right, int64_t pad_top, int64_t pad_bottom, int64_t output_start,
                        int64_t output_count, void *pad_raw);

// mlir::speir::spekernel
spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function(
    const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes,
    const size_t mb, const size_t kb, const std::array<int, 2> expand_kernel_shape,
    const std::array<int, 2> format_strides, const std::array<int, 2> format_dilations);

// 工厂返回的可调用类型
using spe_im2col_pack_2d_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const int64_t *input_shape, const int64_t *output_shape,
    int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, int64_t output_start,
    int64_t output_count, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（28 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, kb, expand_kernel_shape, format_strides, format_dilations`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(float), sizeof(float), 16, 8, {8, 8}, {8, 8}, {1, 1}` | scalar、rvv (patch) | `stable` | `#850`、`#865` |
| `sizeof(float), sizeof(float), 16, 8, {16, 16}, {16, 16}, {1, 1}` | scalar、rvv (patch) | `stable` | `#851`、`#866` |
| `sizeof(int8_t), sizeof(int8_t), 32, 16, {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#852`、`#870` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#853`、`#871` |
| `sizeof(int8_t), sizeof(int8_t), 32, 16, {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#854`、`#872` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#855`、`#873` |
| `sizeof(int8_t), sizeof(int8_t), 32, 16, {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#856`、`#874` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#857`、`#876` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#858`、`#875` |
| `sizeof(int8_t), sizeof(int8_t), 8, 8, {7, 8}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#859`、`#869` |
| `sizeof(int8_t), sizeof(int8_t), 8, 8, {6, 6}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#860`、`#868` |
| `sizeof(int8_t), sizeof(int8_t), 8, 8, {3, 4}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#861`、`#867` |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#862`、`#877` |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#863` |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 8, 8, {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#864` |

patch 表示公共工厂为这两个键选择了专用的 RVV 补丁提取函数。

</details>

### spe_im2col_pack_2d_v2

**cv**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　沿用 V1 的空间到 M、K 坐标映射与上表几何键，按输出视图的逻辑块内位置写入。`in_size` 与 `out_size` 都是两维空间尺寸，输出的物理网格需要根据 `output_count`、通道数、窗口和块形状单独计算。

**调用约束**　`restricted`。模板工厂的输入可写成元素类型或稠密输入视图，直接入口传入视图对象。输出使用 `PackedPtr<T,Tile2D<mb,kb>>`，要求块内及外层均按行序。输入和输出不重叠、等宽且各自 `pack_factor=1`。物理输入行与像素步长、输出两维块步长、工厂返回函数的基址偏移都以字节计。通道数仍由像素步长推得。提供非空等宽填充值，保证全部尾块可写。

**特化与陷阱**　`get_spe_im2col_pack_2d_function_v2<int8_t, PackedPtr<int8_t, Tile2D<16, 16>>, 3, 3, 2, 2, 1, 1>(0)` 给出与前例对应的 V2 工厂。RVV 遇到非零空间填充转入 scalar，四字节路径还检查对齐及尾块。IME2 的非 3×3 路径在像素步长不等于 4 字节或有填充时使用 scalar，完整行、完整块和剩余切片有不同执行路径。RVV 两字节、16×8 块、3×4 窗口的 V2 直调符号为兼容保留，内部转 scalar，工厂没有登记该 RVV 键。

<details><summary>接口与模板参数 · get_spe_im2col_pack_2d_function_v2</summary>

```cpp
// scalar, rvv, ime2
template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,
          int dilation_h, int dilation_w>
[[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>>
spe_im2col_pack_2d_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
                      const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
                      const std::array<int64_t, 2> &out_size, int64_t pad_left, int64_t pad_right,
                      int64_t pad_top, int64_t pad_bottom, int64_t start, int64_t count, void *pad);
template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,
          int dilation_h, int dilation_w>
inline std::enable_if_t<!is_pack_storage<in_type, out_type>>
spe_im2col_pack_2d_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
                      const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
                      const std::array<int64_t, 2> &out_size, int64_t pad_left, int64_t pad_right,
                      int64_t pad_top, int64_t pad_bottom, int64_t start, int64_t count, void *pad);

// mlir::speir::spekernel
spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(
    const uint64_t march, std::type_index layout, const std::array<int, 2> &kernel_shape,
    const std::array<int, 2> &strides, const std::array<int, 2> &dilations);
template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,
          int dilation_h, int dilation_w>
spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t march);

// 工厂返回的可调用类型
using spe_im2col_pack_2d_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const int64_t *input_shape, const int64_t *output_shape,
    int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, int64_t output_start,
    int64_t output_count, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（28 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `layout, kernel_shape, strides, dilations`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {8, 8}, {8, 8}, {1, 1}` | scalar、rvv | `stable` | `#878`、`#894` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {16, 16}, {16, 16}, {1, 1}` | scalar、rvv | `stable` | `#879`、`#893` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#880`、`#898` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#881`、`#899` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#882`、`#900` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#883`、`#901` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#884`、`#902` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#885`、`#904` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#886`、`#903` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {7, 8}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#887`、`#897` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {6, 6}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#888`、`#896` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {3, 4}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#889`、`#895` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>), {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#890`、`#905` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>), {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#891` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>), {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#892` |

</details>

### spe_patch_embedding_pack_3d

**cv**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　对单张 HWC 图按行序枚举不重叠的 16×16 patch。每个 token 内按高、宽、通道展开。设 `K=16*16*C`，输出布局为 `[mc,kc,16,kb]`，`kc=ceil(K/kb)`。`mc_start` 和 `mc_count` 按 **16 个 token 的块数** 计，输入从全局 token `16*mc_start` 开始，输出从当前基址的第 0 个块写起。有效 token 上限还受 `token_total` 和实际网格共同限制，剩余位置填充。

**调用约束**　`restricted`。`input_shape={H,W,C}`，`output_shape` 为全局四维块形状。使用能容纳完整窗口的输入。三个输入步长、四个输出步长、偏移都用字节。输出块内连续，末两维步长为 `{kb*B,B}`。输入、输出独立且满足元素对齐，填充值指针非空。处理分片时，若写回全局缓冲区，须自行把 `out_offset` 推进到目标块。

**特化与陷阱**　`get_spe_patch_embedding_pack_3d_function(0, 2, 2, 16, 8, {16, 16}, {16, 16}, {1, 1}, {0, 0, 0, 0})` 对应两字节输入输出。单字节组合改用 16×16 块。仅注册无空间填充、膨胀 1、步幅 16。IME2 的专用路径面向 640×640×4、1600 个 token、100 个 M 块且通道与像素紧排的合法分片。其他尺寸会进入该后端的通用实现。

<details><summary>接口与模板参数 · get_spe_patch_embedding_pack_3d_function</summary>

```cpp
// scalar, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, size_t kernel_h,
          size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w>
void spe_patch_embedding_pack_3d(void *in, int64_t in_offset, const std::array<int64_t, 3> &in_stride,
                                 void *out, int64_t out_offset,
                                 const std::array<int64_t, 4> &out_stride, const int64_t *input_shape,
                                 const int64_t *output_shape, int64_t mc_start, int64_t mc_count,
                                 int64_t token_total, void *pad_raw);

// mlir::speir::spekernel
spe_patch_embedding_pack_3d_function_def get_spe_patch_embedding_pack_3d_function(
    const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes,
    const size_t mb, const size_t nb, const std::array<int, 2> expand_kernel_shape,
    const std::array<int, 2> format_strides, const std::array<int, 2> format_dilations,
    const std::array<int, 4> expand_pad);

// 工厂返回的可调用类型
using spe_patch_embedding_pack_3d_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 3> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 4> &out_stride, const int64_t *input_shape, const int64_t *output_shape,
    int64_t mc_start, int64_t mc_count, int64_t token_total, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, nb, expand_kernel_shape, format_strides, format_dilations, expand_pad`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, {16, 16}, {16, 16}, {1, 1}, {0, 0, 0, 0}` | scalar、ime2 | `stable` | `#906`、`#908` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {16, 16}, {16, 16}, {1, 1}, {0, 0, 0, 0}` | scalar、ime2 | `stable` | `#907`、`#909` |

</details>

### spe_patch_embedding_pack_3d_v2

**cv**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　由 `token_offsets` 逐个指定 16×16×4 patch 的起点，支持改变 token 顺序。第 `t` 项是相对 `in+in_offset` 的无符号 32 位**字节偏移**。展开时再加窗口行、列、通道的字节位移。`token_count` 以 token 计。输出为 `[ceil(token_count/16),128,16,8]`，最后一个 M 块的无效 token 用填充值补齐。

**调用约束**　`restricted`。本入口没有输入边界形状参数，调用者须保证每个起点起的完整 16×16×4 区域可读。输入、偏移表、输出和非空填充值分离，偏移表首地址按 4 字节对齐且至少有 `token_count` 项。scalar 可以按字节步长读取间隔存储的偏移。IME2 完整块及 4、8 个 token 的专用尾部分支按紧排读取。跨后端使用 `token_offsets_stride={4}`、`in_stride={行距,8,2}` 和 `out_stride={32768,256,16,2}`，数据地址与步长保持两字节对齐。

**特化与陷阱**　`get_spe_patch_embedding_pack_3d_v2_function(0, 2, 2, 16, 8, 4, {16, 16}, {1, 1})` 是当前唯一几何与宽度组合。该入口保留原始指针和偏移表 ABI，在普通头文件中声明。`token_offsets_offset` 是偏移表自身的起始字节偏移，不能与表项中的图像相对偏移混用。

<details><summary>接口与模板参数 · get_spe_patch_embedding_pack_3d_v2_function</summary>

```cpp
// scalar, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb, size_t channels,
          size_t kernel_h, size_t kernel_w, size_t dilation_h, size_t dilation_w>
void spe_patch_embedding_pack_3d_v2(void *in, int64_t in_offset,
                                    const std::array<int64_t, 3> &in_stride, void *token_offsets,
                                    int64_t token_offsets_offset,
                                    const std::array<int64_t, 1> &token_offsets_stride, void *out,
                                    int64_t out_offset, const std::array<int64_t, 4> &out_stride,
                                    int64_t token_count, void *pad_raw);

// mlir::speir::spekernel
spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(
    const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes,
    const size_t mb, const size_t kb, const size_t channels, const std::array<int, 2> kernel_shape,
    const std::array<int, 2> dilations);

// 工厂返回的可调用类型
using spe_patch_embedding_pack_3d_v2_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 3> &in_stride, void *token_offsets,
    int64_t token_offsets_offset, const std::array<int64_t, 1> &token_offsets_stride, void *out,
    int64_t out_offset, const std::array<int64_t, 4> &out_stride, int64_t token_count, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, kb, channels, kernel_shape, dilations`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 4, {16, 16}, {1, 1}` | scalar、ime2 | `stable` | `#910`、`#911` |

</details>

## 图像展开容量

`B=sizeof(T)` 表示一个存储元素的字节数，`q(x,b)=ceil(x/b)`。偏移、对齐与并发占用见[工作区容量](INDEX.md#工作区容量)。

- [`spe_im2col`](#spe_im2col) 的列矩阵是连续输出。空间秩 1、2、3 下，`M=output_count`，`K=product(kernel_shape)*group_channels`，需要 `M*K*B` 字节，另备[一个等宽填充值](../../src/scalar/spe_im2col.cc#L25)。输入从组首通道开始，相邻像素相距 input_channels 个元素。output_start 选窗口，输出从给定地址写起。[实例](#im2col-切片示例)从第 2 号窗口取 3 个 2×2 单通道窗口，列矩阵占 12 字节。rank 0 路径未写结果。
- [`spe_im2col_pack_2d`](#spe_im2col_pack_2d)、[`spe_im2col_pack_2d_v2`](#spe_im2col_pack_2d_v2) [直接写块](../../src/scalar/spe_im2col_pack.cc#L52)。像素紧排，`C=in_stride[1]/B`，`K=kh*kw*C`，输出为 `q(M,mb)*q(K,kb)*mb*kb*B` 字节，另备一个等宽填充值。无需再分配稠密列矩阵。例取单字节 9×9×4 输入、3×3 窗口、步幅 2、膨胀 1、无填充，输出空间 4×4。全图 `M=16,K=36`，普通展开用 576 字节，16×16 块用 768 字节。专用后端的整行和整块条件仍须另外核对。
- [`spe_col2im_nwc`](#spe_col2im_nwc) 把列矩阵当作输入。每轴按有效窗口 `D=(kernel-1)*dilation+1`，位置数 `L=floor((output+pad_begin+pad_end-D)/stride)+1`，各轴 L 须为正。完整列输入计 `product(L)*product(D)*group_channels` 个元素，膨胀留下的空隙也占空间。输出指针定位到当前组的起始像素，连续 count 个像素需覆盖 `(count-1)*output_channels+group_channels` 个输出元素。
- [`spe_patch_embedding_pack_3d`](#spe_patch_embedding_pack_3d) 的分片从当前地址写 `mc_count*q(16*16*C,kb)*16*kb*B` 字节，mc_count 计块。[`spe_patch_embedding_pack_3d_v2`](#spe_patch_embedding_pack_3d_v2) 计 token，紧排输出为 `q(token_count,16)*32768` 字节，另备 token_count 个 uint32_t 相对字节偏移。每个起点都要能读完 16×16×4 的双字节数据。两者都备一个等宽填充值。

## Im2Col 的窗口顺序

用 [`spe_im2col`](#spe_im2col) 做二维展开。输入为 3×3×1，窗口 2×2，步幅和膨胀均为 1，无填充。输出空间为 2×2，按行扫描四个位置，每个窗口写一行。

```text
HWC 输入       窗口左上角     展开矩阵的行
1  2  3          (0,0)         1  2  4  5
4  5  6          (0,1)         2  3  5  6
7  8  9          (1,0)         4  5  7  8
                 (1,1)         5  6  8  9
```

若只传 `output_start=1, output_count=2`，从给定输出指针开始连续写入 `[2,3,5,6,4,5,7,8]`。多通道时先写完一个采样点的组内通道，再移动到下一个采样点。

## Im2Col 切片

输入为单通道，左边和上边各补一个零。窗口为 2×2，输出空间大小为 2×3。下图按行编号，从零开始。

```text
补零后的图像        窗口编号        output_start=2, output_count=3
0  0  0  0         0  1  2        2 → [0,0,2,3] · [1,2,3,4] = 18
0  1  2  3         3  4  5        3 → [0,1,0,4] · [1,2,3,4] = 18
0  4  5  6                        4 → [1,2,4,5] · [1,2,3,4] = 37
```

`output_start` 指定从哪个窗口开始读取。三行结果从传入的输出地址连续写入，调用方无需为前两个窗口预留空行。点积由示例另行计算，用来检查展开后的元素次序。

### Im2Col 切片示例

[二维展开](#spe_im2col)的跨行切片与点积 · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <cstdint>

int main() {
    using namespace mlir::speir::spekernel;
    auto unfold = get_spe_im2col_function(0, sizeof(int8_t), 2);
    if (!unfold) {
        return 1;
    }

    // A single-channel 2x3 image. Pad one row above and one column on the left.
    const int8_t  image[] = { 1, 2, 3, 4, 5, 6 }, zero = 0;
    const int64_t shape[] = { 2, 3 }, kernel[] = { 2, 2 }, pad[] = { 1, 1, 0, 0 };
    const int64_t stride[] = { 1, 1 }, dilation[] = { 1, 1 };
    int8_t        rows[3][4]{};

    // output_start=2 selects the third window. Writes start at rows[0].
    unfold(image, 1, 1, shape, shape, kernel, stride, dilation, pad, 2, 2, 3, rows, &zero);

    const int8_t expected[3][4] = {
        {0,  0, 2, 3},
        { 0, 1, 0, 4},
        { 1, 2, 4, 5}
    };
    const int weights[] = { 1, 2, 3, 4 }, expected_dot[] = { 18, 18, 37 };
    for (int i = 0; i < 3; ++i) {
        int dot = 0;
        for (int j = 0; j < 4; ++j) {
            if (rows[i][j] != expected[i][j]) {
                return 2;
            }
            dot += rows[i][j] * weights[j];
        }
        if (dot != expected_dot[i]) {
            return 2;
        }
    }
    return 0;
}
```

## 验证范围

[Im2Col 切片示例](#im2col-切片示例)在七套成功构建上检查了 12 个输出及点积 `[18,18,37]`。[标量对照](TEMPLATE.md#标量对照)另测秩 1 至 3 的完整展开和切片，共 9 个键、18 例。切片包含末维膨胀率 2 和组内通道选择。

## 已知问题与复现

### OKF-007

**Im2Col 的 rank 0 实例未写输出。** [Im2Col](#spe_im2col) 的 scalar 键 826、830、834 和 RVV 键 838、842、846 覆盖 1、2、4 字节元素。用 2×3×2 输入、2×2 窗口、上左各补一格，`rank_cur` 传 0 或 2 均保留全部 48 个初值。

查找时按实际空间秩选择模板，再核对元素宽度。二维展开改用 rank 2 实例后，对照正确。
