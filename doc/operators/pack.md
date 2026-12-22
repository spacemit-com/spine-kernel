# 打包与解包

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[打包容量](#打包容量) · [Pack 和 Unpack 图解](#pack-和-unpack) · [行序示例](#spe_pack) · [列序示例](#spe_pack_v2)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_pack](#spe_pack) · [spe_pack_v2](#spe_pack_v2) · [spe_pack_dnn_32x8](#spe_pack_dnn_32x8) · [spe_pack_slide](#spe_pack_slide) · [spe_pack_slide_shuffle](#spe_pack_slide_shuffle) · [spe_pack_slide_v2](#spe_pack_slide_v2) · [spe_repack](#spe_repack) · [spe_shuffle_pack_x4](#spe_shuffle_pack_x4) · [spe_unpack](#spe_unpack)

### spe_pack

[打包容量](#打包容量) · [分块与还原图解](#pack-和-unpack)

**layout**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　把二维矩阵按块搬运，保留每个元素的位模式。注册项要求输入、输出元素等宽。`in_size={M,N}`，`mb,nb` 是逻辑行、列块长。设 `M₀=ceil(M/mb)`、`N₀=ceil(N/nb)`，紧凑输出的四维形状如下。

| `perm_inner` | `perm_outer` | `out_size` | 块内元素下标 |
| --- | --- | --- | --- |
| false | false | `{M₀,N₀,mb,nb}` | `i*nb+j` |
| true | false | `{M₀,N₀,nb,mb}` | `j*mb+i` |
| false | true | `{N₀,M₀,mb,nb}` | `i*nb+j` |
| true | true | `{N₀,M₀,nb,mb}` | `j*mb+i` |

对逻辑块 `(r,c)` 和块内坐标 `(i,j)`，复制 `in[r*mb+i,c*nb+j]`，越界位置写入 `pad_raw` 指向的值。`perm_outer` 只决定物理块坐标是 `(r,c)` 还是 `(c,r)`。某种布局能否选择还要查对应的注册键。

**调用约束**　`restricted`。偏移、输入两维步长、输出两维**块间**步长均以字节计。设元素宽度为 `B`、块大小 `T=mb*nb*B`，可移植的连续方案为 `in_stride={pitch,B}`，`pitch>=N*B`，`out_stride={out_size[1]*T,T}`。块内部连续。输入及输出首地址加偏移、行距和填充值按元素自然对齐。对 1 字节、8 列的 RVV 分段存储，保证输出首地址与块间距按 8 字节对齐。输入、输出分离，始终提供一个非空、可读的等宽填充值，即使整除也可能预先读取。无额外工作区。

**工厂选择**　下表把 `(perm_inner,perm_outer)` 写作两位，`10` 仅转置块内，`01` 仅交换外层。相同块形状后的斜线表示多个键。表中 `vector_info` 的单位为字节。RVV 与 IME2 还分别要求对应架构位及编译支持。表内没有任意异宽转换。

| 候选与条件 | 1 字节 | 2 字节 | 4 字节 |
| --- | --- | --- | --- |
| IME2，128 | 16×16 00/11，16×32 11，32×16 00 | 16×8 00，8×16 11，8×32 11，32×8 00 | 无 |
| RVV，长度字段不限 | 无 | 8×8 00 | 8×8 00 |
| RVV，另需 32 | 8×8 00/01/10/11，16×8 00，16×16 00 | 8×8 10，8×16 00，16×16 01/10 | 8×8 10，8×16 01 |
| scalar | 8×8 00/01/10/11，16×8 00，16×16 00/11，32×16 00，16×32 11 | 8×8 00/10，8×16 00/11，16×8 00/10，16×16 01/10，32×8 00，8×32 11 | 8×8 00/10，8×16 00/01/10/11，16×8 00/10，32×8 10 |

**特化与陷阱**　scalar 按给定步长寻址。处理器专用路径可能按行连续加载，不能把任意稀疏步长直接交给 V1。输出遍历由物理块数决定，尾块占用完整空间。不要仅修改 `out_size` 末两维来改变模板块形状。例外如 `get_spe_pack_function(0, 1, 2, 8, 8, false, false)` 将返回空函数。

**最小示例**　两行九列各占 12 字节，首字节跳过。第九列进入第二块，输出偏移为 8 字节。程序逐字节检查两个块及输出边界，成功返回 0。

```cpp
#include <spe_kernel_cxx_helper.h>
#include <array>
#include <cstdint>
int main() {
    using namespace mlir::speir::spekernel;
    auto pack = get_spe_pack_function(0, 1, 1, 8, 8, false, false);
    if (!pack) return 1;
    std::array<int8_t, 1 + 2 * 12> src{};
    alignas(8) std::array<int8_t, 8 + 2 * 64 + 1> dst{};
    int8_t pad = -1;
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 9; ++c)
            src[1 + 12 * r + c] = static_cast<int8_t>(10 * r + c + 1);
    pack(src.data(), 1, {12, 1}, dst.data(), 8, {128, 64},
         {2, 9}, {1, 2, 8, 8}, &pad);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 16; ++c) {
            int expected = (r < 2 && c < 9) ? 10 * r + c + 1 : pad;
            if (dst[8 + (c / 8) * 64 + r * 8 + c % 8] != expected) return 2;
        }
    return dst[7] == 0 && dst.back() == 0 ? 0 : 3;
}
```

<details><summary>接口与模板参数 · get_spe_pack_function</summary>

```cpp
// scalar, rvv, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,
          bool perm_outer>
void spe_pack(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
              int64_t out_offset, const std::array<int64_t, 2> &out_stride,
              const std::array<int64_t, 2> &in_size, const std::array<int64_t, 4> &out_size,
              void *pad_raw);

// mlir::speir::spekernel
spe_pack_function_def get_spe_pack_function(const uint64_t march, const size_t in_element_bytes,
                                            const size_t out_element_bytes, const size_t mb,
                                            const size_t nb, const bool perm_inner,
                                            const bool perm_outer);

// 工厂返回的可调用类型
using spe_pack_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
    const std::array<int64_t, 4> &out_size, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（50 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1, 1, 8, 8, true, true` | scalar、rvv (32 B) | `stable` | `#630`、`#658` |
| `1, 1, 8, 8, true, false` | scalar、rvv (32 B) | `stable` | `#631`、`#659` |
| `1, 1, 8, 8, false, false` | scalar、rvv (32 B) | `stable` | `#632`、`#660` |
| `1, 1, 8, 8, false, true` | scalar、rvv (32 B) | `stable` | `#633`、`#661` |
| `1, 1, 16, 8, false, false` | scalar、rvv (32 B) | `stable` | `#634`、`#662` |
| `1, 1, 16, 16, false, false` | scalar、rvv (32 B)、ime2 (128 B) | `stable` | `#635`、`#663`、`#672` |
| `1, 1, 16, 16, true, true` | scalar、ime2 (128 B) | `stable` | `#636`、`#673` |
| `1, 1, 32, 16, false, false` | scalar、ime2 (128 B) | `stable` | `#637`、`#675` |
| `1, 1, 16, 32, true, true` | scalar、ime2 (128 B) | `stable` | `#638`、`#674` |
| `2, 2, 8, 8, false, false` | scalar、rvv | `stable` | `#639`、`#664` |
| `2, 2, 8, 8, true, false` | scalar、rvv (32 B) | `stable` | `#640`、`#665` |
| `2, 2, 8, 16, false, false` | scalar、rvv (32 B) | `stable` | `#641`、`#666` |
| `2, 2, 16, 8, true, false` | scalar | `stable` | `#642` |
| `2, 2, 16, 16, true, false` | scalar、rvv (32 B) | `stable` | `#643`、`#668` |
| `2, 2, 16, 16, false, true` | scalar、rvv (32 B) | `stable` | `#644`、`#667` |
| `2, 2, 16, 8, false, false` | scalar、ime2 (128 B) | `stable` | `#645`、`#676` |
| `2, 2, 32, 8, false, false` | scalar、ime2 (128 B) | `stable` | `#646`、`#679` |
| `2, 2, 8, 16, true, true` | scalar、ime2 (128 B) | `stable` | `#647`、`#677` |
| `2, 2, 8, 32, true, true` | scalar、ime2 (128 B) | `stable` | `#648`、`#678` |
| `4, 4, 8, 8, false, false` | scalar、rvv | `stable` | `#649`、`#669` |
| `4, 4, 8, 8, true, false` | scalar、rvv (32 B) | `stable` | `#650`、`#670` |
| `4, 4, 8, 16, false, true` | scalar、rvv (32 B) | `stable` | `#651`、`#671` |
| `4, 4, 8, 16, false, false` | scalar | `stable` | `#652` |
| `4, 4, 8, 16, true, false` | scalar | `stable` | `#653` |
| `4, 4, 8, 16, true, true` | scalar | `stable` | `#654` |
| `4, 4, 16, 8, true, false` | scalar | `stable` | `#655` |
| `4, 4, 32, 8, true, false` | scalar | `stable` | `#656` |
| `4, 4, 16, 8, false, false` | scalar | `stable` | `#657` |

</details>

### spe_pack_v2

**layout**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　逻辑坐标与 `spe_pack` 相同，布局由视图类型给出。`Tile2D<mb,nb>` 和 `Tile2D_T<mb,nb>` 对应块内行序与列序，`RowMajor` 和 `ColMajor` 对应外层块网格的行序与列序。输出块内位置由 `inner_tile::logical_offset(i,j)` 决定，输入越界写入等宽填充值。不同同宽类型间只复制存储字节。

**模板与分派**　输入须是外层 `RowMajor`、存储块 1×1 的稠密视图。输入输出的 `pack_factor` 均为 1，元素等宽，输出可写。类型化直接调用通过 `pack_storage_views` 规范化输入输出，要求输出块可按行序或列序表示。公共命名空间直接调用 `spe_pack_v2` 使用 scalar。模板工厂 `get_spe_pack_function_v2<Src,Dst>(march)` 在 `is_dense_pack_input` 为假时返回空函数，否则以 `typeid(spe_pack_storage_t<Dst>)` 查表。手工调用 `std::type_index` 重载时直接传 `typeid(Dst)` 通常不会命中。规范化键保留元素字节数、合并后的块内维序和外层布局。

**注册范围**　按上述布局对应关系，当前 V2 的 28 个 scalar、14 个 RVV、8 个 IME2 布局键及长度条件与 `spe_pack` 表一致。仅有 RVV 位且使用单字节 8×8 双行序时，`vector_info=32` 选择 RVV，128 则回到 scalar。若没有有效候选，工厂返回空函数。

**调用约束**　`restricted`。直接入口传入已经定位的视图、两维字节步长、`in_size={M,N}` 和物理网格 `out_size={grid0,grid1}`。工厂返回的函数仍使用 V1 的裸指针、字节偏移和四维 `out_size`，适配器取前两维，块形状由类型固定。按外层物理顺序传两维块步长。填充值须在调用期间可读，大小至少为单个输出存储元素。输入、输出和填充值不要重叠。

**执行路径**　工厂选择与内核执行分两步。RVV 和 IME2 包装函数遇到非正输出网格直接返回。通常要求正输入尺寸、列连续、行距足够且输出网格紧密排列。它们检查访问到的地址、非单例维的步长和填充值是否对齐，条件不满足时转入 scalar 字节复制。RVV 的 2/4 字节 8×8 双行序另有独立步长路径。单字节 8 列的 RVV 输出需满足 8 字节存储对齐。选择了 RVV 函数地址仍可能在内部转为 scalar。

**最小示例**　将 9 行 2 列打成两个 8×8 块，块内采用列序。第二块起始于输出偏移后的第 64 字节。程序比较工厂返回值与独立的列序下标公式。

```cpp
#include <spe_kernel_cxx_helper.h>
#include <array>
#include <cstdint>
int main() {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    using Src = ConstPackedPtr<uint8_t, Tile2D<1, 1>>;
    using Dst = PackedPtr<uint8_t, Tile2D_T<8, 8>>;
    auto pack = get_spe_pack_function_v2<Src, Dst>(0);
    if (!pack) return 1;
    std::array<uint8_t, 1 + 9 * 3> src{};
    alignas(8) std::array<uint8_t, 8 + 2 * 64 + 1> dst{};
    uint8_t pad = 255;
    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < 2; ++c)
            src[1 + r * 3 + c] = static_cast<uint8_t>(r * 2 + c + 1);
    pack(src.data(), 1, {3, 1}, dst.data(), 8, {64, 64},
         {9, 2}, {2, 1, 8, 8}, &pad);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 8; ++c) {
            int expected = (r < 9 && c < 2) ? r * 2 + c + 1 : pad;
            if (dst[8 + (r / 8) * 64 + c * 8 + r % 8] != expected) return 2;
        }
    return dst[7] == 0 && dst.back() == 0 ? 0 : 3;
}
```

<details><summary>接口与模板参数 · get_spe_pack_function_v2</summary>

```cpp
// scalar, rvv, ime2
template <typename in_type, typename out_type>
[[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>>
spe_pack_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
            const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
            const std::array<int64_t, 2> &out_size, void *pad);
template <typename in_type, typename out_type>
inline std::enable_if_t<!is_pack_storage<in_type, out_type>>
spe_pack_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
            const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
            const std::array<int64_t, 2> &out_size, void *pad);

// mlir::speir::spekernel
spe_pack_function_def get_spe_pack_function_v2(const uint64_t march, std::type_index layout);
template <typename in_type, typename out_type>
spe_pack_function_def get_spe_pack_function_v2(uint64_t march);

// 工厂返回的可调用类型
using spe_pack_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
    const std::array<int64_t, 4> &out_size, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（50 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `layout`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>)` | scalar、rvv (32 B) | `stable` | `#680`、`#708` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>)` | scalar、rvv (32 B) | `stable` | `#681`、`#709` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>)` | scalar、rvv (32 B) | `stable` | `#682`、`#710` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>)` | scalar、rvv (32 B) | `stable` | `#683`、`#711` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>)` | scalar、rvv (32 B) | `stable` | `#684`、`#712` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>)` | scalar、rvv (32 B)、ime2 (128 B) | `stable` | `#685`、`#713`、`#722` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 16>, ColMajor>)` | scalar、ime2 (128 B) | `stable` | `#686`、`#723` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>)` | scalar、ime2 (128 B) | `stable` | `#687`、`#725` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 32>, ColMajor>)` | scalar、ime2 (128 B) | `stable` | `#688`、`#724` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>)` | scalar、rvv | `stable` | `#689`、`#714` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>)` | scalar、rvv (32 B) | `stable` | `#690`、`#715` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>)` | scalar、rvv (32 B) | `stable` | `#691`、`#716` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 8>>)` | scalar | `stable` | `#692` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>)` | scalar、rvv (32 B) | `stable` | `#693`、`#718` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 16>, ColMajor>)` | scalar、rvv (32 B) | `stable` | `#694`、`#717` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>)` | scalar、ime2 (128 B) | `stable` | `#695`、`#726` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>)` | scalar、ime2 (128 B) | `stable` | `#696`、`#729` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 16>, ColMajor>)` | scalar、ime2 (128 B) | `stable` | `#697`、`#727` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 32>, ColMajor>)` | scalar、ime2 (128 B) | `stable` | `#698`、`#728` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>)` | scalar、rvv | `stable` | `#699`、`#719` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>)` | scalar、rvv (32 B) | `stable` | `#700`、`#720` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>)` | scalar、rvv (32 B) | `stable` | `#701`、`#721` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>>)` | scalar | `stable` | `#702` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>>)` | scalar | `stable` | `#703` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>, ColMajor>)` | scalar | `stable` | `#704` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<16, 8>>)` | scalar | `stable` | `#705` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<32, 8>>)` | scalar | `stable` | `#706` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>)` | scalar | `stable` | `#707` |

</details>

### spe_pack_dnn_32x8

**layout**　直调 `ime2`　工厂 `ime2`　`stable`

**语义**　将半精度矩阵按行序打包成 `[ceil(M/32),ceil(N/8),32,8]`。每块连续占 512 字节，超出输入有效区域的行或列用填充值补齐。

**调用约束**　`restricted`。输入列步长 2 字节，行距至少 `2*N`，输出按块紧排，块列步长 512 字节。首地址和偏移需保持半精度对齐，输入输出不重叠。提供非空的 `_spe_fp16_` 填充缓冲区，建议按整行分配并逐元素填同一个值。尾行路径会将缺失行的地址指向该缓冲区，按列连续读取。仅传一个半精度值不足以覆盖这种访问。

**特化与陷阱**　只有 `get_spe_pack_dnn_32x8_function(march, 2, 2, 32, 8, false, false)` 这一组，要求编入 IME2、传入 IME2 位及 `vector_info=128`。`march=0` 会得到空函数。需要可回退到 scalar 的同形状普通打包时，应独立查询 `get_spe_pack_function`。

<details><summary>接口与模板参数 · get_spe_pack_dnn_32x8_function</summary>

```cpp
// ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,
          bool perm_outer>
void spe_pack_dnn_32x8(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                       const std::array<int64_t, 2> &in_size, const std::array<int64_t, 4> &out_size,
                       void *pad_raw);

// mlir::speir::spekernel
spe_pack_dnn_32x8_function_def
get_spe_pack_dnn_32x8_function(const uint64_t march, const size_t in_element_bytes,
                               const size_t out_element_bytes, const size_t mb, const size_t nb,
                               const bool perm_inner, const bool perm_outer);

// 工厂返回的可调用类型
using spe_pack_dnn_32x8_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
    const std::array<int64_t, 4> &out_size, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（1 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `2, 2, 32, 8, false, false` | ime2 (128 B) | `stable` | `#730` |

</details>

### spe_pack_slide

[排列标志不一致时的写回问题](#okf-005)

**layout**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`、`unverified`

> scalar 两个排列标志不一致时不能使用。

**语义**　以打包后逻辑位置 `(r,c)` 为基准，读取 `in[r-in_slide[0],c-in_slide[1]]`。越界时写入 `pad_raw` 的值。正移位在上侧或左侧留空，单位为逻辑行、列。输出网格由调用方决定，留空后放不下的输入会被截断。

**调用约束**　`restricted`。输入尺寸、偏移、字节步长及物理输出形状遵循 `spe_pack`，输入输出分离并提供非空等宽填充值。跨后端使用行内连续、输出块紧排、`0 <= in_slide[0] < mb`、`in_slide[1]=0` 且两个排列标志均为 `false`。不同位移可选支持该布局的 scalar 路径或 V2 包装入口。工厂不检查位移。

**特化与陷阱**　示例为 `get_spe_pack_slide_function(0, 1, 1, 8, 8, false, false)`。RVV 仅列出单字节 8×8、16×16，IME2 另列单字节 8×16 和两字节 16×8，均为双行序。scalar 对两个排列标志不相等的部分组合虽返回函数，调用时却进入未实现分支。调试版触发断言，定义 `NDEBUG` 时可能直接返回且不写输出。这些组合记为 `unverified`，不能依赖非空判断。

<details><summary>接口与模板参数 · get_spe_pack_slide_function</summary>

```cpp
// scalar, rvv, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,
          bool perm_outer>
void spe_pack_slide(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                    int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                    const std::array<int64_t, 2> &in_size, const std::array<int64_t, 4> &out_size,
                    const std::array<int64_t, 2> &in_slide, void *pad_raw);

// mlir::speir::spekernel
spe_pack_slide_function_def get_spe_pack_slide_function(const uint64_t march,
                                                        const size_t in_element_bytes,
                                                        const size_t out_element_bytes, const size_t mb,
                                                        const size_t nb, const bool perm_inner,
                                                        const bool perm_outer);

// 工厂返回的可调用类型
using spe_pack_slide_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
    const std::array<int64_t, 4> &out_size, const std::array<int64_t, 2> &in_slide, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（27 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1, 1, 8, 8, true, true` | scalar | `stable` | `#731` |
| `1, 1, 8, 8, true, false` | scalar | `unverified` | `#732` |
| `1, 1, 8, 8, false, false` | scalar、rvv、ime2 | `stable` | `#733`、`#752`、`#754` |
| `1, 1, 8, 8, false, true` | scalar | `unverified` | `#734` |
| `1, 1, 16, 8, false, false` | scalar | `stable` | `#735` |
| `1, 1, 8, 16, false, false` | scalar、ime2 | `stable` | `#736`、`#756` |
| `1, 1, 16, 16, false, false` | scalar、rvv、ime2 | `stable` | `#737`、`#753`、`#755` |
| `1, 1, 32, 16, false, false` | scalar | `stable` | `#738` |
| `2, 2, 8, 8, false, false` | scalar | `stable` | `#739` |
| `2, 2, 8, 8, true, false` | scalar | `unverified` | `#740` |
| `2, 2, 8, 16, false, false` | scalar | `stable` | `#741` |
| `2, 2, 16, 8, true, false` | scalar | `unverified` | `#742` |
| `2, 2, 16, 16, true, false` | scalar | `unverified` | `#743` |
| `2, 2, 16, 8, false, false` | scalar、ime2 | `stable` | `#744`、`#757` |
| `2, 2, 32, 8, false, false` | scalar | `stable` | `#745` |
| `4, 4, 8, 8, false, false` | scalar | `stable` | `#746` |
| `4, 4, 8, 8, true, false` | scalar | `unverified` | `#747` |
| `4, 4, 8, 16, false, true` | scalar | `unverified` | `#748` |
| `4, 4, 8, 16, false, false` | scalar | `stable` | `#749` |
| `4, 4, 8, 16, true, false` | scalar | `unverified` | `#750` |
| `4, 4, 8, 16, true, true` | scalar | `stable` | `#751` |

</details>

### spe_pack_slide_shuffle

**layout**　直调 `scalar`　工厂 `ime2 → scalar`　`stable`

**语义**　按行号模 `dilation` 分组，再对每组独立做单字节 16×16 的移位打包。对非负行移位，第 `g` 组逻辑行 `r` 取原行 `g+r*dilation-in_slide[0]`。落在输入之外的坐标填充。各组分别从自己的第 0 个物理块开始。

**调用约束**　`restricted`。`outs` 和 `out_sizes` 各至少含 `dilation` 项。`outs[g]` 的 `ptr`、`offset` 和 `stride` 描述第 `g` 组的输出基址、字节偏移及两个块步长，`out_sizes[g]` 传 `{块行数,块列数,16,16}`。组间及与输入均不得重叠。跨后端请使用行内连续、列移位 0、组内行移位小于 16、块紧排且足够容纳移位后所有行的网格。IME2 对缺失行可能从 `pad_raw` 连续加载，提供整行相同填充字节。

**特化与陷阱**　`get_spe_pack_slide_shuffle_function(0, 1, 1, 16, 16, false, false)` 选择 scalar。同一查找键加 IME2 位可选择 IME2，该后端没有公开的直调声明。K3 A100 上传入整行相同的填充值，按 6 组形状和移位、3 种分组、2 种填充值对比 scalar 和 IME2，每套构建的 72 次输出和前后保护区均通过。`dilation` 在调用时传递。scalar 仅接受 1、3、5，其他值不写输出。IME2 已注册的特化没有等价的入口检查，其他值不得跨架构类推。

<details><summary>接口与模板参数 · get_spe_pack_slide_shuffle_function</summary>

```cpp
// scalar
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,
          bool perm_outer>
void spe_pack_slide_shuffle(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride,
                            const MemRef2D *outs, const std::array<int64_t, 2> &in_size,
                            const std::array<int64_t, 4> *out_sizes,
                            const std::array<int64_t, 2> &in_slide, int64_t dilation, void *pad_raw);

// mlir::speir::spekernel
spe_pack_slide_shuffle_function_def
get_spe_pack_slide_shuffle_function(const uint64_t march, const size_t in_element_bytes,
                                    const size_t out_element_bytes, const size_t mb, const size_t nb,
                                    const bool perm_inner, const bool perm_outer);

// 工厂返回的可调用类型
using spe_pack_slide_shuffle_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, const MemRef2D *outs,
    const std::array<int64_t, 2> &in_size, const std::array<int64_t, 4> *out_sizes,
    const std::array<int64_t, 2> &in_slide, int64_t dilation, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1, 1, 16, 16, false, false` | scalar、ime2 | `stable` | `#758`、`#759` |

</details>

### spe_pack_slide_v2

**layout**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　对 `spe_pack_v2` 增加二维逻辑移位 `slide`。按块内逻辑坐标反查输入，移位后的行或列小于 0、达到或超过输入尺寸时写入填充值。scalar 依据视图块内下标复制字节，外层 `ColMajor` 时交换两个物理网格轴。

**调用约束**　`restricted`。输入、输出视图要求和步长单位沿用 `spe_pack_v2`，填充值有效且等宽。直接入口给两维物理网格，工厂返回的适配器接收四维输出尺寸、两维移位和填充指针。源与目标不重叠。登记的 RVV 与 IME2 路径在 `slide[0]` 不属于 `[0,mb)`、`slide[1]!=0` 或行连续与块紧排检查失败时，转入 scalar V2。

**特化与陷阱**　`get_spe_pack_slide_function_v2<ConstPackedPtr<uint8_t, Tile2D<1, 1>>, PackedPtr<uint8_t, Tile2D<8, 8>>>(0)` 可取得单字节双行序入口。专用后端的布局集合与 V1 Slide 的专用表相对应。勿沿用普通 Pack 的全部注册键。例如单字节 16×16、内外均转置的普通 Pack 键未出现在 Slide V2 的表中。

<details><summary>接口与模板参数 · get_spe_pack_slide_function_v2</summary>

```cpp
// scalar, rvv, ime2
template <typename in_type, typename out_type>
[[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>>
spe_pack_slide_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
                  const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
                  const std::array<int64_t, 2> &out_size, const std::array<int64_t, 2> &slide,
                  void *pad);
template <typename in_type, typename out_type>
inline std::enable_if_t<!is_pack_storage<in_type, out_type>>
spe_pack_slide_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
                  const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
                  const std::array<int64_t, 2> &out_size, const std::array<int64_t, 2> &slide,
                  void *pad);

// mlir::speir::spekernel
spe_pack_slide_function_def get_spe_pack_slide_function_v2(const uint64_t march,
                                                           std::type_index layout);
template <typename in_type, typename out_type>
spe_pack_slide_function_def get_spe_pack_slide_function_v2(uint64_t march);

// 工厂返回的可调用类型
using spe_pack_slide_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
    const std::array<int64_t, 4> &out_size, const std::array<int64_t, 2> &in_slide, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（27 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `layout`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>)` | scalar | `stable` | `#760` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>)` | scalar | `stable` | `#761` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>)` | scalar、rvv、ime2 | `stable` | `#762`、`#781`、`#783` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>)` | scalar | `stable` | `#763` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>)` | scalar | `stable` | `#764` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 16>>)` | scalar、ime2 | `stable` | `#765`、`#785` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>)` | scalar、rvv、ime2 | `stable` | `#766`、`#782`、`#784` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>)` | scalar | `stable` | `#767` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>)` | scalar | `stable` | `#768` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>)` | scalar | `stable` | `#769` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>)` | scalar | `stable` | `#770` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 8>>)` | scalar | `stable` | `#771` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>)` | scalar | `stable` | `#772` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>)` | scalar、ime2 | `stable` | `#773`、`#786` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>)` | scalar | `stable` | `#774` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>)` | scalar | `stable` | `#775` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>)` | scalar | `stable` | `#776` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>)` | scalar | `stable` | `#777` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>>)` | scalar | `stable` | `#778` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>>)` | scalar | `stable` | `#779` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>, ColMajor>)` | scalar | `stable` | `#780` |

</details>

### spe_repack

**layout**　直调 `rvv`　工厂 `rvv → scalar`　`stable`

**语义**　把输入网格中的连续 8×8 小块按其逻辑行列拼成 `mb×nb` 大块。对一个目标块，依次取 `mb/8` 行、`nb/8` 列小块，按 8 行、每行 8 个元素拷入相应位置。缺少的小块全部写入填充值。已存在小块内部的尾部填充原样保留。

**调用约束**　`restricted`。`in_size` 是输入块行列数，`out_size` 为 `{目标块行数,目标块列数,mb,nb}`。两组步长均为相邻物理块间的字节距离。输入块内行序连续，跨后端将输入块列步长设为 `64*B`，输出设为 `mb*nb*B`，`B` 为元素字节数。提供有效等宽填充值和独立输出空间。RVV 的完整块分支可直接按连续块处理。

**特化与陷阱**　`get_spe_repack_function(0, 1, 16, 16)` 可取得 scalar 入口，公开直调仅列 RVV。注册键为 1 字节 16×16、32×16 及 2 字节 16×8。RVV 需 `vector_info=128`。把原始矩阵的元素行列数误传给 `in_size` 会使边界判断失效。

<details><summary>接口与模板参数 · get_spe_repack_function</summary>

```cpp
// rvv
template <size_t in_out_element_bytes, size_t mb, size_t nb>
void spe_repack(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                const std::array<int64_t, 2> &in_size, const std::array<int64_t, 4> &out_size,
                void *pad_raw);

// mlir::speir::spekernel
spe_pack_function_def get_spe_repack_function(const uint64_t march, const size_t in_out_element_bytes,
                                              const size_t mb, const size_t nb);

// 工厂返回的可调用类型
using spe_pack_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
    const std::array<int64_t, 4> &out_size, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（6 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_out_element_bytes, mb, nb`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1, 32, 16` | scalar、rvv (128 B) | `stable` | `#787`、`#790` |
| `1, 16, 16` | scalar、rvv (128 B) | `stable` | `#788`、`#791` |
| `2, 16, 8` | scalar、rvv (128 B) | `stable` | `#789`、`#792` |

</details>

### spe_shuffle_pack_x4

**layout**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　将 `[N,K]` 的 4 位数据从相邻 K 成对改为相邻 N 成对。输入每字节低半存偶数 K，高半存奇数 K。输出块内字节 `[p,k]` 的低半来自行 `2p`，高半来自行 `2p+1`，两者取同一列。只重排位模式，缺失半字节补零。

**调用约束**　`restricted`。`in_size={N,K}` 按逻辑值计，输入地址为 `base+offset+n*stride[0]+(k/2)*stride[1]`，两步长为正字节数。`out_size={nc,kc,16,16}`，`nc>=ceil(N/32)`、`kc>=ceil(K/16)`。一个物理块 256 字节，`out_stride[1]=256`。输入、输出分离，无外部填充值。

**特化与陷阱**　`get_spe_shuffle_pack_x4_function(0, 32, 16)` 是已登记的逻辑块大小。IME2 在完整块、列步长 1、实际向量长度 128 字节、输入首地址和行距均按 8 字节对齐时可用专用打包路径。尾块按半字节分别检查边界。输入行内相邻的字节数仅需覆盖 `ceil(K/2)` 个存储单元。

<details><summary>接口与模板参数 · get_spe_shuffle_pack_x4_function</summary>

```cpp
// scalar, ime2
template <size_t nb, size_t kb>
void spe_shuffle_pack_x4(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride,
                         void *out, int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                         const std::array<int64_t, 2> &in_size, const std::array<int64_t, 4> &out_size);

// mlir::speir::spekernel
spe_shuffle_pack_x4_function_def get_spe_shuffle_pack_x4_function(const uint64_t march, const size_t nb,
                                                                  const size_t kb);

// 工厂返回的可调用类型
using spe_shuffle_pack_x4_function_def =
    std::function<void(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                       const std::array<int64_t, 2> &in_size, const std::array<int64_t, 4> &out_size)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `nb, kb`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `32, 16` | scalar、ime2 | `stable` | `#793`、`#794` |

</details>

### spe_unpack

[故障复盘 · 第九行开始读取错误](#okf-006)

**layout**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`、`unverified`

> scalar 两个排列标志不一致时不能使用。K3 A100 上，[`rvclang126` 和 `rvclang117`](INDEX.md#构建代号) 编译的 IME2 单字节 8×8 双行序在跨块行时读错输入。单块对照正确，16×16 的第 9 行起有误。见[回归记录](INDEX.md#项目回归)。

**语义**　常用双行序将块 `(r,c)` 的元素 `(i,j)` 写回 `out[r*mb+i,c*nb+j]`。scalar 逐行拷贝并按 `out_size` 裁切尾块。该路径不写尾部以外的填充值。

**调用约束**　`restricted`。`in_size={ceil(M/mb),ceil(N/nb),mb,nb}`，`out_size={M,N}`。输入两步长按块，输出两步长按元素，单位均为字节。块内连续，跨后端相邻列块紧排。输出列步长必须等于元素字节数，scalar 用该值计算整行拷贝长度。请使用恰好覆盖输出的块网格，避免多余块导致尾部长度计算下溢。输入输出不得重叠。

**特化与陷阱**　`get_spe_unpack_function(0, 1, 1, 8, 8, false, false)` 可得普通解包入口。IME2 只注册单字节 8×8、32×16 双行序。scalar 双 `true` 分支按输入完整块转置写出，不按尾部尺寸裁切，必须准备完整的转置输出。两个标志不相等的注册键进入未实现分支，调试版断言，发布版可能无写入。将这些键标为 `unverified`。

<details><summary>接口与模板参数 · get_spe_unpack_function</summary>

```cpp
// scalar, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,
          bool perm_outer>
void spe_unpack(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                const std::array<int64_t, 4> &in_size, const std::array<int64_t, 2> &out_size);

// mlir::speir::spekernel
spe_unpack_function_def get_spe_unpack_function(const uint64_t march, const size_t in_element_bytes,
                                                const size_t out_element_bytes, const size_t mb,
                                                const size_t nb, const bool perm_inner,
                                                const bool perm_outer);

// 工厂返回的可调用类型
using spe_unpack_function_def =
    std::function<void(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                       int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                       const std::array<int64_t, 4> &in_size, const std::array<int64_t, 2> &out_size)>;
```

</details>

<details><summary>工厂查找参数与状态（22 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `1, 1, 8, 8, true, true` | scalar | `stable` | `#795` |
| `1, 1, 8, 8, true, false` | scalar | `unverified` | `#796` |
| `1, 1, 8, 8, false, false` | scalar | `stable` | `#797` |
| `1, 1, 8, 8, false, false` | ime2 | `unverified` | `#816` |
| `1, 1, 8, 8, false, true` | scalar | `unverified` | `#798` |
| `1, 1, 16, 8, false, false` | scalar | `stable` | `#799` |
| `1, 1, 16, 16, false, false` | scalar | `stable` | `#800` |
| `1, 1, 32, 16, false, false` | scalar、ime2 | `stable` | `#801`、`#815` |
| `2, 2, 8, 8, false, false` | scalar | `stable` | `#802` |
| `2, 2, 8, 8, true, false` | scalar | `unverified` | `#803` |
| `2, 2, 8, 16, false, false` | scalar | `stable` | `#804` |
| `2, 2, 16, 8, true, false` | scalar | `unverified` | `#805` |
| `2, 2, 16, 16, true, false` | scalar | `unverified` | `#806` |
| `2, 2, 16, 8, false, false` | scalar | `stable` | `#807` |
| `2, 2, 32, 8, false, false` | scalar | `stable` | `#808` |
| `4, 4, 8, 8, false, false` | scalar | `stable` | `#809` |
| `4, 4, 8, 8, true, false` | scalar | `unverified` | `#810` |
| `4, 4, 8, 16, false, true` | scalar | `unverified` | `#811` |
| `4, 4, 8, 16, false, false` | scalar | `stable` | `#812` |
| `4, 4, 8, 16, true, false` | scalar | `unverified` | `#813` |
| `4, 4, 8, 16, true, true` | scalar | `stable` | `#814` |

</details>

## 打包容量

`B=sizeof(T)` 表示一个存储元素的字节数，`q(x,b)=ceil(x/b)`。偏移、对齐与并发占用见[工作区容量](INDEX.md#工作区容量)。

打包结果是输出，保留到下游读完。令 `G0,G1` 为实际传入的两个物理块数，每块 `T=mb*nb*B` 字节。紧排输出共 `G0*G1*T` 字节，块步长为 `{G1*T,T}`。保留整块尾部。输入、输出和只读填充值分开。

- [`spe_pack`](#spe_pack)、[`spe_pack_v2`](#spe_pack_v2) 的标准网格为 `q(M,mb)*q(N,nb)`。外层转置时交换两轴，块内转置改变元素顺序。[`spe_pack_slide`](#spe_pack_slide)、[`spe_pack_slide_v2`](#spe_pack_slide_v2) 以调用方网格为准，若要完整容纳正移位后的数据，先给逻辑尺寸加上相应位移再分块。四者均备一个等宽填充值，即使整除也可能[提前读取](../../src/scalar/spe_pack.cc#L16)。
- [`spe_pack_dnn_32x8`](#spe_pack_dnn_32x8) 每块 512 字节。[IME2 尾行](../../src/ime2/inner-kernel/spe_pack_dnn_32x8_inner_kernel.h#L398)可能连续读 pad，建议填满一整行，按 `8*q(N,8)` 个 FP16 预留。[`spe_pack_slide_shuffle`](#spe_pack_slide_shuffle) 的 `outs`、`out_sizes` 各有 dilation 项，每组按自己网格乘 256 字节，组间独立。[IME2 缺行](../../src/ime2/inner-kernel/spe_pack_slide_shuffle_inner_kernel.h#L279)亦建议备满整行相同字节，按各组最大块列数乘 16 预留。
- [`spe_repack`](#spe_repack) 的输入尺寸按 8×8 块计，每块 `64*B`，输出按目标块计，并备一个等宽填充值。[`spe_unpack`](#spe_unpack) 常用双行序读取刚好覆盖输出的完整块网格，输出按 M×N 裁切。scalar 双转置会写完整转置块，必须保留尾部。IME2 单字节 8×8 的跨块风险另见[故障复盘](#okf-006)。
- [`spe_shuffle_pack_x4`](#spe_shuffle_pack_x4) 每输入行需 `q(K,2)` 字节（紧排），输出至少 `q(N,32)*q(K,16)` 块，每块 256 字节。配对轴由 K 变为 N，缺失半字节补零，无外部 pad。

[Pack 示例](#spe_pack)的 2×9 单字节输入偏移 1、行距 12，从基址至最后一个有效元素共 `1+12+9=22` 字节。输出是两个 8×8 块，偏移 8，需 `8+2*64=136` 字节。程序给输入留足两行，输出另加 1 字节检查越界。RVV 单字节 8 列路径还要求输出地址和块间距按 8 字节对齐。

## Pack 和 Unpack

[Pack V1 的完整程序](#spe_pack)使用单字节元素、8×8 块、两个排列标志均为 `false`。源矩阵是 2×9，行距 12 字节。图中 `·` 表示填充值 −1，下标从 0 开始。

```text
源矩阵的两行                 第 0 块                  第 1 块
 1  2  3  4  5  6  7  8  9    1  2  3  4  5  6  7  8     9  ·  ·  ·  ·  ·  ·  ·
11 12 13 14 15 16 17 18 19   11 12 13 14 15 16 17 18    19  ·  ·  ·  ·  ·  ·  ·
                             其余 6 行都填 −1           其余 6 行都填 −1
```

值 19 位于源矩阵 `[1,8]`。算上源偏移 1，读取位置为 `1 + 1×12 + 8 = 21`。算上目标偏移 8，写入位置为 `8 + 1×64 + 1×8 + 0 = 80`。两者均从各自缓冲区首字节起算。反向用 [scalar Unpack](#spe_unpack) 读取两个完整块，输入步长取 `{128,64}`，输出形状取 `{2,9}`、步长取 `{12,1}`，只还原有效的 18 个元素。

## 验证范围

在[五套成功的交叉构建](INDEX.md#构建代号)上核对了 K3 X100 和 A100 的分派与输出。每套构建在两类核簇各通过 7 个 `SpePackContract` 用例。

- [Pack V1](#spe_pack) 的 2、4 字节 8×8 块在两类核簇都命中 RVV。[单字节 V2](#spe_pack_v2) 在 X100 选 RVV，在 A100 选 scalar。偏移 6、8 字节均通过，偏移 6 时 RVV 包装层内部可回退 scalar。
- [Slide Shuffle](#spe_pack_slide_shuffle) 在 A100 上覆盖 6 组形状与移位、分组 1/3/5、填充值 −113/0、scalar 与 IME2，共 72 次全部通过。IME2 需要整行填充值。首轮只分配了 1 字节，结果已排除。
- [标量对照](TEMPLATE.md#标量对照)包含 Pack 和 Unpack 的 40 个键、80 例。双转置 Unpack 只测完整块。

## 已知问题与复现

### OKF-005

**scalar 的两个排列标志不一致时，V1 未写出预期字节。** 涉及 [Slide](#spe_pack_slide) 的键 732、734、740、742、743、747、748、750 和 [Unpack](#spe_unpack) 的键 796、798、803、805、806、810、811、813。Release 下用全为 `0x03` 的满块输入，滑动和填充均设为零，可复现。调试构建可能触发断言。

先显式重排，再选已登记的双 `false` 组合。该组合的往返对照通过，2 字节 16×16 的对照采用两个 16×8 块。

### OKF-006

**单字节 8×8 Unpack 到第 9 行才出错。** A100 上调用 `get_spe_unpack_function(march, 1, 1, 8, 8, false, false)`。[项目回归](INDEX.md#项目回归)中，[两套 Clang](INDEX.md#构建代号)（`rvclang126`、`rvclang117`）各失败 5 次，共 10 次。两套库的 IME2 键 816 均通过单块对照，跨块行的 6 种形状均出错。16×16 有 128 个元素错误。首差在零起点 `(8,0)`，期望 −125，实际 −63。scalar 键 797 和三套 GCC 的 IME2 对照通过。

**定位**　按[专项输入生成逻辑](TEMPLATE.md#k3-复测程序)构造每个元素，不借用 Pack。16×16 的输入形状为 `[2,2,8,8]`，块步长为 `[128,64]` 字节，输出步长为 `[16,1]`。从有效输入起点算，第 9 行应读偏移 128。错误值 −63 恰好等于原矩阵 `(2,0)`，对应偏移 16。检查[下一块行的地址更新](../../src/ime2/inner-kernel/spe_unpack_x8_inner_kernel.h#L349)，反汇编显示 `ist0` 分到了 `t0`，此前 [vsetvli](../../src/ime2/inner-kernel/spe_unpack_x8_inner_kernel.h#L305) 已覆盖它。[寄存器破坏列表](../../src/ime2/inner-kernel/spe_unpack_x8_inner_kernel.h#L356)补上 `t0` 后，两套诊断构建各通过 7 个独立用例和 20 个单测。

**规避与验收**　此[排列组合](#spe_unpack)可用 `march=0` 或通过对照的 GCC 库。另按[编译与绑核步骤](TEMPLATE.md#k3-专项)在 A100 上复测 8、16、32、65 四种正方形。基线数值通过 34/40，两套 Clang 的后三种形状共 6 例失败，65×65 包含双维尾块。输出前后保护区通过 40/40，键 816 因跨块行读错输入地址仍判定边界检查失败。
