# RISC-V 内联汇编宏使用指南

写微内核时，先列出寄存器，再用 `ZIP` 或 `PRODUCT` 组合操作数，最后由指令宏生成内联汇编字符串。**每个元组对应一次操作，字段顺序就是传给指令宏的操作数顺序。**

| 头文件 | 对外宏 | 用途 |
| --- | --- | --- |
| [spe_kernel_asm_common.h](../src/spe_kernel_asm_common.h) | [`SPE_ASM_CVT`](#rvv-类型转换-cvt) | RVV 类型转换、整数扩展、截断和饱和缩位 |
| [spe_kernel_asm_operands.h](../src/spe_kernel_asm_operands.h) | `SPE_ASM_VPR`、`SPE_ASM_GPR`、`SPE_ASM_FPR` | 生成向量、整数、浮点寄存器列表 |
| 同上 | `SPE_ASM_ZIP`、`SPE_ASM_PRODUCT` | 按位置配对或生成笛卡尔积 |
| 同上 | `SPE_ASM_CHECK_SIMM12`、`SPE_ASM_CHECK_RVV_SIMM5`、`SPE_ASM_CHECK_RVV_UIMM5` | 在汇编阶段检查立即数 |
| [spe_kernel_asm_common.h](../src/spe_kernel_asm_common.h) | `SPE_ASM_MV`、`SPE_ASM_MV_S` | RVV 向量移动、标量与向量第 0 个元素之间的移动 |
| [ime2/spe_kernel_asm.h](../src/ime2/spe_kernel_asm.h) | `SPE_ASM_MM` | IME2 矩阵乘加 |

两个指令头文件各自包含 `spe_kernel_asm_operands.h`。同时使用移动和矩阵乘加时，在 `src` 已加入头文件搜索路径的情况下包含这两个文件即可。

```c
#include "spe_kernel_asm_common.h"
#include "ime2/spe_kernel_asm.h"
```

`SPE_ASM_DETAIL_*` 是内部实现。下文在讲解时省略 `SPE_ASM_` 前缀，代码示例使用完整名称。指令宏可以直接拼接到 `__asm__ volatile(...)` 的汇编模板中。

## 从 2×4 组矩阵乘加开始

[IME2 量化微内核](../src/ime2/micro-kernel/spe_mmt4d_quantize_x8x4_asm.h#L65)使用两个左操作数和四个右操作数，向八组不同的目标寄存器累加。

```c
SPE_ASM_MM(i8, i8, i32,
    SPE_ASM_ZIP((SPE_ASM_VPR(v16, v31, 2)),
                (SPE_ASM_PRODUCT(SPE_ASM_VPR(v2, v3),
                                 SPE_ASM_VPR(v8, v11, 1)))))
```

从内向外读这段代码。

1. `VPR(v2, v3)` 列出两个左操作数，`VPR(v8, v11, 1)` 生成四个右操作数。
2. `PRODUCT` 固定一个左操作数，按顺序遍历全部右操作数。先得到 `(v2, v8)` 到 `(v2, v11)`，再得到 `(v3, v8)` 到 `(v3, v11)`。
3. `ZIP` 把八个目标寄存器依次放到每一对源寄存器前面，生成扁平的 `(VD, LHS, RHS)` 三元组。
4. `MM` 按顺序生成八条 `smt.vmadot`。下表每个单元格是对应的 `VD`，按行从左到右读取。

| LHS ＼ RHS | `v8` | `v9` | `v10` | `v11` |
| --- | --- | --- | --- | --- |
| `v2` | `v16` | `v18` | `v20` | `v22` |
| `v3` | `v24` | `v26` | `v28` | `v30` |

```asm
smt.vmadot v16, v2, v8,  i8
smt.vmadot v18, v2, v9,  i8
smt.vmadot v20, v2, v10, i8
smt.vmadot v22, v2, v11, i8
smt.vmadot v24, v3, v8,  i8
smt.vmadot v26, v3, v9,  i8
smt.vmadot v28, v3, v10, i8
smt.vmadot v30, v3, v11, i8
```

这里的 2×4 描述寄存器组合数。类型参数描述指令执行时寄存器里的数据。这个内核已在乘加前将打包的 4 位权重解包并符号扩展到 8 位，因此传入 `i8, i8, i32`。

## 生成寄存器列表

三种宏都展开为逗号分隔的寄存器名，外层没有括号和引号。显式列表保留顺序和重复项。范围写法是 `(FIRST, LAST, STEP)`，从 `FIRST` 开始按步长递增，到下一项将超过 `LAST` 时停止。

| 调用 | 预处理结果 |
| --- | --- |
| `SPE_ASM_VPR(v7, v2, v7)` | `v7, v2, v7` |
| `SPE_ASM_VPR(v0, v6)` | `v0, v6` |
| `SPE_ASM_VPR(v0, v6, 2)` | `v0, v2, v4, v6` |
| `SPE_ASM_VPR(v1, v10, 4)` | `v1, v5, v9` |
| `SPE_ASM_GPR(zero, a0, fp)` | `zero, a0, fp` |
| `SPE_ASM_GPR(x10, x14, 2)` | `x10, x12, x14` |
| `SPE_ASM_FPR(fa0, ft0)` | `fa0, ft0` |
| `SPE_ASM_FPR(f0, f24, 8)` | `f0, f8, f16, f24` |

**两个参数始终表示显式列表。** 连续范围要写出步长 `1`。第三个参数为 `1`、`2`、`4` 或 `8` 时选择范围模式。范围要求 `FIRST <= LAST`，两端使用同类的小写编号名 `v0…v31`、`x0…x31` 或 `f0…f31`。ABI 名只用于显式列表。

## 组合操作数

| 要表达的关系 | 调用 | 预处理结果 |
| --- | --- | --- |
| 一一对应 | `SPE_ASM_ZIP((v0, v2), (a0, a1))` | `(v0, a0), (v2, a1)` |
| 共用一个源 | `SPE_ASM_PRODUCT((v0, v2), (x0))` | `(v0, x0), (v2, x0)` |
| 所有组合 | `SPE_ASM_PRODUCT((v2, v3), (v8, v9))` | `(v2, v8), (v2, v9), (v3, v8), (v3, v9)` |
| 给已有的寄存器对分配目标 | `SPE_ASM_ZIP((v16, v18), ((v2, v8), (v3, v9)))` | `(v16, v2, v8), (v18, v3, v9)` |

- `SPE_ASM_ZIP` 按位置组合 2～8 个等长列表，每个列表最多 32 项。各列表用括号包住，包括 `(SPE_ASM_VPR(...))`。调用方负责保证长度相同。
- `SPE_ASM_PRODUCT` 对 2～8 个列表求笛卡尔积，最右侧变化最快。任一列表为空时结果为空。传入两个列表时可以直接使用寄存器生成器，传入更多列表时每个列表都用括号包住。
- 两个 32 项列表的笛卡尔积有 1024 项。若再把结果交给 `ZIP`，该结果须控制在 32 项以内。
- 两个宏都按输入顺序拼接成扁平元组。`(v2, v8)` 是含两项的列表，`((v2, v8))` 是只含一个寄存器对的列表。字段含义由外层指令宏决定。

## RVV MV

`SPE_ASM_MV` 和 `SPE_ASM_MV_S` 都按 `(DST, SRC)` 接收一对或多对寄存器。各对按书写顺序执行。如果前一条指令改写后一条指令的源寄存器，后一条读到的是新值。

| 接口 | 目标 ← 源 | 汇编指令 |
| --- | --- | --- |
| `SPE_ASM_MV` | 向量 ← 向量 | `vmv.v.v` |
| `SPE_ASM_MV` | 向量 ← 整数标量 | `vmv.v.x` |
| `SPE_ASM_MV` | 向量 ← 浮点标量 | `vfmv.v.f` |
| `SPE_ASM_MV_S` | 向量元素 0 ← 整数或浮点标量 | `vmv.s.x`、`vfmv.s.f` |
| `SPE_ASM_MV_S` | 整数或浮点标量 ← 向量元素 0 | `vmv.x.s`、`vfmv.f.s` |

汇编器按寄存器名选择指令。小写 `v` 开头对应向量寄存器，`f` 开头对应浮点寄存器，其中 `fp` 是整数寄存器 `x8` 的别名。清零时传 `x0` 或 `zero`。

```c
SPE_ASM_MV(SPE_ASM_ZIP((v0, v2, v4), (v8, a0, fa0)))
SPE_ASM_MV_S((v6, a1), (v7, fa1), (a2, v8), (fa2, v9))
```

```asm
vmv.v.v  v0, v8
vmv.v.x  v2, a0
vfmv.v.f v4, fa0
vmv.s.x  v6, a1
vfmv.s.f v7, fa1
vmv.x.s  a2, v8
vfmv.f.s fa2, v9
```

### 用 x0 清零四组向量寄存器

[RVV 转置微内核](../src/rvv/micro-kernel/spe_mmt4d_transb_asm.h#L142)在 `LMUL=2` 时使用 `v0、v2、v4、v6` 作为组首。下面的完整示例把 `vl` 设为当前配置的最大值，并在 clobber 中列出四组占用的全部八个物理寄存器。

```c
#include "spe_kernel_asm_common.h"

void clear_four_groups(void) {
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        SPE_ASM_MV(SPE_ASM_PRODUCT(SPE_ASM_VPR(v0, v6, 2), SPE_ASM_GPR(x0)))
        :
        :
        : "t0");
}
```

复用到其他内核时，按实际 `vl` 和 `vtype` 判断哪些元素会写入。上例使用 `tu`，缩小 `vl` 后尾部元素会保留原值。

## RVV 类型转换 CVT

[`SPE_ASM_CVT`](../src/spe_kernel_asm_common.h#L69) 统一生成 38 个助记符，包括 3 个整数转换伪指令。类型和寄存器均按**目标在前、源在后**排列。类型名可用小写或大写，例如 `i8` 和 `I8` 等价。

```text
SPE_ASM_CVT([MASK,] [MODE,] DST_TYPE, SRC_TYPE, (VD, VS2[, EXTRA]), ...)
```

- `MODE` 可省略，或选 `RTZ`、`ROD`、`EXT`、`SAT` 之一。属性写在类型之前，作用于本次调用的全部元组。
- `MASK` 可与任一模式组合，两个属性的顺序可交换。调用前准备好 `v0`，每条转换指令都会带上 `v0.t`。避免目标组与掩码寄存器重叠。
- `EXTRA` 在 `SAT` 中代表移位量，在多级截断中代表临时寄存器。普通转换只接受寄存器对。
- 调用者配置 VL、SEW、LMUL 和舍入状态，检查目标扩展、组对齐、重叠限制及 clobber。单条转换沿用当前 `vtype`。下文的多级截断会显式切换配置。

| 功能 | 生成的助记符 | 如何选择 |
| --- | --- | --- |
| 浮点和整数转换 | `vfcvt.*`、`vfwcvt.*`、`vfncvt.*` 共 21 种 | 同宽、两倍加宽或减半。`RTZ` 用于浮点转整数，`ROD` 用于浮点缩位 |
| 整数两倍加宽 | `vwcvt.x.x.v`、`vwcvtu.x.x.v` | 缺省采用源位宽作为 SEW |
| 整数扩展 | `vsext.vf2/vf4/vf8`、`vzext.vf2/vf4/vf8` | `EXT` 采用目标位宽作为 SEW。四倍、八倍扩展可省略 `EXT` |
| 整数截断 | `vncvt.x.x.w` | 默认保留低位。每条指令将位宽减半 |
| 整数饱和缩位 | `vnclip.wi/wx/wv`、`vnclipu.wi/wx/wv` | `SAT` 将位宽减半，可指定立即数、整数寄存器或向量寄存器作为移位量 |
| BF16 转换 | `vfncvtbf16.f.f.w`、`vfwcvtbf16.f.f.v` | 仅支持 `bf16` 和 `f32` 互转，需要 `Zvfbfmin` |

### 单级转换

整数支持 `i8/i16/i32/i64` 和 `u8/u16/u32/u64`，整数之间保持符号类型。浮点支持 `f16/f32/f64`。除符号扩展和零扩展采用目标位宽外，单级转换的 SEW 取两端较小的位宽。各行均为独立调用。

```c
SPE_ASM_CVT(f32, i32, (v16, v16), (v17, v17))  // vfcvt.f.x.v
SPE_ASM_CVT(f32, f16, (v8, v0))                // vfwcvt.f.f.v
SPE_ASM_CVT(f16, f32, (v8, v0))                // vfncvt.f.f.w
SPE_ASM_CVT(MASK, RTZ, i16, f32, (v4, v8))     // vfncvt.rtz.x.f.w v4, v8, v0.t
SPE_ASM_CVT(ROD, f16, f32, (v8, v0))           // vfncvt.rod.f.f.w
SPE_ASM_CVT(i16, i8, (v8, v0))                 // vwcvt.x.x.v  (e8,m1)
SPE_ASM_CVT(EXT, i16, i8, (v8, v0))            // vsext.vf2    (e16,m2)
SPE_ASM_CVT(I32, I8, (v8, v0))                 // vsext.vf4    (e32,m4)
SPE_ASM_CVT(EXT, u64, u8, (v8, v0))            // vzext.vf8    (e64,m8)
SPE_ASM_CVT(i8, i16, (v8, v0))                 // vncvt.x.x.w
SPE_ASM_CVT(bf16, f32, (v8, v0))               // vfncvtbf16.f.f.w
SPE_ASM_CVT(f32, bf16, (v8, v0))               // vfwcvtbf16.f.f.v
```

浮点转换需要舍入时默认使用 `frm`，`RTZ` 向零舍入，`ROD` 舍入到奇数。FP16 形式要按目标选择 `Zvfhmin` 或 `Zvfh`。项目默认编译参数未开启 `Zvfbfmin`，需要 BF16 的翻译单元应自行启用该扩展，并确认硬件支持。参见 [RVV 类型转换规范](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L3386-L3465)及 [RISC-V BF16 扩展](https://docs.riscv.org/reference/isa/extensions/bf16min/_attachments/riscv-bfloat16.pdf)。

### 饱和缩位与掩码

`SAT` 在汇编时根据第三个操作数分派。省略时使用 `.wi 0`，立即数范围为 0 至 31，移位寄存器可以使用 ABI 名。`zero` 是寄存器，`0` 是立即数。`vxrm` 控制舍入，发生饱和时会置位 `vxsat`。宏不清除该状态。参见 [RVV 定点缩位规则](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L2878-L2917)。

```c
SPE_ASM_CVT(SAT, i8, i16,
    (v16, v8),          // vnclip.wi v16, v8, 0
    (v17, v10, 3),      // vnclip.wi v17, v10, 3
    (v18, v12, a0),     // vnclip.wx v18, v12, a0
    (v19, v14, v4))     // vnclip.wv v19, v14, v4

SPE_ASM_CVT(SAT, MASK, u8, u16,
    SPE_ASM_ZIP((v16, v17), (v8, v10), (0, a0)))
```

一次 `SAT` 只缩一半。需要 32 → 8 位饱和缩位时，按 [X8X4 的两次缩位](../src/ime2/micro-kernel/spe_mmt4d_quantize_asm.h#L1839) 先后设置 `e16,mf2` 和 `e8,mf4`，分两次调用 `SAT`，分别指定每一步的移位量。

### 多级整数截断

`SPE_ASM_CVT(I8, I32, (v8, v0))` 依次生成两次 `vncvt.x.x.w`，结果是原值的低 8 位。每个元组执行完整链条后再处理下一项。源占一个寄存器，入口要求 `vstart=0`，策略为 `tu,mu`，且使用下表规定的最终配置。宏使用 `vsetvli zero, zero` 同步缩小 SEW 和 LMUL，保持 [VLMAX 和 VL](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L1139-L1152)，最后回到入口配置。

| 源 → 目标 | 入口和出口 | 中间配置 |
| --- | --- | --- |
| 32 → 8 | `e8,mf4` | `e16,mf2` |
| 64 → 16 | `e16,mf4` | `e32,mf2` |
| 64 → 8 | `e8,mf8` | `e32,mf2`、`e16,mf4` |

**二元组会把目标寄存器当临时空间，可能覆盖最终结果的尾部。** 要保留尾部时请显式传入独立的 `TMP`，并在 clobber 中声明。带掩码的多级截断必须提供 `TMP`，它不能与目标、掩码或仍需使用的源重叠。使用其他 LMUL 或策略时，由调用者分别配置和执行每一级转换。

```c
SPE_ASM_CVT(I8, I32, (v8, v0))                // v8 暂存 16 位中间值
SPE_ASM_CVT(i8, i32, (v8, v16, v4))           // v4 暂存，保留 v8 的尾部
SPE_ASM_CVT(MASK, i8, i32, (v8, v16, v4))     // 同时保留掩码关闭的元素
```

### 在内核中使用 ZIP

例如 [X8X4 重量化](../src/ime2/micro-kernel/spe_mmt4d_quantize_asm.h#L1647) 在 `e32,m2` 下从 `v16,v18,…,v30` 读取，依次写入 `v0,v2,…,v14`。保留原来的 `fsrmi` 和 `fsrm`。反量化的 16 次原地转换分成 10 次和 6 次，之间保留加载 `scale` 的指令。

```c
SPE_ASM_CVT(i32, f32,
    SPE_ASM_ZIP((SPE_ASM_VPR(v0,  v14, 2)),
                (SPE_ASM_VPR(v16, v30, 2))))
```

## IME2 矩阵乘加

对外入口是 `SPE_ASM_MM(LHS_TYPE, RHS_TYPE, ACC_TYPE, ...)`。前三个参数用小写类型标记，后面跟一个或多个元组。`i8`、`f16` 等标记由预处理器用来选择指令，无需在 C 或 C++ 中声明类型。

每条指令都累加到 `VD`。调用方负责初始化累加器、配置 `vtype`，并在使用半精度浮点时设置 `MCPM.BF16`。下文并列展示的不同类型调用分别说明指令选择规则，实际执行时要为每种类型准备相应的寄存器内容和配置。

| 运算 | 左、右输入类型 | `ACC_TYPE` | 每个元组 |
| --- | --- | --- | --- |
| 整数普通乘加 | 同宽 4 位或 8 位整数 | `i32` | `(VD, LHS, RHS)` |
| 整数滑窗 | 8 位整数 | `i32` | `(VD, LHS, RHS, OFFSET)` |
| 稀疏乘加 `.sp` | 同宽 4 位或 8 位整数 | `i32` | `(VD, LHS, RHS, MASK, INDEX)` |
| 缩放乘加 `.hp` | 同宽 4 位或 8 位整数 | `f16` 或 `bf16` | `(VD, LHS, RHS, SCALE, INDEX)` |
| 浮点普通乘加 | 两个 `f16` 或两个 `bf16` | `f32` | `(VD, LHS, RHS)` |
| 浮点滑窗 | 两个 `f16` 或两个 `bf16` | `f32` | `(VD, LHS, RHS, OFFSET)` |

整数输入可独立选择有符号 `i4`、`i8` 或无符号 `u4`、`u8`，两侧位宽必须相同。以 8 位普通乘加为例，汇编末尾的 `i8` 表示位宽，助记符后缀表示左右操作数的符号组合。

| 左 × 右 | `i8 × i8` | `u8 × u8` | `u8 × i8` | `i8 × u8` |
| --- | --- | --- | --- | --- |
| 助记符 | `smt.vmadot` | `smt.vmadotu` | `smt.vmadotus` | `smt.vmadotsu` |

### 滑窗与浮点

`OFFSET` 取 `0…3`。`0` 生成普通助记符，其余数字放在符号后缀之前。下面把同一对源寄存器与四个偏移量组合，再依次分配目标寄存器。

```c
SPE_ASM_MM(u8, i8, i32,
    SPE_ASM_ZIP((SPE_ASM_VPR(v16, v22, 2)),
                (SPE_ASM_PRODUCT(((v2, v8)), (0, 1, 2, 3)))))
SPE_ASM_MM(f16, f16, f32, (v24, v4, v10), (v26, v4, v10, 2))
```

```asm
smt.vmadotus   v16, v2, v8, i8
smt.vmadot1us  v18, v2, v8, i8
smt.vmadot2us  v20, v2, v8, i8
smt.vmadot3us  v22, v2, v8, i8
smt.vfwmadot   v24, v4, v10
smt.vfwmadot2  v26, v4, v10
```

### 区分 .sp 和 .hp

**五元组由 `ACC_TYPE` 区分用途。** 第四个字段均可用 `v0` 或 `v1`。`i32` 选择稀疏掩码，8 位输入的索引取 `0…3`，4 位输入取 `0…1`。`f16` 或 `bf16` 选择缩放因子，索引取 `0…7`。

```c
SPE_ASM_MM(i4, i4, i32, (v16, v2, v8, v0, 1))
SPE_ASM_MM(i4, i4, f16, (v16, v2, v8, v0, 1))
```

```asm
smt.vmadot.sp v16, v2, v8, v0, 1, i4
smt.vmadot.hp v16, v2, v8, v0, 1, i4
```

### 让缩放索引跟随右操作数

如果 `v8` 始终用 `v0` 的索引 `0`，`v9` 始终用索引 `1`，先组合 `(RHS, SCALE, INDEX)`，再与左操作数做笛卡尔积。这样切换左操作数时，索引随右操作数从头开始。

```c
SPE_ASM_MM(i8, i8, f16,
    SPE_ASM_ZIP(
        (SPE_ASM_VPR(v16, v19, 1)),
        (SPE_ASM_PRODUCT(
            SPE_ASM_VPR(v2, v3),
            (SPE_ASM_ZIP((v8, v9), (SPE_ASM_PRODUCT((v0), (0, 1)))))
        ))
    )
)
```

```asm
smt.vmadot.hp v16, v2, v8, v0, 0, i8
smt.vmadot.hp v17, v2, v9, v0, 1, i8
smt.vmadot.hp v18, v3, v8, v0, 0, i8
smt.vmadot.hp v19, v3, v9, v0, 1, i8
```

### 让缩放索引跟随左操作数

如果 `v2` 始终用 `v0` 的索引 `0`，`v3` 始终用索引 `1`，先用 `PRODUCT` 生成 `(LHS, RHS)`，再用 `ZIP` 逐项配上 `(SCALE, INDEX)`。每个左操作数依次与两个右操作数配对，因此每个索引要显式重复两次。保持上一例的寄存器顺序，索引序列就从 `(0, 1, 0, 1)` 变为 `(0, 0, 1, 1)`。

```c
SPE_ASM_MM(i8, i8, f16,
    SPE_ASM_ZIP(
        (SPE_ASM_VPR(v16, v19, 1)),
        (SPE_ASM_ZIP(
            (SPE_ASM_PRODUCT((v2, v3), (v8, v9))),
            (SPE_ASM_PRODUCT((v0), (0, 0, 1, 1)))
        ))
    )
)
```

```asm
smt.vmadot.hp v16, v2, v8, v0, 0, i8
smt.vmadot.hp v17, v2, v9, v0, 0, i8
smt.vmadot.hp v18, v3, v8, v0, 1, i8
smt.vmadot.hp v19, v3, v9, v0, 1, i8
```

## 汇编阶段检查立即数

这三个宏都接收两个 C 字符串 `(EXPR, MSG)`。`EXPR` 必须是汇编时可求值的常量表达式。超出范围时，汇编器通过 `.error` 报出 `MSG`。引用命名立即数时使用 `"i"` 约束。

| 宏 | 闭区间 |
| --- | --- |
| `SPE_ASM_CHECK_SIMM12` | `−2048…2047` |
| `SPE_ASM_CHECK_RVV_SIMM5` | `−16…15` |
| `SPE_ASM_CHECK_RVV_UIMM5` | `0…31` |

展开循环时，访存偏移和循环末尾的指针增量要分别检查。下面检查 `addi` 实际使用的增量 `4 × 128`。

```c
#include "spe_kernel_asm_operands.h"

char *advance(char *ptr) {
    __asm__ volatile(
        SPE_ASM_CHECK_SIMM12("%[unroll] * %[step]", "pointer increment exceeds simm12")
        "addi %[ptr], %[ptr], %[unroll] * %[step]\n\t"
        : [ptr] "+r"(ptr)
        : [unroll] "i"(4), [step] "i"(128));
    return ptr;
}
```

## 后续宏规划

| 类别 | 拟新增宏 |
| --- | --- |
| 按位逻辑与同宽移位 | [`SPE_ASM_BIT`](#rvv-位运算与移位-bit) |
| 同宽二元算术与最值 | [`SPE_ASM_ARITH`](#rvv-二元算术-arith) |
| 同宽向量归约 | [`SPE_ASM_REDUCE`](#rvv-向量归约-reduce) |

### RVV 位运算与移位 BIT

**规划中，尚未实现。** `SPE_ASM_BIT` 首版覆盖 6 种操作、18 种指令形式。一次调用指定一个 `OP`，每个三元组按书写顺序生成一条指令。

```text
SPE_ASM_BIT(OP, (VD, VS2, SRC), ...)
```

`VD` 是目标向量，`VS2` 是参与逻辑运算或被移位的向量。调用者设置 `vl` 和 `vtype`。元素位宽由 SEW 决定，右移时由 `SRL` 或 `SRA` 指定高位如何填充，因此接口省去 `TYPE`。

| OP | 逐元素操作 | 向量寄存器 | 整数寄存器 | 立即数 |
| --- | --- | --- | --- | --- |
| `AND` | 按位与 | `vand.vv` | `vand.vx` | `vand.vi` |
| `OR` | 按位或 | `vor.vv` | `vor.vx` | `vor.vi` |
| `XOR` | 按位异或 | `vxor.vv` | `vxor.vx` | `vxor.vi` |
| `SLL` | 左移，低位补零 | `vsll.vv` | `vsll.vx` | `vsll.vi` |
| `SRL` | 逻辑右移，高位补零 | `vsrl.vv` | `vsrl.vx` | `vsrl.vi` |
| `SRA` | 算术右移，高位补符号位 | `vsra.vv` | `vsra.vx` | `vsra.vi` |

#### 根据 SRC 选择指令

每个元组独立选择后缀。向量寄存器用 `.vv`，整数寄存器用 `.vx`，立即数用 `.vi`。例如 `zero` 和 `x0` 是寄存器，`0` 是立即数。浮点寄存器不能作为 `SRC`，ABI 名 `fp` 是整数寄存器 `x8` 的别名。

对于内联汇编的命名操作数，按编译器替换后的值选择后缀。例如 [RVV 二元内核](../src/rvv/inner-kernel/spe_binary_inner_kernel.h#L582-L627) 用 `"r"` 约束传入 `%[inv_mant_mask]`，因此 `SPE_ASM_BIT(AND, (v8, v8, %[inv_mant_mask]))` 应生成 `vand.vx`。

```c
SPE_ASM_BIT(XOR, (v16, v0, v8), (v18, v2, a0), (v20, v4, -1))
```

```asm
vxor.vv v16, v0, v8
vxor.vx v18, v2, a0
vxor.vi v20, v4, -1
```

- `AND`、`OR`、`XOR` 的立即数范围为 `-16…15`，按[有符号 5 位立即数](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L2024-L2030)扩展到 SEW。上例最后一项对 `v4` 按位取反。在 `e8` 下，`AND` 配合 `15` 保留低四位，配合 `-16` 保留高四位。
- `SLL`、`SRL`、`SRA` 的立即数范围为 `0…31`。三种源形式都只取移位量的低 `log₂(SEW)` 位。例如 `e8` 下移位量 `9` 等效于 `1`。在 `e64` 下需要移位 `32…63` 位时，使用寄存器传入移位量。参见 [RVV 位运算与同宽移位](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L2336-L2378)。

超出编码范围的立即数应在汇编时报错。调用者可以先将常量装入整数寄存器，再传给 `SRC`。

#### 将两个 4 位值打包为一个字节

[IME2 X4X4 后处理](../src/ime2/micro-kernel/spe_mmt4d_quantize_x4x4_asm.h#L235-L241) 在 `e8, m1` 下先保留 `v24` 和 `v25` 各元素的低四位，再将 `v25` 左移四位，按位或到 `v24`。例如同一位置的两个输入分别为 `0x0A` 和 `0x03` 时，`v24` 中的结果为 `0x3A`。

```c
SPE_ASM_BIT(AND, (v24, v24, 15), (v25, v25, 15))
SPE_ASM_BIT(SLL, (v25, v25, 4))
SPE_ASM_BIT(OR,  (v24, v24, v25))
```

也可以只把第一行改写为下面的形式。`ZIP` 将目标和源按位置配对，`PRODUCT` 给每对寄存器追加同一个掩码 `15`。

```c
SPE_ASM_BIT(AND,
    SPE_ASM_PRODUCT((SPE_ASM_ZIP((v24, v25), (v24, v25))), (15)))
```

两种写法预期生成相同的四条指令。

```asm
vand.vi v24, v24, 15
vand.vi v25, v25, 15
vsll.vi v25, v25, 4
vor.vv  v24, v24, v25
```

首版只处理无掩码的同宽操作。掩码寄存器之间的逻辑运算、带舍入的移位和缩位移位均不在范围内。仅需截取低半部分时，使用 [`SPE_ASM_CVT`](#rvv-类型转换-cvt) 的整数截断形式。

### RVV 二元算术 ARITH

**规划中，尚未实现。** `SPE_ASM_ARITH` 首版计划支持 9 种操作、39 种指令形式，每个元组按书写顺序生成一条同宽 RVV 指令。

```text
SPE_ASM_ARITH(OP, TYPE, (VD, VS2, SRC), ...)
```

`OP` 和元素类型 `TYPE` 作用于本次调用的全部元组。调用者设置 `vl` 和 `vtype`，确保 SEW 与 `TYPE` 的位宽一致。例如 `i32`、`u32` 和 `f32` 都使用 `e32`。

每个元组按 `(VD, VS2, SRC)` 排列。`VD` 是目标向量，`VS2` 是源向量。`SRC` 决定指令后缀，可以是向量寄存器（`.vv`）、整数寄存器（`.vx`）、浮点寄存器（`.vf`）或有符号 5 位立即数（`.vi`，范围 `-16…15`）。具体可用形式取决于 `OP` 和 `TYPE`。

| OP | 逐元素计算 | 整数指令 | 浮点指令 |
| --- | --- | --- | --- |
| `ADD` | `VS2 + SRC` | `vadd.vv`、`vadd.vx`、`vadd.vi` | `vfadd.vv`、`vfadd.vf` |
| `SUB` | `VS2 - SRC` | `vsub.vv`、`vsub.vx` | `vfsub.vv`、`vfsub.vf` |
| `RSUB` | `SRC - VS2` | `vrsub.vx`、`vrsub.vi` | `vfrsub.vf` |
| `MUL` | `VS2 * SRC` | `vmul.vv`、`vmul.vx` | `vfmul.vv`、`vfmul.vf` |
| `DIV` | `VS2 / SRC` | `vdiv.vv`、`vdiv.vx`、`vdivu.vv`、`vdivu.vx` | `vfdiv.vv`、`vfdiv.vf` |
| `RDIV` | `SRC / VS2` | — | `vfrdiv.vf` |
| `REM` | `VS2 % SRC` | `vrem.vv`、`vrem.vx`、`vremu.vv`、`vremu.vx` | — |
| `MIN` | `min(VS2, SRC)` | `vmin.vv`、`vmin.vx`、`vminu.vv`、`vminu.vx` | `vfmin.vv`、`vfmin.vf` |
| `MAX` | `max(VS2, SRC)` | `vmax.vv`、`vmax.vx`、`vmaxu.vv`、`vmaxu.vx` | `vfmax.vv`、`vfmax.vf` |

整数 `DIV`、`REM`、`MIN`、`MAX` 按 `TYPE` 的符号选择指令，例如 `MAX` 对 `i32` 使用 `vmax`，对 `u32` 使用 `vmaxu`。整数 `MUL` 只保留乘积低位，首版不包含 `MULH` 系列。参见 [RVV 整数运算](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L2156-L2633)和[浮点运算](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L2961-L3244)。

#### 用 ZIP 逐项配对，用 PRODUCT 共享标量

下面的示例假设已配置 `e32, m1`。`ADD` 用三个等长列表依次配对目标、源向量和加数。`MUL` 先用 `ZIP` 配对目标和源向量，再用 `PRODUCT` 给每一对追加同一个浮点标量 `fa0`。

```c
SPE_ASM_ARITH(ADD, i32,
    SPE_ASM_ZIP((SPE_ASM_VPR(v16, v20, 2)), (v0, v2, v4), (v8, a0, -1)))

SPE_ASM_ARITH(MUL, f32,
    SPE_ASM_PRODUCT((SPE_ASM_ZIP((v22, v24), (v10, v12))), (fa0)))
```

预期生成的汇编如下。

```asm
vadd.vv  v16, v0, v8
vadd.vx  v18, v2, a0
vadd.vi  v20, v4, -1
vfmul.vf v22, v10, fa0
vfmul.vf v24, v12, fa0
```

`RSUB` 和 `RDIV` 保持元组顺序，只改变计算方向。例如 `SPE_ASM_ARITH(RSUB, i32, (v16, v8, a0))` 预期生成 `vrsub.vx v16, v8, a0`，逐元素计算 `a0 - v8[i]`。

### RVV 向量归约 REDUCE

**规划中，尚未实现。** `SPE_ASM_REDUCE` 首版覆盖 8 种操作、12 条 RVV 同宽归约指令。每个三元组生成一条无掩码的 `.vs` 指令，按书写顺序执行。

```text
SPE_ASM_REDUCE(OP, TYPE, (VD, VS2, INIT), ...)
```

`OP` 和 `TYPE` 作用于全部元组。三个操作数都传向量寄存器名。以 `SPE_ASM_REDUCE(SUM, i32, (v16, v8, v16))` 为例，若 `v16[0]` 初值为 10，`vl = 3`，`v8` 的前三项为 1、2、3，执行后 `v16[0]` 为 16。

| 字段 | 含义 |
| --- | --- |
| `VD` | 结果写入 `VD[0]`，其余元素遵循尾部策略。可与 `INIT` 相同，便于跨批次累加。 |
| `VS2` | 输入向量寄存器组的起始寄存器，按当前 LMUL 对齐。 |
| `INIT` | 从单个向量寄存器的第 0 个元素读取初值。调用者提前设置，宏不自动清零。 |

调用者设置 `vl`、`vtype`，确保 `vstart = 0`。`VD` 和 `INIT` 各占一个向量寄存器，不受 LMUL 对齐限制。**当 `vl = 0` 时，目标保持原值**，即使 `VD` 与 `INIT` 不同也不会复制初值。参见 [RVV 归约操作数规则](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L3469-L3514)。

`TYPE` 取归约时 `VS2` 的元素类型，位宽与当前 SEW 一致。例如 [FP16 求和内核](../src/rvv/inner-kernel/spe_reduce_inner_kernel.h#L163-L181) 先将输入累加到 FP32，再以 `e32, m8` 执行归约，所以这一条应写成 `SPE_ASM_REDUCE(OSUM, f32, (v16, v8, v16))`。

| OP | 有符号整数 | 无符号整数 | 浮点 |
| --- | --- | --- | --- |
| `SUM` | `vredsum.vs` | `vredsum.vs` | — |
| `OSUM` | — | — | `vfredosum.vs` |
| `USUM` | — | — | `vfredusum.vs` |
| `MIN` | `vredmin.vs` | `vredminu.vs` | `vfredmin.vs` |
| `MAX` | `vredmax.vs` | `vredmaxu.vs` | `vfredmax.vs` |
| `AND` | `vredand.vs` | `vredand.vs` | — |
| `OR` | `vredor.vs` | `vredor.vs` | — |
| `XOR` | `vredxor.vs` | `vredxor.vs` | — |

整数 `SUM` 溢出时只保留低 SEW 位。浮点求和必须显式选择顺序，直接传 `SUM` 不合法。表中 `—` 表示不支持该组合。

- `OSUM` 从 `INIT[0]` 开始，按元素索引递增的顺序累加，见 [FP32 求和](../src/rvv/inner-kernel/spe_reduce_inner_kernel.h#L192-L204)。
- `USUM` 允许硬件使用归约树，浮点舍入结果可能与 `OSUM` 不同，见 [Softmax](../src/rvv/inner-kernel/spe_softmax_nc_inner_kernel.h#L211-L214)。旧助记符 `vfredsum.vs` 是 `vfredusum.vs` 的别名，迁移时选择 `USUM`。参见 [RVV 浮点归约规则](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L3550-L3635)。

#### 用 MV_S 设置初值并读取结果

[量化 Softmax](../src/rvv/inner-kernel/spe_softmax_nc_quantize_single_inner_kernel.h#L370-L376) 在 `e16, m1` 且 `vl > 0` 时，将 `v8[0]` 置零，对 `v20` 求和，再把结果读到 `t1`。

```c
SPE_ASM_MV_S((v8, zero))
SPE_ASM_REDUCE(SUM, u16, (v8, v20, v8))
SPE_ASM_MV_S((t1, v8))
```

```asm
vmv.s.x    v8, zero
vredsum.vs v8, v20, v8
vmv.x.s    t1, v8
```

在 RV64 上，[`vmv.x.s` 会将 16 位结果符号扩展到 64 位](https://github.com/riscvarchive/riscv-v-spec/blob/master/v-spec.adoc#L4030-L4035)。原内核随后执行 `slli t1, t1, 48` 和 `srli t1, t1, 48`，保留无符号结果。

#### 用 ZIP 和 PRODUCT 共享初值

以 [LayerNorm 的两条归约](../src/rvv/inner-kernel/spe_layernorm_inner_kernel.h#L161-L169) 为例，`v16` 和 `v8` 各自原地求和，共用已清零的 `v4[0]`。下面只展示两组操作数的关系，省略原内核穿插的标量计算和存储。

```c
SPE_ASM_REDUCE(OSUM, f32,
    SPE_ASM_PRODUCT((SPE_ASM_ZIP((v16, v8), (v16, v8))), (v4)))
```

```asm
vfredosum.vs v16, v16, v4
vfredosum.vs v8, v8, v4
```

## 从类 PTX 指令到类 CUTLASS 微内核

开发顺序为 **类 PTX 指令层 → 架构适配层 → 类 CuTe 布局与分块层 → 类 CUTLASS 微内核组合层**。目标是让调用者只需描述矩阵块和计算关系。布局层根据后端约束推导寄存器，微内核组合层安排执行顺序。

目前工程处于指令层。已有的 `SPE_ASM_*` 宏直接生成 RISC-V 内联汇编，调用者显式指定寄存器。上表的三个宏继续补齐这一层。下文的分层接口是 SPE 的设计草案，PTX、CuTe 和 CUTLASS 仅表示借鉴的设计思路。

### 微内核分层架构图

从上往下读图，可以看到一次 `gemm<Arch>` 调用如何通过布局和寄存器映射落到目标指令。开发时按相反的顺序，先实现底层指令，再逐层组合微内核。

```text
                             Kernel
                                │
             ┌──────────────────▼──────────────────┐
             │        类 CUTLASS 微内核组合        │
             │         Mainloop / Epilogue         │
             └──────────────────┬──────────────────┘
                                │
             ┌──────────────────▼──────────────────┐
             │         类 CuTe 布局与分块          │
             │         gemm<Arch>(A, B, C)         │
             │          Layout / Fragment          │
             │          Tile / MMA / Copy          │
             └──────────────────┬──────────────────┘
                                │
             ┌──────────────────▼──────────────────┐
             │    架构适配  Architecture Traits    │
             │   指令形状 / 寄存器组 / 对齐约束    │
             └──────────────────┬──────────────────┘
                                │
             ┌──────────────────▼──────────────────┐
             │            类 PTX 指令层            │
             │              SPE_ASM_*              │
             └──────────────────┬──────────────────┘
                                │
        ┌───────────────────────┴─────────┐
        ▼                                 ▼
  通用向量操作                      矩阵乘加指令
    MV / CVT                         SPE_ASM_MM
        │                                 │
        │             ┌─────────┬─────────┼─────────┬─────────┐
        │             │         │         │         │         │
       RVV          IME1      IME2       AME       XME       VME
        │             │         │         │         │         │
        └─────────────┴─────────┼─────────┴─────────┴─────────┘
                                ▼
                            Hardware
```

同一个微内核可以同时使用两条分支。例如 IME2 量化内核可用 RVV 指令转换数据类型，用 IME2 指令完成矩阵乘加。图中列出的是规划覆盖的后端，当前分支已实现 IME2 的 `SPE_ASM_MM`。

| 层次 | 负责的工作 | 以矩阵乘加为例 |
| --- | --- | --- |
| 类 PTX 指令层 | 用类型、属性和操作数元组表达指令 | `PRODUCT` 组合左右输入，`ZIP` 配上累加器，`SPE_ASM_MM` 生成目标汇编 |
| 架构适配层（Architecture Traits） | 声明支持的类型、单条指令的 M×N×K 形状、寄存器类别、组宽和对齐要求 | 选择后端实现，给出输入与累加器的可用寄存器组 |
| 类 CuTe 布局与分块层 | 用 `Layout` 描述坐标映射，用 `Fragment` 表示寄存器中的数据片段 | 根据分块坐标推导 `Copy` 的搬运位置和 `MMA` 的乘加操作数 |
| 类 CUTLASS 微内核组合层 | 组合初始化、K 维主循环、后处理和写回 | 复用同一段乘加主循环，按输出要求选择偏置、缩放、裁剪和量化操作 |

### 从 `gemm<Arch>` 到五个后端的 `SPE_ASM_MM`

固定一个 K 分块，取两个左输入片段 `A[0..1]`、两个右输入片段 `B[0..1]`，更新四个累加器片段 `C[m,n] += A[m] × B[n]`。调用者选择后端，寄存器编号由布局层根据后端约束推导。

```cpp
// 类 CuTe 接口草案。A、B、C 携带元素类型和片段布局。
gemm<Arch>(A, B, C);

// 同一次调用的显式写法，依次指定后端、左右输入类型、累加类型和 M、N 方向的片段数。
gemm<Arch, i8, i8, i32, 2, 2>(A, B, C);
```

这里的 **2×2 表示输出片段数**。每个片段覆盖的元素数和单次累加的 K 长度由后端决定。例如 XME 示例每轮处理 K16，VME 示例每轮处理 K4。要累加同样的 K16，后者需更新同一组累加器四轮。

#### 按 `Arch` 绑定寄存器

表中列出各示例使用的寄存器或寄存器组首。`C` 一列始终按逻辑行排列，最后一列决定发射指令时先切换哪个输入。

| 调用 | `A[0], A[1]` | `B[0], B[1]` | `C[0,0], C[0,1]` / `C[1,0], C[1,1]` | 遍历顺序 |
| --- | --- | --- | --- | --- |
| `gemm<XME>(A, B, C)` | `v0, v4` | `v8, v12` | `mt0, mt4` / `mt8, mt12` | 按列，先切换 A |
| `gemm<VME>(A, B, C)` | `v0, v1` | `v8, v9` | `mt0, mt4` / `mt8, mt12` | 按列，先切换 A |
| `gemm<AME>(A, B, C)` | `tr2, tr3` | `tr0, tr1` | `acc0, acc1` / `acc2, acc3` | 按行，先切换 B |
| `gemm<IME1>(A, B, C)` | `v8, v9` | `v0, v1` | `v16, v18` / `v24, v26` | 按行，先切换 B |
| `gemm<IME2>(A, B, C)` | `v2, v3` | `v8, v9` | `v16, v18` / `v24, v26` | 按行，先切换 B |

XME 的 `A[0]` 占用连续的 `v0、v1、v2、v3`，VME 的 `A[0]` 占用交错的 `v0、v2、v4、v6`，因此两者的 `A[1]` 分别从 `v4` 和 `v1` 开始。[IME1](../src/ime1/micro-kernel/spe_mmt4d_quantize_x8x8_asm.h#L822) 和 [IME2](../src/ime2/micro-kernel/spe_mmt4d_quantize_x8x4_asm.h#L65) 取各自 2×4 布局的前两个列片段，保留原来的行跨度，第二行仍从 `v24` 开始。

#### 五个后端的 `SPE_ASM_MM` 调用与目标汇编

五个后端共用 `SPE_ASM_MM(LHS_TYPE, RHS_TYPE, ACC_TYPE, ...)` 的调用约定。每个元组都按 **`(ACC, LHS, RHS)`** 排列。下面将五个独立编译单元的写法放在一起，右侧注释给出对应的输出坐标和汇编指令。示例只列乘加，省略穿插的访存和地址更新。

**当前分支仅 [IME2](../src/ime2/spe_kernel_asm.h#L16) 已实现该宏。** 其余四个后端展示拟议的宏调用和已有手写内核中的目标指令。各编译单元通过后端头文件选择宏定义，`namespace` 仅区分示例中的 C++ 名称。

```cpp
namespace xme {
inline constexpr char mm_2x2[] =
    SPE_ASM_MM(i8, i8, i32,
        (mt0,  v0, v8),     // C[0,0]  smt.vtmms.tvv mt0, v0, v8
        (mt8,  v4, v8),     // C[1,0]  smt.vtmms.tvv mt8, v4, v8
        (mt4,  v0, v12),    // C[0,1]  smt.vtmms.tvv mt4, v0, v12
        (mt12, v4, v12));   // C[1,1]  smt.vtmms.tvv mt12, v4, v12
}

namespace vme {
inline constexpr char mm_2x2[] =
    SPE_ASM_MM(i8, i8, i32,
        (mt0,  v0, v8),     // C[0,0]  vtmms.tvv mt0, v0, v8
        (mt8,  v1, v8),     // C[1,0]  vtmms.tvv mt8, v1, v8
        (mt4,  v0, v9),     // C[0,1]  vtmms.tvv mt4, v0, v9
        (mt12, v1, v9));    // C[1,1]  vtmms.tvv mt12, v1, v9
}

namespace ame {
inline constexpr char mm_2x2[] =
    SPE_ASM_MM(i8, i8, i32,
        (acc0, tr2, tr0),   // C[0,0]  mmacc.w.b acc0, tr0, tr2
        (acc1, tr2, tr1),   // C[0,1]  mmacc.w.b acc1, tr1, tr2
        (acc2, tr3, tr0),   // C[1,0]  mmacc.w.b acc2, tr0, tr3
        (acc3, tr3, tr1));  // C[1,1]  mmacc.w.b acc3, tr1, tr3
}

namespace ime1 {
inline constexpr char mm_2x2[] =
    SPE_ASM_MM(i8, i8, i32,
        (v16, v8, v0),      // C[0,0]  smt.vmadot v16, v8, v0
        (v18, v8, v1),      // C[0,1]  smt.vmadot v18, v8, v1
        (v24, v9, v0),      // C[1,0]  smt.vmadot v24, v9, v0
        (v26, v9, v1));     // C[1,1]  smt.vmadot v26, v9, v1
}

#include "ime2/spe_kernel_asm.h"
namespace ime2 {
inline constexpr char mm_2x2[] =
    SPE_ASM_MM(i8, i8, i32,
        (v16, v2, v8),      // C[0,0]  smt.vmadot v16, v2, v8, i8
        (v18, v2, v9),      // C[0,1]  smt.vmadot v18, v2, v9, i8
        (v24, v3, v8),      // C[1,0]  smt.vmadot v24, v3, v8, i8
        (v26, v3, v9));     // C[1,1]  smt.vmadot v26, v3, v9, i8
}
```

以 `C[1,0]` 为例，XME 和 VME 在第二条指令更新 `mt8`，AME 在第三条更新 `acc2`，IME1 和 IME2 在第三条更新 `v24`。AME 示例中右源在前，因此后端将 `(acc2, tr3, tr0)` 输出为 `mmacc.w.b acc2, tr0, tr3`。IME2 则在三个寄存器后追加位宽 `i8`。

布局层可以用已有的操作数宏生成这些元组。按列遍历时，用三列 `ZIP` 分别指定累加器、左输入和右输入的顺序。按行遍历时，用 `PRODUCT` 枚举输入对，再用 `ZIP` 配上累加器。

```c
// XME，按列生成上面的四个元组
SPE_ASM_ZIP((mt0, mt8, mt4, mt12), (v0, v4, v0, v4), (v8, v8, v12, v12))

// IME2，按行生成上面的四个元组
SPE_ASM_ZIP((v16, v18, v24, v26), (SPE_ASM_PRODUCT((v2, v3), (v8, v9))))
```

XME、VME 的参考序列取自提交 `ed218c7`，AME 取自提交 `cdba9d1`。对应文件为各后端的 `src/<arch>/asm/spe_mmt4d_quantize_v2_asm.h`。

#### `gemm<Arch>` 在五个后端的最终汇编

下面直接对照同一次 `gemm` 调用在五个后端的乘加代码。假设本轮 K 分块的输入已装入上表指定的寄存器，累加器已初始化或保留了上一轮的结果。

```cpp
gemm<Arch, i8, i8, i32, 2, 2>(A, B, C);
```

按 `gemm` 接口草案，编译时由 `Arch` 选定其中一组。每组四条指令各更新一个输出片段。IME2 展示当前 `SPE_ASM_MM` 的实际展开，其余四组展示对应手写内核的目标汇编。

```asm
# gemm<XME>(A, B, C)
smt.vtmms.tvv mt0,  v0, v8
smt.vtmms.tvv mt8,  v4, v8
smt.vtmms.tvv mt4,  v0, v12
smt.vtmms.tvv mt12, v4, v12

# gemm<VME>(A, B, C)
vtmms.tvv mt0,  v0, v8
vtmms.tvv mt8,  v1, v8
vtmms.tvv mt4,  v0, v9
vtmms.tvv mt12, v1, v9

# gemm<AME>(A, B, C)
mmacc.w.b acc0, tr0, tr2
mmacc.w.b acc1, tr1, tr2
mmacc.w.b acc2, tr0, tr3
mmacc.w.b acc3, tr1, tr3

# gemm<IME1>(A, B, C)
smt.vmadot v16, v8, v0
smt.vmadot v18, v8, v1
smt.vmadot v24, v9, v0
smt.vmadot v26, v9, v1

# gemm<IME2>(A, B, C)
smt.vmadot v16, v2, v8, i8
smt.vmadot v18, v2, v9, i8
smt.vmadot v24, v3, v8, i8
smt.vmadot v26, v3, v9, i8
```

### 从单个分块组合完整微内核

回到 [IME2 X8X4 的完整分块](../src/ime2/spe_mmt4d_quantize_x8x4.cc#L28)，将右输入从两个片段扩展到四个，得到 `gemm<IME2, i8, i8, i32, 2, 4>(A, B, C)`。类 CUTLASS 层沿用[现有调用顺序](../src/ime2/inner-kernel/spe_mmt4d_quantize_x8x4_inner_kernel.h#L33)，将八组乘加放入 K 维主循环。累加器跨轮保留，偏置和重量化在全部 K 分块累加完成后执行一次。

```text
初始化累加器（列和或零）
    ↓
遍历 K 分块 ── 每轮加载输入、解包权重、执行 2×4 组乘加
    ↓
反量化 → 可选偏置 → 裁剪 → 重量化 → 重排与饱和缩位
    ↓
按有效行列数写回
```

先对照现有汇编，核对八组操作数的顺序和 512 个输出元素的位置，再验证完整微内核的整块和尾块结果。预取、双缓冲和寄存器复用留到计算顺序与数值结果对齐后单独评估。

## MMT4D 后处理与 EPILOGUE_TYPE 强绑定

**设计草案，尚未迁移。** 对于同一后端、输入类型和分块形状，所有后处理共用一个 inner kernel 模板。以 IME2 的 S8 × S8、`M16N32K16` 为例，`Epilogue` 决定执行哪些后处理，`OutType` 决定输出精度和存储方式。相同的反量化组合可以分别输出 FP16 或 FP32。

**调用者选择与实际计算一致的 `EPILOGUE_TYPE_*`。** 设置某一位时，调用者必须提供该阶段所需的有效参数。未设置时，内核跳过该阶段。以偏置为例，`ADD_BIAS` 已置位却传入 `nullptr` 属于调用错误，内核不会根据指针值切换到无偏置路径。

| [后处理标志](../inc/spe_kernel_op_types.h#L141-L156) | 调用者保证 | 内核行为 |
| --- | --- | --- |
| `ADD_BIAS` | 当前输出块的偏置地址有效 | 加载偏置并加到对应输出通道 |
| `PReLU` | 提供斜率 `alpha` | 对负值应用斜率 |
| `MinMaxClip` | 提供对应数值域的上下界 | 按当前路径的顺序裁剪 |
| `InplaceADD` | 原输出可读，相关量化参数有效 | 读取原输出并累加 |
| `REQUANT` | 提供重量化所需的缩放参数和零点 | 重量化并写回整数结果 |
| `DEQUANT` | 提供反量化所需的缩放参数 | 反量化并按 `OutType` 写回 |

### .cc 共用分块调度，每种分块形状独立实现 inner kernel

固定后端和输入类型后，`.cc` 共用一套常规 M/N 分块循环，按 `Block` 在编译期选择对应的 inner kernel。**每种分块形状有独立的寄存器布局、K 维计算循环和写回实现。** 同一形状支持的后处理共用该形状的模板，由 `OutType` 和 `Epilogue` 特化。

```text
func_table
    └── .cc  共用 M/N 分块循环、地址和尾块计算
          ├── M16N32K16  →  inner_kernel_m16n32k16<OutType, Epilogue>
          └── M32N32K16  →  inner_kernel_m32n32k16<OutType, Epilogue>
```

例如 IME2 S8 × S8 的 [M16N32K16](../src/ime2/inner-kernel/spe_mmt4d_quantize_x8x8_inner_kernel.h#L12-L40) 和 [M32N32K16 HP](../src/ime2/inner-kernel/spe_mmt4d_quantize_x8x8_hp_inner_kernel.h#L9-L28) 分别实现计算和后处理，两者都可以复用 `SPE_ASM_*` 指令宏。在 `M16N32K16` 内，从 FP32 反量化输出切换到 FP16 时，`.cc` 按输出类型计算地址，同一个 inner kernel 模板按输出类型选择转换和写回指令。

下面是这两种形状的调度伪代码。`Block` 使用项目已有的 [`mb`、`nb`、`kb` 定义](../src/spe_kernel_def.h#L61-L77)。示例沿用 [V2 入口](../src/ime2/spe_mmt4d_quantize_v2.cc#L22-L69) 先遍历 N、再遍历 M 的顺序，使同一列块的 RHS、缩放和偏置地址可以跨行块复用。`params` 表示当前块所需的参数。

```cpp
template <typename OutType, typename Block, size_t Epilogue>
void spe_mmt4d_quantize_s8s8(/* 输入、输出、步长、尺寸和后处理参数 */) {
    constexpr int64_t mb = Block::mb, nb = Block::nb, kb = Block::kb;
    const int64_t kc = (k + kb - 1) / kb;

    for (int64_t ni = 0; ni < n; ni += nb) {
        const int64_t nr = std::min(n - ni, nb);
        const int64_t nc = (epilogue_n_offset + ni) / nb;
        // 定位 RHS，按 Block 和 Epilogue 准备第 nc 列块所需的参数。

        for (int64_t mi = 0; mi < m; mi += mb) {
            const int64_t mr = std::min(m - mi, mb);
            // 定位 LHS、输出和可选行和，将当前块的参数汇入 params。
            if constexpr (std::is_same_v<Block, spe_kernel_block_m16n32k16>) {
                inner_kernel_m16n32k16<OutType, Epilogue>(
                    lhs_ptr, rhs_ptr, out_ptr, out_stride, kc, mr, nr, params);
            } else {
                static_assert(std::is_same_v<Block, spe_kernel_block_m32n32k16>);
                inner_kernel_m32n32k16<OutType, Epilogue>(
                    lhs_ptr, rhs_ptr, out_ptr, out_stride, kc, mr, nr, params);
            }
        }
    }
}
```

**尾块沿用选定的 inner kernel。** 例如 `M=19, N=35, K=48` 使用 `M16N32K16` 时，`kc=3`。上述循环依次传入 `(mr, nr) = (16, 32)、(3, 32)、(16, 3)、(3, 3)`。最后一个尾块仍调用 `inner_kernel_m16n32k16`，由 `mr=3`、`nr=3` 限定写回范围。

**复用范围。** 当前 V2 入口已对 `NONE` 和带偏置的反量化共用分块循环，其他组合仍转调已有实现。设计中保留 [单个 K 块和 K=32 的优化路径](../src/ime2/spe_mmt4d_quantize_x8x8.cc#L181-L222)，由 `.cc` 在常规循环前检查适用条件。[Swish 路径](../src/ime2/spe_mmt4d_quantize_x8x8.cc#L487-L532) 目前仍采用标量计算。

## 验证展开结果

在仓库根目录执行以下命令，可单独检查操作数的括号、顺序和数量。

```sh
cc -Isrc -E -P -x c - <<'EOF'
#include "spe_kernel_asm_operands.h"
SPE_ASM_ZIP((SPE_ASM_VPR(v16, v22, 2)),
            (SPE_ASM_PRODUCT((v2, v3), (v8, v9))))
EOF
```

预期输出为 `(v16, v2, v8), (v18, v2, v9), (v20, v3, v8), (v22, v3, v9)`，空白可能不同。

`SPE_ASM_MV` 和 `SPE_ASM_MV_S` 在汇编阶段才选择具体指令，预处理结果中会保留 `.macro` 和 `.irpc`。要查看最终指令，用目标工具链编译为 `.o`，再用配套的 `objdump -d` 反汇编。IME2 指令需要支持该扩展的汇编器。集成到内核时还要核对寄存器组对齐、源与目标的重叠限制，以及内联汇编的输入、输出和 clobber 声明。
