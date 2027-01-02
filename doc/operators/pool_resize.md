# 池化与插值

[接口索引](INDEX.md) · [公共声明](../../inc/spe_kernel_decl.h) · [用例](../../tests/unit-tests/common)

包含 `<spe_kernel_cxx.h>`，在 `mlir::speir::spekernel` 中选择 `scalar::` 或 `rvv::` 的显式实例。调用方负责检查构建及设备能力。以下接口均由调用方划分输出范围，不在内核内分配线程。

## 池化与插值工作区

Pool2D 和深度卷积共用行指针表。表长至少为 `(oh-1)*sh+(kh-1)*dh+1`。每行指针已指向当前通道块的第一列有效数据，整行填充用空指针。横向有效区间为 `[valid_w_begin,valid_w_end)`，输入列距和输出行列距均按元素计。表及底层数据在调用完成前保持有效。

### spe_pool2d_avg_nc

FP16、FP32。模板参数依次为类型、NB、窗口高宽、步幅、膨胀和后处理标记。`count_include_pad` 决定填充值是否计入除数。`EPILOGUE_TYPE_NONE` 保留负值，`EPILOGUE_TYPE_MINMAXCLIP` 在这个接口仅表示 ReLU。

### spe_pool2d_max_nc

FP16、FP32、INT8。只对有效采样点取最大值。浮点填充不应将全负窗口的结果抬到零。

### spe_pool2d_avg_quantize_nc

INT8。行表和除数规则同普通平均池化，末尾依次传输入比例、输入零点、输出比例、输出零点。

### spe_poolnd_avg_nc

### spe_poolnd_max_nc

### spe_poolnd_avg_quantize_nc

任意空间维度由调用方整理有效采样点指针表。每个指针指向连续的 channels 项，每次写一个输出位置。最大池化支持 FP16、FP32、INT8。普通平均池化用 FP32 累加，支持 FP16、FP32。平均池化单独传 divisor，允许计入补零位置。量化平均池化以有效采样数扣除输入零点，按最近偶数舍入后加输出零点。

## 平均池化示例

```cpp
#include <spe_kernel_cxx.h>
int main() {
    using namespace mlir::speir::spekernel;
    float a[]={1,2}, b[]={3,6}, out[2]{};
    const float* taps[]={a,b};
    scalar::spe_poolnd_avg_nc<float>(taps,out,2,2,4);
    return out[0]!=1 || out[1]!=2;
}
```

## Resize

模板参数为类型、NB、`spe_resize_op_coordinate_mode`，最近邻另传 `spe_resize2d_nearest_mode`。支持 asymmetric 和 half_pixel 坐标（`spe_resize2d_linear_nc` 另支持 align_corners 坐标），最近邻支持 floor 和 round_prefer_floor。线性插值的 INT8 使用 scalar。具体类型和分块组合见各实现的显式实例。

依次传输入、输出、有效通道、完整输入和输出尺寸、输入视图尺寸及全局起点、输出全局起点和局部尺寸、输入和输出的空间步长。空间步长按元素计，通道连续，指针已定位到局部视图。坐标变换使用完整尺寸。调用方确保视图覆盖所需采样点。

### spe_resize1d_linear_nc
### spe_resize1d_nearest_nc

一维数组按 W 排列。

### spe_resize2d_linear_nc
### spe_resize2d_nearest_nc

二维数组按 H、W 排列。双线性插值使用相邻采样点，行距可包含填充。

### spe_resize3d_linear_nc
### spe_resize3d_nearest_nc

三维数组按 D、H、W 排列。线性模式执行三线性插值。分块输出与全局调用的对照见[多维测试](../../tests/unit-tests/common/test_resize_nd.cc)。
