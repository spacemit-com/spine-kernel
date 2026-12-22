// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include <cstring>

namespace mlir::speir::spekernel::scalar {

template <typename in_type,
          typename out_type,
          int kernel_h,
          int kernel_w,
          int stride_h,
          int stride_w,
          int dilation_h,
          int dilation_w>
auto spe_im2col_pack_2d_v2(in_type in,
                           STATIC_RANGE_ARGS(in_stride, 2),
                           out_type out,
                           STATIC_RANGE_ARGS(out_stride, 2),
                           STATIC_RANGE_ARGS(in_size, 2),
                           STATIC_RANGE_ARGS(out_size, 2),
                           int64_t                  pad_left,
                           [[maybe_unused]] int64_t pad_right,
                           int64_t                  pad_top,
                           [[maybe_unused]] int64_t pad_bottom,
                           int64_t                  output_start,
                           int64_t                  output_count,
                           void *                   pad) -> std::enable_if_t<is_pack_storage<in_type, out_type>> {
    using element_type   = typename out_type::raw_elem_t;
    constexpr int64_t mb = out_type::logical_tile_r, kb = out_type::logical_tile_c;
    constexpr int64_t bytes = sizeof(element_type);
    static_assert(kernel_h > 0 && kernel_w > 0 && stride_h > 0 && stride_w > 0 && dilation_h > 0 && dilation_w > 0);
    if (output_count == 0) {
        return;
    }
    const int64_t channels = in_stride[1] / bytes;
    SPE_ASSERT(channels > 0 && in_stride[1] % bytes == 0);
#ifndef NDEBUG
    const int64_t     height = in_size[0] + pad_top + pad_bottom, width = in_size[1] + pad_left + pad_right;
    constexpr int64_t window_h = (kernel_h - 1) * dilation_h + 1, window_w = (kernel_w - 1) * dilation_w + 1;
    SPE_ASSERT(pad_left >= 0 && pad_right >= 0 && pad_top >= 0 && pad_bottom >= 0);
    SPE_ASSERT(out_size[0] == (height < window_h ? 0 : 1 + (height - window_h) / stride_h));
    SPE_ASSERT(out_size[1] == (width < window_w ? 0 : 1 + (width - window_w) / stride_w));
    SPE_ASSERT(output_start >= 0 && output_count > 0 && output_start + output_count <= out_size[0] * out_size[1]);
#endif
    const int64_t k = kernel_h * kernel_w * channels;
    for (int64_t mi = 0; mi < output_count; mi += mb) {
        auto * block = byte_offset(out.data(), mi / mb * out_stride[0]);
        for (int64_t i = 0; i < mb; ++i) {
            const int64_t pos = output_start + mi + i;
            const int64_t y0  = pos / out_size[1] * stride_h - pad_top;
            const int64_t x0  = pos % out_size[1] * stride_w - pad_left;
            for (int64_t ki = 0; ki < k; ki += kb) {
                auto * tile = byte_offset(block, ki / kb * out_stride[1]);
                for (int64_t j = 0; j < kb; ++j) {
                    const int64_t depth = ki + j;
                    const void *  value = pad;
                    if (mi + i < output_count && depth < k) {
                        const int64_t tap = depth / channels;
                        const int64_t y   = y0 + tap / kernel_w * dilation_h;
                        const int64_t x   = x0 + tap % kernel_w * dilation_w;
                        if (y >= 0 && y < in_size[0] && x >= 0 && x < in_size[1]) {
                            value = byte_offset(in.data(), y * in_stride[0] + x * in_stride[1]) + depth % channels;
                        }
                    }
                    std::memcpy(tile + out_type::inner_tile::logical_offset(i, j), value, sizeof(element_type));
                }
            }
        }
    }
}

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t /*march*/,
                                                                   std::type_index            layout,
                                                                   const std::array<int, 2> & kernel_shape,
                                                                   const std::array<int, 2> & strides,
                                                                   const std::array<int, 2> & dilations) {
    struct spe_im2col_pack_2d_dispatch_entry_t {
        std::type_index                 layout;
        std::array<int, 2>              kernel, strides, dilations;
        spe_im2col_pack_2d_function_def func;
    };

    // clang-format off
    static const std::vector<spe_im2col_pack_2d_dispatch_entry_t> func_table = {
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {8, 8}, {8, 8}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
              8, 8, 8, 8, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
                  8, 8, 8, 8, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {16, 16}, {16, 16}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
              16, 16, 16, 16, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
                  16, 16, 16, 16, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {7, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              7, 8, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
                  7, 8, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {7, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              7, 8, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  7, 8, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {6, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              6, 8, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
                  6, 8, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {6, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              6, 8, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  6, 8, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              3, 4, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
                  3, 4, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 3}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              3, 3, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  3, 3, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              3, 4, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  3, 4, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {7, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              7, 8, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
                  7, 8, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {6, 6}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              6, 6, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
                  6, 6, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              3, 4, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
                  3, 4, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>), {3, 3}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
              3, 3, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
                  3, 3, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
              3, 4, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
                  3, 4, 2, 2, 1, 1>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>,
              3, 4, 2, 2, 1, 1,
              scalar::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>,
                  3, 4, 2, 2, 1, 1>> },
    };
    // clang-format on
    for (const auto & [dst, kernel, stride, dilation, func] : func_table) {
        if (dst == layout && kernel == kernel_shape && stride == strides && dilation == dilations) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
