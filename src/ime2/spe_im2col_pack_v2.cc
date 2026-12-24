// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_im2col_pack_x8_inner_kernel_intrinsic.h"

namespace mlir::speir::spekernel::ime2 {

template <int kernel_h, int mb> static constexpr auto im2col_ic4_intrinsic() {
    static_assert(mb == 16 || mb == 32);
    if constexpr (kernel_h == 3) {
        return mb == 16 ? _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m16n16_intrinsic :
                          _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m32n16_intrinsic;
    } else if constexpr (kernel_h == 6) {
        return mb == 16 ? _spe_im2col_pack_2d_x8_k6x8_s2x2_d1x1_m16n16_intrinsic :
                          _spe_im2col_pack_2d_x8_k6x8_s2x2_d1x1_m32n16_intrinsic;
    } else {
        static_assert(kernel_h == 7);
        return mb == 16 ? _spe_im2col_pack_2d_x8_k7x8_s2x2_d1x1_m16n16_intrinsic :
                          _spe_im2col_pack_2d_x8_k7x8_s2x2_d1x1_m32n16_intrinsic;
    }
}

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
                           int64_t pad_left,
                           int64_t pad_right,
                           int64_t pad_top,
                           int64_t pad_bottom,
                           int64_t start,
                           int64_t count,
                           void *  pad) -> std::enable_if_t<is_pack_storage<in_type, out_type>> {
    if (count <= 0) {
        return;
    }
    constexpr int64_t element_bytes = sizeof(typename in_type::elem_t);
    if constexpr (element_bytes > 1) {
        constexpr int64_t mb = out_type::tile_r, kb = out_type::tile_c;
        const int64_t     depth = kernel_h * kernel_w * (in_stride[1] / element_bytes);
        if (!has_aligned_pack_view<element_bytes>(in.data(), in_stride, in_size) ||
            !has_aligned_pack_view<element_bytes>(out.data(), out_stride,
                                                  { 1 + (count - 1) / mb, 1 + (depth - 1) / kb }) ||
            reinterpret_cast<uintptr_t>(pad) % element_bytes != 0) {
            scalar::spe_im2col_pack_2d_v2<in_type, out_type, kernel_h, kernel_w, stride_h, stride_w, dilation_h,
                                          dilation_w>(in, in_stride, out, out_stride, in_size, out_size, pad_left,
                                                      pad_right, pad_top, pad_bottom, start, count, pad);
            return;
        }
    }
    // The 3x3 specialization handles padding, partial rows and arbitrary channels itself.
    if constexpr (kernel_w != 3) {
        constexpr int64_t mb = out_type::tile_r;
        static_assert((kernel_h == 3 && kernel_w == 4) || ((kernel_h == 6 || kernel_h == 7) && kernel_w == 8));
        static_assert(sizeof(typename in_type::elem_t) == 1 && out_type::tile_c == 16 && stride_h == 2 &&
                      stride_w == 2 && dilation_h == 1 && dilation_w == 1);
        constexpr auto scalar_pack = scalar::spe_im2col_pack_2d_v2<in_type, out_type, kernel_h, kernel_w, stride_h,
                                                                   stride_w, dilation_h, dilation_w>;
        if (in_stride[1] != 4 || pad_left || pad_right || pad_top || pad_bottom) {
            scalar_pack(in, in_stride, out, out_stride, in_size, out_size, pad_left, pad_right, pad_top, pad_bottom,
                        start, count, pad);
            return;
        }
        const int64_t width       = out_size[1];
        // Assembly consumes complete image rows, packs 16 positions at a time, and hard-codes the K pitch.
        // MB32 can pair two 16-position row ends only when the interval ends on a complete M tile.
        const bool    use_row_asm = width >= mb && width % 16 == 0 && start % width == 0 && count % width == 0 &&
                                 count % mb == 0 && out_stride[1] == static_cast<int64_t>(out_type::tile_bytes);
        if (!use_row_asm) {
            int64_t full = 0;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
            full = count / mb * mb;
            if (full) {
                im2col_ic4_intrinsic<kernel_h, mb>()(const_cast<typename in_type::raw_elem_t *>(in.data()), out.data(),
                                                     in_stride[0], in_stride[1], out_stride[0], out_stride[1], width,
                                                     start, full, *static_cast<const int8_t *>(pad));
            }
#endif
            // The intrinsic loads a complete M tile even at the end of an image.
            if (full < count) {
                auto * tail = byte_offset(out.data(), full / mb * out_stride[0]);
                scalar_pack(in, in_stride, out_type(tail), out_stride, in_size, out_size, 0, 0, 0, 0, start + full,
                            count - full, pad);
            }
            return;
        }
    }
    detail::ime2_im2col_pack_2d<sizeof(typename in_type::elem_t), sizeof(typename out_type::elem_t), out_type::tile_r,
                                out_type::tile_c, kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w>(
        const_cast<typename in_type::raw_elem_t *>(in.data()), 0, in_stride, out.data(), 0, out_stride, in_size.data(),
        out_size.data(), pad_left, pad_right, pad_top, pad_bottom, start, count, pad);
}

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t                   march,
                                                                   std::type_index            layout,
                                                                   const std::array<int, 2> & kernel_shape,
                                                                   const std::array<int, 2> & strides,
                                                                   const std::array<int, 2> & dilations) {
    SpineArchInfoDef arch;
    arch.value = march;
    if (!(arch.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    struct spe_im2col_pack_2d_dispatch_entry_t {
        size_t                          vector_bytes;
        std::type_index                 layout;
        std::array<int, 2>              kernel, strides, dilations;
        spe_im2col_pack_2d_function_def func;
    };

    // clang-format off
    static const std::vector<spe_im2col_pack_2d_dispatch_entry_t> func_table = {
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {7, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              7, 8, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
                  7, 8, 2, 2, 1, 1>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {7, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              7, 8, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  7, 8, 2, 2, 1, 1>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {6, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              6, 8, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
                  6, 8, 2, 2, 1, 1>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {6, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              6, 8, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  6, 8, 2, 2, 1, 1>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              3, 4, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
                  3, 4, 2, 2, 1, 1>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              3, 4, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  3, 4, 2, 2, 1, 1>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 3}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              3, 3, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
                  3, 3, 2, 2, 1, 1>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>), {3, 3}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
              3, 3, 2, 2, 1, 1,
              ime2::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
                  3, 3, 2, 2, 1, 1>> },
    };
    // clang-format on
    for (const auto & [vlen, dst, kernel, stride, dilation, func] : func_table) {
        if ((vlen == 0 || vlen == arch.fields.vector_info) && dst == layout && kernel == kernel_shape &&
            stride == strides && dilation == dilations) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
