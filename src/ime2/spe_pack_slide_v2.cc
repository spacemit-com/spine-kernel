// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

template <typename in_type, typename out_type>
auto spe_pack_slide_v2(in_type in,
                       STATIC_RANGE_ARGS(in_stride, 2),
                       out_type out,
                       STATIC_RANGE_ARGS(out_stride, 2),
                       STATIC_RANGE_ARGS(in_size, 2),
                       STATIC_RANGE_ARGS(out_size, 2),
                       STATIC_RANGE_ARGS(slide, 2),
                       void * pad) -> std::enable_if_t<is_pack_storage<in_type, out_type>> {
    static_assert(out_type::inner_tile::rank == 2);
    if (out_size[0] <= 0 || out_size[1] <= 0) {
        return;
    }
    if (slide[0] < 0 || slide[0] >= static_cast<int64_t>(out_type::logical_tile_r) || slide[1] != 0 ||
        !is_row_contiguous_pack<out_type>(in_stride, out_stride, in_size, out_size)) {
        scalar::spe_pack_slide_v2(in, in_stride, out, out_stride, in_size, out_size, slide, pad);
        return;
    }
    detail::ime2_pack_slide<sizeof(typename in_type::elem_t), sizeof(typename out_type::elem_t), out_type::tile_r,
                            out_type::tile_c, is_col_major_tile<out_type>, has_col_major_outer<out_type>>(
        const_cast<typename in_type::raw_elem_t *>(in.data()), 0, in_stride, out.data(), 0, out_stride, in_size,
        { out_size[0], out_size[1], out_type::inner_tile::sizes[0], out_type::inner_tile::sizes[1] }, slide, pad);
}

spe_pack_slide_function_def get_spe_pack_slide_function_v2(uint64_t march, std::type_index layout) {
    SpineArchInfoDef arch;
    arch.value = march;
    if (!(arch.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, spe_pack_slide_function_def>> func_table = {
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>),
          &spe_pack_slide_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              ime2::spe_pack_slide_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>),
          &spe_pack_slide_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              ime2::spe_pack_slide_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 16>>),
          &spe_pack_slide_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 16>>,
              ime2::spe_pack_slide_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>),
          &spe_pack_slide_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
              ime2::spe_pack_slide_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>>> },
    };
    // clang-format on
    for (const auto & [dst, func] : func_table) {
        if (dst == layout) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
