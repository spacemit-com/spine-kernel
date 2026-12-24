// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

template <typename in_type, typename out_type>
auto spe_pack_v2(in_type in,
                 STATIC_RANGE_ARGS(in_stride, 2),
                 out_type out,
                 STATIC_RANGE_ARGS(out_stride, 2),
                 STATIC_RANGE_ARGS(in_size, 2),
                 STATIC_RANGE_ARGS(out_size, 2),
                 void * pad) -> std::enable_if_t<is_pack_storage<in_type, out_type>> {
    static_assert(out_type::inner_tile::rank == 2);
    if (out_size[0] <= 0 || out_size[1] <= 0) {
        return;
    }
    constexpr int64_t bytes = sizeof(typename out_type::elem_t);
    if (!is_row_contiguous_pack<out_type>(in_stride, out_stride, in_size, out_size) ||
        !has_aligned_pack_view<bytes>(in.data(), in_stride, in_size) ||
        !has_aligned_pack_view<bytes>(out.data(), out_stride, out_size) ||
        reinterpret_cast<uintptr_t>(pad) % bytes != 0) {
        scalar::spe_pack_v2(in, in_stride, out, out_stride, in_size, out_size, pad);
        return;
    }
    detail::ime2_pack<sizeof(typename in_type::elem_t), sizeof(typename out_type::elem_t), out_type::tile_r,
                      out_type::tile_c, is_col_major_tile<out_type>, has_col_major_outer<out_type>>(
        const_cast<typename in_type::raw_elem_t *>(in.data()), 0, in_stride, out.data(), 0, out_stride, in_size,
        { out_size[0], out_size[1], out_type::inner_tile::sizes[0], out_type::inner_tile::sizes[1] }, pad);
}

spe_pack_function_def get_spe_pack_function_v2(uint64_t march, std::type_index layout) {
    SpineArchInfoDef arch;
    arch.value = march;
    if (!(arch.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<size_t, std::type_index, spe_pack_function_def>> func_table = {
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 16>, ColMajor>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 16>, ColMajor>>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 32>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 32>, ColMajor>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 32>, ColMajor>>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 16>, ColMajor>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 16>, ColMajor>>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 32>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 32>, ColMajor>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 32>, ColMajor>>> },
        { 128, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>,
              ime2::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>>> },
    };
    // clang-format on
    for (const auto & [vlen, dst, func] : func_table) {
        if ((vlen == 0 || vlen == arch.fields.vector_info) && dst == layout) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
