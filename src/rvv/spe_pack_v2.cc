// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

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
    constexpr int64_t bytes       = sizeof(typename out_type::elem_t);
    // The INT8 kernels with eight columns per tile use 64-bit segment stores and byte-wide loads.
    constexpr int64_t store_bytes = bytes == 1 && out_type::tile_c == 8 ? sizeof(uint64_t) : bytes;
    // The row-major 8x8 x16/x32 kernels also accept independent input and output pitches.
    constexpr bool    strided_8x8 = out_type::tile_r == 8 && out_type::tile_c == 8 && is_row_major_tile<out_type> &&
                                 !has_col_major_outer<out_type> && (bytes == 2 || bytes == 4);
    if ((!strided_8x8 && !is_row_contiguous_pack<out_type>(in_stride, out_stride, in_size, out_size)) ||
        !has_aligned_pack_view<bytes>(in.data(), in_stride, in_size) ||
        !has_aligned_pack_view<store_bytes>(out.data(), out_stride, out_size) ||
        reinterpret_cast<uintptr_t>(pad) % bytes != 0) {
        scalar::spe_pack_v2(in, in_stride, out, out_stride, in_size, out_size, pad);
        return;
    }
    detail::rvv_pack<sizeof(typename in_type::elem_t), sizeof(typename out_type::elem_t), out_type::tile_r,
                     out_type::tile_c, is_col_major_tile<out_type>, has_col_major_outer<out_type>>(
        const_cast<typename in_type::raw_elem_t *>(in.data()), 0, in_stride, out.data(), 0, out_stride, in_size,
        { out_size[0], out_size[1], out_type::inner_tile::sizes[0], out_type::inner_tile::sizes[1] }, pad);
}

spe_pack_function_def get_spe_pack_function_v2(uint64_t march, std::type_index layout) {
    SpineArchInfoDef arch;
    arch.value = march;
    if (!(arch.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<size_t, std::type_index, spe_pack_function_def>> func_table = {
        { 32, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>>> },
        { 0, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 16>, ColMajor>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 16>, ColMajor>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>>> },
        { 0, typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>>> },
        { 32, typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>,
              rvv::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>>> },
    };
    // clang-format on
    for (const auto & [vlen, dst, func] : func_table) {
        if ((vlen == 0 || vlen == arch.fields.vector_info) && dst == layout) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
