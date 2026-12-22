// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include <cstring>

namespace mlir::speir::spekernel::scalar {

template <typename in_type, typename out_type>
auto spe_pack_v2(in_type in,
                 STATIC_RANGE_ARGS(in_stride, 2),
                 out_type out,
                 STATIC_RANGE_ARGS(out_stride, 2),
                 STATIC_RANGE_ARGS(in_size, 2),
                 STATIC_RANGE_ARGS(out_size, 2),
                 void * pad) -> std::enable_if_t<is_pack_storage<in_type, out_type>> {
    using element_type   = typename out_type::raw_elem_t;
    constexpr int64_t mb = out_type::logical_tile_r, kb = out_type::logical_tile_c;
    constexpr size_t  row_axis = has_col_major_outer<out_type> ? 1 : 0;
    for (int64_t mc = 0; mc < out_size[row_axis]; ++mc) {
        const int64_t mi    = mc * mb;
        auto *        block = byte_offset(out.data(), mc * out_stride[row_axis]);
        for (int64_t kc = 0; kc < out_size[1 - row_axis]; ++kc) {
            const int64_t ki   = kc * kb;
            auto *        tile = byte_offset(block, kc * out_stride[1 - row_axis]);
            for (int64_t i = 0; i < mb; ++i) {
                for (int64_t j = 0; j < kb; ++j) {
                    const void * value = pad;
                    if (mi + i < in_size[0] && ki + j < in_size[1]) {
                        value = byte_offset(in.data(), (mi + i) * in_stride[0] + (ki + j) * in_stride[1]);
                    }
                    std::memcpy(tile + out_type::inner_tile::logical_offset(i, j), value, sizeof(element_type));
                }
            }
        }
    }
}

spe_pack_function_def get_spe_pack_function_v2(uint64_t /*march*/, std::type_index layout) {
    // clang-format off
    static const std::vector<std::tuple<std::type_index, spe_pack_function_def>> func_table = {
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<8, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 16>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 16>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 32>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 32>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D_T<16, 32>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<8, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<16, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 16>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 16>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D<32, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 16>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 16>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 32>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 32>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 2>, Tile2D_T<8, 32>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<8, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>, ColMajor>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>, ColMajor>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D_T<8, 16>, ColMajor>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<16, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D_T<16, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D_T<16, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D_T<32, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D_T<32, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D_T<32, 8>>>> },
        { typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>),
          &spe_pack_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
              scalar::spe_pack_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>>> },
    };
    // clang-format on
    for (const auto & [dst, func] : func_table) {
        if (dst == layout) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
