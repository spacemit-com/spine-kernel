// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void spe_pack_slide_shuffle(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),  //
                            const MemRef2D * outs,                      //
                            STATIC_RANGE_ARGS(in_size, 2),              //
                            const std::array<int64_t, 4> * out_sizes,   //
                            STATIC_RANGE_ARGS(in_slide, 2),             //
                            int64_t dilation,                           //
                            void *  pad_raw) {
    if (dilation != 1 && dilation != 3 && dilation != 5) {
        return;
    }

    const int64_t slide0 = in_slide[0];

    for (int64_t g = 0; g < dilation; ++g) {
        int64_t group_in_slide0 = (slide0 - g + dilation - 1) / dilation;
        int64_t first_input_row = g - slide0 + group_in_slide0 * dilation;
        int64_t group_in_size0 =
            (in_size[0] > first_input_row) ? ((in_size[0] - first_input_row + dilation - 1) / dilation) : 0;
        std::array<int64_t, 2> group_in_stride = { in_stride[0] * dilation, in_stride[1] };
        std::array<int64_t, 2> group_in_size   = { group_in_size0, in_size[1] };
        std::array<int64_t, 2> group_in_slide  = { group_in_slide0, in_slide[1] };
        void *                 out_ptr         = outs[g].ptr;
        int64_t                out_offset      = outs[g].offset;
        std::array<int64_t, 2> out_stride      = outs[g].stride;

        spe_pack_slide_v2(
            ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>(reinterpret_cast<const std::array<std::byte, 1> *>(
                byte_offset(in, in_offset + first_input_row * in_stride[0]))),
            group_in_stride,
            PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>(
                reinterpret_cast<std::array<std::byte, 1> *>(byte_offset(out_ptr, out_offset))),
            out_stride, group_in_size, { out_sizes[g][0], out_sizes[g][1] }, group_in_slide, pad_raw);
    }
}

spe_pack_slide_shuffle_function_def get_spe_pack_slide_shuffle_function(const uint64_t march,
                                                                        const size_t   in_element_bytes,
                                                                        const size_t   out_element_bytes,
                                                                        const size_t   mb,
                                                                        const size_t   nb,
                                                                        const bool     perm_inner,
                                                                        const bool     perm_outer) {
    (void) march;

    if (in_element_bytes != 1 || out_element_bytes != 1 || mb != 16 || nb != 16 || perm_inner || perm_outer) {
        return nullptr;
    }

    return spe_pack_slide_shuffle<1, 1, 16, 16, false, false>;
}

}  // namespace mlir::speir::spekernel::scalar
