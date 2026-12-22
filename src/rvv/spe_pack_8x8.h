// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel::rvv::detail {
template <size_t in_element_bytes>
void Pack8x8(void *                         in,
             int64_t                        in_offset,
             const std::array<int64_t, 2> & in_stride,
             void *                         out,
             int64_t                        out_offset,
             const std::array<int64_t, 2> & out_stride,
             const std::array<int64_t, 2> & in_size,
             const std::array<int64_t, 4> & out_size,
             void *                         pad_raw) {
    static_assert(in_element_bytes == 2 || in_element_bytes == 4);
    constexpr int64_t mb = 8, kb = 8;
    using Bits               = std::conditional_t<in_element_bytes == 2, uint16_t, uint32_t>;
    const Bits    pad        = *static_cast<const Bits *>(pad_raw);
    const auto *  src        = static_cast<const uint8_t *>(in) + in_offset;
    auto *        dst        = static_cast<uint8_t *>(out) + out_offset;
    const int64_t input_rows = in_size[0], input_columns = in_size[1], mc_count = out_size[0], kc_count = out_size[1];
    const int64_t input_row_bytes = in_stride[0], input_col_bytes = in_stride[1], output_mc_bytes = out_stride[0],
                  output_kc_bytes = out_stride[1];
    const auto pack               = [&](auto contiguous) {
        for (int64_t mc = 0; mc < mc_count; ++mc) {
            for (int64_t kc = 0; kc < kc_count; ++kc) {
                auto *        block   = reinterpret_cast<Bits *>(dst + mc * output_mc_bytes + kc * output_kc_bytes);
                const int64_t columns = std::clamp<int64_t>(input_columns - kc * static_cast<int64_t>(kb), 0, kb);
                // Reuse each VL, lane mask and pad vector across all rows in the block.
                for (int64_t k = 0; k < static_cast<int64_t>(kb);) {
                    const size_t  vl    = __riscv_vsetvl_e32m2(kb - k);
                    const int64_t valid = std::clamp<int64_t>(columns - k, 0, vl);
                    if constexpr (in_element_bytes == 2) {
                        const auto fill = __riscv_vmv_v_x_u16m1(pad, vl);
                        const auto mask = __riscv_vmsltu_vx_u16m1_b16(__riscv_vid_v_u16m1(vl), valid, vl);
                        for (int64_t mr = 0; mr < static_cast<int64_t>(mb); ++mr) {
                            auto          value = fill;
                            const int64_t row   = mc * static_cast<int64_t>(mb) + mr;
                            // Entirely padded rows/blocks never form a source address.
                            if (row < input_rows && valid > 0) {
                                const auto * from = reinterpret_cast<const uint16_t *>(
                                    src + row * input_row_bytes +
                                    (kc * static_cast<int64_t>(kb) + k) * input_col_bytes);
                                if constexpr (decltype(contiguous)::value) {
                                    value = valid == vl ? __riscv_vle16_v_u16m1(from, vl) :
                                                                        __riscv_vle16_v_u16m1_tumu(mask, fill, from, vl);
                                } else {
                                    value = valid == vl ?
                                                              __riscv_vlse16_v_u16m1(from, input_col_bytes, vl) :
                                                              __riscv_vlse16_v_u16m1_tumu(mask, fill, from, input_col_bytes, vl);
                                }
                            }
                            __riscv_vse16_v_u16m1(block + mr * kb + k, value, vl);
                        }
                    } else {
                        const auto fill = __riscv_vmv_v_x_u32m2(pad, vl);
                        const auto mask = __riscv_vmsltu_vx_u32m2_b16(__riscv_vid_v_u32m2(vl), valid, vl);
                        for (int64_t mr = 0; mr < static_cast<int64_t>(mb); ++mr) {
                            auto          value = fill;
                            const int64_t row   = mc * static_cast<int64_t>(mb) + mr;
                            // Entirely padded rows/blocks never form a source address.
                            if (row < input_rows && valid > 0) {
                                const auto * from = reinterpret_cast<const uint32_t *>(
                                    src + row * input_row_bytes +
                                    (kc * static_cast<int64_t>(kb) + k) * input_col_bytes);
                                if constexpr (decltype(contiguous)::value) {
                                    value = valid == vl ? __riscv_vle32_v_u32m2(from, vl) :
                                                                        __riscv_vle32_v_u32m2_tumu(mask, fill, from, vl);
                                } else {
                                    value = valid == vl ?
                                                              __riscv_vlse32_v_u32m2(from, input_col_bytes, vl) :
                                                              __riscv_vlse32_v_u32m2_tumu(mask, fill, from, input_col_bytes, vl);
                                }
                            }
                            __riscv_vse32_v_u32m2(block + mr * kb + k, value, vl);
                        }
                    }
                    k += vl;
                }
            }
        }
    };
    if (input_col_bytes == in_element_bytes) {
        pack(std::true_type{});
    } else {
        pack(std::false_type{});
    }
}

}  // namespace mlir::speir::spekernel::rvv::detail
