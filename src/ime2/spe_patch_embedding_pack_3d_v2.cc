// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_patch_embedding_pack_3d_v2_inner_kernel.h"

#include <cassert>
#include <cstdint>

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_patch_embedding_pack_3d_v2<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 4, 16, 16, 1, 1>(
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
    MEMREF_ARGDEF_STRIDEN_CXX(uint32_t, token_offsets, 1),
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 4),
    int64_t token_count,
    void *  pad_raw) {
    constexpr int64_t mb           = 16;
    constexpr int64_t out_mc_bytes = 128 * 16 * 8 * sizeof(_spe_fp16_);

    const auto * input_base = reinterpret_cast<const int8_t *>(in) + in_offset;
    const auto * offsets_base =
        reinterpret_cast<const uint32_t *>(reinterpret_cast<const int8_t *>(token_offsets) + token_offsets_offset);
    auto *        output_base = reinterpret_cast<int8_t *>(out) + out_offset;
    const int64_t full_blocks = token_count / mb;
    const int64_t tail        = token_count % mb;

    if (full_blocks > 0) {
        spe_patch_embedding_pack_3d_v2_f16_m16k8_main_loop(input_base, offsets_base, in_stride[0], output_base,
                                                           full_blocks * mb);
    }

    if (tail == 0) {
        return;
    }

    if (tail == 8) {
        const uint16_t pad_val = reinterpret_cast<const uint16_t *>(pad_raw)[0];
        spe_patch_embedding_pack_3d_v2_f16_m16k8_tail_8(input_base, offsets_base + full_blocks * mb, in_stride[0],
                                                        output_base + full_blocks * out_mc_bytes, pad_val);
        return;
    }

    if (tail == 4) {
        const uint16_t pad_val = reinterpret_cast<const uint16_t *>(pad_raw)[0];
        spe_patch_embedding_pack_3d_v2_f16_m16k8_tail_4(input_base, offsets_base + full_blocks * mb, in_stride[0],
                                                        output_base + full_blocks * out_mc_bytes, pad_val);
        return;
    }

    spe_patch_embedding_pack_3d_v2_fallback<_spe_fp16_, 16, 8, 4, 16, 16, 1, 1>(
        in, in_offset, in_stride, token_offsets, token_offsets_offset + full_blocks * mb * token_offsets_stride[0],
        token_offsets_stride, out, out_offset + full_blocks * out_stride[0], out_stride, tail, pad_raw);
}

spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(
    const uint64_t           march,
    const size_t             in_element_bytes,
    const size_t             out_element_bytes,
    const size_t             mb,
    const size_t             kb,
    const size_t             channels,
    const std::array<int, 2> kernel_shape,
    const std::array<int, 2> dilations) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, size_t, const std::array<int, 2>,
                                            const std::array<int, 2>, spe_patch_embedding_pack_3d_v2_function_def>>
            func_table = {
                {sizeof(_spe_fp16_),
                 sizeof(_spe_fp16_),
                 16, 8,
                 4, { 16, 16 },
                 { 1, 1 },
                 spe_patch_embedding_pack_3d_v2<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 4, 16, 16, 1, 1>},
        };

        for (const auto & [in_element_bytes_def, out_element_bytes_def, mb_def, kb_def, channels_def, kernel_shape_def,
                           dilations_def, func] : func_table) {
            if (in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def &&
                mb == mb_def && kb == kb_def && channels == channels_def && kernel_shape == kernel_shape_def &&
                dilations == dilations_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
