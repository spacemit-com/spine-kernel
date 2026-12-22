// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_def.h"

namespace mlir::speir::spekernel {

template <typename T> inline T * byte_offset(T * base, int64_t offset) {
    using Byte = std::conditional_t<std::is_const_v<T>, const std::byte, std::byte>;
    return offset == 0 ? base : reinterpret_cast<T *>(reinterpret_cast<Byte *>(base) + offset);
}

// Check only addresses the kernel can access. A singleton axis never advances by its pitch.
template <int64_t alignment>
bool has_aligned_pack_view(const void * data, STATIC_RANGE_ARGS(stride, 2), STATIC_RANGE_ARGS(size, 2)) {
    return size[0] <= 0 || size[1] <= 0 ||
           (reinterpret_cast<uintptr_t>(data) % alignment == 0 && (size[0] == 1 || stride[0] % alignment == 0) &&
            (size[1] == 1 || stride[1] % alignment == 0));
}

// The row kernels load contiguous elements and write a densely tiled physical grid.
template <typename out_type>
bool is_row_contiguous_pack(STATIC_RANGE_ARGS(in_stride, 2),
                            STATIC_RANGE_ARGS(out_stride, 2),
                            STATIC_RANGE_ARGS(in_size, 2),
                            STATIC_RANGE_ARGS(out_size, 2)) {
    constexpr int64_t bytes = sizeof(typename out_type::elem_t), tile_bytes = out_type::tile_bytes;
    return in_size[0] > 0 && in_size[1] > 0 && in_stride[1] == bytes && in_stride[0] / bytes >= in_size[1] &&
           out_stride[1] == tile_bytes && out_stride[0] == out_size[1] * tile_bytes;
}

// Only the shared packed and fused quantized kernels still take the original block type.
template <size_t MB, size_t NB, size_t KB> struct spe_quantized_block;

template <> struct spe_quantized_block<4, 16, 8> {
    using type = spe_kernel_block_m4n16k8;
};

template <> struct spe_quantized_block<8, 8, 8> {
    using type = spe_kernel_block_m8n8k8;
};

template <> struct spe_quantized_block<8, 16, 8> {
    using type = spe_kernel_block_m8n16k8;
};

template <> struct spe_quantized_block<16, 8, 8> {
    using type = spe_kernel_block_m16n8k8;
};

template <> struct spe_quantized_block<16, 16, 32> {
    using type = spe_kernel_block_m16n16k32;
};

template <> struct spe_quantized_block<16, 32, 16> {
    using type = spe_kernel_block_m16n32k16;
};

template <> struct spe_quantized_block<32, 32, 16> {
    using type = spe_kernel_block_m32n32k16;
};

template <> struct spe_quantized_block<32, 32, 32> {
    using type = spe_kernel_block_m32n32k32;
};

}  // namespace mlir::speir::spekernel
