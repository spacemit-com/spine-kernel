// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cstdint>

#include "spe_kernel_helper.h"
#include "spe_shuffle_pack_x4_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {
namespace {

uint8_t load_x4(const uint8_t * in, const std::array<int64_t, 2> & in_stride, const int64_t n, const int64_t k) {
    const auto packed = *(in + n * in_stride[0] + (k / 2) * in_stride[1]);
    return static_cast<uint8_t>((packed >> ((k & 1) * 4)) & 0x0F);
}

template <size_t nb, size_t kb>
SPINE_FORCE_INLINE void shuffle_pack_x4_tile_fallback(const uint8_t *                in,
                                                      const std::array<int64_t, 2> & in_stride,
                                                      uint8_t *                      out,
                                                      const int64_t                  n_size,
                                                      const int64_t                  k_size,
                                                      const int64_t                  n_base,
                                                      const int64_t                  k_base) {
    for (int64_t np = 0; np < static_cast<int64_t>(nb / 2); ++np) {
        const int64_t n0 = n_base + 2 * np;
        const int64_t n1 = n0 + 1;
        for (int64_t ki = 0; ki < static_cast<int64_t>(kb); ++ki) {
            const int64_t k    = k_base + ki;
            const uint8_t low  = (n0 < n_size && k < k_size) ? load_x4(in, in_stride, n0, k) : 0;
            const uint8_t high = (n1 < n_size && k < k_size) ? load_x4(in, in_stride, n1, k) : 0;
            out[np * kb + ki]  = static_cast<uint8_t>(low | (high << 4));
        }
    }
}

}  // namespace

template <>
void spe_shuffle_pack_x4<32, 16>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                                 MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                                 STATIC_RANGE_ARGS(in_size, 2),
                                 STATIC_RANGE_ARGS(out_size, 4)) {
    constexpr int64_t nb         = 32;
    constexpr int64_t kb         = 16;
    constexpr int64_t tile_bytes = nb * kb / 2;

    SPE_ASSERT(in_size[0] >= 0 && in_size[1] >= 0);
    SPE_ASSERT(in_stride[0] > 0 && in_stride[1] > 0);
    SPE_ASSERT(out_size[0] >= (in_size[0] + nb - 1) / nb);
    SPE_ASSERT(out_size[1] >= (in_size[1] + kb - 1) / kb);
    SPE_ASSERT(out_size[2] == nb / 2);
    SPE_ASSERT(out_size[3] == kb);
    SPE_ASSERT(out_stride[1] == tile_bytes);

    const auto * src                 = reinterpret_cast<const uint8_t *>(in) + in_offset;
    auto *       dst                 = reinterpret_cast<uint8_t *>(out) + out_offset;
    const bool   use_vpack_tile_path = __riscv_vlenb() == 128 && in_stride[1] == 1 &&
                                     (reinterpret_cast<uintptr_t>(src) & 7U) == 0 &&
                                     (static_cast<uint64_t>(in_stride[0]) & 7U) == 0;

    for (int64_t nci = 0; nci < out_size[0]; ++nci) {
        const int64_t n_base = nci * nb;
        for (int64_t kci = 0; kci < out_size[1]; ++kci) {
            const int64_t k_base = kci * kb;
            auto *        tile   = dst + nci * out_stride[0] + kci * out_stride[1];

            if (n_base + nb <= in_size[0] && k_base + kb <= in_size[1] && in_stride[1] == 1) {
                const auto * src_tile = src + n_base * in_stride[0] + (k_base / 2) * in_stride[1];
                if (use_vpack_tile_path) {
                    _spe_shuffle_pack_x4_n32k16_vpack(src_tile, in_stride[0], tile);
                } else {
                    _spe_shuffle_pack_x4_n32k16(src_tile, in_stride[0], tile);
                }
            } else {
                shuffle_pack_x4_tile_fallback<32, 16>(src, in_stride, tile, in_size[0], in_size[1], n_base, k_base);
            }
        }
    }
}

spe_shuffle_pack_x4_function_def get_spe_shuffle_pack_x4_function(const uint64_t march,
                                                                  const size_t   nb,
                                                                  const size_t   kb) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<size_t, size_t, spe_shuffle_pack_x4_function_def>> func_table = {
            {32, 16, spe_shuffle_pack_x4<32, 16>},
        };
        for (const auto & [nb_def, kb_def, func] : func_table) {
            if (nb == nb_def && kb == kb_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
