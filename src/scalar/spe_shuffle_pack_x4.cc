// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
namespace {

uint8_t load_x4(const uint8_t * in, const std::array<int64_t, 2> & in_stride, const int64_t n, const int64_t k) {
    const auto packed = *(in + n * in_stride[0] + (k / 2) * in_stride[1]);
    return static_cast<uint8_t>((packed >> ((k & 1) * 4)) & 0x0F);
}

}  // namespace

template <size_t nb, size_t kb>
void spe_shuffle_pack_x4(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                         MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                         STATIC_RANGE_ARGS(in_size, 2),
                         STATIC_RANGE_ARGS(out_size, 4)) {
    static_assert(nb % 2 == 0, "paired-N x4 packing requires an even nb");
    static_assert(kb % 2 == 0, "adjacent-K x4 input requires an even kb");

    SPE_ASSERT(in_size[0] >= 0 && in_size[1] >= 0);
    SPE_ASSERT(in_stride[0] > 0 && in_stride[1] > 0);
    SPE_ASSERT(out_size[0] >= (in_size[0] + static_cast<int64_t>(nb) - 1) / static_cast<int64_t>(nb));
    SPE_ASSERT(out_size[1] >= (in_size[1] + static_cast<int64_t>(kb) - 1) / static_cast<int64_t>(kb));
    SPE_ASSERT(out_size[2] == static_cast<int64_t>(nb / 2));
    SPE_ASSERT(out_size[3] == static_cast<int64_t>(kb));
    SPE_ASSERT(out_stride[1] == static_cast<int64_t>(nb * kb / 2));

    const auto * src = reinterpret_cast<const uint8_t *>(in) + in_offset;
    auto *       dst = reinterpret_cast<uint8_t *>(out) + out_offset;

    for (int64_t nci = 0; nci < out_size[0]; ++nci) {
        for (int64_t kci = 0; kci < out_size[1]; ++kci) {
            auto * tile = dst + nci * out_stride[0] + kci * out_stride[1];
            for (int64_t np = 0; np < static_cast<int64_t>(nb / 2); ++np) {
                const int64_t n0 = nci * static_cast<int64_t>(nb) + 2 * np;
                const int64_t n1 = n0 + 1;
                for (int64_t ki = 0; ki < static_cast<int64_t>(kb); ++ki) {
                    const int64_t k    = kci * static_cast<int64_t>(kb) + ki;
                    const uint8_t low  = (n0 < in_size[0] && k < in_size[1]) ? load_x4(src, in_stride, n0, k) : 0;
                    const uint8_t high = (n1 < in_size[0] && k < in_size[1]) ? load_x4(src, in_stride, n1, k) : 0;
                    tile[np * kb + ki] = static_cast<uint8_t>(low | (high << 4));
                }
            }
        }
    }
}

spe_shuffle_pack_x4_function_def get_spe_shuffle_pack_x4_function(const uint64_t march,
                                                                  const size_t   nb,
                                                                  const size_t   kb) {
    (void) march;
    static const std::vector<std::tuple<size_t, size_t, spe_shuffle_pack_x4_function_def>> func_table = {
        {32, 16, spe_shuffle_pack_x4<32, 16>},
    };
    for (const auto & [nb_def, kb_def, func] : func_table) {
        if (nb == nb_def && kb == kb_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
