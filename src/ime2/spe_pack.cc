// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pack_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_pack<sizeof(int8_t), sizeof(int8_t), 16, 16, false, false>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                                                                    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                    STATIC_RANGE_ARGS(in_size, 2),
                                                                    STATIC_RANGE_ARGS(out_size, 4),
                                                                    void * pad_raw) {
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    in_size0          = std::min(in_size0, out_size0 * 16);
    in_size1          = std::min(in_size1, out_size1 * 16);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    // SPE_ASSERT(out_size2 == 8);
    // SPE_ASSERT(out_size3 == 8);
    // SPE_ASSERT(in_stride_0 >= in_size0);
    // SPE_ASSERT(in_stride_1 >= in_size1);
    // SPE_ASSERT(out_stride_1 == out_size2 * out_size3);
    // SPE_ASSERT(out_stride_0 >= out_size1 * out_size2 * out_size3);
    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    if (in_size1 == 32 && in_stride_0 == 32 && out_size1 == 2 && (in_size0 + 15) / 16 == out_size0) {
        _spe_pack_x8_m16n16_inner0_outer0_fastpath(src, dst, in_size0, pad_val);
        return;
    }
    size_t mc = in_size0 / 16;
    if (mc != 0) {
        _spe_pack_x8_m16n16_inner0_outer0_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                             out_stride_1, pad_val, mc);
    }
    mc = in_size0 % 16;
    if (mc != 0) {
        auto * A1 = reinterpret_cast<int8_t *>(in) + in_offset + (in_size0 / 16 * 16) * in_stride_0;
        dst       = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride_0;
        _spe_pack_x8_m16n16_inner0_outer0_p1(A1, in_size1, in_stride_0, dst, out_size1, out_stride_1, pad_val, mc);
    }
    mc = out_size0 - (in_size0 + 15) / 16;
    if (mc != 0) {
        dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 15) / 16 * out_stride_0;
        _spe_pack_x8_m16n16_inner0_outer0_p2(nullptr, 0, 0, 0, dst, out_size0, out_size1, out_stride_0, out_stride_1,
                                             pad_val, mc);
    }
}

template <>
void spe_pack<sizeof(int8_t), sizeof(int8_t), 16, 16, true, true>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                                                                  MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                  STATIC_RANGE_ARGS(in_size, 2),
                                                                  STATIC_RANGE_ARGS(out_size, 4),
                                                                  void * pad_raw) {
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    // po1/pi1 packs [M, N] into [nc, mc, nb, mb].
    const int64_t in_size0 = std::min(in_size[0], out_size[1] * 16);
    const int64_t in_size1 = std::min(in_size[1], out_size[0] * 16);

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x8_m16n16_inner1_outer1(src, in_size0, in_size1, in_stride[0], in_stride[1], dst, out_stride[0],
                                      out_stride[1], out_size[0], out_size[1], pad_val);
}

template <>
void spe_pack<sizeof(int8_t), sizeof(int8_t), 16, 32, true, true>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                                                                  MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                  STATIC_RANGE_ARGS(in_size, 2),
                                                                  STATIC_RANGE_ARGS(out_size, 4),
                                                                  void * pad_raw) {
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    // po1/pi1 packs [M, N] into [nc, mc, nb, mb].
    const int64_t in_size0 = std::min(in_size[0], out_size[1] * 16);
    const int64_t in_size1 = std::min(in_size[1], out_size[0] * 32);

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x8_m16n32_inner1_outer1(src, in_size0, in_size1, in_stride[0], in_stride[1], dst, out_stride[0],
                                      out_stride[1], out_size[0], out_size[1], pad_val);
}

//<int4, int4, 32, 32> = <int8, int8, 32, 16>
template <>
void spe_pack<sizeof(int8_t), sizeof(int8_t), 32, 16, false, false>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                                                                    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                    STATIC_RANGE_ARGS(in_size, 2),
                                                                    STATIC_RANGE_ARGS(out_size, 4),
                                                                    void * pad_raw) {
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    int64_t out_size0 = out_size[0];  // not used in asm
    int64_t out_size1 = out_size[1];  // not used in asm
    int64_t out_size2 = out_size[2];  // not used in asm
    int64_t out_size3 = out_size[3];  // not used in asm
    in_size0          = std::min(in_size0, out_size0 * 32);
    in_size1          = std::min(in_size1, out_size1 * 16);

    int64_t in_stride_0  = in_stride[0];   // Byte
    int64_t in_stride_1  = in_stride[1];   // not used in asm
    int64_t out_stride_0 = out_stride[0];  // not used in asm
    int64_t out_stride_1 = out_stride[1];  // not used in asm

    // SPE_ASSERT(out_size2 == 8);
    // SPE_ASSERT(out_size3 == 8);
    // SPE_ASSERT(in_stride_0 >= in_size0);
    // SPE_ASSERT(in_stride_1 >= in_size1);
    // SPE_ASSERT(out_stride_1 == out_size2 * out_size3);
    // SPE_ASSERT(out_stride_0 >= out_size1 * out_size2 * out_size3);

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t mc  = in_size0 / 32;
    if (mc != 0) {
        _spe_pack_x8_m32n16_inner0_outer0_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                             out_stride_1, pad_val, mc);
    }

    mc = in_size0 % 32;
    if (mc != 0) {
        for (int64_t mi = 0; mi < 32; mi += 16) {
            const int64_t mb_valid = std::min<int64_t>(16, std::max<int64_t>(0, static_cast<int64_t>(mc) - mi));
            auto *        A1       = mb_valid != 0 ? src + (in_size0 / 32 * 32 + mi) * in_stride_0 : nullptr;
            auto * dst_half = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 32 * out_stride_0 + mi * 16;
            _spe_pack_x8_m16n16_inner0_outer0_p1(A1, in_size1, in_stride_0, dst_half, out_size1, out_stride_1, pad_val,
                                                 mb_valid);
        }
    }
    mc = out_size0 - (in_size0 + 31) / 32;
    if (mc != 0) {
        dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 31) / 32 * out_stride_0;
        _spe_pack_x8_m32n16_inner0_outer0_p2(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1,
                                             out_stride_0, out_stride_1, pad_val, mc);
    }
}

template <>
void spe_pack<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 8, 16, true, true>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
                                                                         MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
                                                                         STATIC_RANGE_ARGS(in_size, 2),
                                                                         STATIC_RANGE_ARGS(out_size, 4),
                                                                         void * pad_raw) {
    auto pad_val = reinterpret_cast<int16_t *>(pad_raw)[0];

    // po1/pi1 packs [M, N] into [nc, mc, nb, mb].
    const int64_t in_size0 = std::min(in_size[0], out_size[1] * 8);
    const int64_t in_size1 = std::min(in_size[1], out_size[0] * 16);

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x16_m8n16_inner1_outer1(src, in_size0, in_size1, in_stride[0], in_stride[1], dst, out_stride[0],
                                      out_stride[1], out_size[0], out_size[1], pad_val);
}

template <>
void spe_pack<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 8, 32, true, true>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
                                                                         MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
                                                                         STATIC_RANGE_ARGS(in_size, 2),
                                                                         STATIC_RANGE_ARGS(out_size, 4),
                                                                         void * pad_raw) {
    auto pad_val = reinterpret_cast<int16_t *>(pad_raw)[0];

    // po1/pi1 packs [M, N] into [nc, mc, nb, mb].
    const int64_t in_size0 = std::min(in_size[0], out_size[1] * 8);
    const int64_t in_size1 = std::min(in_size[1], out_size[0] * 32);

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x16_m8n32_inner1_outer1(src, in_size0, in_size1, in_stride[0], in_stride[1], dst, out_stride[0],
                                      out_stride[1], out_size[0], out_size[1], pad_val);
}

template <>
void spe_pack<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, false, false>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
                                                                           MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_,
                                                                                                     out,
                                                                                                     2),
                                                                           STATIC_RANGE_ARGS(in_size, 2),
                                                                           STATIC_RANGE_ARGS(out_size, 4),
                                                                           void * pad_raw) {
    auto pad_val = reinterpret_cast<int16_t *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    in_size0          = std::min(in_size0, out_size0 * 16);
    in_size1          = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t mc  = in_size0 / 16;
    if (mc != 0) {
        _spe_pack_x16_m16n8_inner0_outer0_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                             out_stride_1, pad_val, mc);
    }
    mc = in_size0 % 16;
    if (mc != 0) {
        auto * A1 = reinterpret_cast<int8_t *>(in) + in_offset + (in_size0 / 16 * 16) * in_stride_0;
        dst       = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride_0;
        _spe_pack_x16_m16n8_inner0_outer0_p1(A1, in_size1, in_stride_0, dst, out_size1, pad_val, mc);
    }

    mc = out_size0 - (in_size0 + 15) / 16;
    if (mc != 0) {
        dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 15) / 16 * out_stride_0;

        _spe_pack_x16_m16n8_inner0_outer0_p2(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1,
                                             out_stride_0, out_stride_1, pad_val, mc);
    }
}

template <>
void spe_pack<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 32, 8, false, false>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
                                                                           MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_,
                                                                                                     out,
                                                                                                     2),
                                                                           STATIC_RANGE_ARGS(in_size, 2),
                                                                           STATIC_RANGE_ARGS(out_size, 4),
                                                                           void * pad_raw) {
    auto pad_val = reinterpret_cast<int16_t *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    in_size0          = std::min(in_size0, out_size0 * 32);
    in_size1          = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t mc  = in_size0 / 32;
    if (mc != 0) {
        _spe_pack_x16_m32n8_inner0_outer0_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                             out_stride_1, pad_val, mc);
    }

    mc = in_size0 % 32;
    if (mc != 0) {
        for (int64_t mi = 0; mi < 32; mi += 16) {
            const int64_t mb_valid = std::min<int64_t>(16, std::max<int64_t>(0, static_cast<int64_t>(mc) - mi));
            auto *        A1       = mb_valid != 0 ? src + (in_size0 / 32 * 32 + mi) * in_stride_0 : nullptr;
            auto *        dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 32 * out_stride_0 + mi * 16;
            _spe_pack_x16_m32n8_inner0_outer0_p1(A1, in_size1, in_stride_0, dst, out_size1, pad_val, mb_valid);
        }
    }
    mc = out_size0 - (in_size0 + 31) / 32;
    if (mc != 0) {
        dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 31) / 32 * out_stride_0;
        _spe_pack_x16_m32n8_inner0_outer0_p2(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1,
                                             out_stride_0, out_stride_1, pad_val, mc);
    }
}

spe_pack_function_def get_spe_pack_function(const uint64_t march,
                                            const size_t   in_element_bytes,
                                            const size_t   out_element_bytes,
                                            const size_t   mb,
                                            const size_t   nb,
                                            const bool     perm_inner,
                                            const bool     perm_outer) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, size_t, bool, bool, spe_pack_function_def>>
            func_table = {
                {
                 // 1UL
                    { 128, 1UL, 1UL, 16, 16, false, false, spe_pack<1UL, 1UL, 16, 16, false, false> },
                 { 128, 1UL, 1UL, 16, 16, true, true, spe_pack<1UL, 1UL, 16, 16, true, true> },
                 { 128, 1UL, 1UL, 16, 32, true, true, spe_pack<1UL, 1UL, 16, 32, true, true> },
                 { 128, 1UL, 1UL, 32, 16, false, false, spe_pack<1UL, 1UL, 32, 16, false, false> },
                 // 2UL
                    { 128, 2UL, 2UL, 16, 8, false, false, spe_pack<2UL, 2UL, 16, 8, false, false> },
                 { 128, 2UL, 2UL, 8, 16, true, true, spe_pack<2UL, 2UL, 8, 16, true, true> },
                 { 128, 2UL, 2UL, 8, 32, true, true, spe_pack<2UL, 2UL, 8, 32, true, true> },
                 { 128, 2UL, 2UL, 32, 8, false, false, spe_pack<2UL, 2UL, 32, 8, false, false> },
                 }
        };
        for (const auto & [vector_info_def, in_element_bytes_def, out_element_bytes_def, mb_def, nb_def, perm_inner_def,
                           perm_outer_def, func] : func_table) {
            if ((vector_info_def == 0 || vector_info_def == arch_info.fields.vector_info) &&
                in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def &&
                mb == mb_def && nb == nb_def && perm_inner == perm_inner_def && perm_outer == perm_outer_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
