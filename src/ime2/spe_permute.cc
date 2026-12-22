// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../rvv/spe_kernel_helper.h"
#include "spe_kernel_helper.h"
#include "spe_permute_inner_kernel.h"
#include <iostream>

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_permute<1>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                    STATIC_RANGE_ARGS(in_size, 2),
                    void * cache_buffer) {
    if (in_size[0] == 128 && in_size[1] == 128 && in_stride[0] == in_size[1] && out_stride[0] == in_size[0] &&
        cache_buffer != nullptr) {
        // cache must be 128 * 128 * 1 contiguous buffer
        constexpr int64_t block_stride = 2048;

        // m128n128 -> m8n128m16 = m8 * (m16n128 -> n128m16)
        for (uint32_t idx = 0; idx < 8; ++idx) {
            auto * in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset + in_stride[0] * 16 * idx;
            auto * cache_ptr = reinterpret_cast<uint8_t *>(cache_buffer) + block_stride * idx;
            _spe_permute_x8_m16n128_ime2(in_ptr, cache_ptr);
        }

        // m8n128m16 -> m8 n16n8m16 n8 m8n2n8m16 -> n8 n16m128
        for (uint32_t idx = 0; idx < 8; ++idx) {
            auto * cache_ptr = reinterpret_cast<uint8_t *>(cache_buffer) + 256 * idx;
            auto * out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset + out_stride[0] * 16 * idx;
            _spe_permute_x8_m8n16m16_ime2(cache_ptr, out_ptr, block_stride);
        }
        return;
    }

    if (in_size[0] == 4 && in_size[1] == 640) {
        auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
        auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
        _spe_permute_x8_m4n640_ime2(in_ptr, out_ptr);
        return;
    }

    if (in_size[0] == 4 && in_size[1] == 224) {
        auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
        auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
        _spe_permute_x8_m4n224_ime2(in_ptr, out_ptr);
        return;
    }

    if (in_size[1] == 16 && (in_size[0] == 128) && in_stride[0] == in_size[1] && out_stride[0] == in_size[0]) {
        auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
        auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
        _spe_permute_x8_m128n16_ime2(in_ptr, out_ptr);
        return;
    }
    rvv::spe_permute<1>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, cache_buffer);
}

template <>
void spe_permute<2>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                    STATIC_RANGE_ARGS(in_size, 2),
                    void * cache_buffer) {
    if (in_size[0] == 64 && (in_size[1] == 64) && in_stride[0] == 128 && out_stride[0] == 128 &&
        cache_buffer != nullptr) {
        // cache must be 64 * 64 * 2 contiguous buffer
        constexpr int64_t block_stride = 2048;
        // m4 m16n64k2 -> m4 n64m16k2 -> m4 * (m16n64k2 -> n64m16k2)
        for (uint32_t idx = 0; idx < 4; ++idx) {
            auto * in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset + in_stride[0] * 16 * idx;
            auto * cache_ptr = reinterpret_cast<uint8_t *>(cache_buffer) + in_stride[0] * 16 * idx;
            _spe_permute_x16_m16n64_ime2(in_ptr, cache_ptr);
        }

        // m4n64m16k2 -> n64m64k2
        // m4 n16n4m16k2 = m4n4 n4n4m16k2 = n4 m4n16m16k2 -> n4 n16m64k2
        for (uint32_t idx = 0; idx < 4; ++idx) {
            auto * cache_ptr = reinterpret_cast<uint8_t *>(cache_buffer) + 512 * idx;
            auto * out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset + out_stride[0] * 16 * idx;
            _spe_permute_x8_m4n16k32_ime2(cache_ptr, out_ptr, block_stride);
        }
        return;
    }
    rvv::spe_permute<2>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, cache_buffer);
}

template <>
void spe_permute<4>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                    STATIC_RANGE_ARGS(in_size, 2),
                    void * cache_buffer) {
    if (in_size[0] == 32 && (in_size[1] == 32) && in_stride[0] == 128 && out_stride[0] == 128 &&
        cache_buffer != nullptr) {
        // cache must be 32 * 32 * 4 contiguous buffer
        constexpr int64_t block_stride = 2048;
        // m2 m16n32k4 -> m2 n32m16k4 -> m2 * (m16n32k4 -> n32m16k4)
        for (uint32_t idx = 0; idx < 2; ++idx) {
            auto * in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset + in_stride[0] * 16 * idx;
            auto * cache_ptr = reinterpret_cast<uint8_t *>(cache_buffer) + in_stride[0] * 16 * idx;
            _spe_permute_x32_m16n32_ime2(in_ptr, cache_ptr);
        }

        // m2n32m16k4 -> n32m32k4
        // m2 n16n2m16k4 = m2n2 n8n2m16k4 = n2 m2n16m16k4 -> n2 n16m32k4
        for (uint32_t idx = 0; idx < 2; ++idx) {
            auto * cache_ptr = reinterpret_cast<uint8_t *>(cache_buffer) + 1024 * idx;
            auto * out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset + out_stride[0] * 16 * idx;
            _spe_permute_x8_m2n16k64_ime2(cache_ptr, out_ptr, block_stride);
        }
        return;
    }
    if (in_size[0] == 32 && (in_size[1] == 16) && in_stride[0] == (in_size[1] * in_stride[1])) {
        auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
        auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
        _spe_permute_x32_m32n16_ime2(in_ptr, out_ptr, out_stride[0]);
        return;
    }
    if (in_size[0] == 16 && in_stride[0] == (in_size[1] * in_stride[1]) &&
        out_stride[0] == (int64_t) (in_size[0] * sizeof(int32_t))) {
        auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
        auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;

        _spe_permute_x32_m16_ime2(in_ptr, out_ptr, in_size[1], in_stride[0]);
        return;
    }
    rvv::spe_permute<4>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, cache_buffer);
}

spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    static const std::vector<std::tuple<size_t, spe_permute_function_def>> func_table = {
        { 1UL, spe_permute<1UL> },
        { 2UL, spe_permute<2UL> },
        { 4UL, spe_permute<4UL> },
    };

    for (const auto & [bytes, func] : func_table) {
        if (element_bytes == bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
