// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <typename data_type, typename cache_type, bool interleaved>
void spe_rotary_embedding_hd(                           //
    MEMREF_ARGDEF_STRIDEN_CXX(data_type, input, 4),     //
    MEMREF_ARGDEF_STRIDEN_CXX(cache_type, cos_cache, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(cache_type, sin_cache, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(data_type, output, 4),    //
    int64_t batch_size,
    int64_t sequence_length,
    int64_t num_heads,
    int64_t head_dim,
    int64_t rotary_embedding_dim                        //
) {
    SPE_ASSERT(batch_size > 0);
    SPE_ASSERT(sequence_length > 0);
    SPE_ASSERT(num_heads > 0);
    SPE_ASSERT(head_dim > 0);

    if (rotary_embedding_dim <= 0) {
        rotary_embedding_dim = head_dim;
    }

    SPE_ASSERT(rotary_embedding_dim <= head_dim);
    SPE_ASSERT((rotary_embedding_dim & 1) == 0);

    auto * input_raw    = reinterpret_cast<int8_t *>(input) + input_offset;
    auto * cos_raw      = reinterpret_cast<int8_t *>(cos_cache) + cos_cache_offset;
    auto * sin_raw      = reinterpret_cast<int8_t *>(sin_cache) + sin_cache_offset;
    auto * output_raw   = reinterpret_cast<int8_t *>(output) + output_offset;
    auto   half_rot_dim = rotary_embedding_dim / 2;

    // batch dim loop:
    for (int64_t o = 0; o < batch_size; ++o) {
        // sequence dim loop:
        for (int64_t s = 0; s < sequence_length; ++s) {
            auto * cos_row = cos_raw + s * cos_cache_stride[0];
            auto * sin_row = sin_raw + s * sin_cache_stride[0];
            // num_heads dim loop:
            for (int64_t h = 0; h < num_heads; ++h) {
                auto * input_head  = input_raw + o * input_stride[0] + s * input_stride[1] + h * input_stride[2];
                auto * output_head = output_raw + o * output_stride[0] + s * output_stride[1] + h * output_stride[2];
                // head_dim/ rotary pair loop:
                for (int64_t i = 0; i < half_rot_dim; ++i) {
                    const int64_t d0 = interleaved ? 2 * i : i;
                    const int64_t d1 = interleaved ? 2 * i + 1 : i + half_rot_dim;

                    const auto x0 = static_cast<float>(
                        *reinterpret_cast<data_type *>(input_head + d0 * input_stride[3]));
                    const auto x1 = static_cast<float>(
                        *reinterpret_cast<data_type *>(input_head + d1 * input_stride[3]));
                    const auto cos_v =
                        static_cast<float>(*reinterpret_cast<cache_type *>(cos_row + i * cos_cache_stride[1]));
                    const auto sin_v =
                        static_cast<float>(*reinterpret_cast<cache_type *>(sin_row + i * sin_cache_stride[1]));

                    auto * out0 = reinterpret_cast<data_type *>(output_head + d0 * output_stride[3]);
                    auto * out1 = reinterpret_cast<data_type *>(output_head + d1 * output_stride[3]);
                    out0[0]     = static_cast<data_type>(x0 * cos_v - x1 * sin_v);
                    out1[0]     = static_cast<data_type>(x0 * sin_v + x1 * cos_v);
                }

                for (int64_t d = rotary_embedding_dim; d < head_dim; ++d) {
                    auto * in_ptr  = reinterpret_cast<data_type *>(input_head + d * input_stride[3]);
                    auto * out_ptr = reinterpret_cast<data_type *>(output_head + d * output_stride[3]);
                    out_ptr[0]     = in_ptr[0];
                }
            }
        }
    }
}

spe_rotary_embedding_hd_function_def get_spe_rotary_embedding_hd_function(const uint64_t         march,
                                                                          const std::type_info & data_type,
                                                                          const std::type_info & cache_type,
                                                                          const bool            interleaved) {
    SPE_UNUSED_PARAMETER(march);
    static const std::vector<std::tuple<std::type_index,
                                        std::type_index,
                                        bool,
                                        spe_rotary_embedding_hd_function_def>>
        func_table = {
            {
             { typeid(float), typeid(float), false, spe_rotary_embedding_hd<float, float, false> },
             { typeid(float), typeid(float), true, spe_rotary_embedding_hd<float, float, true> },
             { typeid(float), typeid(_spe_fp16_), false, spe_rotary_embedding_hd<float, _spe_fp16_, false> },
             { typeid(float), typeid(_spe_fp16_), true, spe_rotary_embedding_hd<float, _spe_fp16_, true> },
             { typeid(_spe_fp16_), typeid(float), false, spe_rotary_embedding_hd<_spe_fp16_, float, false> },
             { typeid(_spe_fp16_), typeid(float), true, spe_rotary_embedding_hd<_spe_fp16_, float, true> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), false,
                  spe_rotary_embedding_hd<_spe_fp16_, _spe_fp16_, false> },
             { typeid(_spe_fp16_), typeid(_spe_fp16_), true,
                  spe_rotary_embedding_hd<_spe_fp16_, _spe_fp16_, true> },
             }
    };

    for (const auto & [data_type_def, cache_type_def, interleaved_def, func] : func_table) {
        if (std::type_index(data_type) == data_type_def && std::type_index(cache_type) == cache_type_def &&
            interleaved == interleaved_def) {
            return func;
        }
    }

    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
