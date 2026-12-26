// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_common_inner_v2.h"

namespace mlir::speir::spekernel::detail {

struct DirectEntry {
    std::type_index operands;
    int             slide;
    int             kh, kw, sh, sw;
    size_t          epilogue;
    spe_direct_conv2d_function_def::result_type (*call)(MEMREF_ARGDEF_STRIDEN_CXX(A, feature, 4),
                                                        MEMREF_ARGDEF_STRIDEN_CXX(B, weight, 4),
                                                        MEMREF_ARGDEF_STRIDEN_CXX(C, out, 3),
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        int64_t,
                                                        void *);
};

template <class T, class O, class Block, int Slide, int KH, int KW, int SH, int SW, size_t Epi, auto Kernel>
DirectEntry direct_entry() {
    using A = ConstPackedPtr<T, Tile2D<Block::mb, Block::kb>>;
    using B = ConstPackedPtr<T, Tile2D<Block::nb, Block::kb>>;
    using C = PackedPtr<O, Tile2D<1, 1>>;
    return { typeid(spe_mmt4d_operands_t<A, B, C>),       Slide, KH, KW, SH, SW, Epi,
             &spe_direct_conv2d_entry_v2<A, B, C, Kernel> };
}

template <size_t N>
spe_direct_conv2d_function_def select_direct(const DirectEntry (&entries)[N],
                                             std::type_index            operands,
                                             int                        slide_h,
                                             const std::array<int, 2> & kernel_shape,
                                             const std::array<int, 2> & strides,
                                             const std::array<int, 2> & dilations,
                                             size_t                     epilogue) {
    if (dilations != std::array<int, 2>{ 1, 1 }) {
        return nullptr;
    }
    for (const auto & e : entries) {
        if (e.operands == operands && e.slide == slide_h && e.kh == kernel_shape[0] && e.kw == kernel_shape[1] &&
            e.sh == strides[0] && e.sw == strides[1] && e.epilogue == epilogue) {
            return e.call;
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::detail

#define SPE_DIRECT_ENTRY(NAME, T, O, BLOCK, SLIDE, KH, KW, SH, SW, EPI)                                        \
    detail::direct_entry<                                                                                      \
        T, O, BLOCK, SLIDE, KH, KW, SH, SW, EPI,                                                               \
        NAME<ConstPackedPtr<T, Tile2D<BLOCK::mb, BLOCK::kb>>, ConstPackedPtr<T, Tile2D<BLOCK::nb, BLOCK::kb>>, \
             PackedPtr<O, Tile2D<1, 1>>, SLIDE, KH, KW, SH, SW, 1, 1, EPI>>()
#define SPE_DIRECT_INT8(O, BLOCK, SLIDE, KH, KW, SH, SW, EPI) \
    SPE_DIRECT_ENTRY(spe_direct_conv2d_quantize_v2, int8_t, O, BLOCK, SLIDE, KH, KW, SH, SW, EPI)
#define SPE_DIRECT_OUTPUTS(BLOCK, SLIDE, KH, KW, STRIDE)                                                         \
    SPE_DIRECT_INT8(int8_t, BLOCK, SLIDE, KH, KW, STRIDE, STRIDE, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),    \
        SPE_DIRECT_INT8(float, BLOCK, SLIDE, KH, KW, STRIDE, STRIDE, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT), \
        SPE_DIRECT_INT8(_spe_fp16_, BLOCK, SLIDE, KH, KW, STRIDE, STRIDE, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
#define SPE_DIRECT_FIXED(BLOCK)                                                        \
    SPE_DIRECT_OUTPUTS(BLOCK, 1, 1, 3, 1), SPE_DIRECT_OUTPUTS(BLOCK, 1, 1, 5, 1),      \
        SPE_DIRECT_OUTPUTS(BLOCK, 1, 1, 7, 1), SPE_DIRECT_OUTPUTS(BLOCK, 1, 1, 11, 1), \
        SPE_DIRECT_OUTPUTS(BLOCK, 1, 3, 3, 1), SPE_DIRECT_OUTPUTS(BLOCK, 1, 3, 3, 2),  \
        SPE_DIRECT_OUTPUTS(BLOCK, 1, 5, 5, 1), SPE_DIRECT_OUTPUTS(BLOCK, 1, 7, 7, 2)
#define SPE_DIRECT_IME1_SHAPES                                                                           \
    SPE_DIRECT_FIXED(spe_kernel_block_m8n16k8), SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n8k8, 2, 3, 3, 1), \
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n4k8, 1, 3, 3, 1),                                        \
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n8k8, 1, 3, 3, 1),                                        \
        SPE_DIRECT_INT8(_spe_fp16_, spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1,                             \
                        EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)
#define SPE_DIRECT_IME2_SHAPES \
    SPE_DIRECT_FIXED(spe_kernel_block_m16n32k16), SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n32k16, 2, 3, 3, 1)
#define SPE_DIRECT_HALF_SHAPES                                                                                   \
    SPE_DIRECT_ENTRY(spe_direct_conv2d_v2, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 1, 1,     \
                     EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),                                                         \
        SPE_DIRECT_ENTRY(spe_direct_conv2d_v2, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 1, 1, \
                         EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP),                                                  \
        SPE_DIRECT_ENTRY(spe_direct_conv2d_v2, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, 1, 3, 3, 2, 2, \
                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
