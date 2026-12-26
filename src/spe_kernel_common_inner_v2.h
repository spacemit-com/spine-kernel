// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_def.h"

namespace mlir::speir::spekernel {

// Private IME implementation signatures. Public entry points are typed views.
#define OP_DECL_DIRECT_CONV2D                                                                                        \
    template <typename feature_type, typename weight_type, typename out_type, typename kernel_block, size_t slide_h, \
              size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h,                 \
              size_t dilation_w, size_t epilogue_type>                                                               \
    [[gnu::visibility("hidden")]] void spe_direct_conv2d(                                                            \
        void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride, void * weight,        \
        int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out, int64_t out_offset,         \
        const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,            \
        int64_t m_start, int64_t n_start, void * epilogue);

#define OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL                                                                       \
    template <typename feature_type, typename weight_type, typename out_type, typename kernel_block, size_t slide_h, \
              size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h,                 \
              size_t dilation_w, size_t epilogue_type>                                                               \
    [[gnu::visibility("hidden")]] void spe_direct_conv2d_quantize_channel(                                           \
        void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride, void * weight,        \
        int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out, int64_t out_offset,         \
        const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,            \
        int64_t m_start, int64_t n_start, void * epilogue);

namespace ime1 {
OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL;
}

namespace ime2 {
OP_DECL_DIRECT_CONV2D;
OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL;
}  // namespace ime2

#undef OP_DECL_DIRECT_CONV2D
#undef OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL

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

template <> struct spe_quantized_block<16, 4, 8> {
    using type = spe_kernel_block_m16n4k8;
};

template <> struct spe_quantized_block<8, 32, 16> {
    using type = spe_kernel_block_m8n32k16;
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

namespace detail {

// DirectConv factories match the same view and geometry keys on all backends.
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

// Each backend lists its own supported blocks and geometries in the factory.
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

template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type>
void scalar_mmt4d_quantize(void *                         lhs,
                           int64_t                        lhs_offset,
                           const std::array<int64_t, 2> & lhs_stride,
                           void *                         rhs,
                           int64_t                        rhs_offset,
                           const std::array<int64_t, 2> & rhs_stride,
                           void *                         out,
                           int64_t                        out_offset,
                           const std::array<int64_t, 2> & out_stride,
                           int64_t                        m,
                           int64_t                        n,
                           int64_t                        k,
                           int64_t                        m_start,
                           int64_t                        n_start,
                           void *                         epilogue);

template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type>
void ime1_mmt4d_quantize(void *                         lhs,
                         int64_t                        lhs_offset,
                         const std::array<int64_t, 2> & lhs_stride,
                         void *                         rhs,
                         int64_t                        rhs_offset,
                         const std::array<int64_t, 2> & rhs_stride,
                         void *                         out,
                         int64_t                        out_offset,
                         const std::array<int64_t, 2> & out_stride,
                         int64_t                        m,
                         int64_t                        n,
                         int64_t                        k,
                         int64_t                        m_start,
                         int64_t                        n_start,
                         void *                         epilogue);

template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type>
void ime2_mmt4d_quantize(void *                         lhs,
                         int64_t                        lhs_offset,
                         const std::array<int64_t, 2> & lhs_stride,
                         void *                         rhs,
                         int64_t                        rhs_offset,
                         const std::array<int64_t, 2> & rhs_stride,
                         void *                         out,
                         int64_t                        out_offset,
                         const std::array<int64_t, 2> & out_stride,
                         int64_t                        m,
                         int64_t                        n,
                         int64_t                        k,
                         int64_t                        m_start,
                         int64_t                        n_start,
                         void *                         epilogue);

template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void rvv_pack(void *                         in,
              int64_t                        in_offset,
              const std::array<int64_t, 2> & in_stride,
              void *                         out,
              int64_t                        out_offset,
              const std::array<int64_t, 2> & out_stride,
              const std::array<int64_t, 2> & in_size,
              const std::array<int64_t, 4> & out_size,
              void *                         pad_raw);

template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void ime2_pack(void *                         in,
               int64_t                        in_offset,
               const std::array<int64_t, 2> & in_stride,
               void *                         out,
               int64_t                        out_offset,
               const std::array<int64_t, 2> & out_stride,
               const std::array<int64_t, 2> & in_size,
               const std::array<int64_t, 4> & out_size,
               void *                         pad_raw);

template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void rvv_pack_slide(void *                         in,
                    int64_t                        in_offset,
                    const std::array<int64_t, 2> & in_stride,
                    void *                         out,
                    int64_t                        out_offset,
                    const std::array<int64_t, 2> & out_stride,
                    const std::array<int64_t, 2> & in_size,
                    const std::array<int64_t, 4> & out_size,
                    const std::array<int64_t, 2> & in_slide,
                    void *                         pad_raw);

template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void ime2_pack_slide(void *                         in,
                     int64_t                        in_offset,
                     const std::array<int64_t, 2> & in_stride,
                     void *                         out,
                     int64_t                        out_offset,
                     const std::array<int64_t, 2> & out_stride,
                     const std::array<int64_t, 2> & in_size,
                     const std::array<int64_t, 4> & out_size,
                     const std::array<int64_t, 2> & in_slide,
                     void *                         pad_raw);

template <size_t in_element_bytes,
          size_t out_element_bytes,
          size_t mb,
          size_t kb,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w>
void rvv_im2col_pack_2d(void *                         in,
                        int64_t                        in_offset,
                        const std::array<int64_t, 2> & in_stride,
                        void *                         out,
                        int64_t                        out_offset,
                        const std::array<int64_t, 2> & out_stride,
                        const int64_t *                input_shape,
                        const int64_t *                output_shape,
                        int64_t                        pad_left,
                        int64_t                        pad_right,
                        int64_t                        pad_top,
                        int64_t                        pad_bottom,
                        int64_t                        output_start,
                        int64_t                        output_count,
                        void *                         pad_raw);

template <size_t in_element_bytes,
          size_t out_element_bytes,
          size_t mb,
          size_t kb,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w>
void ime2_im2col_pack_2d(void *                         in,
                         int64_t                        in_offset,
                         const std::array<int64_t, 2> & in_stride,
                         void *                         out,
                         int64_t                        out_offset,
                         const std::array<int64_t, 2> & out_stride,
                         const int64_t *                input_shape,
                         const int64_t *                output_shape,
                         int64_t                        pad_left,
                         int64_t                        pad_right,
                         int64_t                        pad_top,
                         int64_t                        pad_bottom,
                         int64_t                        output_start,
                         int64_t                        output_count,
                         void *                         pad_raw);

}  // namespace detail

}  // namespace mlir::speir::spekernel
