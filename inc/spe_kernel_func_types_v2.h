// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "packed_ptr.hpp"
#include "spe_kernel_func_types.h"

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <utility>

namespace mlir::speir::spekernel {

template <typename lhs_type, typename rhs_type, typename out_type>
using spe_mmt4d_v2_function_def = void(lhs_type lhs,
                                       STATIC_RANGE_ARGS(lhs_stride, 2),
                                       rhs_type rhs,
                                       STATIC_RANGE_ARGS(rhs_stride, 2),
                                       out_type out,
                                       STATIC_RANGE_ARGS(out_stride, 2),
                                       int64_t m,
                                       int64_t n,
                                       int64_t k,
                                       int64_t epilogue_m_offset,
                                       int64_t epilogue_n_offset,
                                       void *  epilogue);

using spe_mmt4d_add_function_def          = std::function<void(void *                         lhs,
                                                      int64_t                        lhs_offset,
                                                      const std::array<int64_t, 2> & lhs_stride,
                                                      void *                         rhs,
                                                      int64_t                        rhs_offset,
                                                      const std::array<int64_t, 2> & rhs_stride,
                                                      const void *                   out_rhs,
                                                      int64_t                        out_rhs_offset,
                                                      const std::array<int64_t, 2> & out_rhs_stride,
                                                      void *                         out,
                                                      int64_t                        out_offset,
                                                      const std::array<int64_t, 2> & out_stride,
                                                      int64_t                        m,
                                                      int64_t                        n,
                                                      int64_t                        k,
                                                      int64_t                        m_start,
                                                      int64_t                        n_start,
                                                      void *                         epilogue)>;
using spe_mmt4d_add_quantize_function_def = spe_mmt4d_add_function_def;

template <typename lhs_type, typename rhs_type, typename out_rhs_type, typename out_type>
using spe_mmt4d_add_v2_function_def = void(lhs_type lhs,
                                           STATIC_RANGE_ARGS(lhs_stride, 2),
                                           rhs_type rhs,
                                           STATIC_RANGE_ARGS(rhs_stride, 2),
                                           out_rhs_type out_rhs,
                                           STATIC_RANGE_ARGS(out_rhs_stride, 2),
                                           out_type out,
                                           STATIC_RANGE_ARGS(out_stride, 2),
                                           int64_t m,
                                           int64_t n,
                                           int64_t k,
                                           int64_t epilogue_m_offset,
                                           int64_t epilogue_n_offset,
                                           void *  epilogue);

template <typename in_type, typename out_type>
using spe_pack_v2_function_def = void(in_type in,
                                      STATIC_RANGE_ARGS(in_stride, 2),
                                      out_type out,
                                      STATIC_RANGE_ARGS(out_stride, 2),
                                      STATIC_RANGE_ARGS(in_size, 2),
                                      STATIC_RANGE_ARGS(out_size, 2),
                                      void * pad);
template <typename in_type, typename out_type>
using spe_pack_slide_v2_function_def = void(in_type in,
                                            STATIC_RANGE_ARGS(in_stride, 2),
                                            out_type out,
                                            STATIC_RANGE_ARGS(out_stride, 2),
                                            STATIC_RANGE_ARGS(in_size, 2),
                                            STATIC_RANGE_ARGS(out_size, 2),
                                            STATIC_RANGE_ARGS(slide, 2),
                                            void * pad);
template <typename in_type, typename out_type>
using spe_im2col_pack_2d_v2_function_def = void(in_type in,
                                                STATIC_RANGE_ARGS(in_stride, 2),
                                                out_type out,
                                                STATIC_RANGE_ARGS(out_stride, 2),
                                                STATIC_RANGE_ARGS(in_size, 2),
                                                STATIC_RANGE_ARGS(out_size, 2),
                                                int64_t pad_left,
                                                int64_t pad_right,
                                                int64_t pad_top,
                                                int64_t pad_bottom,
                                                int64_t output_start,
                                                int64_t output_count,
                                                void *  pad);

template <typename view_type>
inline constexpr bool is_dense_tile = view_type::storage_tile_r == 1 && view_type::storage_tile_c == 1;

template <typename view_type, typename element_type>
using spe_mmt4d_view_t =
    PackedPtr<element_type,
              std::conditional_t<is_dense_tile<view_type>, Tile2D<1, 1>, typename view_type::inner_tile::canonical_t>,
              typename view_type::outer_layout,
              alignof(element_type),
              view_type::pack_factor == 1 ? Axis::C : view_type::pack_axis>;

template <typename view_type>
using spe_mmt4d_input_t = spe_mmt4d_view_t<view_type, const typename view_type::raw_elem_t>;
template <typename view_type> using spe_mmt4d_output_t = spe_mmt4d_view_t<view_type, typename view_type::elem_t>;
template <typename lhs_type, typename rhs_type, typename out_type>
using spe_mmt4d_operands_t =
    std::tuple<spe_mmt4d_input_t<lhs_type>, spe_mmt4d_input_t<rhs_type>, spe_mmt4d_output_t<out_type>>;

template <typename view_type>
inline constexpr bool is_col_major_tile =
    is_layout_equivalent_v<typename view_type::inner_tile,
                           Tile2D_T<view_type::storage_tile_r, view_type::storage_tile_c>>;
template <typename view_type>
inline constexpr bool is_row_major_tile =
    is_layout_equivalent_v<typename view_type::inner_tile,
                           Tile2D<view_type::storage_tile_r, view_type::storage_tile_c>>;

// A named signature keeps the type checks out of the exported C++ symbol names.
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type> struct spe_mmt4d_signature {
  private:
    static constexpr bool canonical =
        std::is_same_v<std::tuple<lhs_type, rhs_type, out_type>, spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>>;
    static constexpr bool valid =
        !std::is_const_v<typename out_type::elem_t> && std::is_same_v<typename lhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename rhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename out_type::outer_layout, RowMajor> && is_row_major_tile<lhs_type> &&
        (is_row_major_tile<rhs_type> || is_col_major_tile<rhs_type>) && is_row_major_tile<out_type> &&
        lhs_type::logical_tile_c == rhs_type::logical_tile_c &&
        (is_dense_tile<out_type> || (out_type::logical_tile_r == lhs_type::logical_tile_r &&
                                     out_type::logical_tile_c == rhs_type::logical_tile_r)) &&
        (lhs_type::pack_factor == 1 || lhs_type::pack_axis == Axis::C) &&
        (rhs_type::pack_factor == 1 || rhs_type::pack_axis == (lhs_type::pack_factor == 1 ? Axis::R : Axis::C)) &&
        (out_type::pack_factor == 1 || out_type::pack_axis == Axis::C);
    static constexpr bool is_floating =
        (std::is_same_v<typename out_type::raw_elem_t, float> ||
         std::is_same_v<typename out_type::raw_elem_t, _spe_fp16_>) &&
        std::is_same_v<typename lhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        std::is_same_v<typename rhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        (epilogue_type & ((1u << spe_epilogue_type::DEQUANT) | (1u << spe_epilogue_type::REQUANT) |
                          (1u << spe_epilogue_type::HP_DEQUANT) | (1u << spe_epilogue_type::HP_REQUANT))) == 0;

    template <bool supported> struct match {
        using direct     = std::enable_if<valid && supported && canonical>;
        using equivalent = std::enable_if<valid && supported && !canonical>;
    };

  public:
    using floating   = match<is_floating>;
    using normal     = match<is_floating && is_row_major_tile<rhs_type>>;
    using transposed = match<is_floating && is_col_major_tile<rhs_type>>;
    using quantized  = match<is_row_major_tile<rhs_type>>;
};

template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
struct spe_mmt4d_add_signature {
  private:
    static constexpr bool canonical =
        std::is_same_v<std::tuple<lhs_type, rhs_type, out_type>, spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>>;
    static constexpr bool valid =
        !std::is_const_v<typename out_type::elem_t> && std::is_same_v<typename lhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename rhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename out_type::outer_layout, RowMajor> && is_row_major_tile<lhs_type> &&
        is_row_major_tile<rhs_type> && is_dense_tile<out_type> &&
        lhs_type::logical_tile_c == rhs_type::logical_tile_c && lhs_type::pack_factor == 1 &&
        rhs_type::pack_factor == 1 && out_type::pack_factor == 1 &&
        (epilogue_type & (0x01 << spe_epilogue_type::InplaceADD)) == 0;
    static constexpr bool is_floating =
        (std::is_same_v<typename out_type::raw_elem_t, float> ||
         std::is_same_v<typename out_type::raw_elem_t, _spe_fp16_>) &&
        std::is_same_v<typename lhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        std::is_same_v<typename rhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        (epilogue_type & ((1u << spe_epilogue_type::DEQUANT) | (1u << spe_epilogue_type::REQUANT) |
                          (1u << spe_epilogue_type::HP_DEQUANT) | (1u << spe_epilogue_type::HP_REQUANT))) == 0;

    template <bool supported> struct match {
        using direct     = std::enable_if<valid && supported && canonical>;
        using equivalent = std::enable_if<valid && supported && !canonical>;
    };

  public:
    using floating  = match<is_floating>;
    using normal    = match<is_floating>;
    using quantized = match<true>;
};

template <typename view_type>
inline constexpr bool has_col_major_outer = std::is_same_v<typename view_type::outer_layout, ColMajor>;
template <typename in_type, typename out_type>
inline constexpr bool is_dense_pack_input =
    std::is_same_v<typename in_type::outer_layout, RowMajor> && is_dense_tile<in_type> && in_type::pack_factor == 1 &&
    out_type::pack_factor == 1 && !std::is_const_v<typename out_type::elem_t> &&
    sizeof(typename in_type::elem_t) == sizeof(typename out_type::elem_t);

// Pack copies bits of equal-width storage elements. The table uses their actual
// coalesced tile order and byte alignment, accepting stronger alignment.
template <typename out_type>
using spe_pack_storage_t = PackedPtr<std::array<std::byte, sizeof(typename out_type::elem_t)>,
                                     typename out_type::inner_tile::canonical_t,
                                     typename out_type::outer_layout>;

template <typename in_type>
using spe_pack_input_t = ConstPackedPtr<std::array<std::byte, sizeof(typename in_type::elem_t)>, Tile2D<1, 1>>;
template <typename in_type, typename out_type>
inline constexpr bool is_pack_storage =
    std::is_same_v<in_type, spe_pack_input_t<in_type>> && std::is_same_v<out_type, spe_pack_storage_t<out_type>>;

// The memref factory also accepts the element type of a dense NHWC input.
template <typename element_type, typename = void> struct spe_im2col_input {
    using type = ConstPackedPtr<element_type, Tile2D<1, 1>>;
};

template <typename view_type> struct spe_im2col_input<view_type, std::void_t<typename view_type::inner_tile>> {
    using type = view_type;
};

template <typename in_type, typename out_type> auto pack_storage_views(in_type in, out_type out) {
    static_assert(is_dense_pack_input<in_type, out_type> &&
                  (is_row_major_tile<out_type> || is_col_major_tile<out_type>) );
    return std::make_pair(spe_pack_input_t<in_type>::from_raw(static_cast<const void *>(in.data())),
                          spe_pack_storage_t<out_type>::from_raw(static_cast<void *>(out.data())));
}

// Equivalent views forward their addresses and byte pitches to the compiled four-parameter kernel.
#define SPE_MMT4D_V2_ARGS                                                                                         \
    lhs_type lhs, STATIC_RANGE_ARGS(lhs_stride, 2), rhs_type rhs, STATIC_RANGE_ARGS(rhs_stride, 2), out_type out, \
        STATIC_RANGE_ARGS(out_stride, 2), int64_t m, int64_t n, int64_t k, int64_t epilogue_m_offset,             \
        int64_t epilogue_n_offset, void *epilogue

#define SPE_DECLARE_MMT4D_V2(NAME, KIND)                                                                              \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                          \
    [[gnu::used]] typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::direct::type NAME( \
        SPE_MMT4D_V2_ARGS);                                                                                           \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                          \
    inline typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::equivalent::type NAME(    \
        SPE_MMT4D_V2_ARGS) {                                                                                          \
        NAME<spe_mmt4d_input_t<lhs_type>, spe_mmt4d_input_t<rhs_type>, spe_mmt4d_output_t<out_type>, epilogue_type>(  \
            spe_mmt4d_input_t<lhs_type>(lhs.data()), lhs_stride, spe_mmt4d_input_t<rhs_type>(rhs.data()), rhs_stride, \
            spe_mmt4d_output_t<out_type>(out.data()), out_stride, m, n, k, epilogue_m_offset, epilogue_n_offset,      \
            epilogue);                                                                                                \
    }

#define OP_DECL_MMT4D_V2(KIND)    SPE_DECLARE_MMT4D_V2(spe_mmt4d_v2, KIND)
#define OP_DECL_MMT4D_QUANTIZE_V2 SPE_DECLARE_MMT4D_V2(spe_mmt4d_quantize_v2, quantized)

#define SPE_MMT4D_ADD_V2_ARGS                                                                         \
    lhs_type lhs, STATIC_RANGE_ARGS(lhs_stride, 2), rhs_type rhs, STATIC_RANGE_ARGS(rhs_stride, 2),   \
        spe_mmt4d_input_t<out_type> out_rhs, STATIC_RANGE_ARGS(out_rhs_stride, 2), out_type out,      \
        STATIC_RANGE_ARGS(out_stride, 2), int64_t m, int64_t n, int64_t k, int64_t epilogue_m_offset, \
        int64_t epilogue_n_offset, void *epilogue

#define SPE_DECLARE_MMT4D_ADD_V2(NAME, KIND)                                                                           \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                           \
    [[gnu::used]]                                                                                                      \
    typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::direct::type NAME(            \
        SPE_MMT4D_ADD_V2_ARGS);                                                                                        \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                           \
    inline typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::equivalent::type NAME( \
        SPE_MMT4D_ADD_V2_ARGS) {                                                                                       \
        NAME<spe_mmt4d_input_t<lhs_type>, spe_mmt4d_input_t<rhs_type>, spe_mmt4d_output_t<out_type>, epilogue_type>(   \
            spe_mmt4d_input_t<lhs_type>(lhs.data()), lhs_stride, spe_mmt4d_input_t<rhs_type>(rhs.data()), rhs_stride,  \
            spe_mmt4d_input_t<out_type>(out_rhs.data()), out_rhs_stride, spe_mmt4d_output_t<out_type>(out.data()),     \
            out_stride, m, n, k, epilogue_m_offset, epilogue_n_offset, epilogue);                                      \
    }

#define OP_DECL_MMT4D_ADD_V2(KIND)    SPE_DECLARE_MMT4D_ADD_V2(spe_mmt4d_add_v2, KIND)
#define OP_DECL_MMT4D_ADD_QUANTIZE_V2 SPE_DECLARE_MMT4D_ADD_V2(spe_mmt4d_add_quantize_v2, quantized)

#define SPE_PACK_V2_ARGS(in_type, out_type)                                                      \
    in_type in, STATIC_RANGE_ARGS(in_stride, 2), out_type out, STATIC_RANGE_ARGS(out_stride, 2), \
        STATIC_RANGE_ARGS(in_size, 2), STATIC_RANGE_ARGS(out_size, 2)

#define OP_DECL_PACK_V2                                                                                           \
    template <typename in_type, typename out_type>                                                                \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_pack_v2(                               \
        SPE_PACK_V2_ARGS(in_type, out_type), void * pad);                                                         \
    template <typename in_type, typename out_type>                                                                \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_pack_v2(SPE_PACK_V2_ARGS(in_type, out_type), \
                                                                             void * pad) {                        \
        auto [src, dst] = pack_storage_views(in, out);                                                            \
        spe_pack_v2(src, in_stride, dst, out_stride, in_size, out_size, pad);                                     \
    }

#define OP_DECL_PACK_SLIDE_V2                                                              \
    template <typename in_type, typename out_type>                                         \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_pack_slide_v2(  \
        SPE_PACK_V2_ARGS(in_type, out_type), STATIC_RANGE_ARGS(slide, 2), void * pad);     \
    template <typename in_type, typename out_type>                                         \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_pack_slide_v2(        \
        SPE_PACK_V2_ARGS(in_type, out_type), STATIC_RANGE_ARGS(slide, 2), void * pad) {    \
        auto [src, dst] = pack_storage_views(in, out);                                     \
        spe_pack_slide_v2(src, in_stride, dst, out_stride, in_size, out_size, slide, pad); \
    }

#define OP_DECL_IM2COL_PACK_2D_V2                                                                                      \
    template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,             \
              int dilation_h, int dilation_w>                                                                          \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_im2col_pack_2d_v2(                          \
        SPE_PACK_V2_ARGS(in_type, out_type), int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, \
        int64_t start, int64_t count, void * pad);                                                                     \
    template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,             \
              int dilation_h, int dilation_w>                                                                          \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_im2col_pack_2d_v2(                                \
        SPE_PACK_V2_ARGS(in_type, out_type), int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, \
        int64_t start, int64_t count, void * pad) {                                                                    \
        static_assert(is_row_major_tile<out_type> && !has_col_major_outer<out_type>);                                  \
        auto [src, dst] = pack_storage_views(in, out);                                                                 \
        spe_im2col_pack_2d_v2<spe_pack_input_t<in_type>, spe_pack_storage_t<out_type>, kernel_h, kernel_w, stride_h,   \
                              stride_w, dilation_h, dilation_w>(src, in_stride, dst, out_stride, in_size, out_size,    \
                                                                pad_left, pad_right, pad_top, pad_bottom, start,       \
                                                                count, pad);                                           \
    }

#define GET_OP_DECL_MMT4D_V2                                                                         \
    spe_mmt4d_function_def get_spe_mmt4d_function_v2(const uint64_t march, std::type_index operands, \
                                                     size_t epilogue_type);

#define GET_OP_DECL_MMT4D_QUANTIZE_V2                                                                                  \
    spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(const uint64_t march, std::type_index operands, \
                                                                       size_t epilogue_type);

#define GET_OP_DECL_MMT4D_ADD_V2                                                                             \
    spe_mmt4d_add_function_def get_spe_mmt4d_add_function_v2(const uint64_t march, std::type_index operands, \
                                                             size_t epilogue_type);

#define GET_OP_DECL_MMT4D_ADD_QUANTIZE_V2                                       \
    spe_mmt4d_add_quantize_function_def get_spe_mmt4d_add_quantize_function_v2( \
        const uint64_t march, std::type_index operands, size_t epilogue_type);

#define GET_OP_DECL_PACK_V2 \
    spe_pack_function_def get_spe_pack_function_v2(const uint64_t march, std::type_index layout);

#define GET_OP_DECL_PACK_SLIDE_V2 \
    spe_pack_slide_function_def get_spe_pack_slide_function_v2(const uint64_t march, std::type_index layout);

#define GET_OP_DECL_IM2COL_PACK_2D_V2                                                          \
    spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(                        \
        const uint64_t march, std::type_index layout, const std::array<int, 2> & kernel_shape, \
        const std::array<int, 2> & strides, const std::array<int, 2> & dilations);

}  // namespace mlir::speir::spekernel
