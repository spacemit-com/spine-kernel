// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_func_types_v2.h"

namespace mlir::speir::spekernel {

GET_OP_DECL_DIRECT_CONV2D_V2;
GET_OP_DECL_DIRECT_CONV2D_QUANTIZE_V2;

template <class A, class B, class C>
spe_direct_conv2d_function_def get_spe_direct_conv2d_function_v2(uint64_t                   march,
                                                                 int                        slide_h,
                                                                 const std::array<int, 2> & kernel_shape,
                                                                 const std::array<int, 2> & strides,
                                                                 const std::array<int, 2> & dilations,
                                                                 size_t                     epilogue) {
    if constexpr (is_direct_layout<A, B, C>) {
        return get_spe_direct_conv2d_function_v2(march, typeid(spe_mmt4d_operands_t<A, B, C>), slide_h, kernel_shape,
                                                 strides, dilations, epilogue);
    }
    return nullptr;
}

template <class A, class B, class C>
spe_direct_conv2d_function_def get_spe_direct_conv2d_quantize_function_v2(uint64_t                   march,
                                                                          int                        slide_h,
                                                                          const std::array<int, 2> & kernel_shape,
                                                                          const std::array<int, 2> & strides,
                                                                          const std::array<int, 2> & dilations,
                                                                          size_t                     epilogue) {
    if constexpr (is_direct_layout<A, B, C>) {
        return get_spe_direct_conv2d_quantize_function_v2(march, typeid(spe_mmt4d_operands_t<A, B, C>), slide_h,
                                                          kernel_shape, strides, dilations, epilogue);
    }
    return nullptr;
}

template <class A, class B, class C, auto kernel>
inline void spe_direct_conv2d_entry_v2(MEMREF_ARGDEF_STRIDEN_CXX(A, feature, 4),
                                       MEMREF_ARGDEF_STRIDEN_CXX(B, weight, 4),
                                       MEMREF_ARGDEF_STRIDEN_CXX(C, out, 3),
                                       int64_t b,
                                       int64_t h,
                                       int64_t m,
                                       int64_t n,
                                       int64_t k,
                                       int64_t m_start,
                                       int64_t n_start,
                                       void *  epilogue) {
    kernel(memref_view<A>(feature, feature_offset), feature_stride, memref_view<B>(weight, weight_offset),
           weight_stride, memref_view<C>(out, out_offset), out_stride, b, h, m, n, k, m_start, n_start, epilogue);
}

GET_OP_DECL_MMT4D_V2;
GET_OP_DECL_MMT4D_QUANTIZE_V2;
GET_OP_DECL_MMT4D_ADD_V2;
GET_OP_DECL_MMT4D_ADD_QUANTIZE_V2;
GET_OP_DECL_PACK_V2;
GET_OP_DECL_PACK_SLIDE_V2;
GET_OP_DECL_IM2COL_PACK_2D_V2;

template <typename lhs_type, typename rhs_type, typename out_type>
spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, size_t epilogue) {
    return get_spe_mmt4d_function_v2(march, typeid(spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>), epilogue);
}

template <typename lhs_type, typename rhs_type, typename out_type>
spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(uint64_t march, size_t epilogue) {
    return get_spe_mmt4d_quantize_function_v2(march, typeid(spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>),
                                              epilogue);
}

template <typename lhs_type, typename rhs_type, typename out_type>
spe_mmt4d_add_function_def get_spe_mmt4d_add_function_v2(uint64_t march, size_t epilogue) {
    return get_spe_mmt4d_add_function_v2(march, typeid(spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>), epilogue);
}

template <typename lhs_type, typename rhs_type, typename out_type>
spe_mmt4d_add_quantize_function_def get_spe_mmt4d_add_quantize_function_v2(uint64_t march, size_t epilogue) {
    return get_spe_mmt4d_add_quantize_function_v2(march, typeid(spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>),
                                                  epilogue);
}

template <typename in_type, typename out_type> spe_pack_function_def get_spe_pack_function_v2(uint64_t march) {
    if constexpr (is_dense_pack_input<in_type, out_type>) {
        return get_spe_pack_function_v2(march, typeid(spe_pack_storage_t<out_type>));
    }
    return nullptr;
}

template <typename in_type, typename out_type>
spe_pack_slide_function_def get_spe_pack_slide_function_v2(uint64_t march) {
    if constexpr (is_dense_pack_input<in_type, out_type>) {
        return get_spe_pack_slide_function_v2(march, typeid(spe_pack_storage_t<out_type>));
    }
    return nullptr;
}

template <typename in_type,
          typename out_type,
          int kernel_h,
          int kernel_w,
          int stride_h,
          int stride_w,
          int dilation_h,
          int dilation_w>
spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t march) {
    if constexpr (is_dense_pack_input<typename spe_im2col_input<in_type>::type, out_type>) {
        return get_spe_im2col_pack_2d_function_v2(march, typeid(spe_pack_storage_t<out_type>), { kernel_h, kernel_w },
                                                  { stride_h, stride_w }, { dilation_h, dilation_w });
    }
    return nullptr;
}

// The public callable keeps signed byte offsets and pitches at the memref boundary.
template <typename lhs_type, typename rhs_type, typename out_type, auto kernel>
inline void spe_mmt4d_entry_v2(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
                               MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
                               MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                               int64_t m,
                               int64_t n,
                               int64_t k,
                               int64_t m_start,
                               int64_t n_start,
                               void *  epilogue) {
    kernel(memref_view<lhs_type>(lhs, lhs_offset), lhs_stride, memref_view<rhs_type>(rhs, rhs_offset), rhs_stride,
           memref_view<out_type>(out, out_offset), out_stride, m, n, k, m_start, n_start, epilogue);
}

template <typename lhs_type, typename rhs_type, typename out_type, auto kernel>
inline void spe_mmt4d_add_entry_v2(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
                                   MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
                                   const void *                   out_rhs,
                                   int64_t                        out_rhs_offset,
                                   const std::array<int64_t, 2> & out_rhs_stride,
                                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                   int64_t m,
                                   int64_t n,
                                   int64_t k,
                                   int64_t m_start,
                                   int64_t n_start,
                                   void *  epilogue) {
    kernel(memref_view<lhs_type>(lhs, lhs_offset), lhs_stride, memref_view<rhs_type>(rhs, rhs_offset), rhs_stride,
           memref_view<spe_mmt4d_input_t<out_type>>(out_rhs, out_rhs_offset), out_rhs_stride,
           memref_view<out_type>(out, out_offset), out_stride, m, n, k, m_start, n_start, epilogue);
}

template <typename in_type, typename out_type, auto kernel = scalar::spe_pack_v2<in_type, out_type>>
void spe_pack_entry_v2(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       STATIC_RANGE_ARGS(in_size, 2),
                       STATIC_RANGE_ARGS(out_size, 4),
                       void * pad_raw) {
    kernel(memref_view<in_type>(in, in_offset), in_stride, memref_view<out_type>(out, out_offset), out_stride, in_size,
           { out_size[0], out_size[1] }, pad_raw);
}

template <typename in_type, typename out_type, auto kernel = scalar::spe_pack_slide_v2<in_type, out_type>>
void spe_pack_slide_entry_v2(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                             MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                             STATIC_RANGE_ARGS(in_size, 2),
                             STATIC_RANGE_ARGS(out_size, 4),
                             STATIC_RANGE_ARGS(in_slide, 2),
                             void * pad_raw) {
    kernel(memref_view<in_type>(in, in_offset), in_stride, memref_view<out_type>(out, out_offset), out_stride, in_size,
           { out_size[0], out_size[1] }, in_slide, pad_raw);
}

template <typename in_type,
          typename out_type,
          int  kernel_h,
          int  kernel_w,
          int  stride_h,
          int  stride_w,
          int  dilation_h,
          int  dilation_w,
          auto kernel = scalar::spe_im2col_pack_2d_v2<typename spe_im2col_input<in_type>::type,
                                                      out_type,
                                                      kernel_h,
                                                      kernel_w,
                                                      stride_h,
                                                      stride_w,
                                                      dilation_h,
                                                      dilation_w>>
void spe_im2col_pack_2d_entry_v2(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                                 MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                 const int64_t * input_shape,
                                 const int64_t * output_shape,
                                 int64_t         pad_left,
                                 int64_t         pad_right,
                                 int64_t         pad_top,
                                 int64_t         pad_bottom,
                                 int64_t         output_start,
                                 int64_t         output_count,
                                 void *          pad_raw) {
    kernel(memref_view<typename spe_im2col_input<in_type>::type>(in, in_offset), in_stride,
           memref_view<out_type>(out, out_offset), out_stride, { input_shape[0], input_shape[1] },
           { output_shape[0], output_shape[1] }, pad_left, pad_right, pad_top, pad_bottom, output_start, output_count,
           pad_raw);
}

}  // namespace mlir::speir::spekernel
