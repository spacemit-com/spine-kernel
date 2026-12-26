// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_func_types.h"

#include <typeindex>

namespace mlir::speir::spekernel {

template <class A, class B, class C> using spe_direct_conv2d_v2_function_def = void(SPE_DIRECT_V2_ARGS);

#define GET_OP_DECL_DIRECT_CONV2D_V2                                                                    \
    spe_direct_conv2d_function_def get_spe_direct_conv2d_function_v2(                                   \
        uint64_t march, std::type_index operands, int slide_h, const std::array<int, 2> & kernel_shape, \
        const std::array<int, 2> & strides, const std::array<int, 2> & dilations, size_t epilogue);
#define GET_OP_DECL_DIRECT_CONV2D_QUANTIZE_V2                                                           \
    spe_direct_conv2d_function_def get_spe_direct_conv2d_quantize_function_v2(                          \
        uint64_t march, std::type_index operands, int slide_h, const std::array<int, 2> & kernel_shape, \
        const std::array<int, 2> & strides, const std::array<int, 2> & dilations, size_t epilogue);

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
