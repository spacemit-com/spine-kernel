// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_data_types.h"
#include "spe_kernel_op_types.h"
#include <array>
#include <cstddef>
#include <functional>

// for function args define
#define MEMREF_ARGDEF_STRIDE0(type, name) void *name, int64_t name##_offset

#define MEMREF_ARGDEF_STRIDE1(type, name) MEMREF_ARGDEF_STRIDE0(type, name), int64_t name##_stride_0

#define MEMREF_ARGDEF_STRIDE2(type, name) MEMREF_ARGDEF_STRIDE1(type, name), int64_t name##_stride_1

#define MEMREF_ARGDEF_STRIDE3(type, name) MEMREF_ARGDEF_STRIDE2(type, name), int64_t name##_stride_2

#define MEMREF_ARGDEF_STRIDE4(type, name) MEMREF_ARGDEF_STRIDE3(type, name), int64_t name##_stride_3

#define MEMREF_ARGDEF_STRIDEN(type, name, N) MEMREF_ARGDEF_STRIDE##N(type, name)
//

// for quantize args define
#define QUANTIZE_ARGDEF(type, name) float name##_scale, int32_t name##_zero_point

// for quantize args
#define QUANTIZE_ARG(name) name##_scale, name##_zero_point

// for quantize args define
#define QUANTIZE_PTR_ARGDEF(type, name) float *name##_scale, type *name##_zero_point

// for quantize args
#define QUANTIZE_PTR_ARG(name) name##_scale, name##_zero_point

// for function args
#define MEMREF_ARG_STRIDE0(name) name, name##_offset

#define MEMREF_ARG_STRIDE1(name) MEMREF_ARG_STRIDE0(name), name##_stride_0

#define MEMREF_ARG_STRIDE2(name) MEMREF_ARG_STRIDE1(name), name##_stride_1

#define MEMREF_ARG_STRIDE3(name) MEMREF_ARG_STRIDE2(name), name##_stride_2

#define MEMREF_ARG_STRIDE4(name) MEMREF_ARG_STRIDE3(name), name##_stride_3

#define MEMREF_ARG_STRIDEN(name, N) MEMREF_ARG_STRIDE##N(name)

#define STATIC_RANGE_ARGS(name, N) const std::array<int64_t, N> & name

#define MEMREF_ARGDEF_STRIDEN_CXX(type, name, N) \
    void *name, int64_t name##_offset, const std::array<int64_t, N> &name##_stride

#define MEMREF_ARG_STRIDE1_CXX2C(name) \
    name, name##_offset, {             \
        name##_stride_0                \
    }

#define MEMREF_ARG_STRIDE2_CXX2C(name)   \
    name, name##_offset, {               \
        name##_stride_0, name##_stride_1 \
    }

#define MEMREF_ARG_STRIDE3_CXX2C(name)                    \
    name, name##_offset, {                                \
        name##_stride_0, name##_stride_1, name##_stride_2 \
    }

#define MEMREF_ARG_STRIDE4_CXX2C(name)                                     \
    name, name##_offset, {                                                 \
        name##_stride_0, name##_stride_1, name##_stride_2, name##_stride_3 \
    }

#define MEMREF_ARG_STRIDEN_CXX2C(name, N) MEMREF_ARG_STRIDE##N##_CXX2C(name)

namespace mlir::speir::spekernel {

struct MemRef2D {
    void *                 ptr;
    int64_t                offset;
    std::array<int64_t, 2> stride;
};

// binary
using spe_binary_function_def = std::function<void(void *  lhs,
                                                   int64_t lhs_offset,
                                                   int64_t lhs_stride_0,
                                                   void *  rhs,
                                                   int64_t rhs_offset,
                                                   int64_t rhs_stride_0,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride_0,
                                                   int64_t lhs_size,
                                                   int64_t rhs_size,
                                                   int64_t out_size)>;
#define OP_DECL_BINARY                                                                                                \
    template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op, bool vector_scalar>          \
    void spe_binary(MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1), MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),                 \
                    MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t lhs_size, int64_t rhs_size, int64_t out_size);

#define GET_OP_DECL_BINARY                                                                                            \
    spe_binary_function_def get_spe_binary_function(const uint64_t march, const std::type_info & lhs_type,            \
                                                    const std::type_info & rhs_type, const std::type_info & out_type, \
                                                    const spe_binary_op op, const bool has_scalar);

// binary_2d
using spe_binary_2d_function_def = std::function<void(void *                         lhs,
                                                      int64_t                        lhs_offset,
                                                      const std::array<int64_t, 2> & lhs_stride,
                                                      void *                         rhs,
                                                      int64_t                        rhs_offset,
                                                      const std::array<int64_t, 1> & rhs_stride,
                                                      void *                         out,
                                                      int64_t                        out_offset,
                                                      const std::array<int64_t, 2> & out_stride,
                                                      int64_t                        n,
                                                      int64_t                        c)>;

#define OP_DECL_BINARY_2D                                                                                             \
    template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op>                              \
    void spe_binary_2d(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2), MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 1),      \
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t n, int64_t c);

#define GET_OP_DECL_BINARY_2D                                                                                         \
    spe_binary_2d_function_def get_spe_binary_2d_function(const uint64_t march, const std::type_info & lhs_type,      \
                                                          const std::type_info & rhs_type,                            \
                                                          const std::type_info & out_type, const spe_binary_op op);

// binary_quantize
using spe_binary_quantize_function_def = std::function<void(void *  lhs,
                                                            int64_t lhs_offset,
                                                            int64_t lhs_stride_0,
                                                            void *  rhs,
                                                            int64_t rhs_offset,
                                                            int64_t rhs_stride_0,
                                                            void *  out,
                                                            int64_t out_offset,
                                                            int64_t out_stride_0,
                                                            int64_t lhs_size,
                                                            int64_t rhs_size,
                                                            int64_t out_size,
                                                            float   lhs_scale,
                                                            int32_t lhs_zero_point,
                                                            float   rhs_scale,
                                                            int32_t rhs_zero_point,
                                                            float   out_scale,
                                                            int32_t out_zero_point)>;
#define OP_DECL_BINARY_QUANTIZE                                                                                \
    template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op, bool vector_scalar>   \
    void spe_binary_quantize(MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1), MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1), \
                             MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t lhs_size, int64_t rhs_size,      \
                             int64_t out_size, QUANTIZE_ARGDEF(lhs_type, lhs), QUANTIZE_ARGDEF(rhs_type, rhs), \
                             QUANTIZE_ARGDEF(out_type, out));

#define GET_OP_DECL_BINARY_QUANTIZE                                                             \
    spe_binary_quantize_function_def get_spe_binary_quantize_function(                          \
        const uint64_t march, const std::type_info & lhs_type, const std::type_info & rhs_type, \
        const std::type_info & out_type, const spe_binary_op op, const bool vector_scalar);

// unary
#define OP_DECL_UNARY                                                                                            \
    template <typename in_type, typename out_type, spe_unary_op op>                                              \
    void spe_unary(MEMREF_ARGDEF_STRIDEN(in_type, in, 1), MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t size, \
                   void * config);
using spe_unary_function_def = std::function<void(void *  in,
                                                  int64_t in_offset,
                                                  int64_t in_stride_0,
                                                  void *  out,
                                                  int64_t out_offset,
                                                  int64_t out_stride_0,
                                                  int64_t size,
                                                  void *  config)>;

#define GET_OP_DECL_UNARY                                                                               \
    spe_unary_function_def get_spe_unary_function(const uint64_t march, const std::type_info & in_type, \
                                                  const std::type_info & outs_type, const spe_unary_op op);
// unary_quantize
#define OP_DECL_UNARY_QUANTIZE                                                                              \
    template <typename in_type, typename out_type, spe_unary_op op>                                         \
    void spe_unary_quantize(MEMREF_ARGDEF_STRIDEN(in_type, in, 1), MEMREF_ARGDEF_STRIDEN(out_type, out, 1), \
                            int64_t size, void * config, QUANTIZE_ARGDEF(in_type, in),                      \
                            QUANTIZE_ARGDEF(out_type, out));
using spe_unary_quantize_function_def = std::function<void(void *  in,
                                                           int64_t in_offset,
                                                           int64_t in_stride_0,
                                                           void *  out,
                                                           int64_t out_offset,
                                                           int64_t out_stride_0,
                                                           int64_t size,
                                                           void *  config,
                                                           float   in_scale,
                                                           int32_t in_zero_point,
                                                           float   out_scale,
                                                           int32_t out_zero_point)>;

#define GET_OP_DECL_UNARY_QUANTIZE                                                              \
    spe_unary_quantize_function_def get_spe_unary_quantize_function(                            \
        const uint64_t march, const std::type_info & in_type, const std::type_info & outs_type, \
        const spe_unary_op op);

// unary_2d_quantize
using spe_unary_2d_quantize_function_def = std::function<void(void *                         in,
                                                              int64_t                        in_offset,
                                                              const std::array<int64_t, 2> & in_stride,
                                                              void *                         out,
                                                              int64_t                        out_offset,
                                                              const std::array<int64_t, 2> & out_stride,
                                                              int64_t                        n,
                                                              int64_t                        c,
                                                              void *                         config,
                                                              float                          in_scale,
                                                              int32_t                        in_zero_point,
                                                              float                          out_scale,
                                                              int32_t                        out_zero_point)>;

#define OP_DECL_UNARY_2D_QUANTIZE                                                                                      \
    template <typename in_type, typename out_type, spe_unary_op op>                                                    \
    void spe_unary_2d_quantize(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                               int64_t n, int64_t c, void * config, QUANTIZE_ARGDEF(in_type, in),                      \
                               QUANTIZE_ARGDEF(out_type, out));

#define GET_OP_DECL_UNARY_2D_QUANTIZE                                                           \
    spe_unary_2d_quantize_function_def get_spe_unary_2d_quantize_function(                      \
        const uint64_t march, const std::type_info & in_type, const std::type_info & outs_type, \
        const spe_unary_op op);

// quantize
using spe_quantize_function_def = std::function<void(void *                         in,
                                                     int64_t                        in_offset,
                                                     const std::array<int64_t, 2> & in_stride,
                                                     void *                         scale,
                                                     int64_t                        scale_offset,
                                                     const std::array<int64_t, 1> & scale_stride,
                                                     void *                         zp,
                                                     int64_t                        zp_offset,
                                                     const std::array<int64_t, 1> & zp_stride,
                                                     void *                         out,
                                                     int64_t                        out_offset,
                                                     const std::array<int64_t, 2> & out_stride,
                                                     int64_t                        n,
                                                     int64_t                        c)>;
#define OP_DECL_QUANTIZE                                                                                        \
    template <typename in_type, typename out_type>                                                              \
    void spe_quantize(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, scale, 1), \
                      MEMREF_ARGDEF_STRIDEN_CXX(in_type, zp, 1), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),   \
                      int64_t n, int64_t c); \
    template <typename in_type, typename scale_type, typename out_type> \
    void spe_quantize_with_scale_type(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), \
                                      MEMREF_ARGDEF_STRIDEN_CXX(scale_type, scale, 1), \
                                      MEMREF_ARGDEF_STRIDEN_CXX(out_type, zp, 1), \
                                      MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t n, int64_t c);

#define GET_OP_DECL_QUANTIZE                                                                                  \
    spe_quantize_function_def get_spe_quantize_function(const uint64_t march, const std::type_info & in_type, \
                                                        const std::type_info & outs_type);

#define GET_OP_DECL_QUANTIZE_WITH_SCALE_TYPE                                                     \
    spe_quantize_function_def get_spe_quantize_with_scale_type_function(                         \
        const uint64_t march, const std::type_info & in_type, const std::type_info & scale_type, \
        const std::type_info & outs_type);

// dequantize
using spe_dequantize_function_def = std::function<void(void *                         in,
                                                       int64_t                        in_offset,
                                                       const std::array<int64_t, 2> & in_stride,
                                                       void *                         scale,
                                                       int64_t                        scale_offset,
                                                       const std::array<int64_t, 1> & scale_stride,
                                                       void *                         zp,
                                                       int64_t                        zp_offset,
                                                       const std::array<int64_t, 1> & zp_stride,
                                                       void *                         out,
                                                       int64_t                        out_offset,
                                                       const std::array<int64_t, 2> & out_stride,
                                                       int64_t                        n,
                                                       int64_t                        c)>;
#define OP_DECL_DEQUANTIZE                                                                                        \
    template <typename in_type, typename out_type>                                                                \
    void spe_dequantize(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, scale, 1), \
                        MEMREF_ARGDEF_STRIDEN_CXX(in_type, zp, 1), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),   \
                        int64_t n, int64_t c);

#define GET_OP_DECL_DEQUANTIZE                                                                                    \
    spe_dequantize_function_def get_spe_dequantize_function(const uint64_t march, const std::type_info & in_type, \
                                                            const std::type_info & outs_type);

// cast
using spe_cast_function_def = std::function<void(void *  in,
                                                 int64_t in_offset,
                                                 int64_t in_stride_0,
                                                 void *  out,
                                                 int64_t out_offset,
                                                 int64_t out_stride_0,
                                                 int64_t size)>;

#define OP_DECL_CAST                               \
    template <typename in_type, typename out_type> \
    void spe_cast(MEMREF_ARGDEF_STRIDEN(in_type, in, 1), MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t size);

#define GET_OP_DECL_CAST                                                                              \
    spe_cast_function_def get_spe_cast_function(const uint64_t march, const std::type_info & in_type, \
                                                const std::type_info & out_type);

// reduce
using spe_reduce_function_def = std::function<void(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride_0,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride_0,
                                                   int64_t in_size)>;

#define OP_DECL_REDUCE                                               \
    template <typename in_type, typename out_type, spe_reduce_op op> \
    void spe_reduce(MEMREF_ARGDEF_STRIDEN(in_type, in, 1), MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t in_size);

#define GET_OP_DECL_REDUCE                                                                                \
    spe_reduce_function_def get_spe_reduce_function(const uint64_t march, const std::type_info & in_type, \
                                                    const std::type_info & out_type, const spe_reduce_op op);

// reduce_max_nc
using spe_reduce_max_nc_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          int64_t                        c,
                                                          int64_t                        n,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;

#define OP_DECL_REDUCE_MAX_NC                                                                                      \
    template <typename in_type, typename out_type, size_t epilogue_type>                                           \
    void spe_reduce_max_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                           int64_t c, int64_t n, int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_MAX_NC                                                              \
    spe_reduce_max_nc_function_def get_spe_reduce_max_nc_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_max_cn
using spe_reduce_max_cn_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          int64_t                        c,
                                                          int64_t                        n,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;

#define OP_DECL_REDUCE_MAX_CN                                                                                      \
    template <typename in_type, typename out_type, size_t epilogue_type>                                           \
    void spe_reduce_max_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                           int64_t c, int64_t n, int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_MAX_CN                                                              \
    spe_reduce_max_cn_function_def get_spe_reduce_max_cn_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_avg_cn
using spe_reduce_avg_cn_function_def = spe_reduce_max_cn_function_def;
#define OP_DECL_REDUCE_AVG_CN                                                                                      \
    template <typename in_type, typename out_type, size_t epilogue_type>                                           \
    void spe_reduce_avg_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                           int64_t c, int64_t n, int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_AVG_CN                                                              \
    spe_reduce_avg_cn_function_def get_spe_reduce_avg_cn_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_sum_cn
using spe_reduce_sum_cn_function_def = spe_reduce_max_cn_function_def;
#define OP_DECL_REDUCE_SUM_CN                                                                                      \
    template <typename in_type, typename out_type, size_t epilogue_type>                                           \
    void spe_reduce_sum_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                           int64_t c, int64_t n, int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_SUM_CN                                                              \
    spe_reduce_sum_cn_function_def get_spe_reduce_sum_cn_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_avg_nc
using spe_reduce_avg_nc_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          int64_t                        c,
                                                          int64_t                        n,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;

#define OP_DECL_REDUCE_AVG_NC                                                                                      \
    template <typename in_type, typename out_type, size_t epilogue_type>                                           \
    void spe_reduce_avg_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                           int64_t c, int64_t n, int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_AVG_NC                                                              \
    spe_reduce_avg_nc_function_def get_spe_reduce_avg_nc_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_sum_nc
using spe_reduce_sum_nc_function_def = spe_reduce_avg_nc_function_def;
#define OP_DECL_REDUCE_SUM_NC                                                                                      \
    template <typename in_type, typename out_type, size_t epilogue_type>                                           \
    void spe_reduce_sum_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                           int64_t c, int64_t n, int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_SUM_NC                                                              \
    spe_reduce_sum_nc_function_def get_spe_reduce_sum_nc_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_L2_nc
using spe_reduce_L2_nc_function_def = spe_reduce_avg_nc_function_def;
#define OP_DECL_REDUCE_L2_NC                                                                                      \
    template <typename in_type, typename out_type, size_t epilogue_type>                                          \
    void spe_reduce_L2_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                          int64_t c, int64_t n, int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_L2_NC                                                                                      \
    spe_reduce_L2_nc_function_def get_spe_reduce_L2_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                                const std::type_info & out_type,                      \
                                                                const size_t           epilogue_type);

// reduce_L2_cn
using spe_reduce_L2_cn_function_def = std::function<void(void *  input,
                                                         int64_t input_offset,
                                                         int64_t input_stride,
                                                         void *  output,
                                                         int64_t output_offset,
                                                         int64_t output_stride,
                                                         int64_t n,
                                                         int64_t c,
                                                         void *  buffer)>;
#define OP_DECL_REDUCE_L2_CN                                                                       \
    template <typename T>                                                                          \
    void spe_reduce_L2_cn(void * input, int64_t input_offset, int64_t input_stride, void * output, \
                          int64_t output_offset, int64_t output_stride, int64_t n, int64_t c, void * buffer);

#define GET_OP_DECL_REDUCE_L2_CN \
    spe_reduce_L2_cn_function_def get_spe_reduce_L2_cn_function(const uint64_t march, const std::type_info & datatype);

// reduce_avg_nc_quantize_single
using spe_reduce_avg_nc_quantize_single_function_def = spe_reduce_avg_nc_function_def;
#define OP_DECL_REDUCE_AVG_NC_QUANTIZE_SINGLE                                                             \
    template <typename in_type, typename out_type, size_t epilogue_type>                                  \
    void spe_reduce_avg_nc_quantize_single(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),                     \
                                           MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t channels, \
                                           int64_t kernel_elements, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_REDUCE_AVG_NC_QUANTIZE_SINGLE                                                  \
    spe_reduce_avg_nc_quantize_single_function_def get_spe_reduce_avg_nc_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_sum_nc_quantize_single
using spe_reduce_sum_nc_quantize_single_function_def = spe_reduce_sum_nc_function_def;
#define OP_DECL_REDUCE_SUM_NC_QUANTIZE_SINGLE                                                             \
    template <typename in_type, typename out_type, size_t epilogue_type>                                  \
    void spe_reduce_sum_nc_quantize_single(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),                     \
                                           MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t channels, \
                                           int64_t kernel_elements, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_REDUCE_SUM_NC_QUANTIZE_SINGLE                                                  \
    spe_reduce_sum_nc_quantize_single_function_def get_spe_reduce_sum_nc_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_avg_cn_quantize_single
using spe_reduce_avg_cn_quantize_single_function_def = spe_reduce_max_cn_function_def;
#define OP_DECL_REDUCE_AVG_CN_QUANTIZE_SINGLE                                                                 \
    template <typename in_type, typename out_type, size_t epilogue_type>                                      \
    void spe_reduce_avg_cn_quantize_single(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),                         \
                                           MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n, \
                                           int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_AVG_CN_QUANTIZE_SINGLE                                                  \
    spe_reduce_avg_cn_quantize_single_function_def get_spe_reduce_avg_cn_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_sum_cn_quantize_single
using spe_reduce_sum_cn_quantize_single_function_def = spe_reduce_max_cn_function_def;
#define OP_DECL_REDUCE_SUM_CN_QUANTIZE_SINGLE                                                                 \
    template <typename in_type, typename out_type, size_t epilogue_type>                                      \
    void spe_reduce_sum_cn_quantize_single(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),                         \
                                           MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n, \
                                           int64_t n_start, void * epilogue);

#define GET_OP_DECL_REDUCE_SUM_CN_QUANTIZE_SINGLE                                                  \
    spe_reduce_sum_cn_quantize_single_function_def get_spe_reduce_sum_cn_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_avg_nc_quantize_channel
using spe_reduce_avg_nc_quantize_channel_function_def = spe_reduce_avg_nc_function_def;
#define OP_DECL_REDUCE_AVG_NC_QUANTIZE_CHANNEL                                                             \
    template <typename in_type, typename out_type, size_t epilogue_type>                                   \
    void spe_reduce_avg_nc_quantize_channel(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),                     \
                                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t channels, \
                                            int64_t kernel_elements, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_REDUCE_AVG_NC_QUANTIZE_CHANNEL                                                   \
    spe_reduce_avg_nc_quantize_channel_function_def get_spe_reduce_avg_nc_quantize_channel_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,       \
        const size_t epilogue_type);

// maxpool_nc
using spe_maxpool_nc_function_def = std::function<void(const void **   in,
                                                       int64_t         in_offset,
                                                       int64_t         in_stride_0,
                                                       const int64_t * in_mask,
                                                       int64_t         mask_max,
                                                       void *          pad_val,
                                                       void *          out,
                                                       int64_t         out_offset,
                                                       int64_t         out_stride_0,
                                                       int64_t         output_pixels,
                                                       int64_t         channels,
                                                       int64_t         kernel_elements,
                                                       int64_t         input_increment,
                                                       int64_t         output_increment,
                                                       int64_t         channel_start,
                                                       void *          epilogue)>;

#define OP_DECL_MAXPOOL_NC                                                                                         \
    template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>                                \
    void spe_maxpool_nc(const void ** in, int64_t in_offset, int64_t in_stride_0, const int64_t * in_mask,         \
                        int64_t mask_max, void * pad_val, void * out, int64_t out_offset, int64_t out_stride_0,    \
                        int64_t output_pixels, int64_t channels, int64_t kernel_elements, int64_t input_increment, \
                        int64_t output_increment, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_MAXPOOL_NC                                                                                    \
    spe_maxpool_nc_function_def get_spe_maxpool_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                            const std::type_info & out_type, const size_t kb,     \
                                                            const size_t epilogue_type);

// avgpool_nc
using spe_avgpool_nc_function_def = std::function<void(const void **   in,
                                                       int64_t         in_offset,
                                                       int64_t         in_stride_0,
                                                       const int64_t * in_mask,
                                                       int64_t         mask_max,
                                                       void *          pad_val,
                                                       void *          out,
                                                       int64_t         out_offset,
                                                       int64_t         out_stride_0,
                                                       int64_t         output_pixels,
                                                       int64_t         channels,
                                                       int64_t         kernel_elements,
                                                       int64_t         input_increment,
                                                       int64_t         output_increment,
                                                       int64_t         channel_start,
                                                       void *          epilogue)>;

#define OP_DECL_AVGPOOL_NC                                                                                         \
    template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>                                \
    void spe_avgpool_nc(const void ** in, int64_t in_offset, int64_t in_stride_0, const int64_t * in_mask,         \
                        int64_t mask_max, void * pad_val, void * out, int64_t out_offset, int64_t out_stride_0,    \
                        int64_t output_pixels, int64_t channels, int64_t kernel_elements, int64_t input_increment, \
                        int64_t output_increment, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_AVGPOOL_NC                                                                                    \
    spe_avgpool_nc_function_def get_spe_avgpool_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                            const std::type_info & out_type, const size_t kb,     \
                                                            const size_t epilogue_type);

// avgpool_nc_quantize_single
using spe_avgpool_nc_quantize_single_function_def = std::function<void(const void **   in,
                                                                       int64_t         in_offset,
                                                                       int64_t         in_stride_0,
                                                                       const int64_t * in_mask,
                                                                       int64_t         mask_max,
                                                                       void *          pad_val,
                                                                       void *          out,
                                                                       int64_t         out_offset,
                                                                       int64_t         out_stride_0,
                                                                       int64_t         output_pixels,
                                                                       int64_t         channels,
                                                                       int64_t         kernel_elements,
                                                                       int64_t         input_increment,
                                                                       int64_t         output_increment,
                                                                       int64_t         channel_start,
                                                                       void *          epilogue)>;

#define OP_DECL_AVGPOOL_NC_QUANTIZE_SINGLE                                                                     \
    template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>                            \
    void spe_avgpool_nc_quantize_single(const void ** in, int64_t in_offset, int64_t in_stride_0,              \
                                        const int64_t * in_mask, int64_t mask_max, void * pad_val, void * out, \
                                        int64_t out_offset, int64_t out_stride_0, int64_t output_pixels,       \
                                        int64_t channels, int64_t kernel_elements, int64_t input_increment,    \
                                        int64_t output_increment, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_AVGPOOL_NC_QUANTIZE_SINGLE                                                                  \
    spe_avgpool_nc_quantize_single_function_def get_spe_avgpool_nc_quantize_single_function(                    \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, const size_t kb, \
        const size_t epilogue_type);

// spe_softmax (base type, layout-agnostic)
using spe_softmax_function_def = std::function<void(void *  input,
                                                    int64_t input_offset,
                                                    int64_t input_stride,
                                                    void *  output,
                                                    int64_t output_offset,
                                                    int64_t output_stride,
                                                    int64_t n,
                                                    int64_t c,
                                                    void *  softmax_buffer)>;

#define OP_DECL_SOFTMAX_NC                                                                       \
    template <typename T>                                                                        \
    void spe_softmax_nc(void * input, int64_t input_offset, int64_t input_stride, void * output, \
                        int64_t output_offset, int64_t output_stride, int64_t n, int64_t c, void * softmax_buffer);

#define GET_OP_DECL_SOFTMAX_NC \
    spe_softmax_function_def get_spe_softmax_nc_function(const uint64_t march, const std::type_info & datatype);

#define OP_DECL_SOFTMAX_CN                                                                       \
    template <typename T>                                                                        \
    void spe_softmax_cn(void * input, int64_t input_offset, int64_t input_stride, void * output, \
                        int64_t output_offset, int64_t output_stride, int64_t n, int64_t c, void * softmax_buffer);

#define GET_OP_DECL_SOFTMAX_CN \
    spe_softmax_function_def get_spe_softmax_cn_function(const uint64_t march, const std::type_info & datatype);

// spe_softmax_quantize_single (base type, layout-agnostic)
using spe_softmax_quantize_single_function_def = std::function<void(void *  input,
                                                                    int64_t input_offset,
                                                                    int64_t input_stride,
                                                                    void *  output,
                                                                    int64_t output_offset,
                                                                    int64_t output_stride,
                                                                    int64_t n,
                                                                    int64_t c,
                                                                    void *  softmax_buffer,
                                                                    float   input_scale,
                                                                    int32_t input_zero_point,
                                                                    float   output_scale,
                                                                    int32_t output_zero_point,
                                                                    int64_t precision_mode)>;

#define OP_DECL_SOFTMAX_NC_QUANTIZE_SINGLE                                                                       \
    template <typename T>                                                                                        \
    void spe_softmax_nc_quantize_single(void * input, int64_t input_offset, int64_t input_stride, void * output, \
                                        int64_t output_offset, int64_t output_stride, int64_t n, int64_t c,      \
                                        void * softmax_buffer, float input_scale, int32_t input_zero_point,      \
                                        float output_scale, int32_t output_zero_point, int64_t precision_mode);

#define GET_OP_DECL_SOFTMAX_NC_QUANTIZE_SINGLE                                            \
    spe_softmax_quantize_single_function_def get_spe_softmax_nc_quantize_single_function( \
        const uint64_t march, const std::type_info & datatype);

#define OP_DECL_SOFTMAX_CN_QUANTIZE_SINGLE                                                                       \
    template <typename T>                                                                                        \
    void spe_softmax_cn_quantize_single(void * input, int64_t input_offset, int64_t input_stride, void * output, \
                                        int64_t output_offset, int64_t output_stride, int64_t n, int64_t c,      \
                                        void * softmax_buffer, float input_scale, int32_t input_zero_point,      \
                                        float output_scale, int32_t output_zero_point, int64_t precision_mode);

#define GET_OP_DECL_SOFTMAX_CN_QUANTIZE_SINGLE                                            \
    spe_softmax_quantize_single_function_def get_spe_softmax_cn_quantize_single_function( \
        const uint64_t march, const std::type_info & datatype);

// memcpy
using spe_memcpy_function_def = std::function<void(void * dst, const void * src, int64_t size)>;

#define OP_DECL_MEMCPY void spe_memcpy(void * dst, const void * src, int64_t size);

#define GET_OP_DECL_MEMCPY spe_memcpy_function_def get_spe_memcpy_function(const uint64_t march);

// fill_n
using spe_fill_n_function_def = std::function<void *(void * dst, const int64_t size, void *)>;

#define OP_DECL_FILL_N template <size_t element_bytes> void * spe_fill_n(void * dst, const int64_t size, const void *);

#define GET_OP_DECL_FILL_N \
    spe_fill_n_function_def get_spe_fill_n_function(const uint64_t march, const size_t element_bytes);

// memcpy2d
using spe_memcpy2d_function_def = std::function<void(void *  in,
                                                     int64_t in_offset,
                                                     int64_t in_stride_0,
                                                     void *  out,
                                                     int64_t out_offset,
                                                     int64_t out_stride_0,
                                                     int64_t n,
                                                     int64_t c)>;

#define OP_DECL_MEMCPY2D                                                                                 \
    template <size_t element_bytes>                                                                      \
    void spe_memcpy2d(void * in, int64_t in_offset, int64_t in_stride_0, void * out, int64_t out_offset, \
                      int64_t out_stride_0, int64_t n, int64_t c);

#define GET_OP_DECL_MEMCPY2D \
    spe_memcpy2d_function_def get_spe_memcpy2d_function(const uint64_t march, const size_t element_bytes);

// pad
using spe_pad_function_def = std::function<void(void *          in,
                                                int64_t         in_offset,
                                                int64_t         in_stride_0,
                                                int64_t         in_stride_1,
                                                void *          out,
                                                int64_t         out_offset,
                                                int64_t         out_stride_0,
                                                int64_t         out_stride_1,
                                                const int64_t * in_shape,
                                                const int64_t * out_shape,
                                                const void *    pad)>;

#define OP_DECL_PAD                                                                             \
    template <size_t element_bytes, mlir::speir::spekernel::SpinePadMode mode>                  \
    void spe_pad(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 2), MEMREF_ARGDEF_STRIDEN(uint8_t, out, 2), \
                 const int64_t * in_shape, const int64_t * out_shape, const void * pad);

#define GET_OP_DECL_PAD                                                                         \
    spe_pad_function_def get_spe_pad_function(const uint64_t march, const size_t element_bytes, \
                                              const mlir::speir::spekernel::SpinePadMode mode);

// memcpy_quantize
using spe_memcpy_quantize_function_def = std::function<void(void *  in,
                                                            int64_t in_offset,
                                                            int64_t in_stride_0,
                                                            void *  out,
                                                            int64_t out_offset,
                                                            int64_t out_stride_0,
                                                            float   in_scale,
                                                            int32_t in_zero_point,
                                                            float   out_scale,
                                                            int32_t out_zero_point,
                                                            int64_t size)>;

#define OP_DECL_MEMCPY_QUANTIZE                                                                                 \
    template <typename in_type>                                                                                 \
    void spe_memcpy_quantize(void * in, int64_t in_offset, int64_t in_stride_0, void * out, int64_t out_offset, \
                             int64_t out_stride_0, float in_scale, int32_t in_zero_point, float out_scale,      \
                             int32_t out_zero_point, int64_t size);

#define GET_OP_DECL_MEMCPY_QUANTIZE                                                                 \
    spe_memcpy_quantize_function_def get_spe_memcpy_quantize_function(const uint64_t         march, \
                                                                      const std::type_info & datatype);

// memcpy2d_quantize
using spe_memcpy2d_quantize_function_def = std::function<void(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride_0,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride_0,
                                                              float   in_scale,
                                                              int32_t in_zero_point,
                                                              float   out_scale,
                                                              int32_t out_zero_point,
                                                              int64_t n,
                                                              int64_t c)>;

#define OP_DECL_MEMCPY2D_QUANTIZE                                                                                 \
    template <typename in_type>                                                                                   \
    void spe_memcpy2d_quantize(void * in, int64_t in_offset, int64_t in_stride_0, void * out, int64_t out_offset, \
                               int64_t out_stride_0, float in_scale, int32_t in_zero_point, float out_scale,      \
                               int32_t out_zero_point, int64_t n, int64_t c);

#define GET_OP_DECL_MEMCPY2D_QUANTIZE                                                                   \
    spe_memcpy2d_quantize_function_def get_spe_memcpy2d_quantize_function(const uint64_t         march, \
                                                                          const std::type_info & datatype);

// permute
using spe_permute_function_def = std::function<void(void *                           in,
                                                    int64_t                          in_offset,
                                                    const std::array<int64_t, 2UL> & in_stride,
                                                    void *                           out,
                                                    int64_t                          out_offset,
                                                    const std::array<int64_t, 2UL> & out_stride,
                                                    const std::array<int64_t, 2UL> & in_size,
                                                    void *                           cache_buffer)>;

#define OP_DECL_PERMUTE                                                                                    \
    template <size_t element_bytes>                                                                        \
    void spe_permute(void * in, int64_t in_offset, const std::array<int64_t, 2UL> & in_stride, void * out, \
                     int64_t out_offset, const std::array<int64_t, 2UL> & out_stride,                      \
                     const std::array<int64_t, 2UL> & in_size, void * cache_buffer);

#define GET_OP_DECL_PERMUTE \
    spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes);

// permute_3d
using spe_permute_3d_function_def = std::function<void(void *                           in,
                                                       int64_t                          in_offset,
                                                       const std::array<int64_t, 3UL> & in_stride,
                                                       void *                           out,
                                                       int64_t                          out_offset,
                                                       const std::array<int64_t, 3UL> & out_stride,
                                                       const std::array<int64_t, 3UL> & in_size,
                                                       const std::array<int64_t, 3UL> & out_size,
                                                       const std::array<int, 3UL> &     permute_order)>;

#define OP_DECL_PERMUTE_3D                                                                                     \
    template <size_t element_bytes>                                                                            \
    void spe_permute_3d(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3), MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 3), \
                        const std::array<int64_t, 3UL> & in_size, const std::array<int64_t, 3UL> & out_size,   \
                        const std::array<int, 3UL> & permute_order);

#define GET_OP_DECL_PERMUTE_3D \
    spe_permute_3d_function_def get_spe_permute_3d_function(const uint64_t march, const size_t element_bytes);

// resize_nearest_nc
using spe_resize_nearest_nc_function_def = std::function<void(void *          input,
                                                              int64_t         input_offset,
                                                              int64_t         input_stride_0,
                                                              void *          output,
                                                              int64_t         output_offset,
                                                              int64_t         output_stride_0,
                                                              void *          resize_mask,
                                                              int64_t         channels,
                                                              const int64_t * input_shape,
                                                              const int64_t * output_shape,
                                                              int64_t         output_start,
                                                              int64_t         output_count)>;

#define OP_DECL_RESIZE_NEAREST_NC                                                                                    \
    template <typename in_type, spe_resize_op_coordinate_mode coordinate_mode, size_t RANK>                          \
    void spe_resize_nearest_nc(void * input, int64_t input_offset, int64_t input_stride_0, void * output,            \
                               int64_t output_offset, int64_t output_stride_0, void * resize_mask, int64_t channels, \
                               const int64_t * input_shape, const int64_t * output_shape, int64_t output_start,      \
                               int64_t output_count);

#define GET_OP_DECL_RESIZE_NEAREST_NC                                                                               \
    spe_resize_nearest_nc_function_def get_spe_resize_nearest_nc_function(                                          \
        const uint64_t march, const std::type_info & datatype, const spe_resize_op_coordinate_mode coordinate_mode, \
        const size_t rank);

// resize_linear_nc
using spe_resize_linear_nc_function_def = std::function<void(void *          input,
                                                             int64_t         input_offset,
                                                             int64_t         input_stride_0,
                                                             void *          output,
                                                             int64_t         output_offset,
                                                             int64_t         output_stride_0,
                                                             void *          resize_mask,
                                                             int64_t         channels,
                                                             const int64_t * input_shape,
                                                             const int64_t * output_shape,
                                                             int64_t         output_start,
                                                             int64_t         output_count)>;

#define OP_DECL_RESIZE_LINEAR_NC                                                                                    \
    template <typename in_type, spe_resize_op_coordinate_mode coordinate_mode, size_t RANK>                         \
    void spe_resize_linear_nc(void * input, int64_t input_offset, int64_t input_stride_0, void * output,            \
                              int64_t output_offset, int64_t output_stride_0, void * resize_mask, int64_t channels, \
                              const int64_t * input_shape, const int64_t * output_shape, int64_t output_start,      \
                              int64_t output_count);

#define GET_OP_DECL_RESIZE_LINEAR_NC                                                                                \
    spe_resize_linear_nc_function_def get_spe_resize_linear_nc_function(                                            \
        const uint64_t march, const std::type_info & datatype, const spe_resize_op_coordinate_mode coordinate_mode, \
        const size_t rank);

// layernorm
using spe_layernorm_function_def = std::function<void(void *  in,
                                                      int64_t in_offset,
                                                      void *  gamma,
                                                      int64_t gamma_offset,
                                                      void *  beta,
                                                      int64_t beta_offset,
                                                      void *  out,
                                                      int64_t out_offset,
                                                      int64_t size,
                                                      float   epsilon,
                                                      float * mean_out,
                                                      float * inv_mean_square_out)>;

#define OP_DECL_LAYERNORM                                                                                \
    template <typename in_type, bool simplified>                                                         \
    void spe_layernorm(void * in, int64_t in_offset, void * gamma, int64_t gamma_offset, void * beta,    \
                       int64_t beta_offset, void * out, int64_t out_offset, int64_t size, float epsilon, \
                       float * mean_out, float * inv_mean_square_out);

#define GET_OP_DECL_LAYERNORM                                                                                    \
    spe_layernorm_function_def get_spe_layernorm_function(const uint64_t march, const std::type_info & datatype, \
                                                          const bool simplified);

// layernorm_cn: input [C, N] (channel-major, N contiguous), full LayerNorm reducing over C,
// vectorized over N. gamma/beta are per-channel (length C); beta may be null. in_stride/out_stride
// are byte strides between consecutive C rows.
using spe_layernorm_cn_function_def = std::function<void(void *  in,
                                                         int64_t in_offset,
                                                         int64_t in_stride,
                                                         void *  gamma,
                                                         int64_t gamma_offset,
                                                         void *  beta,
                                                         int64_t beta_offset,
                                                         void *  out,
                                                         int64_t out_offset,
                                                         int64_t out_stride,
                                                         int64_t n,
                                                         int64_t c,
                                                         float   epsilon)>;

#define OP_DECL_LAYERNORM_CN                                                                                       \
    template <typename in_type>                                                                                    \
    void spe_layernorm_cn(void * in, int64_t in_offset, int64_t in_stride, void * gamma, int64_t gamma_offset,     \
                          void * beta, int64_t beta_offset, void * out, int64_t out_offset, int64_t out_stride,    \
                          int64_t n, int64_t c, float epsilon);

#define GET_OP_DECL_LAYERNORM_CN                                                       \
    spe_layernorm_cn_function_def get_spe_layernorm_cn_function(const uint64_t march,  \
                                                               const std::type_info & datatype);

// layernorm_nc
using spe_layernorm_nc_function_def = std::function<void(void *  in,
                                                         int64_t in_offset,
                                                         void *  gamma,
                                                         int64_t gamma_offset,
                                                         void *  beta,
                                                         int64_t beta_offset,
                                                         void *  out,
                                                         int64_t out_offset,
                                                         int64_t n,
                                                         int64_t c,
                                                         float   epsilon,
                                                         float * mean_out,
                                                         float * inv_mean_square_out)>;

#define OP_DECL_LAYERNORM_NC                                                                                        \
    template <typename in_type, bool simplified>                                                                    \
    void spe_layernorm_nc(void * in, int64_t in_offset, void * gamma, int64_t gamma_offset, void * beta,            \
                          int64_t beta_offset, void * out, int64_t out_offset, int64_t n, int64_t c, float epsilon, \
                          float * mean_out, float * inv_mean_square_out);

#define GET_OP_DECL_LAYERNORM_NC                                                                                       \
    spe_layernorm_nc_function_def get_spe_layernorm_nc_function(const uint64_t march, const std::type_info & datatype, \
                                                                const bool simplified);

// skip_layernorm_nc
using spe_skip_layernorm_nc_function_def = std::function<void(void *  in,
                                                              int64_t in_offset,
                                                              void *  skip_in,
                                                              int64_t skip_in_offset,
                                                              void *  gamma,
                                                              int64_t gamma_offset,
                                                              void *  beta,
                                                              int64_t beta_offset,
                                                              void *  bias,
                                                              int64_t bias_offset,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              void *  skip_out,
                                                              int64_t skip_out_offset,
                                                              int64_t n,
                                                              int64_t c,
                                                              float   epsilon,
                                                              float * mean_out,
                                                              float * inv_mean_square_out)>;

#define OP_DECL_SKIP_LAYERNORM_NC                                                                                        \
    template <typename in_type, bool simplified>                                                                         \
    void spe_skip_layernorm_nc(void * in, int64_t in_offset, void * skip_in, int64_t skip_in_offset, void * gamma,       \
                               int64_t gamma_offset, void * beta, int64_t beta_offset, void * bias, int64_t bias_offset, \
                               void * out, int64_t out_offset, void * skip_out, int64_t skip_out_offset, int64_t n,      \
                               int64_t c, float epsilon, float * mean_out, float * inv_mean_square_out);

#define GET_OP_DECL_SKIP_LAYERNORM_NC                                      \
    spe_skip_layernorm_nc_function_def get_spe_skip_layernorm_nc_function( \
        const uint64_t march, const std::type_info & datatype, const bool simplified);

// skip_layernorm
using spe_skip_layernorm_function_def = std::function<void(void *  in,
                                                           int64_t in_offset,
                                                           void *  skip_in,
                                                           int64_t skip_in_offset,
                                                           void *  gamma,
                                                           int64_t gamma_offset,
                                                           void *  beta,
                                                           int64_t beta_offset,
                                                           void *  bias,
                                                           int64_t bias_offset,
                                                           void *  out,
                                                           int64_t out_offset,
                                                           void *  skip_out,
                                                           int64_t skip_out_offset,
                                                           int64_t size,
                                                           float   epsilon,
                                                           float * mean_out,
                                                           float * inv_mean_square_out)>;

#define OP_DECL_SKIP_LAYERNORM                                                                                        \
    template <typename in_type, bool simplified>                                                                      \
    void spe_skip_layernorm(void * in, int64_t in_offset, void * skip_in, int64_t skip_in_offset, void * gamma,       \
                            int64_t gamma_offset, void * beta, int64_t beta_offset, void * bias, int64_t bias_offset, \
                            void * out, int64_t out_offset, void * skip_out, int64_t skip_out_offset, int64_t size,   \
                            float epsilon, float * mean_out, float * inv_mean_square_out);

#define GET_OP_DECL_SKIP_LAYERNORM                                   \
    spe_skip_layernorm_function_def get_spe_skip_layernorm_function( \
        const uint64_t march, const std::type_info & datatype, const bool simplified);

// rotary_embedding_hd
using spe_rotary_embedding_hd_function_def = std::function<void(  //
    void *                         input,
    int64_t                        input_offset,
    const std::array<int64_t, 4> & input_stride,
    void *                         cos_cache,
    int64_t                        cos_cache_offset,
    const std::array<int64_t, 2> & cos_cache_stride,
    void *                         sin_cache,
    int64_t                        sin_cache_offset,
    const std::array<int64_t, 2> & sin_cache_stride,
    void *                         output,
    int64_t                        output_offset,
    const std::array<int64_t, 4> & output_stride,
    int64_t                        batch_size,
    int64_t                        sequence_length,
    int64_t                        num_heads,
    int64_t                        head_dim,
    int64_t                        rotary_embedding_dim)>;

#define OP_DECL_ROTARY_EMBEDDING_HD                                                                           \
    template <typename data_type, typename cache_type, bool interleaved>                                      \
    void spe_rotary_embedding_hd(                                                                             \
        MEMREF_ARGDEF_STRIDEN_CXX(data_type, input, 4), MEMREF_ARGDEF_STRIDEN_CXX(cache_type, cos_cache, 2),  \
        MEMREF_ARGDEF_STRIDEN_CXX(cache_type, sin_cache, 2), MEMREF_ARGDEF_STRIDEN_CXX(data_type, output, 4), \
        int64_t batch_size, int64_t sequence_length, int64_t num_heads, int64_t head_dim,                     \
        int64_t rotary_embedding_dim);

#define GET_OP_DECL_ROTARY_EMBEDDING_HD                                                            \
    spe_rotary_embedding_hd_function_def get_spe_rotary_embedding_hd_function(                     \
        const uint64_t march, const std::type_info & data_type, const std::type_info & cache_type, \
        const bool interleaved);

/*
dwconv2d_nc
in: hi,wi,cin
weight: ratio,kh,kw,cin
out: ho,wo,cin,ratio
*/
using spe_dwconv2d_nc_function_def = std::function<void(void *                 in,
                                                        int64_t                in_offset,
                                                        std::array<int64_t, 2> in_stride,
                                                        void *                 weight,
                                                        int64_t                weight_offset,
                                                        std::array<int64_t, 2> weight_stride,
                                                        void *                 out,
                                                        int64_t                out_offset,
                                                        std::array<int64_t, 2> out_stride,
                                                        int64_t                ih,
                                                        int64_t                iw,
                                                        int64_t                cin,
                                                        int64_t                cout,
                                                        int64_t                group,
                                                        int64_t                channel_start,
                                                        void *                 epilogue)>;

#define OP_DECL_DWCONV2D_NC                                                                                           \
    template <typename in_type, typename weight_type, typename out_type, size_t kh, size_t kw, size_t stride_h,       \
              size_t stride_w, size_t epilogue_type>                                                                  \
    void spe_dwconv2d_nc(void * in, int64_t in_offset, std::array<int64_t, 2> in_stride, void * weight,               \
                         int64_t weight_offset, std::array<int64_t, 2> weight_stride, void * out, int64_t out_offset, \
                         std::array<int64_t, 2> out_stride, int64_t ih, int64_t iw, int64_t cin, int64_t cout,        \
                         int64_t group, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_DWCONV2D_NC                                                                   \
    spe_dwconv2d_nc_function_def get_spe_dwconv2d_nc_function(                                    \
        const uint64_t march, const std::type_info & in_type, const std::type_info & weight_type, \
        const std::type_info & out_type, const size_t kh, const size_t kw, const size_t stride_h, \
        const size_t stride_w, const size_t epilogue_type);

// dwconv_nc
using spe_dwconv_nc_function_def = std::function<void(const void **   in,
                                                      int64_t         in_offset,
                                                      int64_t         in_stride_0,
                                                      const int64_t * in_mask,
                                                      int64_t         mask_max,
                                                      void *          pad_val,
                                                      const void **   kernel,
                                                      int64_t         kernel_offset,
                                                      int64_t         kernel_stride_0,
                                                      void *          out,
                                                      int64_t         out_offset,
                                                      int64_t         out_stride_0,
                                                      int64_t         output_pixels,
                                                      int64_t         channels,
                                                      int64_t         kernel_elements,
                                                      int64_t         input_increment,
                                                      int64_t         output_increment,
                                                      int64_t         channel_start,
                                                      void *          epilogue)>;

#define OP_DECL_DWCONV_NC                                                                                         \
    template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>                               \
    void spe_dwconv_nc(const void ** in, int64_t in_offset, int64_t in_stride_0, const int64_t * in_mask,         \
                       int64_t mask_max, void * pad_val, const void ** kernel, int64_t kernel_offset,             \
                       int64_t kernel_stride_0, void * out, int64_t out_offset, int64_t out_stride_0,             \
                       int64_t output_pixels, int64_t channels, int64_t kernel_elements, int64_t input_increment, \
                       int64_t output_increment, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_DWCONV_NC                                                                                   \
    spe_dwconv_nc_function_def get_spe_dwconv_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                          const std::type_info & out_type, const size_t kb,     \
                                                          const size_t epilogue_type);

// dwconv_nc_quantize_channel
using spe_dwconv_nc_quantize_channel_function_def = std::function<void(const void **   in,
                                                                       int64_t         in_offset,
                                                                       int64_t         in_stride_0,
                                                                       const int64_t * in_mask,
                                                                       int64_t         mask_max,
                                                                       void *          pad_val,
                                                                       const void **   kernel,
                                                                       int64_t         kernel_offset,
                                                                       int64_t         kernel_stride_0,
                                                                       void *          out,
                                                                       int64_t         out_offset,
                                                                       int64_t         out_stride_0,
                                                                       int64_t         output_pixels,
                                                                       int64_t         channels,
                                                                       int64_t         kernel_elements,
                                                                       int64_t         input_increment,
                                                                       int64_t         output_increment,
                                                                       int64_t         channel_start,
                                                                       void *          epilogue)>;

#define OP_DECL_DWCONV_NC_QUANTIZE_CHANNEL                                                                          \
    template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>                                 \
    void spe_dwconv_nc_quantize_channel(                                                                            \
        const void ** in, int64_t in_offset, int64_t in_stride_0, const int64_t * in_mask, int64_t mask_max,        \
        void * pad_val, const void ** kernel, int64_t kernel_offset, int64_t kernel_stride_0, void * out,           \
        int64_t out_offset, int64_t out_stride_0, int64_t output_pixels, int64_t channels, int64_t kernel_elements, \
        int64_t input_increment, int64_t output_increment, int64_t channel_start, void * epilogue);

#define GET_OP_DECL_DWCONV_NC_QUANTIZE_CHANNEL                                                                  \
    spe_dwconv_nc_quantize_channel_function_def get_spe_dwconv_nc_quantize_channel_function(                    \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, const size_t kb, \
        const size_t epilogue_type);

// im2col
using spe_im2col_function_def = std::function<void(const void *    data_im_raw,
                                                   int64_t         group_channels,
                                                   int64_t         input_channels,
                                                   const int64_t * input_shape,
                                                   const int64_t * output_shape,
                                                   const int64_t * kernel_shape,
                                                   const int64_t * stride,
                                                   const int64_t * dilation,
                                                   const int64_t * pad,
                                                   int64_t         rank_cur,
                                                   int64_t         output_start,
                                                   int64_t         output_count,
                                                   void *          data_col_raw,
                                                   const void *    padding_value_raw)>;

#define OP_DECL_IM2COL                                                                                       \
    template <size_t element_bytes, size_t RANK>                                                             \
    void spe_im2col(const void * data_im_raw, int64_t group_channels, int64_t input_channels,                \
                    const int64_t * input_shape, const int64_t * output_shape, const int64_t * kernel_shape, \
                    const int64_t * stride, const int64_t * dilation, const int64_t * pad, int64_t rank_cur, \
                    int64_t output_start, int64_t output_count, void * data_col_raw, const void * padding_value_raw);

#define GET_OP_DECL_IM2COL                                                                            \
    spe_im2col_function_def get_spe_im2col_function(const uint64_t march, const size_t element_bytes, \
                                                    const size_t rank);

// im2col_pack_2d
using spe_im2col_pack_2d_function_def = std::function<void(void *                         in,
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
                                                           void *                         pad_raw)>;

#define OP_DECL_IM2COL_PACK_2D                                                                                  \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb, size_t kernel_h,         \
              size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w>          \
    void spe_im2col_pack_2d(                                                                                    \
        void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, int64_t out_offset, \
        const std::array<int64_t, 2> & out_stride, const int64_t * input_shape, const int64_t * output_shape,   \
        int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, int64_t output_start,         \
        int64_t output_count, void * pad_raw);

#define GET_OP_DECL_IM2COL_PACK_2D                                                                              \
    spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function(                                            \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb,   \
        const size_t kb, const std::array<int, 2> expand_kernel_shape, const std::array<int, 2> format_strides, \
        const std::array<int, 2> format_dilations);

// patch_embedding_pack_3d
using spe_patch_embedding_pack_3d_function_def = std::function<void(
    void *                         in,
    int64_t                        in_offset,
    const std::array<int64_t, 3> & in_stride,
    void *                         out,
    int64_t                        out_offset,
    const std::array<int64_t, 4> & out_stride,
    const int64_t *                input_shape,
    const int64_t *                output_shape,
    int64_t                        mc_start,
    int64_t                        mc_count,
    int64_t                        token_total,
    void *                         pad_raw
)>;

#define OP_DECL_PATCH_EMBEDDING_PACK_3D                                                                         \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, size_t kernel_h,         \
              size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w>          \
    void spe_patch_embedding_pack_3d(void * in, int64_t in_offset, const std::array<int64_t, 3> & in_stride,    \
                                     void * out, int64_t out_offset, const std::array<int64_t, 4> & out_stride, \
                                     const int64_t * input_shape, const int64_t * output_shape,                 \
                                     int64_t mc_start, int64_t mc_count, int64_t token_total, void * pad_raw);

#define GET_OP_DECL_PATCH_EMBEDDING_PACK_3D                                                                     \
    spe_patch_embedding_pack_3d_function_def get_spe_patch_embedding_pack_3d_function(                          \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb,   \
        const size_t nb, const std::array<int, 2> expand_kernel_shape, const std::array<int, 2> format_strides, \
        const std::array<int, 2> format_dilations, const std::array<int, 4> expand_pad);

// patch_embedding_pack_3d_v2
// token_offsets contains uint32 byte offsets relative to in + in_offset. The
// token order in this MemRef is also the output token order.
using spe_patch_embedding_pack_3d_v2_function_def =
    std::function<void(void *                         in,
                       int64_t                        in_offset,
                       const std::array<int64_t, 3> & in_stride,
                       void *                         token_offsets,
                       int64_t                        token_offsets_offset,
                       const std::array<int64_t, 1> & token_offsets_stride,
                       void *                         out,
                       int64_t                        out_offset,
                       const std::array<int64_t, 4> & out_stride,
                       int64_t                        token_count,
                       void *                         pad_raw)>;

#define OP_DECL_PATCH_EMBEDDING_PACK_3D_V2                                                                \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb, size_t channels,   \
              size_t kernel_h, size_t kernel_w, size_t dilation_h, size_t dilation_w>                     \
    void spe_patch_embedding_pack_3d_v2(                                                                  \
        MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3), MEMREF_ARGDEF_STRIDEN_CXX(uint32_t, token_offsets, 1), \
        MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 4), int64_t token_count, void * pad_raw);

#define GET_OP_DECL_PATCH_EMBEDDING_PACK_3D_V2                                                                \
    spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(                  \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb, \
        const size_t kb, const size_t channels, const std::array<int, 2> kernel_shape,                        \
        const std::array<int, 2> dilations);

// im2col_transpose

using spe_col2im_nwc_function_def = std::function<void(  //
    const void *    data_col_raw,
    int64_t         group_channels,
    int64_t         output_channels,
    const int64_t * output_shape,
    const int64_t * kernel_shape,
    const int64_t * stride,
    const int64_t * dilation,
    const int64_t * pad,
    int64_t         rank_cur,
    int64_t         output_start,
    int64_t         output_count,
    void *          data_im_raw,
    const void *    padding_value_raw,
    void *          epilogue_raw)>;

#define OP_DECL_COL2IM_NWC                                                                                     \
    template <typename in_dtype, typename out_dtype, size_t RANK, size_t epilogue_type>                        \
    void spe_col2im_nwc(const void * data_col_raw, int64_t group_channels, int64_t output_channels,            \
                        const int64_t * output_shape, const int64_t * kernel_shape, const int64_t * stride,    \
                        const int64_t * dilation, const int64_t * pad, int64_t rank_cur, int64_t output_start, \
                        int64_t output_count, void * data_im_raw, const void * padding_value_raw,              \
                        void * epilogue_raw);

#define GET_OP_DECL_COL2IM_NWC                                                                                 \
    spe_col2im_nwc_function_def get_spe_col2im_nwc_function(                                                   \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,                 \
        const size_t rank, size_t epilogue_type)

// pack
using spe_pack_function_def = std::function<void(void *                         in,
                                                 int64_t                        in_offset,
                                                 const std::array<int64_t, 2> & in_stride,
                                                 void *                         out,
                                                 int64_t                        out_offset,
                                                 const std::array<int64_t, 2> & out_stride,
                                                 const std::array<int64_t, 2> & in_size,
                                                 const std::array<int64_t, 4> & out_size,
                                                 void *                         pad_raw)>;

#define OP_DECL_PACK                                                                                    \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, \
              bool perm_outer>                                                                          \
    void spe_pack(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out,   \
                  int64_t out_offset, const std::array<int64_t, 2> & out_stride,                        \
                  const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size, void * pad_raw);

#define GET_OP_DECL_PACK                                                                                          \
    spe_pack_function_def get_spe_pack_function(const uint64_t march, const size_t in_element_bytes,              \
                                                const size_t out_element_bytes, const size_t mb, const size_t nb, \
                                                const bool perm_inner, const bool perm_outer);

// pack for dnn 32x8 only
using spe_pack_dnn_32x8_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          const std::array<int64_t, 2> & in_size,
                                                          const std::array<int64_t, 4> & out_size,
                                                          void *                         pad_raw)>;

#define OP_DECL_PACK_DNN                                                                                       \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,        \
              bool perm_outer>                                                                                 \
    void spe_pack_dnn_32x8(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                           int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                           const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size,    \
                           void * pad_raw);

#define GET_OP_DECL_PACK_DNN                                                                                  \
    spe_pack_dnn_32x8_function_def get_spe_pack_dnn_32x8_function(                                            \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb, \
        const size_t nb, const bool perm_inner, const bool perm_outer);

// unpack
using spe_unpack_function_def = std::function<void(void *                         in,
                                                   int64_t                        in_offset,
                                                   const std::array<int64_t, 2> & in_stride,
                                                   void *                         out,
                                                   int64_t                        out_offset,
                                                   const std::array<int64_t, 2> & out_stride,
                                                   const std::array<int64_t, 4> & in_size,
                                                   const std::array<int64_t, 2> & out_size)>;

#define OP_DECL_UNPACK                                                                                  \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, \
              bool perm_outer>                                                                          \
    void spe_unpack(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                    int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                    const std::array<int64_t, 4> & in_size, const std::array<int64_t, 2> & out_size);

#define GET_OP_DECL_UNPACK                                                                                            \
    spe_unpack_function_def get_spe_unpack_function(const uint64_t march, const size_t in_element_bytes,              \
                                                    const size_t out_element_bytes, const size_t mb, const size_t nb, \
                                                    const bool perm_inner, const bool perm_outer);

// repack
using spe_repack_function_def = std::function<void(void *                         in,
                                                   int64_t                        in_offset,
                                                   const std::array<int64_t, 2> & in_stride,
                                                   void *                         out,
                                                   int64_t                        out_offset,
                                                   const std::array<int64_t, 2> & out_stride,
                                                   const std::array<int64_t, 2> & in_size,
                                                   const std::array<int64_t, 4> & out_size,
                                                   void *                         pad_raw)>;

#define OP_DECL_REPACK                                                                                  \
    template <size_t in_out_element_bytes, size_t mb, size_t nb>                                        \
    void spe_repack(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                    int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                    const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size, void * pad_raw);

#define GET_OP_DECL_REPACK                                                                                 \
    spe_pack_function_def get_spe_repack_function(const uint64_t march, const size_t in_out_element_bytes, \
                                                  const size_t mb, const size_t nb);

// pack_slide
using spe_pack_slide_function_def = std::function<void(void *                         in,
                                                       int64_t                        in_offset,
                                                       const std::array<int64_t, 2> & in_stride,
                                                       void *                         out,
                                                       int64_t                        out_offset,
                                                       const std::array<int64_t, 2> & out_stride,
                                                       const std::array<int64_t, 2> & in_size,
                                                       const std::array<int64_t, 4> & out_size,
                                                       const std::array<int64_t, 2> & in_slide,
                                                       void *                         pad_raw)>;

#define OP_DECL_PACK_SLIDE                                                                                  \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,     \
              bool perm_outer>                                                                              \
    void spe_pack_slide(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                        int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                        const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size,    \
                        const std::array<int64_t, 2> & in_slide, void * pad_raw);

#define GET_OP_DECL_PACK_SLIDE                                                                                \
    spe_pack_slide_function_def get_spe_pack_slide_function(                                                  \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb, \
        const size_t nb, const bool perm_inner, const bool perm_outer);

// pack_slide_shuffle
using spe_pack_slide_shuffle_function_def = std::function<void(void *                         in,
                                                               int64_t                        in_offset,
                                                               const std::array<int64_t, 2> & in_stride,
                                                               const MemRef2D *               outs,
                                                               const std::array<int64_t, 2> & in_size,
                                                               const std::array<int64_t, 4> * out_sizes,
                                                               const std::array<int64_t, 2> & in_slide,
                                                               int64_t                        dilation,
                                                               void *                         pad_raw)>;

#define OP_DECL_PACK_SLIDE_SHUFFLE                                                                                 \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,            \
              bool perm_outer>                                                                                     \
    void spe_pack_slide_shuffle(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride,            \
                                const MemRef2D * outs, const std::array<int64_t, 2> & in_size,                     \
                                const std::array<int64_t, 4> * out_sizes, const std::array<int64_t, 2> & in_slide, \
                                int64_t dilation, void * pad_raw);

#define GET_OP_DECL_PACK_SLIDE_SHUFFLE                                                                        \
    spe_pack_slide_shuffle_function_def get_spe_pack_slide_shuffle_function(                                  \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb, \
        const size_t nb, const bool perm_inner, const bool perm_outer);

// shuffle_pack_x4: logical [N,K] x i4 -> [nc,kc,nb/2,kb,shuffle_2] x i4.
// Input bytes pack adjacent K values; output bytes pack adjacent N values. The
// physical out_size is [nc,kc,nb/2,kb], with shuffle_2 represented by the
// low/high nibble of each output byte.
using spe_shuffle_pack_x4_function_def = std::function<void(void *                         in,
                                                           int64_t                        in_offset,
                                                           const std::array<int64_t, 2> & in_stride,
                                                           void *                         out,
                                                           int64_t                        out_offset,
                                                           const std::array<int64_t, 2> & out_stride,
                                                           const std::array<int64_t, 2> & in_size,
                                                           const std::array<int64_t, 4> & out_size)>;

#define OP_DECL_SHUFFLE_PACK_X4                                                                                  \
    template <size_t nb, size_t kb>                                                                              \
    void spe_shuffle_pack_x4(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                             int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                             const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size);

#define GET_OP_DECL_SHUFFLE_PACK_X4                                                                              \
    spe_shuffle_pack_x4_function_def get_spe_shuffle_pack_x4_function(const uint64_t march, const size_t nb,     \
                                                                      const size_t kb);

// direct_conv2d
using spe_direct_conv2d_function_def = std::function<void(void *                         feature,
                                                          int64_t                        feature_offset,
                                                          const std::array<int64_t, 4> & feature_stride,
                                                          void *                         weight,
                                                          int64_t                        weight_offset,
                                                          const std::array<int64_t, 4> & weight_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 3> & out_stride,
                                                          int64_t                        b,
                                                          int64_t                        h,
                                                          int64_t                        m,
                                                          int64_t                        n,
                                                          int64_t                        k,
                                                          int64_t                        m_start,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;
#define OP_DECL_DIRECT_CONV2D                                                                                        \
    template <typename feature_type, typename weight_type, typename out_type, typename kernel_block, size_t slide_h, \
              size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h,                 \
              size_t dilation_w, size_t epilogue_type>                                                               \
    void spe_direct_conv2d(void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride,    \
                           void * weight, int64_t weight_offset, const std::array<int64_t, 4> & weight_stride,       \
                           void * out, int64_t out_offset, const std::array<int64_t, 3> & out_stride, int64_t b,     \
                           int64_t h, int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,             \
                           void * epilogue);

#define GET_OP_DECL_DIRECT_CONV2D                                                                   \
    spe_direct_conv2d_function_def get_spe_direct_conv2d_function(                                  \
        const uint64_t march, const std::type_info & in_dtype, const std::type_info & weight_dtype, \
        const std::type_info & out_dtype, std::array<int, 3> kernel_block, int slide_h,             \
        std::array<int, 2> kernel_shape, std::array<int, 2> strides, std::array<int, 2> dilations,  \
        size_t epilogue_type);

// direct_conv2d_quantize_single TODO
using spe_direct_conv2d_quantize_single_function_def = spe_direct_conv2d_function_def;
#define OP_DECL_DIRECT_CONV2D_QUANTIZE_SINGLE                                                                        \
    template <typename feature_type, typename weight_type, typename out_type, typename kernel_block, size_t slide_h, \
              size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h,                 \
              size_t dilation_w, size_t epilogue_type>                                                               \
    void spe_direct_conv2d_quantize_single(                                                                          \
        void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride, void * weight,        \
        int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out, int64_t out_offset,         \
        const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,            \
        int64_t m_start, int64_t n_start, void * epilogue);

#define GET_OP_DECL_DIRECT_CONV2D_QUANTIZE_SINGLE                                                   \
    spe_direct_conv2d_quantize_single_function_def get_spe_direct_conv2d_quantize_single_function(  \
        const uint64_t march, const std::type_info & in_dtype, const std::type_info & weight_dtype, \
        const std::type_info & out_dtype, std::array<int, 3> kernel_block, int slide_h,             \
        std::array<int, 2> kernel_shape, std::array<int, 2> strides, std::array<int, 2> dilations,  \
        size_t epilogue_type);

// direct_conv2d_quantize_channel
using spe_direct_conv2d_quantize_channel_function_def = spe_direct_conv2d_function_def;
#define OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL                                                                       \
    template <typename feature_type, typename weight_type, typename out_type, typename kernel_block, size_t slide_h, \
              size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h,                 \
              size_t dilation_w, size_t epilogue_type>                                                               \
    void spe_direct_conv2d_quantize_channel(                                                                         \
        void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride, void * weight,        \
        int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out, int64_t out_offset,         \
        const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,            \
        int64_t m_start, int64_t n_start, void * epilogue);

#define GET_OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL                                                   \
    spe_direct_conv2d_quantize_channel_function_def get_spe_direct_conv2d_quantize_channel_function( \
        const uint64_t march, const std::type_info & in_dtype, const std::type_info & weight_dtype,  \
        const std::type_info & out_dtype, std::array<int, 3> kernel_block, int slide_h,              \
        std::array<int, 2> kernel_shape, std::array<int, 2> strides, std::array<int, 2> dilations,   \
        size_t epilogue_type);

// direct_conv1d_quantize_channel
using spe_direct_conv1d_quantize_channel_function_def =
    std::function<void(void *                         feature,
                       int64_t                        feature_offset,
                       const std::array<int64_t, 3> & feature_stride,
                       void *                         weight,
                       int64_t                        weight_offset,
                       const std::array<int64_t, 2> & weight_stride,
                       void *                         out,
                       int64_t                        out_offset,
                       const std::array<int64_t, 2> & out_stride,
                       int64_t                        b,
                       int64_t                        m,
                       int64_t                        n,
                       int64_t                        k,
                       int64_t                        m_start,
                       int64_t                        n_start,
                       void *                         epilogue)>;
#define OP_DECL_DIRECT_CONV1D_QUANTIZE_CHANNEL                                                                        \
    template <typename feature_type, typename weight_type, typename out_type, typename kernel_block, size_t kernel_w, \
              size_t epilogue_type>                                                                                   \
    void spe_direct_conv1d_quantize_channel(                                                                          \
        void * feature, int64_t feature_offset, const std::array<int64_t, 3> & feature_stride, void * weight,         \
        int64_t weight_offset, const std::array<int64_t, 2> & weight_stride, void * out, int64_t out_offset,          \
        const std::array<int64_t, 2> & out_stride, int64_t b, int64_t m, int64_t n, int64_t k, int64_t m_start,       \
        int64_t n_start, void * epilogue);

#define GET_OP_DECL_DIRECT_CONV1D_QUANTIZE_CHANNEL                                                   \
    spe_direct_conv1d_quantize_channel_function_def get_spe_direct_conv1d_quantize_channel_function( \
        const uint64_t march, const std::type_info & in_dtype, const std::type_info & weight_dtype,  \
        const std::type_info & out_dtype, std::array<int, 3> kernel_block, size_t kernel_w, size_t epilogue_type);

//mmt4d
using spe_mmt4d_function_def = std::function<void(void *                         lhs,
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
                                                  void *                         epilogue)>;
#define OP_DECL_MMT4D                                                                                                \
    template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, bool blockwise_output, \
              size_t epilogue_type>                                                                                  \
    void spe_mmt4d(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride, void * rhs,            \
                   int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride, void * out, int64_t out_offset,    \
                   const std::array<int64_t, 2> & out_stride, int64_t m, int64_t n, int64_t k, int64_t m_start,      \
                   int64_t n_start, void * epilogue);

#define GET_OP_DECL_MMT4D                                                                                           \
    spe_mmt4d_function_def get_spe_mmt4d_function(const uint64_t march, const std::type_info & lhs_type,            \
                                                  const std::type_info & rhs_type, const std::type_info & out_type, \
                                                  std::array<int, 3> kernel_block, bool blockwise_output,           \
                                                  size_t epilogue_type);

//mmt4d_quantize
using spe_mmt4d_quantize_function_def = spe_mmt4d_function_def;
#define OP_DECL_MMT4D_QUANTIZE                                                                                       \
    template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, bool blockwise_output, \
              size_t epilogue_type>                                                                                  \
    void spe_mmt4d_quantize(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride, void * rhs,   \
                            int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride, void * out,               \
                            int64_t out_offset, const std::array<int64_t, 2> & out_stride, int64_t m, int64_t n,     \
                            int64_t k, int64_t m_start, int64_t n_start, void * epilogue);

#define GET_OP_DECL_MMT4D_QUANTIZE                                                               \
    spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function(                             \
        const uint64_t march, const std::type_info & lhs_type, const std::type_info & rhs_type,  \
        const std::type_info & out_type, std::array<int, 3> kernel_block, bool blockwise_output, \
        size_t epilogue_type);

//mmt4d_transb
using spe_mmt4d_transb_function_def = spe_mmt4d_function_def;
#define OP_DECL_MMT4D_TRANSB                                                                                         \
    template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, bool blockwise_output, \
              size_t epilogue_type>                                                                                  \
    void spe_mmt4d_transb(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride, void * rhs,     \
                          int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride, void * out,                 \
                          int64_t out_offset, const std::array<int64_t, 2> & out_stride, int64_t m, int64_t n,       \
                          int64_t k, int64_t m_start, int64_t n_start, void * epilogue);

#define GET_OP_DECL_MMT4D_TRANSB                                                                 \
    spe_mmt4d_transb_function_def get_spe_mmt4d_transb_function(                                 \
        const uint64_t march, const std::type_info & lhs_type, const std::type_info & rhs_type,  \
        const std::type_info & out_type, std::array<int, 3> kernel_block, bool blockwise_output, \
        size_t epilogue_type);

//mmt4d_repack_quantize
using spe_mmt4d_repack_quantize_function_def = spe_mmt4d_function_def;
#define OP_DECL_MMT4D_REPACK_QUANTIZE                                                                               \
    template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, size_t epilogue_type> \
    void spe_mmt4d_repack_quantize(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride,       \
                                   void * rhs, int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride,       \
                                   void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,       \
                                   int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,               \
                                   void * epilogue);

#define GET_OP_DECL_MMT4D_REPACK_QUANTIZE                                                       \
    spe_mmt4d_repack_quantize_function_def get_spe_mmt4d_repack_quantize_function(              \
        const uint64_t march, const std::type_info & lhs_type, const std::type_info & rhs_type, \
        const std::type_info & out_type, std::array<int, 3> kernel_block, size_t epilogue_type);

//mmt4d_repack
using spe_mmt4d_repack_function_def = spe_mmt4d_function_def;
#define OP_DECL_MMT4D_REPACK                                                                                        \
    template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, size_t epilogue_type> \
    void spe_mmt4d_repack(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride, void * rhs,    \
                          int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride, void * out,                \
                          int64_t out_offset, const std::array<int64_t, 2> & out_stride, int64_t m, int64_t n,      \
                          int64_t k, int64_t m_start, int64_t n_start, void * epilogue);

#define GET_OP_DECL_MMT4D_REPACK                                                                \
    spe_mmt4d_repack_function_def get_spe_mmt4d_repack_function(                                \
        const uint64_t march, const std::type_info & lhs_type, const std::type_info & rhs_type, \
        const std::type_info & out_type, std::array<int, 3> kernel_block, size_t epilogue_type);

// concat - concatenates multiple input tensors along axis=1 (2D version)
// All inputs and output have the same element type (no quantization)
using spe_concat_function_def = std::function<void(void **                        inputs,
                                                   const int64_t *                input_offsets,
                                                   const std::array<int64_t, 2> * input_strides,
                                                   void *                         output,
                                                   int64_t                        output_offset,
                                                   const std::array<int64_t, 2> & output_stride,
                                                   int64_t                        num_inputs,
                                                   const int64_t *                concat_sizes,
                                                   const std::array<int64_t, 2> & output_shape)>;

#define OP_DECL_CONCAT                                                                                           \
    template <size_t element_bytes>                                                                              \
    void spe_concat(void ** inputs, const int64_t * input_offsets, const std::array<int64_t, 2> * input_strides, \
                    void * output, int64_t output_offset, const std::array<int64_t, 2> & output_stride,          \
                    int64_t num_inputs, const int64_t * concat_sizes, const std::array<int64_t, 2> & output_shape);

#define GET_OP_DECL_CONCAT \
    spe_concat_function_def get_spe_concat_function(const uint64_t march, const size_t element_bytes);

// concat_quantize - concatenates multiple quantized input tensors along axis=1 with requantization
// Each input has its own scale/zero_point; output uses shared quantization parameters
using spe_concat_quantize_function_def = std::function<void(void **                        inputs,
                                                            const int64_t *                input_offsets,
                                                            const std::array<int64_t, 2> * input_strides,
                                                            void *                         output,
                                                            int64_t                        output_offset,
                                                            const std::array<int64_t, 2> & output_stride,
                                                            const float *                  input_scales,
                                                            const int32_t *                input_zero_points,
                                                            float                          output_scale,
                                                            int32_t                        output_zero_point,
                                                            int64_t                        num_inputs,
                                                            const int64_t *                concat_sizes,
                                                            const std::array<int64_t, 2> & output_shape)>;

#define OP_DECL_CONCAT_QUANTIZE                                                                                     \
    template <size_t element_bytes>                                                                                 \
    void spe_concat_quantize(                                                                                       \
        void ** inputs, const int64_t * input_offsets, const std::array<int64_t, 2> * input_strides, void * output, \
        int64_t output_offset, const std::array<int64_t, 2> & output_stride, const float * input_scales,            \
        const int32_t * input_zero_points, float output_scale, int32_t output_zero_point, int64_t num_inputs,       \
        const int64_t * concat_sizes, const std::array<int64_t, 2> & output_shape);

#define GET_OP_DECL_CONCAT_QUANTIZE \
    spe_concat_quantize_function_def get_spe_concat_quantize_function(const uint64_t march, const size_t element_bytes);

// split - splits input tensor into multiple outputs along specified axis (2D version)
// If split_sizes is nullptr, performs equal split (input_dim[axis] must be divisible by num_outputs)
// If split_sizes is not nullptr, performs variable split according to split_sizes array
using spe_split_function_def = std::function<void(void *                         input,
                                                  int64_t                        input_offset,
                                                  const std::array<int64_t, 2> & input_stride,
                                                  void **                        outputs,
                                                  const std::array<int64_t, 2> & output_stride_common,
                                                  const int64_t *                split_sizes,
                                                  int64_t                        axis,
                                                  int64_t                        num_outputs,
                                                  const std::array<int64_t, 2> & input_shape)>;

#define OP_DECL_SPLIT                                                                                                \
    template <size_t element_bytes>                                                                                  \
    void spe_split(void * input, int64_t input_offset, const std::array<int64_t, 2> & input_stride, void ** outputs, \
                   const std::array<int64_t, 2> & output_stride_common, const int64_t * split_sizes, int64_t axis,   \
                   int64_t num_outputs, const std::array<int64_t, 2> & input_shape);

#define GET_OP_DECL_SPLIT \
    spe_split_function_def get_spe_split_function(const uint64_t march, const size_t element_bytes);

}  // namespace mlir::speir::spekernel
