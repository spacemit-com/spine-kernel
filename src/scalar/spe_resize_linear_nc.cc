// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
inline float clamp_coordinate(float val, int64_t max_val) {
    if (val < 0.0f) {
        return 0.0f;
    }
    if (val > static_cast<float>(max_val)) {
        return static_cast<float>(max_val);
    }
    return val;
}

template <typename T> inline T linear_interp(T val0, T val1, float weight) {
    if constexpr (std::is_integral_v<T>) {
        float res = static_cast<float>(val0) * (1.0f - weight) + static_cast<float>(val1) * weight;
        return static_cast<T>(std::round(res));
    } else {
        return static_cast<T>(static_cast<float>(val0) * (1.0f - weight) + static_cast<float>(val1) * weight);
    }
}

template <typename T> inline T bilinear_interp(T q11, T q12, T q21, T q22, float wx, float wy) {
    T r1 = linear_interp(q11, q12, wx);
    T r2 = linear_interp(q21, q22, wx);
    return linear_interp(r1, r2, wy);
}

template <typename in_type, spe_resize_op_coordinate_mode coordinate_mode, size_t RANK>
void spe_resize_linear_nc(void *          input,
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
                          int64_t         output_count) {
    if constexpr (RANK == 2) {
        int64_t input_h  = input_shape[0];
        int64_t input_w  = input_shape[1];
        int64_t output_h = output_shape[0];
        int64_t output_w = output_shape[1];

        int64_t mh = output_start / output_w;
        int64_t mw = output_start % output_w;

        auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
        auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;

        {
            const float scale_h = static_cast<float>(output_h) / static_cast<float>(input_h);
            const float scale_w = static_cast<float>(output_w) / static_cast<float>(input_w);
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                float iy = 0.0f, ix = 0.0f;
                if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
                    iy = static_cast<float>(mh) / scale_h;
                    ix = static_cast<float>(mw) / scale_w;
                } else if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL) {
                    iy = (static_cast<float>(mh) + 0.5f) / scale_h - 0.5f;
                    ix = (static_cast<float>(mw) + 0.5f) / scale_w - 0.5f;
                } else if constexpr (coordinate_mode ==
                                     spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS) {
                    iy = static_cast<float>(mh) * static_cast<float>(input_h - 1) /
                         static_cast<float>(output_h - 1);
                    ix = static_cast<float>(mw) * static_cast<float>(input_w - 1) /
                         static_cast<float>(output_w - 1);
                }

                iy = clamp_coordinate(iy, input_h - 1);
                ix = clamp_coordinate(ix, input_w - 1);

                int64_t y0 = static_cast<int64_t>(std::floor(iy));
                int64_t y1 = std::min(y0 + 1, input_h - 1);
                int64_t x0 = static_cast<int64_t>(std::floor(ix));
                int64_t x1 = std::min(x0 + 1, input_w - 1);

                float wy = iy - static_cast<float>(y0);
                float wx = ix - static_cast<float>(x0);

                for (int64_t c = 0; c < channels; c++) {
                    auto * q11_ptr =
                        reinterpret_cast<in_type *>(input_raw_ptr + (y0 * input_w + x0) * input_stride_0) + c;
                    auto * q12_ptr =
                        reinterpret_cast<in_type *>(input_raw_ptr + (y0 * input_w + x1) * input_stride_0) + c;
                    auto * q21_ptr =
                        reinterpret_cast<in_type *>(input_raw_ptr + (y1 * input_w + x0) * input_stride_0) + c;
                    auto * q22_ptr =
                        reinterpret_cast<in_type *>(input_raw_ptr + (y1 * input_w + x1) * input_stride_0) + c;
                    in_type q11 = *q11_ptr;
                    in_type q12 = *q12_ptr;
                    in_type q21 = *q21_ptr;
                    in_type q22 = *q22_ptr;

                    in_type out_val = bilinear_interp(q11, q12, q21, q22, wx, wy);

                    auto * output_ptr = reinterpret_cast<in_type *>(output_raw_ptr + mw * output_stride_0) + c;
                    *output_ptr       = out_val;
                }

                mw += 1;
                mz += 1;
                if (mw == output_w) {
                    mw = 0;
                    mh += 1;
                    output_raw_ptr += output_stride_0 * output_w;
                }
            }
        }
    } else if constexpr (RANK == 1) {
        int64_t input_w  = input_shape[0];
        int64_t output_w = output_shape[0];

        int64_t mw = output_start % output_w;

        auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
        auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;
        {
            const float scale_w = static_cast<float>(output_w) / static_cast<float>(input_w);
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                float ix = 0.0f;
                if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
                    ix = static_cast<float>(mw) / scale_w;
                } else if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL) {
                    ix = (static_cast<float>(mw) + 0.5f) / scale_w - 0.5f;
                } else if constexpr (coordinate_mode ==
                                     spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS) {
                    ix = static_cast<float>(mw) * static_cast<float>(input_w - 1) /
                         static_cast<float>(output_w - 1);
                }

                ix = clamp_coordinate(ix, input_w - 1);

                int64_t x0 = static_cast<int64_t>(std::floor(ix));
                int64_t x1 = std::min(x0 + 1, input_w - 1);
                float   wx = ix - static_cast<float>(x0);

                for (int64_t c = 0; c < channels; c++) {
                    auto *  val0_ptr = reinterpret_cast<in_type *>(input_raw_ptr + x0 * input_stride_0) + c;
                    auto *  val1_ptr = reinterpret_cast<in_type *>(input_raw_ptr + x1 * input_stride_0) + c;
                    in_type val0     = *val0_ptr;
                    in_type val1     = *val1_ptr;

                    in_type out_val = linear_interp(val0, val1, wx);

                    auto * output_ptr = reinterpret_cast<in_type *>(output_raw_ptr + mw * output_stride_0) + c;
                    *output_ptr       = out_val;
                }

                mw += 1;
                mz += 1;
            }
        }
    }
}

spe_resize_linear_nc_function_def get_spe_resize_linear_nc_function(const uint64_t                      march,
                                                                    const std::type_info &              datatype,
                                                                    const spe_resize_op_coordinate_mode coordinate_mode,
                                                                    const size_t                        rank) {
    static const std::vector<
        std::tuple<std::type_index, spe_resize_op_coordinate_mode, size_t, spe_resize_linear_nc_function_def>>
        func_table = {
            {
             { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2,
                  spe_resize_linear_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2> },
             { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2,
                  spe_resize_linear_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2> },
             { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2,
                  spe_resize_linear_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2> },
             { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1,
                  spe_resize_linear_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1> },
             { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1,
                  spe_resize_linear_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1> },
             { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1,
                  spe_resize_linear_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1> },

             { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2,
                  spe_resize_linear_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2> },
             { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2,
                  spe_resize_linear_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2> },
             { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2,
                  spe_resize_linear_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2> },
             { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1,
                  spe_resize_linear_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1> },
             { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1,
                  spe_resize_linear_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1> },
             { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1,
                  spe_resize_linear_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1> },

             { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2,
                  spe_resize_linear_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2> },
             { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2,
                  spe_resize_linear_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2> },
             { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2,
                  spe_resize_linear_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 2> },
             { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1,
                  spe_resize_linear_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1> },
             { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1,
                  spe_resize_linear_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1> },
             { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1,
                  spe_resize_linear_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS, 1> },
             }
    };

    for (const auto & [data_type_def, coordinate_mode_def, rank_def, func] : func_table) {
        if (std::type_index(datatype) == data_type_def && coordinate_mode == coordinate_mode_def && rank == rank_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
