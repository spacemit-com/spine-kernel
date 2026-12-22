// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_resize_nearest_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, spe_resize_op_coordinate_mode coordinate_mode, size_t RANK>
void spe_resize_nearest_nc(void *          input,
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
        int64_t output_w = output_shape[1];
        int64_t output_h = output_shape[0];

        int64_t mh = output_start / output_w;
        int64_t mw = output_start % output_w;

        // mh % scale_h == 0;
        // mw % scale_w == 0;
        auto * input_raw_ptr  = reinterpret_cast<int8_t *>(input) + input_offset;
        auto * output_raw_ptr = reinterpret_cast<int8_t *>(output) + output_offset;
        auto * ddd            = reinterpret_cast<in_type *>(input_raw_ptr);
        if (2 * input_h == output_h && 2 * input_w == output_w) {
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                auto ih = mh / 2;
                auto iw = mw / 2;

                auto *  cur_input_raw_ptr  = input_raw_ptr + (ih * input_w + iw) * input_stride_0;
                auto *  input_ptr          = reinterpret_cast<in_type *>(cur_input_raw_ptr);
                auto *  cur_output_raw_ptr = output_raw_ptr + mw * output_stride_0;
                int64_t c_temp             = channels;
                for (int64_t vl; c_temp > 0;
                     c_temp -= vl, input_ptr += vl, cur_output_raw_ptr += vl * sizeof(in_type)) {
                    if constexpr (std::is_same<in_type, int8_t>::value) {
                        _spe_resize_nearest_nc_s8_2d_sh2_sw2(
                            input_ptr, cur_output_raw_ptr, cur_output_raw_ptr + output_stride_0,
                            cur_output_raw_ptr + output_stride_0 * output_w,
                            cur_output_raw_ptr + output_stride_0 * (output_w + 1), c_temp, vl);

                    } else if constexpr (std::is_same<in_type, float>::value) {
                        _spe_resize_nearest_nc_f32_2d_sh2_sw2(
                            input_ptr, (float *) (cur_output_raw_ptr), (float *) (cur_output_raw_ptr + output_stride_0),
                            (float *) (cur_output_raw_ptr + output_stride_0 * output_w),
                            (float *) (cur_output_raw_ptr + output_stride_0 * (output_w + 1)), c_temp, vl);
                    } else if constexpr (std::is_same<in_type, _spe_fp16_>::value) {
                        vl = 1;

                        auto in_val = input_ptr[0];

                        auto * output_ptr = reinterpret_cast<in_type *>(cur_output_raw_ptr);
                        output_ptr[0]     = in_val;

                        output_ptr    = reinterpret_cast<in_type *>(cur_output_raw_ptr + output_stride_0);
                        output_ptr[0] = in_val;

                        output_ptr    = reinterpret_cast<in_type *>(cur_output_raw_ptr + output_stride_0 * output_w);
                        output_ptr[0] = in_val;

                        output_ptr = reinterpret_cast<in_type *>(cur_output_raw_ptr + output_stride_0 * (output_w + 1));
                        output_ptr[0] = in_val;
                    }
                }

                mw += 2;
                mz += 2;
                if (mw == output_w) {
                    mw = 0;
                    mh += 2;
                    mz += output_w;
                    output_raw_ptr += output_stride_0 * output_w * 2;
                }
            }
        } else if (4 * input_h == output_h && 4 * input_w == output_w) {
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                auto ih = mh / 4;
                auto iw = mw / 4;

                auto *  cur_input_raw_ptr  = input_raw_ptr + (ih * input_w + iw) * input_stride_0;
                auto *  input_ptr          = reinterpret_cast<in_type *>(cur_input_raw_ptr);
                auto *  cur_output_raw_ptr = output_raw_ptr + mw * output_stride_0;
                int64_t c_temp             = channels;
                for (int64_t vl; c_temp > 0;
                     c_temp -= vl, input_ptr += vl, cur_output_raw_ptr += vl * sizeof(in_type)) {
                    if constexpr (std::is_same<in_type, int8_t>::value) {
                        _spe_resize_nearest_nc_s8_2d_sh4_sw4(input_ptr, cur_output_raw_ptr, output_w, output_stride_0,
                                                             c_temp, vl);
                    } else if constexpr (std::is_same<in_type, float>::value) {
                        _spe_resize_nearest_nc_f32_2d_sh4_sw4(input_ptr, cur_output_raw_ptr, output_w, output_stride_0,
                                                              c_temp, vl);
                    } else if constexpr (std::is_same<in_type, _spe_fp16_>::value) {
                        _spe_resize_nearest_nc_f16_2d_sh4_sw4(input_ptr, cur_output_raw_ptr, output_w, output_stride_0,
                                                              c_temp, vl);
                    }
                }

                mw += 4;
                mz += 4;
                if (mw == output_w) {
                    mw = 0;
                    mh += 4;
                    mz += 3 * output_w;
                    output_raw_ptr += output_stride_0 * output_w * 4;
                }
            }
        } else {
            float scale_w = output_w * 1.0 / input_w;
            float scale_h = output_h * 1.0 / input_h;
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                int64_t ih = 0;
                int64_t iw = 0;
                if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
                    ih = mh / scale_h;
                    iw = mw / scale_w;
                } else if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL) {
                    ih = (mh + 0.5) / scale_h - 0.5;
                    iw = (mw + 0.5) / scale_w - 0.5;
                }

                auto * cur_input_raw_ptr  = input_raw_ptr + (ih * input_w + iw) * input_stride_0;
                auto * input_ptr          = reinterpret_cast<in_type *>(cur_input_raw_ptr);
                auto * cur_output_raw_ptr = output_raw_ptr + mw * output_stride_0;

                for (int64_t c = 0; c < channels; c++) {
                    auto   in_val     = input_ptr[c];
                    auto * output_ptr = reinterpret_cast<in_type *>(cur_output_raw_ptr);
                    output_ptr[c]     = in_val;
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
        if (2 * input_w == output_w) {
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                auto iw = mw / 2;

                auto *  cur_input_raw_ptr  = input_raw_ptr + iw * input_stride_0;
                auto *  input_ptr          = reinterpret_cast<in_type *>(cur_input_raw_ptr);
                auto *  cur_output_raw_ptr = output_raw_ptr + mw * output_stride_0;
                int64_t c_temp             = channels;
                for (int64_t vl; c_temp > 0;
                     c_temp -= vl, input_ptr += vl, cur_output_raw_ptr += vl * sizeof(in_type)) {
                    if constexpr (std::is_same<in_type, int8_t>::value) {
                        _spe_resize_nearest_nc_s8_1d_sw2(input_ptr, cur_output_raw_ptr,
                                                         cur_output_raw_ptr + output_stride_0, c_temp, vl);
                    } else if constexpr (std::is_same<in_type, float>::value) {
                        _spe_resize_nearest_nc_f32_1d_sw2(input_ptr, (float *) cur_output_raw_ptr,
                                                          (float *) (cur_output_raw_ptr + output_stride_0), c_temp, vl);
                    } else if constexpr (std::is_same<in_type, _spe_fp16_>::value) {
                        vl = 1;

                        auto in_val = input_ptr[0];

                        auto * output_ptr = reinterpret_cast<in_type *>(cur_output_raw_ptr);
                        output_ptr[0]     = in_val;

                        output_ptr    = reinterpret_cast<in_type *>(cur_output_raw_ptr + output_stride_0);
                        output_ptr[0] = in_val;
                    }
                }

                mw += 2;
                mz += 2;
            }
        } else if (4 * input_w == output_w) {
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                auto iw = mw / 4;

                auto *  cur_input_raw_ptr  = input_raw_ptr + iw * input_stride_0;
                auto *  input_ptr          = reinterpret_cast<in_type *>(cur_input_raw_ptr);
                auto *  cur_output_raw_ptr = output_raw_ptr + mw * output_stride_0;
                int64_t c_temp             = channels;
                for (int64_t vl; c_temp > 0;
                     c_temp -= vl, input_ptr += vl, cur_output_raw_ptr += vl * sizeof(in_type)) {
                    if constexpr (std::is_same<in_type, int8_t>::value) {
                        _spe_resize_nearest_nc_s8_1d_sw4(
                            input_ptr, cur_output_raw_ptr + output_stride_0 * (0 * output_w + 0),
                            cur_output_raw_ptr + output_stride_0 * (0 * output_w + 1),
                            cur_output_raw_ptr + output_stride_0 * (0 * output_w + 2),
                            cur_output_raw_ptr + output_stride_0 * (0 * output_w + 3), c_temp, vl);
                    } else if constexpr (std::is_same<in_type, float>::value) {
                        _spe_resize_nearest_nc_f32_1d_sw4(
                            input_ptr, (float *) (cur_output_raw_ptr + output_stride_0 * (0 * output_w + 0)),
                            (float *) (cur_output_raw_ptr + output_stride_0 * (0 * output_w + 1)),
                            (float *) (cur_output_raw_ptr + output_stride_0 * (0 * output_w + 2)),
                            (float *) (cur_output_raw_ptr + output_stride_0 * (0 * output_w + 3)), c_temp, vl);
                    } else if constexpr (std::is_same<in_type, _spe_fp16_>::value) {
                        _spe_resize_nearest_nc_f16_1d_sw4(input_ptr,
                                                          cur_output_raw_ptr + output_stride_0 * (0 * output_w + 0),
                                                          cur_output_raw_ptr + output_stride_0 * (0 * output_w + 1),
                                                          cur_output_raw_ptr + output_stride_0 * (0 * output_w + 2),
                                                          cur_output_raw_ptr + output_stride_0 * (0 * output_w + 3),
                                                          c_temp, output_w, output_stride_0, vl);
                    }
                }

                mw += 4;
                mz += 4;
            }
        } else {
            float scale_w = output_w * 1.0 / input_w;
            for (int64_t mz = output_start; mz < (output_start + output_count);) {
                int64_t iw = 0;
                if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
                    iw = mw / scale_w;
                } else if constexpr (coordinate_mode == spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL) {
                    iw = (mw + 0.5) / scale_w - 0.5;
                }
                auto * cur_input_raw_ptr  = input_raw_ptr + iw * input_stride_0;
                auto * input_ptr          = reinterpret_cast<in_type *>(cur_input_raw_ptr);
                auto * cur_output_raw_ptr = output_raw_ptr + mw * output_stride_0;

                for (int64_t c = 0; c < channels; c++) {
                    auto   in_val     = input_ptr[c];
                    auto * output_ptr = reinterpret_cast<in_type *>(cur_output_raw_ptr);
                    output_ptr[c]     = in_val;
                }

                mw += 1;
                mz += 1;
            }
        }
    }
}

spe_resize_nearest_nc_function_def get_spe_resize_nearest_nc_function(
    const uint64_t                      march,
    const std::type_info &              datatype,
    const spe_resize_op_coordinate_mode coordinate_mode,
    const size_t                        rank) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<
            std::tuple<std::type_index, spe_resize_op_coordinate_mode, size_t, spe_resize_nearest_nc_function_def>>
            func_table = {
                {
                 { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2,
                      spe_resize_nearest_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2> },
                 { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2,
                      spe_resize_nearest_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2> },
                 { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2,
                      spe_resize_nearest_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2> },
                 { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1,
                      spe_resize_nearest_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1> },
                 { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1,
                      spe_resize_nearest_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1> },
                 { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1,
                      spe_resize_nearest_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1> },

                 { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2,
                      spe_resize_nearest_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2> },
                 { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2,
                      spe_resize_nearest_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2> },
                 { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2,
                      spe_resize_nearest_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2> },
                 { typeid(int8_t), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1,
                      spe_resize_nearest_nc<int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1> },
                 { typeid(_spe_fp16_), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1,
                      spe_resize_nearest_nc<_spe_fp16_, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1> },
                 { typeid(float), spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1,
                      spe_resize_nearest_nc<float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1> },
                 }
        };

        for (const auto & [data_type_def, coordinate_mode_def, rank_def, func] : func_table) {
            if (std::type_index(datatype) == data_type_def && coordinate_mode == coordinate_mode_def &&
                rank == rank_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
