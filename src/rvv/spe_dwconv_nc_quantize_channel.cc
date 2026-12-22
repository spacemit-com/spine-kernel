// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
template <>
void spe_dwconv_nc_quantize_channel<int8_t, int8_t, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(  //
    const void **   in,
    int64_t         in_offset,
    int64_t         in_stride_0,  //
    const int64_t * in_mask,
    int64_t         mask_max,
    void *          pad_val,  //
    const void **   kernel,
    int64_t         kernel_offset,
    int64_t         kernel_stride_0,  //
    void *          out,
    int64_t         out_offset,
    int64_t         out_stride_0,  //
    int64_t         output_pixels,
    int64_t         channels,
    int64_t         kernel_elements,   //
    int64_t         input_increment,
    int64_t         output_increment,  //
    int64_t         channel_start,
    void *          epilogue) {
    using in_type              = int8_t;
    using out_type             = int8_t;
    const size_t epilogue_type = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    const size_t kb            = 9;

    float         kernel_elements_f32 = static_cast<float>(kernel_elements);
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int32_t min_i           = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_i           = epilogue_params->parameters.MinMaxClip.max_value;

    auto * accumulator_buffer = reinterpret_cast<int32_t *>(epilogue_params->tls_scratch_buffer);

    int64_t mask_len = (kernel_elements + kb - 1) / kb * kb;

    auto * scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale + channel_start;
    auto * cols_sum = epilogue_params->parameters.MMT4D.cols_sum + channel_start;

    // bias may be nullptr
    auto * bias =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias + channel_start : nullptr;

    [[maybe_unused]] int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    std::vector<int8_t *>  input_raw(mask_len);
    std::vector<int64_t>   mask(mask_len);
    std::vector<in_type *> kernel_data(kernel_elements);

    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i]   = (int8_t *) (in[i]) + in_offset;
        mask[i]        = in_mask[i];
        kernel_data[i] = reinterpret_cast<int8_t *>((int8_t *) (kernel[i]) + kernel_offset);
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }

    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * pad_ptr    = reinterpret_cast<in_type *>(pad_val) + channel_start;

    size_t                    cvl    = 0;
    int64_t                   cblock = 0;
    std::array<in_type *, kb> input_window;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    for (int64_t i = 0; i < output_pixels; ++i, output_raw += out_stride_0 * output_increment) {
        int8_t * out_data = reinterpret_cast<int8_t *>(output_raw);
        int64_t  ki       = 0;
        for (; ki + kb <= kernel_elements; ki += kb) {
            const int64_t cur_kb = kernel_elements - ki >= kb ? kb : kernel_elements - ki;

            for (int64_t j = 0; j < kb; ++j) {
                if (mask[j + ki] < 0 || mask[j + ki] >= mask_max) {
                    input_window[j] = pad_ptr;
                } else {
                    input_window[j] = reinterpret_cast<in_type *>(input_raw[j + ki]);
                }
                if (j >= cur_kb) {
                    input_window[j] = pad_ptr;
                }
            }

            const int is_last = (ki + kb >= kernel_elements) ? 1 : 0;

            for (int64_t c = 0; c < channels; c += cvl) {
                cblock = channels - c;

                asm volatile(
                    "vsetvli   %[VL], %[CBK], e32, m4, ta, ma           \n\t"
                    "vmv.v.x   v0, zero                                 \n\t"
                    "vmv.v.x   v4, zero                                 \n\t"
                    "vmv.v.x   v8, zero                                 \n\t"

                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "mv        t0,  %[p_K]                              \n\t"
                    "mv        t2,  %[p_IN]                             \n\t"
                    "ld        t1,  0(t0)                               \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v12,  (t1)                               \n\t"
                    "ld        t1,  8(t0)                               \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v13,  (t1)                               \n\t"
                    "ld        t1,  16(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v14,  (t1)                               \n\t"
                    "ld        t1,  24(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v15,  (t1)                               \n\t"
                    "ld        t1,  32(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v16,  (t1)                               \n\t"

                    "ld        t3,  0(t2)                               \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v21,  (t3)                               \n\t"
                    "ld        t3,  8(t2)                               \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v28,  (t3)                               \n\t"
                    "ld        t3,  16(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v29,  (t3)                               \n\t"
                    "ld        t3,  24(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v30,  (t3)                               \n\t"
                    "ld        t3,  32(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v31,  (t3)                               \n\t"

                    "vwmul.vv  v22, v21, v12                            \n\t"  //a0*w0
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v0,  v0,  v22                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  40(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v17,  (t1)                               \n\t"
                    "ld        t3,  40(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v21,  (t3)                               \n\t"

                    "vwmul.vv  v24, v28, v13                            \n\t"  //a1*w1
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v4,  v4,  v24                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  48(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v18,  (t1)                               \n\t"
                    "ld        t3,  48(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v28,  (t3)                               \n\t"

                    "vwmul.vv  v26, v29, v14                            \n\t"  //a2*w2
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v8,  v8,  v26                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  56(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v19,  (t1)                               \n\t"
                    "ld        t3,  56(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v29,  (t3)                               \n\t"

                    "vwmul.vv  v22, v30, v15                            \n\t"  //a3*w3
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v0,  v0,  v22                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  64(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v20,  (t1)                               \n\t"
                    "ld        t3,  64(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v30,  (t3)                               \n\t"

                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "vwmul.vv  v12, v31, v16                            \n\t"  //a4*w4
                    "vwmul.vv  v26, v21, v17                            \n\t"  //a5*w5
                    "vwmul.vv  v22, v28, v18                            \n\t"  //a6*w6
                    "vwmul.vv  v24, v29, v19                            \n\t"  //a7*w7
                    "vwmul.vv  v14, v30, v20                            \n\t"  //a8*w8

                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v4,  v4,  v12                            \n\t"
                    "vwadd.wv  v8,  v8,  v26                            \n\t"
                    "vwadd.wv  v0,  v0,  v22                            \n\t"
                    "vwadd.wv  v4,  v4,  v24                            \n\t"
                    "vwadd.wv  v8,  v8,  v14                            \n\t"

                    "vsetvli   %[VL], %[CBK], e32, m4, ta, ma           \n\t"
                    "vadd.vv   v0,  v0,  v4                             \n\t"
                    "vadd.vv   v0,  v0,  v8                             \n\t"

                    "beqz     %[KID], NOT_FIRST%=                       \n\t"
                    "vle32.v  v4,  (%[ACC])                             \n\t"
                    "vadd.vv   v0,  v0,  v4                             \n\t"

                    "NOT_FIRST%=:                                       \n\t"
                    "beqz     %[ILT], ST_TO_ACC_BUFFER%=                \n\t"
                    "vle32.v  v4,  (%[CLS])                             \n\t"
                    "vadd.vv   v0,  v0,  v4                             \n\t"
                    "vfcvt.f.x.v v4, v0                                 \n\t"
                    "vle32.v  v8,  (%[SCL])                             \n\t"
                    "vfmul.vv  v4,  v4,  v8                             \n\t"

                    "beqz     %[BIAS], NO_BIAS%=                        \n\t"
                    "vle32.v  v8,  (%[BIAS])                            \n\t"
                    "vfadd.vv   v4,  v4,  v8                            \n\t"

                    "NO_BIAS%=:                                         \n\t"
                    "vfcvt.x.f.v v0, v4                                 \n\t"
                    "vadd.vx   v0,  v0,  %[ZP]                          \n\t"
                    "vmax.vx   v0,  v0,  %[MIN]                         \n\t"
                    "vmin.vx   v0,  v0,  %[MAX]                         \n\t"

                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "csrw      vxrm, zero                               \n\t"
                    "vnclip.wi  v4, v0, 0                               \n\t"

                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "vnclip.wi  v0, v4, 0                               \n\t"
                    "vse8.v   v0,  (%[OUT])                             \n\t"
                    "j        END%=                                     \n\t"
                    "ST_TO_ACC_BUFFER%=:                                \n\t"
                    "vse32.v  v0,  (%[ACC])                             \n\t"
                    "END%=:                                             \n\t"
                    : [VL] "=&r"(cvl)
                    : [CBK] "r"(cblock), [KID] "r"(ki), [ILT] "r"(is_last), [COF] "r"(c), [p_K] "r"(&kernel_data[ki]),
                      [p_IN] "r"(&input_window[0]), [ACC] "r"(accumulator_buffer + c),
                      [BIAS] "r"(bias ? &bias[c] : nullptr), [OUT] "r"(out_data + c), [MIN] "r"(min_i),
                      [MAX] "r"(max_i), [SCL] "r"(scale + c), [ZP] "r"(zero_point), [CLS] "r"(cols_sum + c)
                    : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                      "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                      "v29", "v30", "v31", "t0", "t1", "t2", "t3", "memory");
            }
        }
        const int64_t cur_kb = kernel_elements - ki >= kb ? kb : kernel_elements - ki;
        if (cur_kb > 0) {
            for (int64_t j = 0; j < kb; ++j) {
                if (mask[j + ki] < 0 || mask[j + ki] >= mask_max) {
                    input_window[j] = pad_ptr;
                } else {
                    input_window[j] = reinterpret_cast<in_type *>(input_raw[j + ki]);
                }
                if (j >= cur_kb) {
                    input_window[j] = pad_ptr;
                }
            }
            for (int64_t c = 0; c < channels; c += cvl) {
                cblock = channels - c;
                asm volatile(
                    "vsetvli    %[VL], %[CBK], e32, m4, ta, ma              \n\t"
                    "vmv.v.x    v0, zero                                    \n\t"

                    "mv         t0, %[p_K]                                  \n\t"
                    "mv         t1, %[p_IN]                                 \n\t"
                    "mv         t2, %[CKB]                                  \n\t"
                    "TAIL_LOOP%=:                                           \n\t"
                    "vsetvli    %[VL], %[CBK], e8, m1, ta, ma               \n\t"
                    "ld         t3, (t0)                                    \n\t"
                    "ld         t4, (t1)                                    \n\t"
                    "add        t3, t3, %[COF]                              \n\t"
                    "add        t4, t4, %[COF]                              \n\t"
                    "vle8.v     v8,  (t3)                                   \n\t"
                    "vle8.v     v17, (t4)                                   \n\t"
                    "vwmul.vv   v4,  v17, v8                                \n\t"
                    "vsetvli    %[VL], %[CBK], e16, m2, ta, ma              \n\t"
                    "vwadd.wv   v0,  v0,  v4                                \n\t"
                    "addi       t0, t0, 8                                   \n\t"
                    "addi       t1, t1, 8                                   \n\t"
                    "addi       t2, t2, -1                                  \n\t"
                    "bnez       t2, TAIL_LOOP%=                             \n\t"

                    "vsetvli    %[VL], %[CBK], e32, m4, ta, ma              \n\t"
                    "beqz       %[KID], NO_ACC%=                            \n\t"
                    "vle32.v    v4,  (%[ACC])                               \n\t"
                    "vadd.vv    v0,  v0,  v4                                \n\t"

                    "NO_ACC%=:                                              \n\t"
                    "vle32.v    v4,  (%[CLS])                               \n\t"
                    "vadd.vv    v0,  v0,  v4                                \n\t"
                    "vfcvt.f.x.v v4, v0                                     \n\t"
                    "vle32.v    v8,  (%[SCL])                               \n\t"
                    "vfmul.vv   v4,  v4,  v8                                \n\t"

                    "beqz       %[BIAS], NO_BIAS%=                          \n\t"
                    "vle32.v    v8,  (%[BIAS])                              \n\t"
                    "vfadd.vv   v4,  v4,  v8                                \n\t"

                    "NO_BIAS%=:                                             \n\t"
                    "vfcvt.x.f.v v0, v4                                     \n\t"
                    "vadd.vx    v0,  v0,  %[ZP]                             \n\t"
                    "vmax.vx    v0,  v0,  %[MIN]                            \n\t"
                    "vmin.vx    v0,  v0,  %[MAX]                            \n\t"

                    "vsetvli    %[VL], %[CBK], e16, m2, ta, ma              \n\t"
                    "csrw       vxrm, zero                                  \n\t"
                    "vnclip.wi  v4, v0, 0                                   \n\t"

                    "vsetvli    %[VL], %[CBK], e8, m1, ta, ma               \n\t"
                    "vnclip.wi  v0, v4, 0                                   \n\t"
                    "vse8.v     v0,  (%[OUT])                               \n\t"

                    : [VL] "=&r"(cvl)
                    : [CBK] "r"(cblock), [COF] "r"(c), [KID] "r"(ki), [CKB] "r"(cur_kb), [p_K] "r"(&kernel_data[ki]),
                      [p_IN] "r"(&input_window[0]), [ACC] "r"(accumulator_buffer + c), [CLS] "r"(cols_sum + c),
                      [SCL] "r"(scale + c), [BIAS] "r"(bias ? &bias[c] : nullptr), [OUT] "r"(out_data + c),
                      [ZP] "r"(zero_point), [MIN] "r"(min_i), [MAX] "r"(max_i)
                    : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                      "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "t0",
                      "t1", "t2", "t3", "t4", "memory");
            }
        }
        for (int64_t j = 0; j < kernel_elements; ++j) {
            input_raw[j] += in_stride_0 * input_increment;
            mask[j] += input_increment;
        }
    }
#endif
}

template <>
void spe_dwconv_nc_quantize_channel<int8_t,
                                    int8_t,
                                    25,
                                    (0x01 << spe_epilogue_type::REQUANT) |       //
                                        (0x01 << spe_epilogue_type::ADD_BIAS) |  //
                                        (0x01 << spe_epilogue_type::MinMaxClip)  //
                                    >(                                           //
    const void **   in,
    int64_t         in_offset,
    int64_t         in_stride_0,  //
    const int64_t * in_mask,
    int64_t         mask_max,
    void *          pad_val,  //
    const void **   kernel,
    int64_t         kernel_offset,
    int64_t         kernel_stride_0,  //
    void *          out,
    int64_t         out_offset,
    int64_t         out_stride_0,  //
    int64_t         output_pixels,
    int64_t         channels,
    int64_t         kernel_elements,   //
    int64_t         input_increment,
    int64_t         output_increment,  //
    int64_t         channel_start,
    void *          epilogue) {
    constexpr int64_t kb              = 25;
    using in_type                     = int8_t;
    using out_type                    = int8_t;
    float         kernel_elements_f32 = static_cast<float>(kernel_elements);
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int32_t min_i           = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_i           = epilogue_params->parameters.MinMaxClip.max_value;

    auto * accumulator_buffer = reinterpret_cast<int32_t *>(epilogue_params->tls_scratch_buffer);

    int64_t mask_len = (kernel_elements + kb - 1) / kb * kb;

    auto * scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale + channel_start;
    auto * cols_sum = epilogue_params->parameters.MMT4D.cols_sum + channel_start;

    // bias may be nullptr
    auto * bias =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias + channel_start : nullptr;

    int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    std::array<int8_t *, kb> input_raw;
    std::array<int64_t, kb>  mask;
    std::array<int8_t *, kb> kernel_data;

    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i]   = (int8_t *) (in[i]) + in_offset;
        mask[i]        = in_mask[i];
        kernel_data[i] = reinterpret_cast<int8_t *>((int8_t *) (kernel[i]) + kernel_offset);
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }

    auto * tls_buffer = reinterpret_cast<int32_t *>(epilogue_params->tls_scratch_buffer);

    auto *        output_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto *        pad_ptr    = reinterpret_cast<in_type *>(pad_val) + channel_start;
    const int64_t mb         = epilogue_params->tls_scratch_buffer_size / sizeof(int32_t) / channels;
    int64_t       mblock     = 0;
    int64_t       cblock     = 0;
    for (int64_t i = 0; i < output_pixels; i += mb) {
        mblock = std::min(mb, output_pixels - i);
        for (int64_t ki = 0; ki < kb; ki += 5) {
            size_t cvl = 0;

            for (int64_t c = 0; c < channels; c += cvl) {
                cblock = channels - c;
                cvl    = __riscv_vsetvl_e8m1(cblock);

                // load weight for kernel mask [0 - 9] [9, cvl]
                vint8m1_t w0    = __riscv_vle8_v_i8m1(kernel_data[ki + 0] + c, cvl);
                vint8m1_t w1    = __riscv_vle8_v_i8m1(kernel_data[ki + 1] + c, cvl);
                vint8m1_t w2    = __riscv_vle8_v_i8m1(kernel_data[ki + 2] + c, cvl);
                vint8m1_t w3    = __riscv_vle8_v_i8m1(kernel_data[ki + 3] + c, cvl);
                vint8m1_t w4    = __riscv_vle8_v_i8m1(kernel_data[ki + 4] + c, cvl);
                int64_t   mask0 = mask[ki + 0];
                int64_t   mask1 = mask[ki + 1];
                int64_t   mask2 = mask[ki + 2];
                int64_t   mask3 = mask[ki + 3];
                int64_t   mask4 = mask[ki + 4];

                int8_t * in0 = input_raw[ki + 0];
                int8_t * in1 = input_raw[ki + 1];
                int8_t * in2 = input_raw[ki + 2];
                int8_t * in3 = input_raw[ki + 3];
                int8_t * in4 = input_raw[ki + 4];

                int8_t * in0_ptr;
                int8_t * in1_ptr;
                int8_t * in2_ptr;
                int8_t * in3_ptr;
                int8_t * in4_ptr;
                for (int64_t mm = 0; mm < mblock; mm += 1) {
                    cvl = __riscv_vsetvl_e32m4(cblock);
                    vint32m4_t reduce_sum;
                    if (ki == 0) {
                        reduce_sum = __riscv_vle32_v_i32m4(cols_sum + c, cvl);
                    } else {
                        reduce_sum = __riscv_vle32_v_i32m4(tls_buffer + mm * channels + c,
                                                           cvl);  // todo
                    }

                    if (mask0 < 0 || mask0 >= mask_max) {
                        in0_ptr = pad_ptr + c;
                    } else {
                        in0_ptr = reinterpret_cast<in_type *>(in0) + c;
                    }
                    if (mask1 < 0 || mask1 >= mask_max) {
                        in1_ptr = pad_ptr + c;
                    } else {
                        in1_ptr = reinterpret_cast<in_type *>(in1) + c;
                    }
                    if (mask2 < 0 || mask2 >= mask_max) {
                        in2_ptr = pad_ptr + c;
                    } else {
                        in2_ptr = reinterpret_cast<in_type *>(in2) + c;
                    }
                    if (mask3 < 0 || mask3 >= mask_max) {
                        in3_ptr = pad_ptr + c;
                    } else {
                        in3_ptr = reinterpret_cast<in_type *>(in3) + c;
                    }
                    if (mask4 < 0 || mask4 >= mask_max) {
                        in4_ptr = pad_ptr + c;
                    } else {
                        in4_ptr = reinterpret_cast<in_type *>(in4) + c;
                    }
                    cvl          = __riscv_vsetvl_e8m1(cblock);
                    // load feature for feature mask [0 - 9] [9, cvl]
                    vint8m1_t a0 = __riscv_vle8_v_i8m1(in0_ptr, cvl);
                    vint8m1_t a1 = __riscv_vle8_v_i8m1(in1_ptr, cvl);
                    vint8m1_t a2 = __riscv_vle8_v_i8m1(in2_ptr, cvl);
                    vint8m1_t a3 = __riscv_vle8_v_i8m1(in3_ptr, cvl);
                    vint8m1_t a4 = __riscv_vle8_v_i8m1(in4_ptr, cvl);
#if 0  // may overflow GOPS=4.54
          vint16m2_t aw0 = __riscv_vwmul_vv_i16m2(a0, w0, cvl);
          aw0 = __riscv_vwmacc_vv_i16m2(aw0, a1, w1, cvl);
          aw0 = __riscv_vwmacc_vv_i16m2(aw0, a2, w2, cvl);
          cvl = __riscv_vsetvl_e16m2(cblock);
          reduce_sum = __riscv_vwmacc_vx_i32m4(reduce_sum, 1, aw0, cvl);

          cvl = __riscv_vsetvl_e8m1(cblock);
          aw0 = __riscv_vwmul_vv_i16m2(a3, w3, cvl);
          aw0 = __riscv_vwmacc_vv_i16m2(aw0, a4, w4, cvl);
          cvl = __riscv_vsetvl_e16m2(cblock);
          reduce_sum = __riscv_vwmacc_vx_i32m4(reduce_sum, 1, aw0, cvl);
#else  // no overflow GOPS=4.18
                    vint16m2_t aw0 = __riscv_vwmul_vv_i16m2(a0, w0, cvl);
                    vint16m2_t aw1 = __riscv_vwmul_vv_i16m2(a1, w1, cvl);
                    vint16m2_t aw2 = __riscv_vwmul_vv_i16m2(a2, w2, cvl);
                    vint16m2_t aw3 = __riscv_vwmul_vv_i16m2(a3, w3, cvl);
                    vint16m2_t aw4 = __riscv_vwmul_vv_i16m2(a4, w4, cvl);
                    cvl            = __riscv_vsetvl_e16m2(cblock);
                    reduce_sum     = __riscv_vwadd_wv_i32m4(reduce_sum, aw0, cvl);
                    reduce_sum     = __riscv_vwadd_wv_i32m4(reduce_sum, aw1, cvl);
                    reduce_sum     = __riscv_vwadd_wv_i32m4(reduce_sum, aw2, cvl);
                    reduce_sum     = __riscv_vwadd_wv_i32m4(reduce_sum, aw3, cvl);
                    reduce_sum     = __riscv_vwadd_wv_i32m4(reduce_sum, aw4, cvl);

#endif
                    cvl = __riscv_vsetvl_e32m4(cblock);
                    __riscv_vse32_v_i32m4(tls_buffer + mm * channels + c, reduce_sum, cvl);
                    in0 += in_stride_0 * input_increment;
                    in1 += in_stride_0 * input_increment;
                    in2 += in_stride_0 * input_increment;
                    in3 += in_stride_0 * input_increment;
                    in4 += in_stride_0 * input_increment;

                    mask0 += input_increment;
                    mask1 += input_increment;
                    mask2 += input_increment;
                    mask3 += input_increment;
                    mask4 += input_increment;
                }
            }
        }
        size_t cvl     = 0;
        auto * out_ptr = output_raw;
        for (int64_t c = 0; c < channels; c += cvl) {
            out_ptr                = output_raw;
            cblock                 = channels - c;
            cvl                    = __riscv_vsetvl_e32m4(cblock);
            vfloat32m4_t scale_f32 = __riscv_vle32_v_f32m4(scale + c, cvl);

            vfloat32m4_t bias_f32;
            if (bias) {
                bias_f32 = __riscv_vle32_v_f32m4(bias + c, cvl);
            }

            for (int64_t mm = 0; mm < mblock; mm += 1) {
                cvl                   = __riscv_vsetvl_e32m4(cblock);
                vint32m4_t reduce_sum = __riscv_vle32_v_i32m4(tls_buffer + mm * channels + c, cvl);

                vfloat32m4_t reduce_sum_f32 = __riscv_vfcvt_f_x_v_f32m4(reduce_sum, cvl);

                reduce_sum_f32 = __riscv_vfmul_vv_f32m4(reduce_sum_f32, scale_f32, cvl);
                if (bias) {
                    reduce_sum_f32 = __riscv_vfadd_vv_f32m4(reduce_sum_f32, bias_f32, cvl);
                }

                reduce_sum_f32 = __riscv_vfadd_vf_f32m4(reduce_sum_f32, (float) zero_point, cvl);

                cvl                    = __riscv_vsetvl_e16m2(cblock);
                vint16m2_t vec_out_s16 = __riscv_vfncvt_x_f_w_i16m2(reduce_sum_f32, cvl);

                cvl = __riscv_vsetvl_e8m1(cblock);
#if (__riscv_v_intrinsic > 11000)
                vint8m1_t vec_out_s8 = __riscv_vnclip_wx_i8m1(vec_out_s16, 0, __RISCV_VXRM_RNU, cvl);
#else
                vint8m1_t vec_out_s8 = __riscv_vnclip_wx_i8m1(vec_out_s16, 0, cvl);
#endif
                __riscv_vse8_v_i8m1(out_ptr + c, vec_out_s8, cvl);
                out_ptr += out_stride_0 * output_increment;
            }
        }

        for (int64_t m = 0; m < mblock; m++) {
            for (int64_t j = 0; j < kernel_elements; ++j) {
                input_raw[j] += in_stride_0 * input_increment;
                mask[j] += input_increment;
            }
        }
        output_raw += mb * out_stride_0 * output_increment;
    }
}

template <>
void spe_dwconv_nc_quantize_channel<int8_t,
                                    int8_t,
                                    49,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(  //
    const void **   in,
    int64_t         in_offset,
    int64_t         in_stride_0,  //
    const int64_t * in_mask,
    int64_t         mask_max,
    void *          pad_val,  //
    const void **   kernel,
    int64_t         kernel_offset,
    int64_t         kernel_stride_0,  //
    void *          out,
    int64_t         out_offset,
    int64_t         out_stride_0,  //
    int64_t         output_pixels,
    int64_t         channels,
    int64_t         kernel_elements,   //
    int64_t         input_increment,
    int64_t         output_increment,  //
    int64_t         channel_start,
    void *          epilogue) {
    constexpr int64_t kb              = 49;
    using in_type                     = int8_t;
    using out_type                    = int8_t;
    float         kernel_elements_f32 = static_cast<float>(kernel_elements);
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int32_t min_i           = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_i           = epilogue_params->parameters.MinMaxClip.max_value;

    auto * accumulator_buffer = reinterpret_cast<int32_t *>(epilogue_params->tls_scratch_buffer);

    int64_t mask_len = (kernel_elements + kb - 1) / kb * kb;

    auto * scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale + channel_start;
    auto * cols_sum = epilogue_params->parameters.MMT4D.cols_sum + channel_start;

    // bias may be nullptr
    auto * bias = epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias : nullptr;

    int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    std::array<int8_t *, kb> input_raw;
    std::array<int64_t, kb>  mask;
    std::array<int8_t *, kb> kernel_data;

    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i]   = (int8_t *) (in[i]) + in_offset;
        mask[i]        = in_mask[i];
        kernel_data[i] = reinterpret_cast<int8_t *>((int8_t *) (kernel[i]) + kernel_offset);
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }

    auto * tls_buffer = reinterpret_cast<int32_t *>(epilogue_params->tls_scratch_buffer);

    auto *        output_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto *        pad_ptr    = reinterpret_cast<in_type *>(pad_val);
    const int64_t mb         = epilogue_params->tls_scratch_buffer_size / sizeof(int32_t) / channels;
    int64_t       mblock     = 0;
    int64_t       cblock     = 0;
    for (int64_t i = 0; i < output_pixels; i += mb) {
        mblock = std::min(mb, output_pixels - i);
        for (int64_t ki = 0; ki < kb; ki += 7) {
            size_t cvl = 0;

            for (int64_t c = 0; c < channels; c += cvl) {
                cblock = channels - c;
                cvl    = __riscv_vsetvl_e8m1(cblock);

                // load weight for kernel mask [0 - 9] [9, cvl]
                vint8m1_t w0    = __riscv_vle8_v_i8m1(kernel_data[ki + 0] + c, cvl);
                vint8m1_t w1    = __riscv_vle8_v_i8m1(kernel_data[ki + 1] + c, cvl);
                vint8m1_t w2    = __riscv_vle8_v_i8m1(kernel_data[ki + 2] + c, cvl);
                vint8m1_t w3    = __riscv_vle8_v_i8m1(kernel_data[ki + 3] + c, cvl);
                vint8m1_t w4    = __riscv_vle8_v_i8m1(kernel_data[ki + 4] + c, cvl);
                vint8m1_t w5    = __riscv_vle8_v_i8m1(kernel_data[ki + 5] + c, cvl);
                vint8m1_t w6    = __riscv_vle8_v_i8m1(kernel_data[ki + 6] + c, cvl);
                int64_t   mask0 = mask[ki + 0];
                int64_t   mask1 = mask[ki + 1];
                int64_t   mask2 = mask[ki + 2];
                int64_t   mask3 = mask[ki + 3];
                int64_t   mask4 = mask[ki + 4];
                int64_t   mask5 = mask[ki + 5];
                int64_t   mask6 = mask[ki + 6];

                int8_t * in0 = input_raw[ki + 0];
                int8_t * in1 = input_raw[ki + 1];
                int8_t * in2 = input_raw[ki + 2];
                int8_t * in3 = input_raw[ki + 3];
                int8_t * in4 = input_raw[ki + 4];
                int8_t * in5 = input_raw[ki + 5];
                int8_t * in6 = input_raw[ki + 6];

                int8_t * in0_ptr;
                int8_t * in1_ptr;
                int8_t * in2_ptr;
                int8_t * in3_ptr;
                int8_t * in4_ptr;
                int8_t * in5_ptr;
                int8_t * in6_ptr;
                for (int64_t mm = 0; mm < mblock; mm += 1) {
                    cvl = __riscv_vsetvl_e32m4(cblock);
                    vint32m4_t reduce_sum;
                    if (ki == 0) {
                        reduce_sum = __riscv_vle32_v_i32m4(cols_sum + c, cvl);
                    } else {
                        reduce_sum = __riscv_vle32_v_i32m4(tls_buffer + mm * channels + c,
                                                           cvl);  // todo
                    }

                    if (mask0 < 0 || mask0 >= mask_max) {
                        in0_ptr = pad_ptr + c;
                    } else {
                        in0_ptr = reinterpret_cast<in_type *>(in0) + c;
                    }
                    if (mask1 < 0 || mask1 >= mask_max) {
                        in1_ptr = pad_ptr + c;
                    } else {
                        in1_ptr = reinterpret_cast<in_type *>(in1) + c;
                    }
                    if (mask2 < 0 || mask2 >= mask_max) {
                        in2_ptr = pad_ptr + c;
                    } else {
                        in2_ptr = reinterpret_cast<in_type *>(in2) + c;
                    }
                    if (mask3 < 0 || mask3 >= mask_max) {
                        in3_ptr = pad_ptr + c;
                    } else {
                        in3_ptr = reinterpret_cast<in_type *>(in3) + c;
                    }
                    if (mask4 < 0 || mask4 >= mask_max) {
                        in4_ptr = pad_ptr + c;
                    } else {
                        in4_ptr = reinterpret_cast<in_type *>(in4) + c;
                    }
                    if (mask5 < 0 || mask5 >= mask_max) {
                        in5_ptr = pad_ptr + c;
                    } else {
                        in5_ptr = reinterpret_cast<in_type *>(in5) + c;
                    }
                    if (mask6 < 0 || mask6 >= mask_max) {
                        in6_ptr = pad_ptr + c;
                    } else {
                        in6_ptr = reinterpret_cast<in_type *>(in6) + c;
                    }
                    cvl          = __riscv_vsetvl_e8m1(cblock);
                    // load feature for feature mask [0 - 9] [9, cvl]
                    vint8m1_t a0 = __riscv_vle8_v_i8m1(in0_ptr, cvl);
                    vint8m1_t a1 = __riscv_vle8_v_i8m1(in1_ptr, cvl);
                    vint8m1_t a2 = __riscv_vle8_v_i8m1(in2_ptr, cvl);
                    vint8m1_t a3 = __riscv_vle8_v_i8m1(in3_ptr, cvl);
                    vint8m1_t a4 = __riscv_vle8_v_i8m1(in4_ptr, cvl);
                    vint8m1_t a5 = __riscv_vle8_v_i8m1(in5_ptr, cvl);
                    vint8m1_t a6 = __riscv_vle8_v_i8m1(in6_ptr, cvl);
#if 0  // may overflow  GOPS=4.87
          vint16m2_t aw0 = __riscv_vwmul_vv_i16m2(a0, w0, cvl);
          aw0 = __riscv_vwmacc_vv_i16m2(aw0, a1, w1, cvl);
          aw0 = __riscv_vwmacc_vv_i16m2(aw0, a2, w2, cvl);
          cvl = __riscv_vsetvl_e16m2(cblock);
          reduce_sum = __riscv_vwmacc_vx_i32m4(reduce_sum, 1, aw0, cvl);

          cvl = __riscv_vsetvl_e8m1(cblock);
          aw0 = __riscv_vwmul_vv_i16m2(a3, w3, cvl);
          aw0 = __riscv_vwmacc_vv_i16m2(aw0, a4, w4, cvl);
          aw0 = __riscv_vwmacc_vv_i16m2(aw0, a5, w5, cvl);
          cvl = __riscv_vsetvl_e16m2(cblock);
          reduce_sum = __riscv_vwmacc_vx_i32m4(reduce_sum, 1, aw0, cvl);

          cvl = __riscv_vsetvl_e8m1(cblock);
          aw0 = __riscv_vwmul_vv_i16m2(a6, w6, cvl);
          cvl = __riscv_vsetvl_e16m2(cblock);
          reduce_sum = __riscv_vwmacc_vx_i32m4(reduce_sum, 1, aw0, cvl);
#else  // no overflow GOPS=4.47
                    vint16m2_t aw0 = __riscv_vwmul_vv_i16m2(a0, w0, cvl);
                    vint16m2_t aw1 = __riscv_vwmul_vv_i16m2(a1, w1, cvl);
                    vint16m2_t aw2 = __riscv_vwmul_vv_i16m2(a2, w2, cvl);
                    vint16m2_t aw3 = __riscv_vwmul_vv_i16m2(a3, w3, cvl);
                    cvl            = __riscv_vsetvl_e16m2(cblock);
                    reduce_sum     = __riscv_vwmacc_vx_i32m4(reduce_sum, 1, aw0, cvl);
                    vint32m4_t re0 = __riscv_vwadd_vv_i32m4(aw1, aw2, cvl);
                    reduce_sum     = __riscv_vwadd_wv_i32m4(reduce_sum, aw3, cvl);

                    cvl        = __riscv_vsetvl_e8m1(cblock);
                    aw0        = __riscv_vwmul_vv_i16m2(a4, w4, cvl);
                    aw1        = __riscv_vwmul_vv_i16m2(a5, w5, cvl);
                    aw2        = __riscv_vwmul_vv_i16m2(a6, w6, cvl);
                    cvl        = __riscv_vsetvl_e16m2(cblock);
                    reduce_sum = __riscv_vwadd_wv_i32m4(reduce_sum, aw0, cvl);
                    re0        = __riscv_vwadd_wv_i32m4(re0, aw1, cvl);
                    reduce_sum = __riscv_vwadd_wv_i32m4(reduce_sum, aw2, cvl);
                    reduce_sum = __riscv_vadd_vv_i32m4(reduce_sum, re0, cvl);

#endif
                    cvl = __riscv_vsetvl_e32m4(cblock);
                    __riscv_vse32_v_i32m4(tls_buffer + mm * channels + c, reduce_sum, cvl);
                    in0 += in_stride_0 * input_increment;
                    in1 += in_stride_0 * input_increment;
                    in2 += in_stride_0 * input_increment;
                    in3 += in_stride_0 * input_increment;
                    in4 += in_stride_0 * input_increment;
                    in5 += in_stride_0 * input_increment;
                    in6 += in_stride_0 * input_increment;

                    mask0 += input_increment;
                    mask1 += input_increment;
                    mask2 += input_increment;
                    mask3 += input_increment;
                    mask4 += input_increment;
                    mask5 += input_increment;
                    mask6 += input_increment;
                }
            }
        }
        size_t cvl     = 0;
        auto * out_ptr = output_raw;
        for (int64_t c = 0; c < channels; c += cvl) {
            out_ptr                = output_raw;
            cblock                 = channels - c;
            cvl                    = __riscv_vsetvl_e32m4(cblock);
            vfloat32m4_t scale_f32 = __riscv_vle32_v_f32m4(scale + c, cvl);

            vfloat32m4_t bias_f32;
            if (bias) {
                bias_f32 = __riscv_vle32_v_f32m4(bias + c, cvl);
            }

            for (int64_t mm = 0; mm < mblock; mm += 1) {
                cvl                   = __riscv_vsetvl_e32m4(cblock);
                vint32m4_t reduce_sum = __riscv_vle32_v_i32m4(tls_buffer + mm * channels + c, cvl);

                vfloat32m4_t reduce_sum_f32 = __riscv_vfcvt_f_x_v_f32m4(reduce_sum, cvl);

                reduce_sum_f32 = __riscv_vfmul_vv_f32m4(reduce_sum_f32, scale_f32, cvl);
                if (bias) {
                    reduce_sum_f32 = __riscv_vfadd_vv_f32m4(reduce_sum_f32, bias_f32, cvl);
                }

                reduce_sum_f32 = __riscv_vfadd_vf_f32m4(reduce_sum_f32, (float) zero_point, cvl);

                cvl                    = __riscv_vsetvl_e16m2(cblock);
                vint16m2_t vec_out_s16 = __riscv_vfncvt_x_f_w_i16m2(reduce_sum_f32, cvl);

                cvl = __riscv_vsetvl_e8m1(cblock);
#if (__riscv_v_intrinsic > 11000)
                vint8m1_t vec_out_s8 = __riscv_vnclip_wx_i8m1(vec_out_s16, 0, __RISCV_VXRM_RNU, cvl);
#else
                vint8m1_t vec_out_s8 = __riscv_vnclip_wx_i8m1(vec_out_s16, 0, cvl);
#endif
                __riscv_vse8_v_i8m1(out_ptr + c, vec_out_s8, cvl);
                out_ptr += out_stride_0 * output_increment;
            }
        }

        for (int64_t m = 0; m < mblock; m++) {
            for (int64_t j = 0; j < kernel_elements; ++j) {
                input_raw[j] += in_stride_0 * input_increment;
                mask[j] += input_increment;
            }
        }
        output_raw += mb * out_stride_0 * output_increment;
    }
}

template <>
void spe_dwconv_nc_quantize_channel<int8_t, float, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(  //
    const void **   in,
    int64_t         in_offset,
    int64_t         in_stride_0,  //
    const int64_t * in_mask,
    int64_t         mask_max,
    void *          pad_val,  //
    const void **   kernel,
    int64_t         kernel_offset,
    int64_t         kernel_stride_0,  //
    void *          out,
    int64_t         out_offset,
    int64_t         out_stride_0,  //
    int64_t         output_pixels,
    int64_t         channels,
    int64_t         kernel_elements,   //
    int64_t         input_increment,
    int64_t         output_increment,  //
    int64_t         channel_start,
    void *          epilogue) {
    using in_type              = int8_t;
    using out_type             = float;
    const size_t epilogue_type = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    const size_t kb            = 9;

    float         kernel_elements_f32 = static_cast<float>(kernel_elements);
    auto *        epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const int32_t min_i           = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_i           = epilogue_params->parameters.MinMaxClip.max_value;

    auto * accumulator_buffer = reinterpret_cast<int32_t *>(epilogue_params->tls_scratch_buffer);

    int64_t mask_len = (kernel_elements + kb - 1) / kb * kb;

    auto * scale    = epilogue_params->parameters.ReQuantAndDeQuant.scale + channel_start;
    auto * cols_sum = epilogue_params->parameters.MMT4D.cols_sum + channel_start;

    // bias may be nullptr
    auto * bias =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias + channel_start : nullptr;

    [[maybe_unused]] int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    std::vector<int8_t *>  input_raw(mask_len);
    std::vector<int64_t>   mask(mask_len);
    std::vector<in_type *> kernel_data(kernel_elements);

    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i]   = (int8_t *) (in[i]) + in_offset;
        mask[i]        = in_mask[i];
        kernel_data[i] = reinterpret_cast<int8_t *>((int8_t *) (kernel[i]) + kernel_offset);
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }

    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * pad_ptr    = reinterpret_cast<in_type *>(pad_val) + channel_start;

    size_t                    cvl    = 0;
    int64_t                   cblock = 0;
    std::array<in_type *, kb> input_window;
    for (int64_t i = 0; i < output_pixels; ++i, output_raw += out_stride_0 * output_increment) {
        auto *  out_data = reinterpret_cast<out_type *>(output_raw);
        int64_t ki       = 0;
        for (; ki + kb <= kernel_elements; ki += kb) {
            const int64_t cur_kb = kernel_elements - ki >= kb ? kb : kernel_elements - ki;

            for (int64_t j = 0; j < kb; ++j) {
                if (mask[j + ki] < 0 || mask[j + ki] >= mask_max) {
                    input_window[j] = pad_ptr;
                } else {
                    input_window[j] = reinterpret_cast<in_type *>(input_raw[j + ki]);
                }
                if (j >= cur_kb) {
                    input_window[j] = pad_ptr;
                }
            }

            const int is_last = (ki + kb >= kernel_elements) ? 1 : 0;

            for (int64_t c = 0; c < channels; c += cvl) {
                cblock = channels - c;

                asm volatile(
                    "vsetvli   %[VL], %[CBK], e32, m4, ta, ma           \n\t"
                    "vmv.v.x   v0, zero                                 \n\t"
                    "vmv.v.x   v4, zero                                 \n\t"
                    "vmv.v.x   v8, zero                                 \n\t"

                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "mv        t0,  %[p_K]                              \n\t"
                    "mv        t2,  %[p_IN]                             \n\t"
                    "ld        t1,  0(t0)                               \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v12,  (t1)                               \n\t"
                    "ld        t1,  8(t0)                               \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v13,  (t1)                               \n\t"
                    "ld        t1,  16(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v14,  (t1)                               \n\t"
                    "ld        t1,  24(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v15,  (t1)                               \n\t"
                    "ld        t1,  32(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v16,  (t1)                               \n\t"

                    "ld        t3,  0(t2)                               \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v21,  (t3)                               \n\t"
                    "ld        t3,  8(t2)                               \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v28,  (t3)                               \n\t"
                    "ld        t3,  16(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v29,  (t3)                               \n\t"
                    "ld        t3,  24(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v30,  (t3)                               \n\t"
                    "ld        t3,  32(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v31,  (t3)                               \n\t"

                    "vwmul.vv  v22, v21, v12                            \n\t"
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v0,  v0,  v22                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  40(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v17,  (t1)                               \n\t"
                    "ld        t3,  40(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v21,  (t3)                               \n\t"

                    "vwmul.vv  v24, v28, v13                            \n\t"
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v4,  v4,  v24                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  48(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v18,  (t1)                               \n\t"
                    "ld        t3,  48(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v28,  (t3)                               \n\t"

                    "vwmul.vv  v26, v29, v14                            \n\t"
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v8,  v8,  v26                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  56(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v19,  (t1)                               \n\t"
                    "ld        t3,  56(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v29,  (t3)                               \n\t"

                    "vwmul.vv  v22, v30, v15                            \n\t"
                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v0,  v0,  v22                            \n\t"
                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "ld        t1,  64(t0)                              \n\t"
                    "add       t1,  t1,  %[COF]                         \n\t"
                    "vle8.v    v20,  (t1)                               \n\t"
                    "ld        t3,  64(t2)                              \n\t"
                    "add       t3,  t3,  %[COF]                         \n\t"
                    "vle8.v    v30,  (t3)                               \n\t"

                    "vsetvli   %[VL], %[CBK], e8, m1, ta, ma            \n\t"
                    "vwmul.vv  v12, v31, v16                            \n\t"
                    "vwmul.vv  v26, v21, v17                            \n\t"
                    "vwmul.vv  v22, v28, v18                            \n\t"
                    "vwmul.vv  v24, v29, v19                            \n\t"
                    "vwmul.vv  v14, v30, v20                            \n\t"

                    "vsetvli   %[VL], %[CBK], e16, m2, ta, ma           \n\t"
                    "vwadd.wv  v4,  v4,  v12                            \n\t"
                    "vwadd.wv  v8,  v8,  v26                            \n\t"
                    "vwadd.wv  v0,  v0,  v22                            \n\t"
                    "vwadd.wv  v4,  v4,  v24                            \n\t"
                    "vwadd.wv  v8,  v8,  v14                            \n\t"

                    "vsetvli   %[VL], %[CBK], e32, m4, ta, ma           \n\t"
                    "vadd.vv   v0,  v0,  v4                             \n\t"
                    "vadd.vv   v0,  v0,  v8                             \n\t"

                    "beqz      %[KID], NOT_FIRST%=                      \n\t"
                    "vle32.v   v4,  (%[ACC])                            \n\t"
                    "vadd.vv   v0,  v0,  v4                             \n\t"

                    "NOT_FIRST%=:                                       \n\t"
                    "beqz      %[ILT], ST_TO_ACC_BUFFER%=               \n\t"
                    "vle32.v   v4,  (%[CLS])                            \n\t"
                    "vadd.vv   v0,  v0,  v4                             \n\t"
                    "vfcvt.f.x.v v4, v0                                 \n\t"
                    "vle32.v   v8,  (%[SCL])                            \n\t"
                    "vfmul.vv  v4,  v4,  v8                             \n\t"

                    "beqz      %[BIAS], NO_BIAS%=                       \n\t"
                    "vle32.v   v8,  (%[BIAS])                           \n\t"
                    "vfadd.vv  v4,  v4,  v8                             \n\t"

                    "NO_BIAS%=:                                         \n\t"
                    "vse32.v   v4,  (%[OUT])                            \n\t"
                    "j         END%=                                    \n\t"
                    "ST_TO_ACC_BUFFER%=:                                \n\t"
                    "vse32.v   v0,  (%[ACC])                            \n\t"
                    "END%=:                                             \n\t"
                    : [VL] "=&r"(cvl)
                    : [CBK] "r"(cblock), [KID] "r"(ki), [ILT] "r"(is_last), [COF] "r"(c), [p_K] "r"(&kernel_data[ki]),
                      [p_IN] "r"(&input_window[0]), [ACC] "r"(accumulator_buffer + c),
                      [BIAS] "r"(bias ? &bias[c] : nullptr), [OUT] "r"(out_data + c), [SCL] "r"(scale + c),
                      [CLS] "r"(cols_sum + c)
                    : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                      "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                      "v29", "v30", "v31", "t0", "t1", "t2", "t3", "memory");
            }
        }

        const int64_t cur_kb = kernel_elements - ki >= kb ? kb : kernel_elements - ki;
        if (cur_kb > 0) {
            for (int64_t j = 0; j < kb; ++j) {
                if (mask[j + ki] < 0 || mask[j + ki] >= mask_max) {
                    input_window[j] = pad_ptr;
                } else {
                    input_window[j] = reinterpret_cast<in_type *>(input_raw[j + ki]);
                }
                if (j >= cur_kb) {
                    input_window[j] = pad_ptr;
                }
            }
            for (int64_t c = 0; c < channels; c += cvl) {
                cblock = channels - c;
                asm volatile(
                    "vsetvli    %[VL], %[CBK], e32, m4, ta, ma              \n\t"
                    "vmv.v.x    v0, zero                                    \n\t"

                    "mv         t0, %[p_K]                                  \n\t"
                    "mv         t1, %[p_IN]                                 \n\t"
                    "mv         t2, %[CKB]                                  \n\t"
                    "TAIL_LOOP%=:                                           \n\t"
                    "vsetvli    %[VL], %[CBK], e8, m1, ta, ma               \n\t"
                    "ld         t3, (t0)                                    \n\t"
                    "ld         t4, (t1)                                    \n\t"
                    "add        t3, t3, %[COF]                              \n\t"
                    "add        t4, t4, %[COF]                              \n\t"
                    "vle8.v     v8,  (t3)                                   \n\t"
                    "vle8.v     v17, (t4)                                   \n\t"
                    "vwmul.vv   v4,  v17, v8                                \n\t"
                    "vsetvli    %[VL], %[CBK], e16, m2, ta, ma              \n\t"
                    "vwadd.wv   v0,  v0,  v4                                \n\t"
                    "addi       t0, t0, 8                                   \n\t"
                    "addi       t1, t1, 8                                   \n\t"
                    "addi       t2, t2, -1                                  \n\t"
                    "bnez       t2, TAIL_LOOP%=                             \n\t"

                    "vsetvli    %[VL], %[CBK], e32, m4, ta, ma              \n\t"
                    "beqz       %[KID], NO_ACC%=                            \n\t"
                    "vle32.v    v4,  (%[ACC])                               \n\t"
                    "vadd.vv    v0,  v0,  v4                                \n\t"

                    "NO_ACC%=:                                              \n\t"
                    "vle32.v    v4,  (%[CLS])                               \n\t"
                    "vadd.vv    v0,  v0,  v4                                \n\t"
                    "vfcvt.f.x.v v4, v0                                     \n\t"
                    "vle32.v    v8,  (%[SCL])                               \n\t"
                    "vfmul.vv   v4,  v4,  v8                                \n\t"

                    "beqz       %[BIAS], NO_BIAS%=                          \n\t"
                    "vle32.v    v8,  (%[BIAS])                              \n\t"
                    "vfadd.vv   v4,  v4,  v8                                \n\t"

                    "NO_BIAS%=:                                             \n\t"
                    "vse32.v    v4,  (%[OUT])                               \n\t"

                    : [VL] "=&r"(cvl)
                    : [CBK] "r"(cblock), [COF] "r"(c), [KID] "r"(ki), [CKB] "r"(cur_kb), [p_K] "r"(&kernel_data[ki]),
                      [p_IN] "r"(&input_window[0]), [ACC] "r"(accumulator_buffer + c), [CLS] "r"(cols_sum + c),
                      [SCL] "r"(scale + c), [BIAS] "r"(bias ? &bias[c] : nullptr), [OUT] "r"(out_data + c)
                    : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                      "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "t0",
                      "t1", "t2", "t3", "t4", "memory");
            }
        }
        for (int64_t j = 0; j < kernel_elements; ++j) {
            input_raw[j] += in_stride_0 * input_increment;
            mask[j] += input_increment;
        }
    }
}

spe_dwconv_nc_quantize_channel_function_def get_spe_dwconv_nc_quantize_channel_function(const uint64_t         march,
                                                                                        const std::type_info & in_type,
                                                                                        const std::type_info & out_type,
                                                                                        const size_t           kb,
                                                                                        const size_t epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<
            std::tuple<std::type_index, std::type_index, size_t, size_t, spe_dwconv_nc_quantize_channel_function_def>>
            func_table = {
                {
                 { typeid(int8_t), typeid(int8_t), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv_nc_quantize_channel<int8_t, int8_t, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t), typeid(int8_t), 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv_nc_quantize_channel<int8_t, int8_t, 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t), typeid(int8_t), 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_dwconv_nc_quantize_channel<int8_t, int8_t, 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t), typeid(float), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                      spe_dwconv_nc_quantize_channel<int8_t, float, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
                 }
        };

        for (const auto & [in_type_def, out_type_def, kb_def, epilogue_type_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def && kb == kb_def &&
                epilogue_type == epilogue_type_def) {
                return func;
            }
        }

        for (const auto & [in_type_def, out_type_def, kb_def, epilogue_type_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
                epilogue_type == epilogue_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
