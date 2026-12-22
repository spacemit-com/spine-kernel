// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_dwconv_nc<_spe_fp16_,
                   _spe_fp16_,
                   9,
                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(  //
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
    using in_type                  = _spe_fp16_;
    using out_type                 = _spe_fp16_;
    constexpr size_t epilogue_type = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    constexpr size_t kb            = 9;

    auto *     epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const auto min_f           = epilogue_params->parameters.MinMaxClip.f_min_value;
    const auto max_f           = epilogue_params->parameters.MinMaxClip.f_max_value;

    auto * accumulator_buffer = reinterpret_cast<float *>(epilogue_params->tls_scratch_buffer) + channel_start;

    int64_t mask_len = (kernel_elements + kb - 1) / kb * kb;

    // bias may be nullptr
    auto * bias =
        epilogue_params->parameters.AddBias.bias ? epilogue_params->parameters.AddBias.bias + channel_start : nullptr;

    std::vector<int8_t *>  input_raw(mask_len);
    std::vector<int64_t>   mask(mask_len);
    std::vector<in_type *> kernel_data(kernel_elements);

    for (int64_t i = 0; i < kernel_elements; ++i) {
        input_raw[i]   = (int8_t *) (in[i]) + in_offset;
        mask[i]        = in_mask[i];
        kernel_data[i] = reinterpret_cast<in_type *>((int8_t *) (kernel[i]) + kernel_offset);
    }
    for (int64_t i = kernel_elements; i < mask_len; i++) {
        mask[i] = -1;
    }

    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    auto * pad_ptr    = reinterpret_cast<in_type *>(pad_val) + channel_start;

    size_t                    cvl    = 0;
    int64_t                   cblock = 0;
    std::array<in_type *, kb> input_window;
#if defined(__riscv_vector)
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
                    "vsetvli    %[cvl], %[cblock], e32, m2, ta, ma      \n\t"
                    "fmv.w.x   ft0, zero                                \n\t"
                    "vfmv.v.f  v0,  ft0                                 \n\t"
                    "vfmv.v.f  v2,  ft0                                 \n\t"
                    "vfmv.v.f  v4,  ft0                                 \n\t"

                    "vsetvli    %[cvl], %[cblock], e16, m1, ta, ma      \n\t"
                    "vle16.v   v8,  (%[w0])                             \n\t"
                    "vle16.v   v9,  (%[w1])                             \n\t"
                    "vle16.v   v10, (%[w2])                             \n\t"
                    "vle16.v   v11, (%[w3])                             \n\t"
                    "vle16.v   v12, (%[w4])                             \n\t"

                    "vle16.v   v17, (%[a0])                             \n\t"
                    "vle16.v   v18, (%[a1])                             \n\t"
                    "vle16.v   v19, (%[a2])                             \n\t"
                    "vle16.v   v20, (%[a3])                             \n\t"
                    "vle16.v   v21, (%[a4])                             \n\t"

                    "vfwmacc.vv v0,  v8,  v17                           \n\t"
                    "vle16.v   v13, (%[w5])                             \n\t"
                    "vle16.v   v22, (%[a5])                             \n\t"
                    "vfwmacc.vv v2,  v9,  v18                           \n\t"
                    "vle16.v   v14, (%[w6])                             \n\t"
                    "vle16.v   v23, (%[a6])                             \n\t"
                    "vfwmacc.vv v4,  v10, v19                           \n\t"
                    "vle16.v   v15, (%[w7])                             \n\t"
                    "vle16.v   v24, (%[a7])                             \n\t"
                    "vfwmacc.vv v0,  v11, v20                           \n\t"
                    "vle16.v   v16, (%[w8])                             \n\t"
                    "vle16.v   v25, (%[a8])                             \n\t"
                    "vfwmacc.vv v2,  v12, v21                           \n\t"

                    "vfwmacc.vv v4,  v13, v22                           \n\t"
                    "vfwmacc.vv v0,  v14, v23                           \n\t"
                    "vfwmacc.vv v2,  v15, v24                           \n\t"
                    "vfwmacc.vv v4,  v16, v25                           \n\t"

                    "vsetvli    %[cvl], %[cblock], e32, m2, ta, ma      \n\t"
                    "vfadd.vv  v0,  v0,  v2                             \n\t"
                    "vfadd.vv  v0,  v0,  v4                             \n\t"

                    "beqz      %[ki], NOT_FIRST%=                       \n\t"
                    "vle32.v   v6,  (%[acc])                            \n\t"
                    "vfadd.vv  v0,  v0,  v6                             \n\t"
                    "NOT_FIRST%=:                                       \n\t"

                    "beqz      %[is_last], ST_TO_ACC_BUFFER%=           \n\t"
                    "beqz      %[bias], NO_BIAS%=                       \n\t"
                    "vle32.v   v6,  (%[bias])                           \n\t"
                    "vfadd.vv  v0,  v0,  v6                             \n\t"

                    "NO_BIAS%= :                                        \n\t"
                    "vfmax.vf  v0,  v0,  %[fmin]                        \n\t"
                    "vfmin.vf  v0,  v0,  %[fmax]                        \n\t"

                    "vsetvli    zero, %[cblock], e16, m1, ta, ma        \n\t"
                    "vfncvt.f.f.w v6, v0                                \n\t"
                    "vse16.v   v6,  (%[out])                            \n\t"
                    "j         END%=                                    \n\t"
                    "ST_TO_ACC_BUFFER%=:                                \n\t"

                    "vse32.v   v0,  (%[acc])                            \n\t"
                    "END%=:                                             \n\t"

                    : [cvl] "=&r"(cvl)
                    : [cblock] "r"(cblock), [ki] "r"(ki), [is_last] "r"(is_last), [w0] "r"(&kernel_data[0 + ki][c]),
                      [w1] "r"(&kernel_data[1 + ki][c]), [w2] "r"(&kernel_data[2 + ki][c]),
                      [w3] "r"(&kernel_data[3 + ki][c]), [w4] "r"(&kernel_data[4 + ki][c]),
                      [w5] "r"(&kernel_data[5 + ki][c]), [w6] "r"(&kernel_data[6 + ki][c]),
                      [w7] "r"(&kernel_data[7 + ki][c]), [w8] "r"(&kernel_data[8 + ki][c]),
                      [a0] "r"(input_window[0] + c), [a1] "r"(input_window[1] + c), [a2] "r"(input_window[2] + c),
                      [a3] "r"(input_window[3] + c), [a4] "r"(input_window[4] + c), [a5] "r"(input_window[5] + c),
                      [a6] "r"(input_window[6] + c), [a7] "r"(input_window[7] + c), [a8] "r"(input_window[8] + c),
                      [acc] "r"(accumulator_buffer + c), [bias] "r"(bias ? &bias[c] : nullptr), [out] "r"(out_data + c),
                      [fmin] "f"(min_f), [fmax] "f"(max_f)
                    : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                      "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "ft0", "memory");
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
                int64_t coff = c * (int64_t) sizeof(in_type);
                asm volatile(
                    "vsetvli    %[cvl], %[cblock], e32, m2, ta, ma      \n\t"
                    "fmv.w.x   ft0, zero                                \n\t"
                    "vfmv.v.f  v0,  ft0                                 \n\t"

                    "vsetvli    %[cvl], %[cblock], e16, m1, ta, ma      \n\t"
                    "mv         t0, %[kbase]                            \n\t"
                    "mv         t1, %[abase]                            \n\t"
                    "mv         t2, %[cur_kb]                           \n\t"
                    "TAIL_LOOP%=:                                       \n\t"
                    "ld         t3, (t0)                                \n\t"
                    "ld         t4, (t1)                                \n\t"
                    "add        t3, t3, %[coff]                         \n\t"
                    "add        t4, t4, %[coff]                         \n\t"
                    "vle16.v    v8,  (t3)                               \n\t"
                    "vle16.v    v17, (t4)                               \n\t"
                    "vfwmacc.vv v0,  v8,  v17                           \n\t"
                    "addi       t0, t0, 8                               \n\t"
                    "addi       t1, t1, 8                               \n\t"
                    "addi       t2, t2, -1                              \n\t"
                    "bnez       t2, TAIL_LOOP%=                         \n\t"

                    "vsetvli    %[cvl], %[cblock], e32, m2, ta, ma      \n\t"
                    "beqz       %[ki],    NOT_FIRST%=                   \n\t"
                    "vle32.v    v6,  (%[acc])                           \n\t"
                    "vfadd.vv   v0,  v0,  v6                            \n\t"

                    "NOT_FIRST%=:                                       \n\t"
                    "beqz       %[bias],  NO_BIAS%=                     \n\t"
                    "vle32.v    v6,  (%[bias])                          \n\t"
                    "vfadd.vv   v0,  v0,  v6                            \n\t"

                    "NO_BIAS%=:                                         \n\t"
                    "vfmax.vf   v0,  v0,  %[fmin]                       \n\t"
                    "vfmin.vf   v0,  v0,  %[fmax]                       \n\t"
                    "vsetvli    zero, %[cblock], e16, m1, ta, ma        \n\t"
                    "vfncvt.f.f.w v6, v0                                \n\t"
                    "vse16.v    v6,  (%[out])                           \n\t"

                    : [cvl] "=&r"(cvl)
                    : [cblock] "r"(cblock), [coff] "r"(coff), [ki] "r"(ki), [cur_kb] "r"(cur_kb),
                      [kbase] "r"(&kernel_data[ki]), [abase] "r"(&input_window[0]), [acc] "r"(accumulator_buffer + c),
                      [bias] "r"(bias ? &bias[c] : nullptr), [out] "r"(out_data + c), [fmin] "f"(min_f),
                      [fmax] "f"(max_f)
                    : "v0", "v1", "v6", "v7", "v8", "v9", "v17", "t0", "t1", "t2", "t3", "t4", "ft0", "memory");
            }
        }
        for (int64_t j = 0; j < kernel_elements; ++j) {
            input_raw[j] += in_stride_0 * input_increment;
            mask[j] += input_increment;
        }
    }

#endif
}

}  // namespace mlir::speir::spekernel::rvv
