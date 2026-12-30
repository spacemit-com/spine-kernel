// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    throw std::invalid_argument("in_type not implemented");
}

template <>
void spe_reduce_sum_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>(MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),
                                                               MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
                                                               int64_t c,
                                                               int64_t n,
                                                               int64_t n_start,
                                                               void *  epilogue) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1] == sizeof(float));
    SPE_ASSERT(out_stride[0] == sizeof(float));

    auto *      epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float min_value = epilogue ? epilogue_params->parameters.MinMaxClip.f_min_value : numeric_limits_min<float>();
    const float max_value = epilogue ? epilogue_params->parameters.MinMaxClip.f_max_value : numeric_limits_max<float>();
    auto *      input_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *      output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    const size_t width  = static_cast<size_t>(c);
    const size_t lanes  = __riscv_vsetvlmax_e32m1();
    const size_t cap    = 8 * lanes;
    auto *       dst    = reinterpret_cast<float *>(output_raw);
    const auto   row_at = [&](int64_t i) {
        return reinterpret_cast<const float *>(input_raw + i * in_stride[0]);
    };
    const auto clip = [&](float x) {
        return std::min(std::max(x, min_value), max_value);
    };

    // K3 X100: parallelize rows, leaving each row's FP32 addition order intact.
    // A100 (VLEN=1024) has substantially more expensive strided loads.
    if (lanes == 8 && n >= (width <= cap ? 4 : 8) && width <= 2 * cap && in_stride[0] > 0) {
        const auto src_addr  = reinterpret_cast<uintptr_t>(input_raw);
        const auto dst_addr  = reinterpret_cast<uintptr_t>(output_raw);
        const auto src_bytes = static_cast<size_t>(n - 1) * in_stride[0] + width * sizeof(float);
        const auto dst_bytes = static_cast<size_t>(n) * sizeof(float);
        // A group must never read a later row before an aliased store to that row.
        if (dst_addr < src_addr ? src_addr - dst_addr >= dst_bytes : dst_addr - src_addr >= src_bytes) {
            // Match the upstream m8 chunk boundary even if vsetvl balances two chunks.
            const size_t first   = __riscv_vsetvl_e32m8(width);
            const size_t paired  = width - first;
            int64_t      i       = 0;
            auto         columns = [&](int64_t end, auto set_vl, auto make_zero, auto load) {
                while (i < end) {
                    const size_t nr   = set_vl(end - i);
                    const auto * p    = row_at(i);
                    const auto   zero = make_zero(nr);
                    auto         acc  = zero;
                    for (size_t j = 0; j < paired; ++j) {
                        auto x = __riscv_vfadd(zero, load(p + j, nr), nr);
                        auto y = load(p + first + j, nr);
                        acc    = __riscv_vfadd(acc, __riscv_vfadd(x, y, nr), nr);
                    }
                    for (size_t j = paired; j < first; ++j) {
                        acc = __riscv_vfadd(acc, load(p + j, nr), nr);
                    }
                    // Match std::min/max including unordered comparisons and signed zero.
                    acc = __riscv_vfmerge(acc, min_value, __riscv_vmflt(acc, min_value, nr), nr);
                    acc = __riscv_vfmerge(acc, max_value, __riscv_vmfgt(acc, max_value, nr), nr);
                    __riscv_vse32(dst + i, acc, nr);
                    i += nr;
                }
            };
            // Use m1 for a final partial group of up to eight X100 rows.
            const int64_t rest      = n % (2 * lanes);
            const int64_t main_rows = rest <= static_cast<int64_t>(lanes) ? n - rest : n;
            columns(
                main_rows, [](size_t l) { return __riscv_vsetvl_e32m2(l); },
                [](size_t l) { return __riscv_vfmv_v_f_f32m2(0.0f, l); },
                [&](const float * p, size_t l) { return __riscv_vlse32_v_f32m2(p, in_stride[0], l); });
            return columns(
                n, [](size_t l) { return __riscv_vsetvl_e32m1(l); },
                [](size_t l) { return __riscv_vfmv_v_f_f32m1(0.0f, l); },
                [&](const float * p, size_t l) { return __riscv_vlse32_v_f32m1(p, in_stride[0], l); });
        }
    }

    // A few extra columns should not double the reduction width. Explicit scalar
    // additions avoid a second compiler-generated m8 reduction on the short tail.
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    auto       rows = [&](size_t limit, auto load) {
        const size_t len  = std::min(width, limit);
        const size_t tail = width - len;
        for (int64_t i = 0; i < n; ++i) {
            const auto * p     = row_at(i);
            const auto   sum   = __riscv_vfredosum(load(p, len), zero, len);
            float        value = __riscv_vfmv_f_s_f32m1_f32(sum);
            if (tail >= 1) {
                value += p[len];
            }
            if (tail >= 2) {
                value += p[len + 1];
            }
            if (tail >= 3) {
                value += p[len + 2];
            }
            if (tail >= 4) {
                value += p[len + 3];
            }
            dst[i] = clip(value);
        }
    };
    if (width <= cap) {
        const size_t extra = lanes >= 16 ? 4 : 1;
#    if __riscv_v_elen >= 64
        if (width <= lanes / 2 + extra) {
            return rows(lanes / 2, [](const float * p, size_t l) { return __riscv_vle32_v_f32mf2(p, l); });
        }
#    endif
        if (width <= lanes + extra) {
            return rows(lanes, [](const float * p, size_t l) { return __riscv_vle32_v_f32m1(p, l); });
        }
        if (width <= 2 * lanes + extra) {
            return rows(2 * lanes, [](const float * p, size_t l) { return __riscv_vle32_v_f32m2(p, l); });
        }
        if (width <= 4 * lanes + extra) {
            return rows(4 * lanes, [](const float * p, size_t l) { return __riscv_vle32_v_f32m4(p, l); });
        }
        return rows(cap, [](const float * p, size_t l) { return __riscv_vle32_v_f32m8(p, l); });
    }

    // Preserve the original m8 lane accumulation and undisturbed final tail.
    for (int64_t i = 0; i < n; ++i) {
        const auto * p    = row_at(i);
        size_t       left = width;
        auto         acc  = __riscv_vfmv_v_f_f32m8(0.0f, cap);
        do {
            const size_t count = __riscv_vsetvl_e32m8(left);
            acc                = __riscv_vfadd_vv_f32m8_tu(acc, acc, __riscv_vle32_v_f32m8(p, count), count);
            p += count;
            left -= count;
        } while (left != 0);
        const auto sum = __riscv_vfredosum_vs_f32m8_f32m1(acc, zero, cap);
        dst[i]         = clip(__riscv_vfmv_f_s_f32m1_f32(sum));
    }
#else
    for (int64_t ni = 0; ni < n; ++ni) {
        float out_val = 0.0f;
        spe_reduce<float, float, spe_reduce_op::ReduceSum>(input_raw + ni * in_stride[0], 0, sizeof(float), &out_val, 0,
                                                           sizeof(float), c);
        out_val = std::max(out_val, min_value);
        out_val = std::min(out_val, max_value);

        auto * output_ptr = reinterpret_cast<float *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = out_val;
    }
#endif
}

template <>
void spe_reduce_sum_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>(MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
                                                                         MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
                                                                         int64_t c,
                                                                         int64_t n,
                                                                         int64_t n_start,
                                                                         void *  epilogue) {
    SPE_UNUSED_PARAMETER(n_start);
    SPE_ASSERT(n > 0);
    SPE_ASSERT(c > 0);
    SPE_ASSERT(in_stride[1] == sizeof(_spe_fp16_));
    SPE_ASSERT(out_stride[0] == sizeof(_spe_fp16_));

    auto *      epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float min_value =
        epilogue ? epilogue_params->parameters.MinMaxClip.f_min_value : numeric_limits_min<_spe_fp16_>();
    const float max_value =
        epilogue ? epilogue_params->parameters.MinMaxClip.f_max_value : numeric_limits_max<_spe_fp16_>();
    auto * input_raw  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        _spe_fp16_ reduced_val = {};
        spe_reduce<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceSum>(
            input_raw + ni * in_stride[0], 0, sizeof(_spe_fp16_), &reduced_val, 0, sizeof(_spe_fp16_), c);
        float out_val = static_cast<float>(reduced_val);
        out_val       = std::max(out_val, min_value);
        out_val       = std::min(out_val, max_value);

        auto * output_ptr = reinterpret_cast<_spe_fp16_ *>(output_raw + ni * out_stride[0]);
        output_ptr[0]     = static_cast<_spe_fp16_>(out_val);
    }
}

spe_reduce_sum_nc_function_def get_spe_reduce_sum_nc_function(const uint64_t         march,
                                                              const std::type_info & in_type,
                                                              const std::type_info & out_type,
                                                              const size_t           epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<std::type_index, std::type_index, size_t, spe_reduce_sum_nc_function_def>>
            func_table = {
                {
                 { typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP,
                      spe_reduce_sum_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP,
                      spe_reduce_sum_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP> },
                 }
        };

        for (const auto & [in_type_def, out_type_def, epilogue, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
                epilogue_type == epilogue) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
