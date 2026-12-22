// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_assert.h"
#include "spe_kernel_cxx_helper.h"
#include "spe_kernel_def.h"
#include "spe_log.h"
#include "spert_arch_info.h"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cxxabi.h>
#include <stdexcept>
#include <type_traits>
#include <typeindex>
#pragma once
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
#    include <riscv_vector.h>
#endif
#define SPE_UNUSED_PARAMETER(x) (void) (x)
#ifdef _MSC_VER
#    define SPINE_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__CLANG__)
#    define SPINE_FORCE_INLINE inline __attribute__((always_inline))
#else
#    define SPINE_FORCE_INLINE inline
#endif

inline uint32_t spe_bits_of_fp32(float fval) {
    union {
        uint32_t ival;
        float    fval;
    } u;

    u.fval = fval;
    return u.ival;
}

inline float spe_fp32_from_bits(uint32_t ival) {
    union {
        uint32_t ival;
        float    fval;
    } u;

    u.ival = ival;
    return u.fval;
}

const struct {
    float LowerRange;
    float UpperRange;
    float alpha_9;
    float alpha_7;
    float alpha_5;
    float alpha_3;
    float alpha_1;
    float beta_10;
    float beta_8;
    float beta_6;
    float beta_4;
    float beta_2;
    float beta_0;
    float one_half;
} SpeLogisticConstants = {
    -18.0f,
    18.0f,
    4.37031012579801e-11f,
    1.15627324459942e-07f,
    6.08574864600143e-05f,
    8.51377133304701e-03f,
    2.48287947061529e-01f,
    6.10247389755681e-13f,
    5.76102136993427e-09f,
    6.29106785017040e-06f,
    1.70198817374094e-03f,
    1.16817656904453e-01f,
    9.93151921023180e-01f,
    0.5f,
};

const struct {
    float vmagic_bias;
    float vminus_log2e;
    float vln2_hi;
    float vln2_lo;
    float vc5;
    float vc4;
    float vc3;
    float vc2;
    float vc1;
    float vone;
    float vdenorm_cutoff;
} SpeSigmoidConstants = {
    0x1.8000FEp23f, -0x1.715476p0f,  0x1.62E400p-1f, 0x1.7F7D1Cp-20f, -0x1.0F9F9Cp-7f, 0x1.573A1Ap-5f, -0x1.555A80p-3f,
    0x1.FFFDC6p-2f, -0x1.FFFFF6p-1f, 1.0f,           0x1.5D589Ep+6f,
};

struct {
    float LowerRange;
    float UpperRange;
    float alpha_13;
    float alpha_11;
    float alpha_9;
    float alpha_7;
    float alpha_5;
    float alpha_3;
    float alpha_1;
    float beta_6;
    float beta_4;
    float beta_2;
    float beta_0;
} SpeTanhConstants_RVV = {
    -9.0f,
    9.0f,
    -2.76076847742355e-16f,
    2.00018790482477e-13f,
    -8.60467152213735e-11f,
    5.12229709037114e-08f,
    1.48572235717979e-05f,
    6.37261928875436e-04f,
    4.89352455891786e-03f,
    1.19825839466702e-06f,
    1.18534705686654e-04f,
    2.26843463243900e-03f,
    4.89352518554385e-03f,
};

struct {
    float alpha_13;
    float alpha_11;
    float alpha_9;
    float alpha_7;
    float alpha_5;
    float alpha_3;
    float alpha_1;
    float beta_6;
    float beta_4;
    float beta_2;
    float beta_0;
    float GELU_COEF_A;
    float GELU_QUICK_COEF;
    float SQRT_2_OVER_PI;
} SpeGeluTanhConstants = {
    -2.76076847742355e-16f,
    2.00018790482477e-13f,
    -8.60467152213735e-11f,
    5.12229709037114e-08f,
    1.48572235717979e-05f,
    6.37261928875436e-04f,
    4.89352455891786e-03f,
    1.19825839466702e-06f,
    1.18534705686654e-04f,
    2.26843463243900e-03f,
    4.89352518554385e-03f,
    0.044715f,
    -1.702f,
    0.79788456080286535587989211986876f,
};

struct {
    float   ErfUpperAbsRange;
    float   ErfSplitBoundary;
    float   ErfSMALL_P0;
    float   ErfSMALL_P1;
    float   ErfSMALL_P2;
    float   ErfSMALL_P3;
    float   ErfSMALL_P4;
    float   ErfSMALL_P5_Minus_One;
    float   ErfReserved0;
    float   ErfBIG_P0;
    float   ErfBIG_P1;
    float   ErfBIG_P2;
    float   ErfBIG_P3;
    float   ErfBIG_P4;
    float   ErfBIG_P5;
    float   ErfBIG_P6_Minus_One;
    float   ErfNegZero;
    float   ErfOne;
    float   Exp_UpperRange;
    float   Exp_LowerRange;
    float   Exp_Log2Reciprocal;
    float   Exp_log2_hi;
    float   Exp_log2_lo;
    float   Exp_P0;
    float   Exp_P1;
    float   Exp_P2;
    float   Exp_P3;
    float   Exp_P4;
    float   Exp_P5;
    float   Exp_P6;
    float   Exp_C;
    int32_t Exp_X7F;
} SpeErfConstants_RVV = {
    3.925f,
    0.921875f,
    -5.99104969e-4f,
    4.99339588e-3f,
    -2.67667342e-2f,
    1.12818025e-1f,
    -3.76124859e-1f,
    1.28379151e-1f,
    0.0f,
    1.72948930e-5f,
    -3.83208680e-4f,
    3.88393435e-3f,
    -2.42545605e-2f,
    1.06777847e-1f,
    6.34846687e-1f,
    1.28717512e-1f,
    -0.0f,
    1.0f,
    // Independent parameters to calculate Exp for Erff()
    88.3762626647950f,
    -88.3762626647949f,
    1.44269504088896341f,
    -6.93145752e-1f,
    -1.42860677e-6f,
    1.38319808e-3f,
    8.37550033e-3f,
    4.16689515e-2f,
    1.66664466e-1f,
    4.99999851e-1f,
    1.00000000e+0f,
    1.00000000e+0f,
    1.25829120e+7f,
    127,
};

#define SPE_ARCH_IME1 ((uint8_t) (1 << 0))
#define SPE_ARCH_IME2 ((uint8_t) (1 << 1))

#define SPINE_ROUNDING_BIAS_MAGIC 12582912.f

template <size_t epilogue_type, mlir::speir::spekernel::spe_epilogue_type flag> constexpr bool has_epilogue_flag() {
    return (epilogue_type & (0x01 << flag)) != 0;
}

template <size_t Bytes> struct type_selector {
    static_assert(Bytes == 1 || Bytes == 2 || Bytes == 4 || Bytes == 8, "Unsupported byte size");
    using type =
        std::conditional_t<Bytes == 1,
                           int8_t,
                           std::conditional_t<Bytes == 2, int16_t, std::conditional_t<Bytes == 4, int32_t, int64_t>>>;
};

constexpr inline bool is_a_ge_zero_and_a_lt_b(int64_t a, int64_t b) {
    return static_cast<uint64_t>(a) < static_cast<uint64_t>(b);
}

#ifdef SPINE_KERNEL_ENABLE_RVV
#    define RISCV_RVV_INSTANCE(...) __VA_ARGS__
#else
#    define RISCV_RVV_INSTANCE(...)
#endif

#ifdef SPINE_KERNEL_ENABLE_IME1
#    define RISCV_IME1_INSTANCE(...) __VA_ARGS__
#else
#    define RISCV_IME1_INSTANCE(...)
#endif

#ifdef SPINE_KERNEL_ENABLE_IME2
#    define RISCV_IME2_INSTANCE(...) __VA_ARGS__
#else
#    define RISCV_IME2_INSTANCE(...)
#endif  // 0

#define GET_FUNC_INSTANCE_LOG(GET_FUNC_DECL) SPE_LOG_DEBUG("get function impl from %s.\n", #GET_FUNC_DECL)

#define GENERIC_FUNC_INSTANCE(FUNC, GET_FUNC, GET_FUNC_DECL)     \
    FUNC = GET_FUNC;                                             \
    if (FUNC) {                                                  \
        GET_FUNC_INSTANCE_LOG(GET_FUNC_DECL);                    \
        return FUNC;                                             \
    } else {                                                     \
        SPE_LOG_ERROR("execute %s return nullptr;\n", __func__); \
    }

#ifdef SPINE_KERNEL_ENABLE_RVV
#    define RISCV_RVV_FUNC_INSTANCE(FUNC, GET_FUNC, GET_FUNC_DECL) \
        FUNC = GET_FUNC;                                           \
        if (FUNC) {                                                \
            GET_FUNC_INSTANCE_LOG(GET_FUNC_DECL);                  \
            return FUNC;                                           \
        }
#else
#    define RISCV_RVV_FUNC_INSTANCE(FUNC, GET_FUNC, GET_FUNC_DECL)
#endif

#ifdef SPINE_KERNEL_ENABLE_IME1
#    define RISCV_IME1_FUNC_INSTANCE(FUNC, GET_FUNC, GET_FUNC_DECL) \
        FUNC = GET_FUNC;                                            \
        if (FUNC) {                                                 \
            GET_FUNC_INSTANCE_LOG(GET_FUNC_DECL);                   \
            return FUNC;                                            \
        }
#else
#    define RISCV_IME1_FUNC_INSTANCE(FUNC, GET_FUNC, GET_FUNC_DECL)
#endif

#ifdef SPINE_KERNEL_ENABLE_IME2
#    define RISCV_IME2_FUNC_INSTANCE(FUNC, GET_FUNC, GET_FUNC_DECL) \
        FUNC = GET_FUNC;                                            \
        if (FUNC) {                                                 \
            GET_FUNC_INSTANCE_LOG(GET_FUNC_DECL);                   \
            return FUNC;                                            \
        }
#else
#    define RISCV_IME2_FUNC_INSTANCE(FUNC, GET_FUNC, GET_FUNC_DECL)
#endif  // 0
