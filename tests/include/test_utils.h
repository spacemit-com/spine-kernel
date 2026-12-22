// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_common_inner.h"
#include "gtest/gtest.h"
#include <bitset>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <spe_kernel.h>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mlir::speir::spekernel {
namespace test {
using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;

#define VALUE_CHECK_TEST_LOOP 5
#define TEST_INT64_MAX        4294967295
#define TEST_INT64_MIN        -4294967295
#define TEST_INT32_MAX        65535
#define TEST_INT32_MIN        -65535
#define TEST_INT16_MAX        2048
#define TEST_INT16_MIN        -2048
#define TEST_INT8_MAX         127
#define TEST_INT8_MIN         -128
#define TEST_UINT8_MAX        255
#define TEST_UINT8_MIN        0
#define TEST_FP16_MAX         64.0f
#define TEST_FP16_MIN         -64.0f
#define TEST_FP32_MAX         256.0f
#define TEST_FP32_MIN         -256.0f
#define TEST_FP32_RTOL        1e-2
#define TEST_FP32_ATOL        1e-4
#define TEST_FP16_RTOL        1e-2
#define TEST_FP16_ATOL        1e-4
#define DATA_FP16_MAX         (float) 1  // 2000.0
#define DATA_FP16_MIN         (float) 1  //-2000.0

const std::vector<int64_t> TEST_DATA_UNARY_LENGTH_RANGE = { 1, 15, 31, 63, 127, 129, 267 };

const std::vector<int64_t> TEST_DATA_ROW_RANGE = { 1, 3, 8, 16, 17, 32, 3, 7, 8, 10, 15, 16, 31, 56, 63, 64, 127, 129 };
const std::vector<int64_t> TEST_DATA_COL_RANGE = { 8,  1,  3,  7,   8,   10,  15,  16,  31,
                                                   32, 63, 64, 127, 128, 129, 256, 267, 1024 };
const std::vector<int64_t> TEST_DATA_PACKM_RANGE      = { 16, 8 };
const std::vector<int64_t> TEST_DATA_PACKN_RANGE      = { 16, 8 };
const std::vector<int64_t> TEST_DATA_PACK_SLIDE_RANGE = { 1, 2, 3, 4, 5, 6, 7 };

const std::vector<int64_t> TEST_DATA_PACK_VALUE          = { 0 };
const std::vector<bool>    TEST_DATA_PERMUTE_OUTER_RANGE = { true, false };
const std::vector<bool>    TEST_DATA_PERMUTE_INNER_RANGE = { true, false };
const std::vector<int64_t> TEST_DATA_PACK_DATA_WIDTH     = { 1 };

const std::vector<int64_t> TEST_DATA_QUANTIZE_N_RANGE = { 1, 3, 7, 8, 10, 15, 16, 31, 63, 64, 127, 129, 267 };
const std::vector<int64_t> TEST_DATA_QUANTIZE_C_RANGE = { 1, 3, 7, 8, 10, 15, 16, 31, 63, 64, 127, 129, 267 };

const std::vector<int64_t> TEST_DATA_LAYERNORM_N_RANGE    = { 1, 3, 7, 8, 10, 15, 16, 31, 63, 64, 127, 129, 267 };
const std::vector<bool>    TEST_DATA_LAYERNORM_NULL_RANGE = { false, true };

const std::vector<int64_t> TEST_DATA_GEMM_M_RANGE_IME1 = { 4, 8, 16, 32, 512 };
const std::vector<int64_t> TEST_DATA_GEMM_N_RANGE_IME1 = { 16, 32, 512 };
const std::vector<int64_t> TEST_DATA_GEMM_K_RANGE_IME1 = { 8, 32, 512 };

const std::vector<int64_t> TEST_DATA_CONV2D_B_RANGE_IME1 = { 1 };
const std::vector<int64_t> TEST_DATA_CONV2D_H_RANGE_IME1 = { 1 };
const std::vector<int64_t> TEST_DATA_CONV2D_M_RANGE_IME1 = { 16, 32, 48, 64, 128, 144 };
const std::vector<int64_t> TEST_DATA_CONV2D_N_RANGE_IME1 = { 16, 32, 48, 64, 96, 128, 144 };
const std::vector<int64_t> TEST_DATA_CONV2D_K_RANGE_IME1 = { 8, 16, 24, 32, 48, 64, 72, 80 };

const std::vector<int64_t> TEST_DATA_GEMM_M_RANGE_IME2 = { 16, 32, 64, 128, 256, 512 };
const std::vector<int64_t> TEST_DATA_GEMM_N_RANGE_IME2 = { 32, 64, 128, 200, 256, 512 };
const std::vector<int64_t> TEST_DATA_GEMM_K_RANGE_IME2 = { 16, 32, 64, 128, 256, 512 };

const std::vector<int64_t> TEST_DATA_CONV2D_B_RANGE_IME2 = { 1 };
const std::vector<int64_t> TEST_DATA_CONV2D_H_RANGE_IME2 = { 1, 2, 7 };
const std::vector<int64_t> TEST_DATA_CONV2D_M_RANGE_IME2 = { 1, 2, 7 };
const std::vector<int64_t> TEST_DATA_CONV2D_N_RANGE_IME2 = { 16, 32, 64, 1024 };
const std::vector<int64_t> TEST_DATA_CONV2D_K_RANGE_IME2 = { 8, 16, 32, 64, 128 };

const std::vector<int64_t> TEST_DATA_POOL_N_RANGE = { 4, 8, 16, 32, 128 };
const std::vector<int64_t> TEST_DATA_POOL_C_RANGE = { 8, 16, 32, 128, 267 };
const std::vector<int64_t> TEST_DATA_POOL_K_RANGE = { 4, 9, 25, 49 };

const std::vector<int64_t> TEST_DATA_DWCONV_M_RANGE = { 16, 17, 21, 32, 33, 53, 64, 128 };
const std::vector<int64_t> TEST_DATA_DWCONV_C_RANGE = { 8, 9, 16, 17, 32, 33, 128, 256 };

const std::vector<int64_t> TEST_DATA_SOFTMAX_N_RANGE = { 1, 4, 8, 16, 32, 128, 1029 };
const std::vector<int64_t> TEST_DATA_SOFTMAX_C_RANGE = { 1, 4, 8, 16, 32, 63, 128, 1029 };

const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 16, 17, 21, 32, 33, 53, 64, 128, 1024 };
const std::vector<int64_t> TEST_DATA_REDUCE_ELEMENTS_RANGE = { 8, 9, 16, 17, 32, 33, 128, 256, 1024, 2048 };

const std::vector<int64_t> TEST_DATA_RESIZE_N_RANGE = { 1, 2 };
const std::vector<int64_t> TEST_DATA_RESIZE_C_RANGE = { 4, 514 };
const std::vector<int64_t> TEST_DATA_RESIZE_H_RANGE = { 8, 63 };
const std::vector<int64_t> TEST_DATA_RESIZE_W_RANGE = { 4, 32 };
const std::vector<float>   TEST_DATA_RESIZE_S_RANGE = { 1.0, 2.0, 4.0 };

template <typename T> float CalculateCosine(std::vector<T> & test_value, std::vector<T> & ref_value) {
    float cosine = 0.0;
    if (test_value.size() != ref_value.size()) {
        return cosine;
    }

    double sum       = 0.0f;
    double test_sqrt = 0.0f, ref_sqrt = 0.0f;
    for (size_t i = 0; i < test_value.size(); i++) {
        sum += (double) test_value[i] * (double) ref_value[i];
        test_sqrt += (double) test_value[i] * (double) test_value[i];
        ref_sqrt += (double) ref_value[i] * (double) ref_value[i];
    }
    cosine = sum / (sqrt(test_sqrt) * sqrt(ref_sqrt) + 1e-8);
    return cosine;
}

template <typename T> float CalculateCosine(const T * test_value, const T * ref_value, size_t count) {
    float cosine = 0.0;
    if (count < 0) {
        return cosine;
    }

    double sum       = 0.0f;
    double test_sqrt = 0.0f, ref_sqrt = 0.0f;
    for (size_t i = 0; i < count; i++) {
        sum += (float) (test_value[i]) * (float) (ref_value[i]);
        test_sqrt += (float) (test_value[i]) * (float) (test_value[i]);
        ref_sqrt += (float) (ref_value[i]) * (float) (ref_value[i]);
    }
    cosine = sum / (sqrt(test_sqrt) * sqrt(ref_sqrt) + 1e-8);
    return cosine;
}

template <typename T>
void CheckValue(const T * output,
                const T * expected_output,
                int64_t   size,
                int64_t   ref_size,
                double    atol = 1e-5f,
                double    rtol = 1e-3f) {
    GTEST_ASSERT_TRUE(size == ref_size) << "output shape mismatch, expected: " << ref_size << ", actual: " << size;
    std::vector<std::tuple<int64_t, T, T, double>> error_pair;
    double                                         max_diff_rate = 0.0f;
    double                                         max_diff      = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        T      output_val          = output[i];
        T      expected_output_val = expected_output[i];
        double diff                = fabs((double) output_val - (double) expected_output_val);
        double round_diff =
            fabs((double) output_val - (double) expected_output_val) / fabs((double) expected_output_val + 1e-8f);

        max_diff_rate = fmax(round_diff, max_diff_rate);

        if (diff > atol && round_diff > rtol && diff > max_diff) {
            max_diff = fmax(diff, max_diff);
            error_pair.emplace_back(std::make_tuple<int64_t, T, T, double>(
                std::move(i), std::move(output_val), std::move(expected_output_val), std::move(diff)));
        }
    }

    if (error_pair.size() > 0) {
        std::sort(error_pair.begin(), error_pair.end(),
                  [](const std::tuple<int64_t, T, T, double> & a, const std::tuple<int64_t, T, T, double> & b) {
                      return std::get<3>(a) > std::get<3>(b);
                  });
        auto cosine_diff = CalculateCosine(output, expected_output, size);
        for (size_t i = 0; i < std::min(error_pair.size(), size_t(5)); ++i) {
            int64_t idx                 = std::get<0>(error_pair[i]);
            T       output_val          = std::get<1>(error_pair[i]);
            T       expected_output_val = std::get<2>(error_pair[i]);
            double  diff                = std::get<3>(error_pair[i]);
            std::cout << "output[" << idx << "] mismatch, expected: " << static_cast<float>(expected_output_val)
                      << ", actual: " << static_cast<float>(output_val) << ", diff: " << diff << std::endl;
        }
        double error_rate = ((double) error_pair.size()) / size;

        if constexpr (std::is_same<T, float>::value || std::is_same<T, _spe_fp16_>::value) {
            if (cosine_diff >= 0.9999 && max_diff <= 0.5f) {
                std::cout << "[WARNING] cosine_diff: " << cosine_diff << ", check passed" << std::endl;
            } else {
                ADD_FAILURE() << "cosine_diff: " << cosine_diff << ", max_diff: " << max_diff << ", show top5 error";
            }
        } else {
            if (cosine_diff >= 0.9999 && max_diff <= 5) {
                std::cout << "[WARNING] cosine_diff: " << cosine_diff << ", check passed" << std::endl;
            } else {
                ADD_FAILURE() << "cosine_diff: " << cosine_diff << ", max_diff: " << max_diff << ", show top5 error";
            }
        }
    }
}

template <typename T>
void CheckValue(std::vector<T> & output_value,
                std::vector<T> & ref_output_value,
                const double     rtol = TEST_FP32_RTOL,
                const double     atol = TEST_FP32_ATOL) {
    CheckValue<T>(output_value.data(), ref_output_value.data(), output_value.size(), ref_output_value.size(), atol,
                  rtol);
}

template <typename T> std::vector<T> generateRandomNumbers(T min, T max, int64_t length) {
    static_assert(std::is_arithmetic<T>::value || std::is_same<T, _spe_fp16_>::value,
                  "T must be an arithmetic type or float16");
    std::random_device rd;
    std::mt19937       gen(rd());
    if constexpr (std::is_integral<T>::value) {
        std::uniform_int_distribution<T> int_dis(min, max);
        std::vector<T>                   random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = int_dis(gen);
        }
        return random_numbers;
    } else {
        std::uniform_real_distribution<double> real_dis(static_cast<double>(min), static_cast<double>(max));
        std::vector<T>                         random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = static_cast<T>(real_dis(gen));
        }
        return random_numbers;
    }
}

template <typename T> std::vector<T> generateRandomNumbers(int64_t length) {
    T min = numeric_limits_min<T>();
    T max = numeric_limits_max<T>();
    static_assert(std::is_arithmetic<T>::value || std::is_same<T, _spe_fp16_>::value,
                  "T must be an arithmetic type or float16");
    if (std::is_signed<T>::value) {
        min = -63;
        max = 63;
    } else {
        min = 0;
        max = 255;
        if (std::is_same<T, _spe_fp16_>::value) {
            min = -10;
            max = 10;
        }
    }
    std::random_device rd;
    std::mt19937       gen(rd());
    if constexpr (std::is_integral<T>::value) {
        std::uniform_int_distribution<T> int_dis(min, max);
        std::vector<T>                   random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = int_dis(gen);
        }
        return random_numbers;
    } else {
        std::uniform_real_distribution<double> real_dis(static_cast<double>(min), static_cast<double>(max));
        std::vector<T>                         random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = static_cast<T>(real_dis(gen));
        }
        return random_numbers;
    }
}

template <typename T> std::vector<T> generateRandomNumbersHP(int64_t length) {
    T min = numeric_limits_min<T>();
    T max = numeric_limits_max<T>();
    static_assert(std::is_arithmetic<T>::value || std::is_same<T, _spe_fp16_>::value,
                  "T must be an arithmetic type or float16");
    min = -8;
    max = 8;
    if (std::is_same<T, _spe_fp16_>::value) {
        min = -0.45;
        max = 0.45;
    }

    std::random_device rd;
    std::mt19937       gen(rd());
    if constexpr (std::is_integral<T>::value) {
        std::uniform_int_distribution<T> int_dis(min, max);
        std::vector<T>                   random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = int_dis(gen);
        }
        return random_numbers;
    } else {
        std::uniform_real_distribution<double> real_dis(static_cast<double>(min), static_cast<double>(max));
        std::vector<T>                         random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = static_cast<T>(real_dis(gen));
        }
        return random_numbers;
    }
}

class BinaryTest : public TestWithParam<std::tuple<int64_t, bool>> {};

class UnaryTest : public TestWithParam<int64_t> {};

class ReduceTest : public TestWithParam<std::tuple<int64_t, int64_t>> {};

class GemmTest : public TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

class Conv2DTest : public TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> {};

class PoolTest : public TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

// the param list: M, N, mb, nb, slide, pad_value, data_width, permute.
class PackTest
    : public TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, bool>> {};

class PermuteTest : public TestWithParam<std::tuple<int64_t, int64_t>> {};

class UnpackTest : public TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t>> {};

class Im2ColTest : public TestWithParam<int64_t> {};

class QuantizeTest : public TestWithParam<std::tuple<int64_t, int64_t>> {};

// the LayerNormTest param list: n, store_in, mean, inv_mean_square, bias, beta
class LayerNormTest : public TestWithParam<std::tuple<int64_t, bool, bool, bool, bool, bool>> {};

// the SoftmaxTest param list: n, c, permute
class SoftmaxTest : public TestWithParam<std::tuple<int64_t, int64_t>> {};

// the ResizeTest param list: n, c, h, w, scale_w, scale_h
class ResizeTest : public TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, float, float>> {};

struct TestPackParams {
    size_t in_element_bytes;
    size_t out_element_bytes;
    size_t mb;
    size_t nb;
    bool   perm_inner;
    bool   perm_outer;
};
}  // namespace test
}  // namespace mlir::speir::spekernel
