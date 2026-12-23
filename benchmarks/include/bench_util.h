// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_common_inner.h"
#include <benchmark/benchmark.h>

#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

#define BENCH_INT64_MAX 4294967295
#define BENCH_INT64_MIN -4294967295
#define BENCH_INT32_MAX 65535
#define BENCH_INT32_MIN -65535
#define BENCH_INT16_MAX 2048
#define BENCH_INT16_MIN -2048
#define BENCH_INT8_MAX  127
#define BENCH_INT8_MIN  -128
#define BENCH_UINT8_MAX 255
#define BENCH_UINT8_MIN 0
#define BENCH_FP16_MAX  64.0f
#define BENCH_FP16_MIN  -64.0f
#define BENCH_FP32_MAX  256.0f
#define BENCH_FP32_MIN  -256.0f

struct BenchInput {
    template <typename T>
    BenchInput(std::vector<T> & values, bool in_tcm) :
        data(values.data()),
        shared_bytes(in_tcm ? values.size() * sizeof(T) : 0) {}

    void * data;
    size_t shared_bytes;
};

// The callback owns the warmup and timed loop. Its input pointers are valid only during the call.
void run_with_bench_inputs(benchmark::State &                          state,
                           BenchInput                                  lhs,
                           BenchInput                                  rhs,
                           const std::function<void(void *, void *)> & run);

template <typename T> std::vector<T> generateRandomNumbers(T min, T max, int64_t length) {
    static_assert(std::is_arithmetic<T>::value, "T must be an arithmetic type");

    std::random_device rd;
    std::mt19937       gen(rd());

    std::uniform_real_distribution<> dis(
        static_cast<double>(min),
        static_cast<double>(mlir::speir::numeric_limits_max<T>() > max ? max : mlir::speir::numeric_limits_max<T>()));

    if constexpr (std::is_integral<T>::value) {
        std::uniform_int_distribution<T> int_dis(min, max);
        std::vector<T>                   random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = int_dis(gen);
        }
        return random_numbers;
    } else {
        std::vector<T> random_numbers(length);
        for (size_t i = 0; i < length; ++i) {
            random_numbers[i] = static_cast<T>(dis(gen) * (max - min + static_cast<T>(1)) + min -
                                               static_cast<T>(dis(gen) >= 1 ? 1 : 0));
            if (random_numbers[i] > max) {
                random_numbers[i] = max;
            }
            if (random_numbers[i] < min) {
                random_numbers[i] = min;
            }
        }
        return random_numbers;
    }
}
