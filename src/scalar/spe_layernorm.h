// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#define CODE_CPU_LAYERNORM_SKIP                                                                                    \
    float sum    = 0.0;                                                                                            \
    float sum_sq = 0.0;                                                                                            \
    for (int64_t ii = 0; ii < size; ii += 1) {                                                                     \
        float src_data  = static_cast<float>(p_input[ii]);                                                         \
        float skip_data = static_cast<float>(p_skip[ii]);                                                          \
        src_data        = src_data + skip_data;                                                                    \
        if (nullptr != p_bias_data) {                                                                              \
            float bias_data_v = static_cast<float>(p_bias_data[ii]);                                               \
            src_data          = src_data + bias_data_v;                                                            \
        }                                                                                                          \
        if constexpr (!simplified)                                                                                 \
            sum = sum + src_data;                                                                                  \
        sum_sq                                = sum_sq + src_data * src_data;                                      \
        p_skip_input_bias_add_output_data[ii] = static_cast<in_type>(src_data);                                    \
    }                                                                                                              \
    float zero_v = 0.0;                                                                                            \
    float mean   = 0.f;                                                                                            \
    if constexpr (!simplified) {                                                                                   \
        mean = sum / size;                                                                                         \
    }                                                                                                              \
    if (nullptr != mean_out)                                                                                       \
        *mean_out = mean;                                                                                          \
    float inv_mean_square = sum_sq / size;                                                                         \
    if constexpr (simplified) {                                                                                    \
        inv_mean_square = sqrt(inv_mean_square + epsilon);                                                         \
    } else {                                                                                                       \
        inv_mean_square = sqrt(inv_mean_square - mean * mean + epsilon);                                           \
    }                                                                                                              \
    inv_mean_square = 1.0f / inv_mean_square;                                                                      \
    if (nullptr != inv_mean_square_out)                                                                            \
        *inv_mean_square_out = inv_mean_square;                                                                    \
    for (int64_t ii = 0; ii < size; ii += 1) {                                                                     \
        if constexpr (simplified) {                                                                                \
            p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii])) * inv_mean_square *        \
                                                static_cast<float>(p_gamma_data[ii]));                             \
        } else if (nullptr == p_beta_data) {                                                                       \
            p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii]) - mean) * inv_mean_square * \
                                                static_cast<float>(p_gamma_data[ii]));                             \
        } else {                                                                                                   \
            p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii]) - mean) * inv_mean_square * \
                                                    static_cast<float>(p_gamma_data[ii]) +                         \
                                                static_cast<float>(p_beta_data[ii]));                              \
        }                                                                                                          \
    }

#define CODE_CPU_LAYERNORM                                                                                  \
    float mean(0.0f);                                                                                       \
    float inv_mean_square(0.0f);                                                                            \
    for (int64_t h = 0; h < size; h++) {                                                                    \
        p_output[h] = p_input[h];                                                                           \
        mean += static_cast<float>(p_input[h]);                                                             \
        inv_mean_square += static_cast<float>(p_input[h]) * static_cast<float>(p_input[h]);                 \
    }                                                                                                       \
    mean            = mean / size;                                                                          \
    inv_mean_square = inv_mean_square / size;                                                               \
    if (simplified) {                                                                                       \
        inv_mean_square = static_cast<float>(sqrt(inv_mean_square + epsilon));                              \
    } else {                                                                                                \
        inv_mean_square = static_cast<float>(sqrt(inv_mean_square - mean * mean + epsilon));                \
    }                                                                                                       \
    inv_mean_square = 1.0 / inv_mean_square;                                                                \
    for (int64_t h = 0; h < size; h++) {                                                                    \
        if (simplified) {                                                                                   \
            p_output[h] = static_cast<in_type>(static_cast<float>(p_output[h]) * inv_mean_square *          \
                                               static_cast<float>(p_gamma_data[h]));                        \
        } else if (nullptr == p_beta_data) {                                                                \
            p_output[h] = static_cast<in_type>((static_cast<float>(p_output[h]) - mean) * inv_mean_square * \
                                               static_cast<float>(p_gamma_data[h]));                        \
        } else {                                                                                            \
            p_output[h] = static_cast<in_type>((static_cast<float>(p_output[h]) - mean) * inv_mean_square * \
                                                   static_cast<float>(p_gamma_data[h]) +                    \
                                               static_cast<float>(p_beta_data[h]));                         \
        }                                                                                                   \
    }                                                                                                       \
    if (mean_out != nullptr) {                                                                              \
        *mean_out = mean;                                                                                   \
    }                                                                                                       \
    if (inv_mean_square_out != nullptr) {                                                                   \
        *inv_mean_square_out = inv_mean_square;                                                             \
    }
