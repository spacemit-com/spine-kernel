// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <data_types.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

namespace mlir::speir {
template <typename out_type> constexpr auto numeric_limits_min() {
    if constexpr (std::is_same_v<out_type, float>) {
        return std::numeric_limits<float>::lowest();
    } else if constexpr (std::is_same_v<out_type, _spe_fp16_>) {
        return static_cast<float>(-65504.0f);
    } else {
        return static_cast<int32_t>(std::numeric_limits<out_type>::lowest());
    }
};

template <typename out_type> constexpr auto numeric_limits_max() {
    if constexpr (std::is_same_v<out_type, float>) {
        return std::numeric_limits<float>::max();
    } else if constexpr (std::is_same_v<out_type, _spe_fp16_>) {
        return static_cast<float>(65504.0f);
    } else {
        return static_cast<int32_t>(std::numeric_limits<out_type>::max());
    }
};

}  // namespace mlir::speir
