// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_cxx.h"

namespace mlir::speir::spekernel {

// Floor division rounded toward negative infinity (den > 0). The resize
// coordinate math is exact int64 rational arithmetic; half_pixel produces
// negative numerators at the low edge, where truncation would round up.
inline int64_t ResizeFloorDiv(int64_t num, int64_t den) {
    return num >= 0 ? num / den : -((-num + den - 1) / den);
}

template <mlir::speir::spekernel::spe_resize_op_coordinate_mode>
inline constexpr bool kUnsupportedResizeCoordMode = false;

// Exact rational source coordinate of GLOBAL output index `dst` along one
// axis, in the full-image frame: num/den == src.
//   asymmetric    : src = dst * i_full / o_full
//   half_pixel    : src = ((2*dst + 1) * i_full - o_full) / (2 * o_full)
//   align_corners : src = (o_full <= 1 || i_full <= 1) ? 0 : dst * (i_full - 1) / (o_full - 1)
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
inline void ResizeSrcCoord(int64_t dst, int64_t i_full, int64_t o_full, int64_t * num, int64_t * den) {
    if constexpr (coordinate_mode ==
                  mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
        *num = dst * i_full;
        *den = o_full;
    } else if constexpr (coordinate_mode ==
                         mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL) {
        *num = (2 * dst + 1) * i_full - o_full;
        *den = 2 * o_full;
    } else if constexpr (coordinate_mode ==
                         mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS) {
        if (o_full <= 1 || i_full <= 1) {
            *num = 0;
            *den = 1;
        } else {
            *num = dst * (i_full - 1);
            *den = o_full - 1;
        }
    } else {
        static_assert(kUnsupportedResizeCoordMode<coordinate_mode>, "unsupported spe_resize_op_coordinate_mode");
    }
}

// Nearest source index (global frame) under the rounding mode.
// round_prefer_floor == round half down: floor((2*num + den - 1) / (2*den)) —
// ties (frac == 0.5) round to floor, frac > 0.5 rounds up. Correct for
// negative coordinates too (dst=0 half_pixel upsample gives src < 0).
template <spe_resize2d_nearest_mode nearest_mode> inline int64_t ResizeNearestIndex(int64_t num, int64_t den) {
    if constexpr (nearest_mode == spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR) {
        return ResizeFloorDiv(num, den);
    } else {
        return ResizeFloorDiv(2 * num + den - 1, 2 * den);
    }
}

// Clamp a GLOBAL source index into the input view
// [i_origin, i_origin + i_view). Caller contract: the view must cover this
// output block's gather range (linear includes the floor+1 tap); edge blocks
// clip the view origin at the image boundary so local clamp == global clamp.
inline int64_t ResizeClampView(int64_t global_src, int64_t i_origin, int64_t i_view) {
    int64_t local = global_src - i_origin;
    if (local < 0) {
        local = 0;
    }
    if (local >= i_view) {
        local = i_view - 1;
    }
    return local;
}

// 3D resize taps.
struct Resize3dTaps {
    std::array<int64_t, 8> offsets;
    std::array<float, 8>   weights;
};

template <mlir::speir::spekernel::spe_resize_op_coordinate_mode mode>
Resize3dTaps Resize3dLinearTaps(const std::array<int64_t, 3> & at,
                                const std::array<int64_t, 3> & i_full,
                                const std::array<int64_t, 3> & o_full,
                                const std::array<int64_t, 3> & i_view,
                                const std::array<int64_t, 3> & i_origin,
                                const std::array<int64_t, 3> & strides) {
    std::array<std::array<int64_t, 2>, 3> indices;
    std::array<float, 3>                  fraction;
    for (size_t axis = 0; axis < 3; ++axis) {
        int64_t num, den;
        ResizeSrcCoord<mode>(at[axis], i_full[axis], o_full[axis], &num, &den);
        const auto lo  = ResizeFloorDiv(num, den);
        indices[axis]  = { ResizeClampView(lo, i_origin[axis], i_view[axis]),
                           ResizeClampView(lo + 1, i_origin[axis], i_view[axis]) };
        fraction[axis] = float(num - lo * den) / float(den);
    }
    Resize3dTaps result{};
    for (size_t tap = 0; tap < 8; ++tap) {
        float weight = 1;
        for (size_t axis = 0; axis < 3; ++axis) {
            const size_t high = (tap >> (2 - axis)) & 1;
            result.offsets[tap] += indices[axis][high] * strides[axis];
            weight *= high ? fraction[axis] : 1 - fraction[axis];
        }
        result.weights[tap] = weight;
    }
    return result;
}

template <mlir::speir::spekernel::spe_resize_op_coordinate_mode mode, spe_resize2d_nearest_mode nearest>
int64_t Resize3dNearestOffset(const std::array<int64_t, 3> & at,
                              const std::array<int64_t, 3> & i_full,
                              const std::array<int64_t, 3> & o_full,
                              const std::array<int64_t, 3> & i_view,
                              const std::array<int64_t, 3> & i_origin,
                              const std::array<int64_t, 3> & strides) {
    int64_t offset = 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        int64_t num, den;
        ResizeSrcCoord<mode>(at[axis], i_full[axis], o_full[axis], &num, &den);
        offset += ResizeClampView(ResizeNearestIndex<nearest>(num, den), i_origin[axis], i_view[axis]) * strides[axis];
    }
    return offset;
}

}  // namespace mlir::speir::spekernel
