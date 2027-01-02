// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "common/spe_resize.h"

namespace mlir::speir::spekernel::rvv {

// Incremental exact-rational coordinate walker for the vectorized bodies.
// Walking consecutive output indices advances the source coordinate by an
// exact rational step (i_full for asymmetric, 2*i_full for half_pixel, and
// (o_full <= 1 || i_full <= 1 ? 0 : i_full - 1) for align_corners), so the
// per-pixel hardware division of ResizeFloorDiv becomes an add + carry —
// on the A100 the division dominates the resize loop (~30 cycles each).
// The scalar reference bodies intentionally keep the division form: they
// are the correctness oracle and stay obviously-matching to the formulas.
struct ResizeCoordStepper {
    int64_t quot;  // floor(num / den)
    int64_t rem;   // num - quot*den, always in [0, den)
    int64_t den;
    int64_t step;  // numerator increment per output index

    static ResizeCoordStepper Init(int64_t num, int64_t den, int64_t step) {
        const int64_t quot = ResizeFloorDiv(num, den);
        return { quot, num - quot * den, den, step };
    }

    void Step() {
        rem += step;
        while (rem >= den) {
            rem -= den;
            ++quot;
        }
    }
};

// Numerator increment per output index for a coordinate mode.
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
constexpr int64_t ResizeCoordStep(int64_t i_full, int64_t o_full) {
    if constexpr (coordinate_mode ==
                  mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
        return i_full;
    } else if constexpr (coordinate_mode ==
                         mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL) {
        return 2 * i_full;
    } else if constexpr (coordinate_mode ==
                         mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS) {
        return (o_full <= 1 || i_full <= 1) ? 0 : (i_full - 1);
    } else {
        static_assert(kUnsupportedResizeCoordMode<coordinate_mode>, "unsupported spe_resize_op_coordinate_mode");
        return 0;
    }
}

// Nearest index from a stepper's (quot, rem, den) decomposition — the
// round_prefer_floor form is floor + (frac > 0.5), ties stay on floor.
template <spe_resize2d_nearest_mode nearest_mode>
inline int64_t ResizeNearestIndexFromQuot(int64_t quot, int64_t rem, int64_t den) {
    if constexpr (nearest_mode == spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR) {
        return quot;
    } else {
        return quot + (2 * rem > den ? 1 : 0);
    }
}

}  // namespace mlir::speir::spekernel::rvv
