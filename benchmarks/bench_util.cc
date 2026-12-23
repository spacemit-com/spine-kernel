// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_util.h"
#include <spert.hpp>

void run_with_bench_inputs(benchmark::State &                          state,
                           BenchInput                                  lhs,
                           BenchInput                                  rhs,
                           const std::function<void(void *, void *)> & run) {
    // Runtime shared memory may itself be backed by DRAM, e.g. on QEMU.
    state.counters["shared_bytes"] = 0;

    // Run DRAM controls on the same class of core as the shared-memory cases.
    spert::BackendHandle backend;
    try {
        backend = spert::default_backend();
    } catch (const std::runtime_error & error) {
        // Unsupported board topology or simulation target.
        state.SetLabel(error.what());
    }
    spert::Stream stream(backend, 1);
    if (!stream.valid()) {
        run(lhs.data, rhs.data);
        return;
    }

    // Dispatch once, outside the timed loop. A shared allocation belongs to the running tile.
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context * ctx) {
        const size_t bytes  = lhs.shared_bytes + rhs.shared_bytes;
        auto         buffer = bytes ? ctx->alloc_shared(bytes) : spert::SharedBufferView{};
        if (!buffer) {
            run(lhs.data, rhs.data);
            return;
        }

        auto * base = static_cast<uint8_t *>(buffer.data);
        void * a    = lhs.shared_bytes ? std::memcpy(base, lhs.data, lhs.shared_bytes) : lhs.data;
        void * b    = rhs.shared_bytes ? std::memcpy(base + lhs.shared_bytes, rhs.data, rhs.shared_bytes) : rhs.data;
        state.counters["shared_bytes"] = bytes;
        run(a, b);
        ctx->free_shared(buffer);
    });
    if (!future.valid()) {
        run(lhs.data, rhs.data);
    } else if (future.sync() != spert::Status::Ok) {
        state.SkipWithError("spine-runtime benchmark tile failed");
    }
}
