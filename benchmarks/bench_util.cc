// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_util.h"
#include <benchmark/benchmark.h>
#include <iostream>

#if defined(SPINE_USE_TCM_CACHE)
// All benchmarks hold a single TCM buffer at a time, so a fixed block id is enough.
static constexpr int kBenchTcmBlockId = 0;

BenchTcmManager::BenchTcmManager() {
    // No-op in direct-link mode; binds libspine_tcm.so in header-only mode.
    spine_tcm_open_handle(nullptr);
    // Treat TCM as usable only when the REAL driver is present (board with
    // /dev/tcm). On a host without it, is_available()==0 and benchmarks run
    // from DRAM instead of a fake buffer, so the numbers stay honest.
    tcm_init_ = (spine_tcm_is_available() != 0);
}

bool BenchTcmManager::enable(void) const {
    return tcm_init_;
}

void BenchTcmManager::tcm_free(void * ptr) const {
    if (ptr != nullptr) {
        spine_tcm_mem_free(kBenchTcmBlockId);
    }
}

void * BenchTcmManager::tcm_alloc(size_t size) const {
    spine_tcm_mem_info_t info{};
    if (spine_tcm_mem_info(&info) != 0) {
        return nullptr;
    }
    // A TCM block is fixed-size; only hand it out when it can hold the request,
    // otherwise return null so the caller falls back to DRAM (no OOB writes).
    if (info.blk_size < size) {
        return nullptr;
    }
    return spine_tcm_mem_get(kBenchTcmBlockId);
}

BenchTcmManager::~BenchTcmManager() {
}

#endif
