#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Cross-compile for riscv64 using the NFS-hosted Spacemit toolchain.
# Builds all test targets, deploys to NFS, and cleans up old builds.
# Called by .gitlab-ci.yml build-cross job.
#
# Prerequisite: setup-env.sh has configured CMake and GitLab HTTPS access.

set -euo pipefail

RISCV_ROOT_PATH="${RISCV_ROOT_PATH:?}"
NFS_BUILD_BASE="${NFS_BUILD_BASE:?}"
CI_PIPELINE_ID="${CI_PIPELINE_ID:?}"

BUILD_DIR="build"
NFS_BUILD_DIR="${NFS_BUILD_BASE}/${CI_PIPELINE_ID}"

case "${TOOLCHAIN_COMPILER:-gcc}" in
    gcc)   TOOLCHAIN_FILE=cmake/linux_riscv64.toolchain.cmake ;;
    clang) TOOLCHAIN_FILE=cmake/linux_riscv64.clang.toolchain.cmake ;;
    *) echo "Unsupported compiler: ${TOOLCHAIN_COMPILER}" >&2; exit 1 ;;
esac

# ---- 1. CMake configure ----
echo "==> [1/4] CMake configure (checking toolchain, downloading dependencies)..."
echo "    Toolchain: ${RISCV_ROOT_PATH}"
echo "    This may take a while if FetchContent downloads spine-tensor-types / spine-runtime / gtest..."
cmake ./ -B "${BUILD_DIR}" \
    -DCMAKE_TOOLCHAIN_FILE="./${TOOLCHAIN_FILE}" \
    -DSPINE_KERNEL_DEPS_SOURCE=NEXUS \
    -DSPINE_KERNEL_BUILD_TEST=ON
echo "==> [1/4] CMake configure done."

# ---- 2. Build ----
echo "==> [2/4] Building spine_test (RVV + IME1 + IME2)..."
cmake --build "${BUILD_DIR}" -j"$(nproc)" --target spine_test
echo "==> [2/4] Build complete."

if [[ "${BUILD_ONLY:-0}" == 1 ]]; then
    exit 0
fi

# ---- 3. Deploy to NFS ----
echo "==> [3/4] Deploying to NFS: ${NFS_BUILD_DIR}"
mkdir -p "${NFS_BUILD_DIR}"
cp -a "${BUILD_DIR}/" "${NFS_BUILD_DIR}/"
echo "==> [3/4] Deploy done."

# ---- 4. Cleanup old builds (keep latest 5, best-effort) ----
echo "==> [4/4] Cleaning up old builds (keeping 5 newest)..."
cd "${NFS_BUILD_BASE}"
old_dirs=$(ls -1dt */ 2>/dev/null | tail -n +6 || true)
if [ -n "${old_dirs}" ]; then
    echo "Removing old builds:"
    echo "${old_dirs}"
    rm -rf ${old_dirs} 2>/dev/null || echo "Warning: some old builds could not be removed (ownership mismatch)"
fi
echo "==> [4/4] Cleanup done."
