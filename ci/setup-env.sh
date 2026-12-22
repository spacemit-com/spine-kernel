#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# CI environment setup for spine-kernel.
# Adds cmake to PATH (via CI_CMAKE_ROOT from x86-host-env template)
# and configures git for GitLab HTTPS auth.

set -euo pipefail

NFS_CI_ENV="/home/share/nfs_share/ci-node-compiler-env"

# ---- PATH: prefer CI_CMAKE_ROOT from template, fallback to auto-detect ----
if [ -n "${CI_CMAKE_ROOT:-}" ]; then
    export PATH="${CI_CMAKE_ROOT}/bin:${NFS_CI_ENV}:${PATH}"
    echo "Using cmake: ${CI_CMAKE_ROOT}"
else
    CMAKE_DIR=$(ls -1d "${NFS_CI_ENV}"/cmake-*-linux-x86_64 2>/dev/null | sort -V | tail -1)
    if [ -z "${CMAKE_DIR}" ]; then
        echo "ERROR: No cmake found in ${NFS_CI_ENV}"
        exit 1
    fi
    export PATH="${CMAKE_DIR}/bin:${NFS_CI_ENV}:${PATH}"
    echo "Using cmake: ${CMAKE_DIR}"
fi

# ---- GitLab token injection ----
if [ -n "${GITLAB_API_TOKEN:-}" ]; then
    index=${GIT_CONFIG_COUNT:-0}
    export "GIT_CONFIG_KEY_${index}=url.https://gitlab-ci-token:${GITLAB_API_TOKEN}@gitlab.dc.com:8443/.insteadOf"
    export "GIT_CONFIG_VALUE_${index}=https://gitlab.dc.com:8443/"
    export GIT_CONFIG_COUNT=$((index + 1))
fi
