#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Run a gtest filter on the pre-built spine_test binary.
# Called by .gitlab-ci.yml test-* jobs.
# The build/ directory is available via GitLab artifacts.

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <gtest_filter>"
    exit 1
fi

GTEST_FILTER="$1"
TEST_BINARY="./build/tests/spine_test"

if [ ! -f "${TEST_BINARY}" ]; then
    echo "ERROR: Test binary not found at ${TEST_BINARY}"
    echo "Make sure build/ is available (artifacts downloaded)."
    exit 1
fi

echo "==> Running tests with filter: ${GTEST_FILTER}"
exec "${TEST_BINARY}" --gtest_filter="${GTEST_FILTER}"
