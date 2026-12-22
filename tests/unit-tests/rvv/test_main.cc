// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_main.cc
 * @brief GTest main entry point for RVV unit tests.
 *
 * Provides the main() function that initializes and runs all registered
 * Google Test suites for the RVV kernel unit test binary.
 */

#include <gtest/gtest.h>

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
