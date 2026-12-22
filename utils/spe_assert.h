// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_log.h"
#include <cassert>

#ifndef NDEBUG
#    define SPE_ASSERT(expr) assert(expr)
#else
#    define SPE_ASSERT(expr) ;
#endif
