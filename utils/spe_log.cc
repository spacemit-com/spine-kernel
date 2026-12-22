// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_log.h"

void spe_log_with_color(const char * level, const char * color, const char * format, ...) {
    printf("%s[%s]" SPE_LOG_COLOR_RESET " ", color, level);
    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
    printf("\n");
}
