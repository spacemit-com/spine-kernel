// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#define SPE_LOG_COLOR_DEBUG "\033[36m"
#define SPE_LOG_COLOR_INFO  "\033[32m"
#define SPE_LOG_COLOR_WARN  "\033[33m"
#define SPE_LOG_COLOR_ERROR "\033[31m"
#define SPE_LOG_COLOR_FATAL "\033[35m"
#define SPE_LOG_COLOR_RESET "\033[0m"
void spe_log_with_color(const char * level, const char * color, const char * format, ...);

#define SPE_LOG_LEVEL_DEBUG   0
#define SPE_LOG_LEVEL_INFO    1
#define SPE_LOG_LEVEL_WARNING 2
#define SPE_LOG_LEVEL_ERROR   3
#define SPE_LOG_LEVEL_FATAL   4
#define SPE_LOG_LEVEL_NONE    5

#ifndef SPE_LOG_LEVEL
#    define SPE_LOG_LEVEL SPE_LOG_LEVEL_NONE
#endif

#if SPE_LOG_LEVEL <= SPE_LOG_LEVEL_DEBUG
#    define SPE_LOG_DEBUG(format, ...) \
        { spe_log_with_color("SPE_DEBUG", SPE_LOG_COLOR_DEBUG, format, ##__VA_ARGS__); }
#else
#    define SPE_LOG_DEBUG(format, ...)
#endif

#if SPE_LOG_LEVEL <= SPE_LOG_LEVEL_INFO
#    define SPE_LOG_INFO(format, ...) \
        { spe_log_with_color("SPE_INFO", SPE_LOG_COLOR_INFO, format, ##__VA_ARGS__); }
#else
#    define SPE_LOG_INFO(format, ...)
#endif

#if SPE_LOG_LEVEL <= SPE_LOG_LEVEL_WARNING
#    define SPE_LOG_WARNING(format, ...) \
        { spe_log_with_color("SPE_WARNING", SPE_LOG_COLOR_WARN, format, ##__VA_ARGS__); }
#else
#    define SPE_LOG_WARNING(format, ...)
#endif

#if SPE_LOG_LEVEL <= SPE_LOG_LEVEL_ERROR
#    define SPE_LOG_ERROR(format, ...) \
        { spe_log_with_color("SPE_ERROR", SPE_LOG_COLOR_ERROR, format, ##__VA_ARGS__); }
#else
#    define SPE_LOG_ERROR(format, ...)
#endif

#if SPE_LOG_LEVEL <= SPE_LOG_LEVEL_FATAL
#    define SPE_LOG_FATAL(format, ...) \
        { spe_log_with_color("SPE_FATAL", SPE_LOG_COLOR_FATAL, format, ##__VA_ARGS__); }
#else
#    define SPE_LOG_FATAL(format, ...)
#endif
