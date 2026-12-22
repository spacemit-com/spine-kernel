# Copyright (c) 2025 SpacemiT. All rights reserved.
# Licensed under the MIT License.

set(TARGET_NAME spine_kernel_ime2)

file(GLOB __SRCS__ CONFIGURE_DEPENDS
    "spe_*.cc"
)

file(GLOB __HDRS__ CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/inner-kernel/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/micro-kernel/*.h"
)

spine_kernel_add_object(${TARGET_NAME} ${__SRCS__} ${__HDRS__})
target_include_directories(${TARGET_NAME} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/inner-kernel"
    "${CMAKE_CURRENT_SOURCE_DIR}/micro-kernel"
)
