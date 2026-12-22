# Copyright (c) 2025 SpacemiT. All rights reserved.
# Licensed under the MIT License.

set(TARGET_NAME spine_kernel_scalar)

file(GLOB __SRCS__ CONFIGURE_DEPENDS
    "spe_*.cc"
)


file(GLOB __HDRS__ CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
)

spine_kernel_add_object(${TARGET_NAME} ${__SRCS__} ${__HDRS__})
