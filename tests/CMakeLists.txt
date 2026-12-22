cmake_policy(SET CMP0135 NEW)
include(FetchContent)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    googletest
    URL https://nexus.bianbu.xyz/repository/ai/onnxruntime_build_deps/github.com_google_googletest_archive_refs_tags_v1.15.0.zip
    URL_HASH SHA1=9d2d0af8d77ac726ea55d44a8fa727ec98311349
    FIND_PACKAGE_ARGS NAMES GTest
)
FetchContent_MakeAvailable(googletest)

# Define common test sources
file(GLOB TESTCOMMON_SOURCE CONFIGURE_DEPENDS "test_*.cc")
message(STATUS "Found TEST_COMMON_SOURCE source files: ${TESTCOMMON_SOURCE}")

# Define test sources for different architectures
file(GLOB TESTRVV_SOURCE CONFIGURE_DEPENDS "unit-tests/rvv/test_*.cc")
file(GLOB IME2_SOURCE CONFIGURE_DEPENDS "unit-tests/ime2/test_*.cc")
file(GLOB IME1_SOURCE CONFIGURE_DEPENDS "unit-tests/ime1/test_*.cc")

# Integration test for the kernel helper function
file(GLOB KERNEL_HELPER_SOURCE CONFIGURE_DEPENDS "integration-tests/test_*.cc")
message(STATUS "Found SPE_KERNEL_HELPER source files: ${KERNEL_HELPER_SOURCE}")

# Function to create test target
function(create_test_target TARGET_NAME SOURCE_FILES)
    if(SOURCE_FILES)
        add_executable(${TARGET_NAME} ${TESTCOMMON_SOURCE} ${SOURCE_FILES} ${KERNEL_HELPER_SOURCE})
        target_link_libraries(${TARGET_NAME} PRIVATE gtest_main ${SPINE_KERNEL_TARGET_NAME})
        target_include_directories(${TARGET_NAME} BEFORE PRIVATE
            ${SPINE_ARCH_INCLUDE_DIR}/ ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../inc
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../utils PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src PRIVATE ${GOOGLETEST_INSTALL_DIR}/include)
        install(TARGETS ${TARGET_NAME} RUNTIME DESTINATION bin)
        message(STATUS "Created test target: ${TARGET_NAME}")
    endif()
endfunction()

# Create RVV test target (always available)
create_test_target(spine_test_rvv "${TESTRVV_SOURCE}")

# Create IME2 test target if enabled and supported
if(SPINE_KERNEL_ENABLE_IME2 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
    message(STATUS "Found SPE_ARCH_IME2 source files: ${IME2_SOURCE}")
    create_test_target(spine_test_ime2 "${IME2_SOURCE}")
endif()

# Create IME1 test target if enabled and supported
if(SPINE_KERNEL_ENABLE_IME1 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_IME1)
    message(STATUS "Found SPE_ARCH_IME1 source files: ${IME1_SOURCE}")
    create_test_target(spine_test_ime1 "${IME1_SOURCE}")
endif()

# Create combined test target (backward compatibility)
set(SPINE_TEST_TARGET spine_test)
set(SPINEKERNEL_TESTSOURCE ${TESTCOMMON_SOURCE} ${TESTRVV_SOURCE})

if(SPINE_KERNEL_ENABLE_IME2 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
    set(SPINEKERNEL_TESTSOURCE ${SPINEKERNEL_TESTSOURCE} ${IME2_SOURCE})
endif()

if(SPINE_KERNEL_ENABLE_IME1 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_IME1)
    set(SPINEKERNEL_TESTSOURCE ${SPINEKERNEL_TESTSOURCE} ${IME1_SOURCE})
endif()

set(SPINEKERNEL_TESTSOURCE ${SPINEKERNEL_TESTSOURCE} ${KERNEL_HELPER_SOURCE})

add_executable(${SPINE_TEST_TARGET} ${SPINEKERNEL_TESTSOURCE})
target_link_libraries(${SPINE_TEST_TARGET} PRIVATE gtest_main ${SPINE_KERNEL_TARGET_NAME})
target_include_directories(${SPINE_TEST_TARGET} BEFORE PRIVATE
    ${SPINE_ARCH_INCLUDE_DIR}/ ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../inc
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../utils PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src PRIVATE ${GOOGLETEST_INSTALL_DIR}/include)

install(TARGETS ${SPINE_TEST_TARGET} RUNTIME DESTINATION bin)
