cmake_policy(SET CMP0135 NEW)
include(FetchContent)

set(INSTALL_GTEST
    OFF
    CACHE BOOL "" FORCE)
FetchContent_Declare(googletest ${SPINE_KERNEL_DEP_googletest}
                                FIND_PACKAGE_ARGS NAMES GTest)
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
function(create_test_target target_name source_files)
  if(source_files)
    add_executable(${target_name} ${TESTCOMMON_SOURCE} ${source_files}
                                  ${KERNEL_HELPER_SOURCE})
    target_link_libraries(${target_name} PRIVATE GTest::gtest_main
                                                 ${SPINE_KERNEL_TARGET_NAME})
    target_include_directories(
      ${target_name} BEFORE PRIVATE ${SPINE_ARCH_INCLUDE_DIR} include ../inc
                                    ../utils ../src)
    install(TARGETS ${target_name} RUNTIME DESTINATION bin)
    message(STATUS "Created test target: ${target_name}")
  endif()
endfunction()

# Create RVV test target (always available)
create_test_target(spine_test_rvv "${TESTRVV_SOURCE}")

# Create IME2 test target if enabled and supported
if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  message(STATUS "Found SPE_ARCH_IME2 source files: ${IME2_SOURCE}")
  create_test_target(spine_test_ime2 "${IME2_SOURCE}")
endif()

# Create IME1 test target if enabled and supported
if(SPINE_KERNEL_ENABLE_IME1 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_IME1)
  message(STATUS "Found SPE_ARCH_IME1 source files: ${IME1_SOURCE}")
  create_test_target(spine_test_ime1 "${IME1_SOURCE}")
endif()

# Create the combined test target from the same enabled backends.
set(SPINEKERNEL_TESTSOURCE ${TESTRVV_SOURCE})
if(TARGET spine_test_ime2)
  list(APPEND SPINEKERNEL_TESTSOURCE ${IME2_SOURCE})
endif()
if(TARGET spine_test_ime1)
  list(APPEND SPINEKERNEL_TESTSOURCE ${IME1_SOURCE})
endif()
create_test_target(spine_test "${SPINEKERNEL_TESTSOURCE}")
