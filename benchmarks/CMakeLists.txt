cmake_policy(SET CMP0135 NEW)
include(FetchContent)

set(BENCHMARK_ENABLE_TESTING
    OFF
    CACHE BOOL "Disable benchmark testing as we don't need it.")
# We will not need to install benchmark since we link it statically.
set(BENCHMARK_ENABLE_INSTALL
    OFF
    CACHE BOOL "Disable benchmark install to avoid overwriting vendor install.")

FetchContent_Declare(google_benchmark ${SPINE_KERNEL_DEP_google_benchmark}
                                      FIND_PACKAGE_ARGS NAMES benchmark)
FetchContent_MakeAvailable(google_benchmark)

file(GLOB BENCH_SOURCES CONFIGURE_DEPENDS "bench_*.cc" "kernels/*.cc")

if(NOT _spert_target)
  # The target SDK is outside the cross-compiler sysroot.
  find_package(
    spine-runtime
    CONFIG
    REQUIRED
    PATHS
    "${spine-runtime_SOURCE_DIR}"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH)
  set(_spert_target spine-runtime::spert)
  install(IMPORTED_RUNTIME_ARTIFACTS spine-runtime::spert LIBRARY DESTINATION
          ${CMAKE_INSTALL_LIBDIR})
endif()

# Build the same benchmark sources with different backend registrations.
function(create_bench_target name)
  add_executable(${name} ${BENCH_SOURCES})
  target_compile_definitions(${name} PRIVATE ${ARGN})
  target_include_directories(${name} PRIVATE include ../utils ../src)
  target_link_libraries(
    ${name} PRIVATE benchmark::benchmark ${SPINE_KERNEL_TARGET_NAME}
                    ${_spert_target})
  set_property(TARGET ${name} PROPERTY INSTALL_RPATH
                                       "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
  install(TARGETS ${name} RUNTIME DESTINATION bin)
endfunction()

create_bench_target(spine_bench_rvv BENCH_REGISTER_RVV)

if(SPINE_KERNEL_ENABLE_IME2
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8
   AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
  create_bench_target(spine_bench_ime2 BENCH_REGISTER_IME2)
endif()

create_bench_target(spine_bench BENCH_REGISTER_SCALAR BENCH_REGISTER_RVV
                    BENCH_REGISTER_IME1 BENCH_REGISTER_IME2)
