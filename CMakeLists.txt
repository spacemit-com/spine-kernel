cmake_minimum_required(VERSION 3.27)
include(CheckCXXCompilerFlag)
include(CheckCSourceCompiles)
include(FindPkgConfig)
include(FetchContent)

if(SPINE_KERNEL_TARGET_NAME)

else()
  set(SPINE_KERNEL_TARGET_NAME spekernel)
endif()

file(READ "${CMAKE_CURRENT_LIST_DIR}/VERSION_NUMBER" SPINE_KERNEL_VERSION)
string(STRIP "${SPINE_KERNEL_VERSION}" SPINE_KERNEL_VERSION)
set(SPINE_KERNEL_VERSION "${SPINE_KERNEL_VERSION}")

project(
  ${SPINE_KERNEL_TARGET_NAME}
  VERSION ${SPINE_KERNEL_VERSION}
  LANGUAGES C CXX ASM)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(FETCHCONTENT_QUIET ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_COMPILER_IS_GNUCXX)
  add_compile_options(-Wno-unused-function -Wno-unused-parameter
                      -Wno-pointer-arith -fomit-frame-pointer -Wno-narrowing)
elseif(MSVC)
  add_compile_options(/wd4100 /wd4505)
endif()

option(SPINE_KERNEL_ENABLE_RVV "Support RVV" ON)
option(SPINE_KERNEL_ENABLE_IME1 "Support IME1" ON)
option(SPINE_KERNEL_ENABLE_IME2 "Support IME2" ON)
option(SPINE_KERNEL_ENABLE_AME "Support AME" ON)

option(SPINE_KERNEL_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(SPINE_KERNEL_BUILD_TEST "Build unit and integration tests" OFF)
option(SPINE_KERNEL_BUILD_SHARED_LIB "build shared library" OFF)

set(SPINE_KERNEL_ROOT_DIR ${CMAKE_CURRENT_LIST_DIR})
include(cmake/spine_kernel_dependencies.cmake)
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${SPINE_KERNEL_ROOT_DIR}/cmake/deps.txt")

if(NOT TARGET spine::tensor_types)
  FetchContent_Declare(spine-tensor-types
                       ${SPINE_KERNEL_DEP_spine_tensor_types})
  FetchContent_MakeAvailable(spine-tensor-types)
  install(FILES "${spine-tensor-types_SOURCE_DIR}/LICENSE"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/spine-tensor-types")
endif()

# Reuse the parent project's runtime. Only RV64 benchmarks need its binary.
if(TARGET spine-runtime::spert)
  set(_spert_target spine-runtime::spert)
elseif(TARGET spert)
  set(_spert_target spert)
endif()

if(_spert_target)
  set(SPINE_ARCH_INCLUDE_DIR
      "$<TARGET_PROPERTY:${_spert_target},INTERFACE_INCLUDE_DIRECTORIES>")
else()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
    set(_runtime_sdk spine_runtime_riscv64)
  else()
    # Other targets only use the platform-independent architecture header.
    set(_runtime_sdk spine_runtime_x86_64)
  endif()
  FetchContent_Declare(spine-runtime ${SPINE_KERNEL_DEP_${_runtime_sdk}}
                                     SOURCE_SUBDIR include)
  FetchContent_MakeAvailable(spine-runtime)
  set(SPINE_ARCH_INCLUDE_DIR "${spine-runtime_SOURCE_DIR}/include")
endif()

# Hook for target-specific compiler flags.
function(spine_kernel_set_compile_flags target_name)
  # for some compiler flags
endfunction()

# Share tensor types with consumers and keep runtime headers private.
function(spine_kernel_configure_target target_name)
  target_link_directories(${target_name} PRIVATE)
  spine_kernel_set_compile_flags(${target_name})

  target_link_libraries(${target_name} PUBLIC spine::tensor_types)
  target_include_directories(
    ${target_name}
    PUBLIC $<BUILD_INTERFACE:${SPINE_KERNEL_ROOT_DIR}/inc>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${SPINE_KERNEL_ROOT_DIR}/utils ${SPINE_KERNEL_ROOT_DIR}/src
            ${SPINE_ARCH_INCLUDE_DIR})
endfunction()

# Create the static kernel library with the common target settings.
function(spine_kernel_add_static_library target_name)
  add_library(${target_name} STATIC ${ARGN})
  spine_kernel_configure_target(${target_name})
endfunction()

# Create the shared kernel library with the common target settings.
function(spine_kernel_add_shared_library target_name)
  add_library(${target_name} SHARED ${ARGN})
  spine_kernel_configure_target(${target_name})
endfunction()

# Add backend objects to the kernel library.
function(spine_kernel_add_object target_name)
  add_library(${target_name} OBJECT ${ARGN})
  spine_kernel_configure_target(${target_name})
  target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${SPINE_KERNEL_TARGET_NAME} PRIVATE ${target_name})
endfunction()

add_subdirectory(src)

if(SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
  if(SPINE_KERNEL_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
  endif()

  if(SPINE_KERNEL_BUILD_TEST)
    add_subdirectory(tests)
  endif()
endif()

install(
  FILES ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_cxx_helper.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_cxx.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_cxx_v2.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_data_types.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_func_types.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_func_types_v2.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_op_types.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel_v2_decl.h
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
