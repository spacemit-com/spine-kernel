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
set(CMAKE_TLS_VERIFY OFF)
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

if(NOT TARGET spine::tensor_types)
  FetchContent_Declare(
    spine-tensor-types
    GIT_REPOSITORY https://github.com/spacemit-com/spine-tensor-types.git
    GIT_TAG 9984de2152bd3b69ebd297fa5ce853901e27ec58)
  FetchContent_MakeAvailable(spine-tensor-types)
  install(FILES "${spine-tensor-types_SOURCE_DIR}/LICENSE"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/spine-tensor-types")
endif()

# The EP provides the runtime source in integrated builds. Standalone builds
# fetch it for the public architecture header only.
FetchContent_Declare(
  spine-runtime
  GIT_REPOSITORY https://gitlab.dc.com:8443/ai/Arch/spine-runtime.git
  GIT_TAG 9de19b50cbdc07768d753ca79d7411d06f184bd3
  GIT_SUBMODULES "" SOURCE_SUBDIR include)
FetchContent_MakeAvailable(spine-runtime)
set(SPINE_ARCH_INCLUDE_DIR "${spine-runtime_SOURCE_DIR}/include")

function(spine_kernel_set_compile_flags target_name)
  # for some compiler flags
endfunction()

function(spine_kernel_configure_target target_name)
  target_link_directories(${target_name} PRIVATE)
  spine_kernel_set_compile_flags(${target_name})

  target_link_libraries(${target_name} PUBLIC spine::tensor_types)
  target_include_directories(
    ${target_name}
    PUBLIC $<BUILD_INTERFACE:${SPINE_KERNEL_ROOT_DIR}/inc>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${SPINE_KERNEL_ROOT_DIR}/utils ${SPINE_KERNEL_ROOT_DIR}/src
            ${SPINE_ARCH_INCLUDE_DIR}/)
endfunction()

function(spine_kernel_add_static_library target_name)
  add_library(${target_name} STATIC ${ARGN})
  spine_kernel_configure_target(${target_name})
endfunction()

function(spine_kernel_add_shared_library target_name)
  add_library(${target_name} SHARED ${ARGN})
  spine_kernel_configure_target(${target_name})
endfunction()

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
        ${SPINE_KERNEL_ROOT_DIR}/inc/spe_kernel.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
