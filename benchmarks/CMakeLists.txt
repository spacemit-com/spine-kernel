cmake_policy(SET CMP0135 NEW)
include(FetchContent)


set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "Disable benchmark testing as we don't need it.")
# We will not need to install benchmark since we link it statically.
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "Disable benchmark install to avoid overwriting vendor install.")

FetchContent_Declare(
        google_benchmark
        URL https://nexus.bianbu.xyz/repository/ai/onnxruntime_build_deps/github.com_google_benchmark_archive_refs_tags_v1.8.5.zip
        URL_HASH SHA1=cd47d3d272faf353600c8cc2fdec2b52d6f69177
        FIND_PACKAGE_ARGS NAMES benchmark
)

FetchContent_MakeAvailable(google_benchmark)

# get source files
file(GLOB BENCHCOMMON_SOURCE CONFIGURE_DEPENDS "bench_*.cc")
file(GLOB KERNELS_SOURCE CONFIGURE_DEPENDS "kernels/*.cc")
set(__SPEKERNEL_BENCH_SRCS__ ${KERNELS_SOURCE})

# get tcm library
FetchContent_Declare(
    tcm
    GIT_REPOSITORY https://gitlab.dc.com:8443/ai/Arch/spine-tcm.git
    GIT_TAG "${TCM_COMMIT_TAG}"
)
FetchContent_Populate(tcm)

# Detect spine-tcm layout and wire up TCM cache support.
#  - New gitlab layout (include/spine_tcm.h): compile the runtime sources into an
#    OBJECT library and link them straight into each bench binary (direct-link
#    mode). No libspine_tcm.so is needed at runtime, which matters because the
#    K3 board has no preinstalled .so.
#  - Legacy gerrit layout (aimm.h): keep the old aimm driver sources.
#  - Neither: compile benchmarks without TCM support.
set(__SPEKERNEL_TCM_SRCS__ "")
if(EXISTS "${tcm_SOURCE_DIR}/include/spine_tcm.h")
    find_package(Threads REQUIRED)
    add_library(spine_tcm_objs OBJECT
        "${tcm_SOURCE_DIR}/src/spine_tcm_runtime.cc"
        "${tcm_SOURCE_DIR}/vendor/core/spine_tcm.cc"
        "${tcm_SOURCE_DIR}/vendor/core/spine_tcm_v1.cc"
        "${tcm_SOURCE_DIR}/vendor/core/spine_tcm_v2.cc"
        "${tcm_SOURCE_DIR}/vendor/core/tcm_sync_futex.c"
        "${tcm_SOURCE_DIR}/vendor/core/tcm_sync_spin.c"
        "${tcm_SOURCE_DIR}/vendor/core/tcm_sync_spin_futex.c"
        "${tcm_SOURCE_DIR}/vendor/core/tcm_sync_resource.c"
        "${tcm_SOURCE_DIR}/vendor/core/tcm_sync_resource_sync_mem.c"
        "${tcm_SOURCE_DIR}/vendor/core/tcm_sync_resource_tcm_block.c"
        "${tcm_SOURCE_DIR}/vendor/core/tcm_sync_resource_shm.c"
    )
    target_include_directories(spine_tcm_objs PRIVATE
        "${tcm_SOURCE_DIR}/include"
        "${tcm_SOURCE_DIR}/src"
        "${tcm_SOURCE_DIR}/vendor"
    )
    # Same define the upstream .so build uses, so the runtime exports the
    # spine_tcm_runtime_* ABI that the direct-link header calls into.
    target_compile_definitions(spine_tcm_objs PRIVATE SPINE_TCM_BUILD_SHARED=1)
    set(__SPEKERNEL_HAVE_TCM__ TRUE)
    set(__SPEKERNEL_TCM_NEW_LAYOUT__ TRUE)
    message(STATUS "tcm: new spine-tcm layout -> runtime compiled into bench (direct-link)")
elseif(EXISTS "${tcm_SOURCE_DIR}/aimm.h")
    file(GLOB_RECURSE __SPEKERNEL_TCM_SRCS__ CONFIGURE_DEPENDS
        "${tcm_SOURCE_DIR}/udma/udma.c"
        "${tcm_SOURCE_DIR}/tcm/tcm.c"
        "${tcm_SOURCE_DIR}/aimm.c"
    )
    set(__SPEKERNEL_HAVE_TCM__ TRUE)
    set(__SPEKERNEL_TCM_NEW_LAYOUT__ FALSE)
    message(STATUS "tcm: found aimm.h (legacy layout), enabling TCM cache support")
else()
    set(__SPEKERNEL_HAVE_TCM__ FALSE)
    set(__SPEKERNEL_TCM_NEW_LAYOUT__ FALSE)
    message(STATUS "tcm: neither spine_tcm.h nor aimm.h found, TCM cache disabled")
endif()

function(create_bench_target TARGET_NAME SOURCE_FILES)
    if(SOURCE_FILES)
        if(__SPEKERNEL_TCM_NEW_LAYOUT__)
            add_executable(${TARGET_NAME} ${BENCHCOMMON_SOURCE} ${SOURCE_FILES}
                $<TARGET_OBJECTS:spine_tcm_objs>)
        else()
            add_executable(${TARGET_NAME} ${BENCHCOMMON_SOURCE} ${SOURCE_FILES} ${__SPEKERNEL_TCM_SRCS__})
        endif()
        target_include_directories(${TARGET_NAME} PRIVATE include ${CMAKE_CURRENT_SOURCE_DIR}/../inc
            ${CMAKE_CURRENT_SOURCE_DIR}/../utils ${CMAKE_CURRENT_SOURCE_DIR}/../src
            ${SPINE_ARCH_INCLUDE_DIR}/
        )
        if(__SPEKERNEL_HAVE_TCM__)
            target_compile_definitions(${TARGET_NAME} PRIVATE SPINE_USE_TCM_CACHE)
            if(__SPEKERNEL_TCM_NEW_LAYOUT__)
                # New layout: public header in direct-link mode + linked-in runtime.
                target_include_directories(${TARGET_NAME} PRIVATE ${tcm_SOURCE_DIR}/include)
                target_compile_definitions(${TARGET_NAME} PRIVATE SPINE_TCM_DIRECT_LINK=1)
                target_link_libraries(${TARGET_NAME} Threads::Threads)
            else()
                # Legacy aimm layout headers.
                target_include_directories(${TARGET_NAME} PRIVATE
                    ${tcm_SOURCE_DIR}/udma ${tcm_SOURCE_DIR}/tcm ${tcm_SOURCE_DIR}/)
            endif()
        endif()
        target_link_libraries(${TARGET_NAME} benchmark)
        target_link_libraries(${TARGET_NAME} ${SPINE_KERNEL_TARGET_NAME})
        install(TARGETS ${TARGET_NAME} RUNTIME DESTINATION bin)
    endif()
endfunction()

create_bench_target(spine_bench_rvv "${KERNELS_SOURCE}")
if(TARGET spine_bench_rvv)
    target_compile_definitions(spine_bench_rvv PRIVATE BENCH_REGISTER_RVV)
endif()

if(SPINE_KERNEL_ENABLE_IME2 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
    create_bench_target(spine_bench_ime2 "${KERNELS_SOURCE}")
    if(TARGET spine_bench_ime2)
        target_compile_definitions(spine_bench_ime2 PRIVATE BENCH_REGISTER_IME2)
    endif()
endif()

set(SPINE_BENCH_TARGET spine_bench)
create_bench_target(${SPINE_BENCH_TARGET} "${__SPEKERNEL_BENCH_SRCS__}")
if(TARGET ${SPINE_BENCH_TARGET})
    target_compile_definitions(${SPINE_BENCH_TARGET} PRIVATE BENCH_REGISTER_SCALAR BENCH_REGISTER_RVV BENCH_REGISTER_IME1 BENCH_REGISTER_IME2)
endif()
