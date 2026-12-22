include(CheckCSourceCompiles)

# Check riscv compiler support for ime extensions
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv)")
set(CMAKE_REQUIRED_FLAGS "${RISCV_MARCH_FLAGS}")
check_c_source_compiles("int main() {_Float16 f = 1.0; return 0;}" SPINE_COMPILER_SUPPORT_RISCV_DEFINE_FLOAT16)
check_c_source_compiles("int main() {__asm__ volatile(\"vsetvli t0, zero, e8, m1,tu,mu\");}" SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vmadot v2, v0, v1\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_IME1)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vmadot v2, v0, v1, i4\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vmadot v2, v0, v1, i8\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vfwmadot v2, v0, v1\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VFWMADOT_FP16)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vmadot.hp v4, v2, v3, v0, 0, i4\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_HP_S4)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vmadot.hp v4, v2, v3, v0, 0, i8\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_HP_S8)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vmadot1 v2, v0, v1\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOTN)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vpack.vv v2, v0, v1, 2\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VPACK)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vupack.vv v2, v0, v1, 0\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VUPACK)
check_c_source_compiles("int main() {__asm__ volatile(\"smt.vnspack.vv v2, v0, v1, 2\");}" SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VNSPACK)
unset(CMAKE_REQUIRED_FLAGS)
endif()

file(GLOB _SRCS__ CONFIGURE_DEPENDS
    "spe_*.cc"
)

file(GLOB _UTILS__ CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../utils/*.cc"
)

set(ALL_SRC_FILES ${_SRCS__} ${_UTILS__})

if(SPINE_KERNEL_BUILD_SHARED_LIB)
    spine_kernel_add_shared_library(${SPINE_KERNEL_TARGET_NAME} ${ALL_SRC_FILES})
else()
    spine_kernel_add_static_library(${SPINE_KERNEL_TARGET_NAME} ${ALL_SRC_FILES})
endif()

add_subdirectory(scalar)

if(SPINE_KERNEL_ENABLE_RVV AND SPINE_COMPILER_SUPPORT_RISCV_DEFINE_RVV)
message(STATUS "RVV support enabled")
target_compile_definitions(${SPINE_KERNEL_TARGET_NAME} PRIVATE SPINE_KERNEL_ENABLE_RVV)
add_subdirectory(rvv)
endif()

if(SPINE_KERNEL_ENABLE_IME1 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_IME1)
message(STATUS "SpacemiT SPE_ARCH_IME1 support enabled")
target_compile_definitions(${SPINE_KERNEL_TARGET_NAME} PRIVATE SPINE_KERNEL_ENABLE_IME1)
 add_subdirectory(ime1)
endif()

if(SPINE_KERNEL_ENABLE_IME2 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S8 AND SPINE_COMPILER_SUPPORT_RISCV_SPACEMIT_VMADOT_S4)
message(STATUS "SpacemiT SPE_ARCH_IME2 support enabled")
target_compile_definitions(${SPINE_KERNEL_TARGET_NAME} PRIVATE SPINE_KERNEL_ENABLE_IME2)
 add_subdirectory(ime2)
endif()

set_target_properties(${SPINE_KERNEL_TARGET_NAME} PROPERTIES
    VERSION ${SPINE_KERNEL_VERSION}
    SOVERSION 1
    INSTALL_RPATH "$ORIGIN"
    BUILD_WITH_INSTALL_RPATH ON
)

install(TARGETS ${SPINE_KERNEL_TARGET_NAME}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_BINDIR}
)
