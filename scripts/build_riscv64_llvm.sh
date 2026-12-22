rm -rf build
cmake ./ -B build  -DCMAKE_TOOLCHAIN_FILE=./cmake/linux_riscv64.clang.toolchain.cmake
cd build
make
