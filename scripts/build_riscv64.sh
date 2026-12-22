#!/bin/bash
export RISCV_ROOT_PATH=$(pwd)/../toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/
export CMAKE_BIN=$(pwd)/../toolchain/cmake-3.27.9/bin/cmake

rm -rf build

"$CMAKE_BIN" ./ -B build  \
        -DCMAKE_TOOLCHAIN_FILE=../cmake/linux_riscv64.toolchain.cmake \
	-DCMAKE_INSTALL_PREFIX=build/installed

pushd build
make -j32
make install
popd
