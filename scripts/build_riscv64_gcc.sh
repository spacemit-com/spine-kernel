rm -rf build

cmake ./ -B build  -DCMAKE_TOOLCHAIN_FILE=./cmake/linux_riscv64.toolchain.cmake \
     -DCMAKE_INSTALL_PREFIX=build/installed

pushd build
make -j10

make install
popd
