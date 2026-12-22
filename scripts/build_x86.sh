rm -rf build
cmake ./ -B build  -DCMAKE_TOOLCHAIN_FILE=./cmake/x86_64.cmake \
     -DCMAKE_INSTALL_PREFIX=build/installed

pushd build
make -j10

make install
popd
