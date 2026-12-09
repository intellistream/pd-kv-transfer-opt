#!/usr/bin/env bash

exp2_runtime=/var/tmp/exp2-state-turnover-20261208/runtime
exp2_sysroot="$exp2_runtime/build-tools/sysroot"

prepare_exp2_sysroot() {
    local lib
    mkdir -p "$exp2_sysroot/lib/aarch64-linux-gnu" "$exp2_sysroot/usr/lib/aarch64-linux-gnu"
    for lib in libc.so.6 libm.so.6 libgcc_s.so.1 libstdc++.so.6 libpthread.so.0 libdl.so.2 librt.so.1 libresolv.so.2; do
        cp -nL -- "/lib/aarch64-linux-gnu/$lib" "$exp2_sysroot/lib/aarch64-linux-gnu/$lib"
        if [ ! -e "$exp2_sysroot/usr/lib/aarch64-linux-gnu/$lib" ]; then
            ln -s "../../../lib/aarch64-linux-gnu/$lib" "$exp2_sysroot/usr/lib/aarch64-linux-gnu/$lib"
        fi
    done
    cp -nL -- /lib/ld-linux-aarch64.so.1 "$exp2_sysroot/lib/ld-linux-aarch64.so.1"
}

prepare_exp2_sysroot
export PATH="$exp2_sysroot/usr/bin:$PATH"
export LD_LIBRARY_PATH="$exp2_sysroot/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export COMPILER_PATH="$exp2_sysroot/usr/lib/gcc/aarch64-linux-gnu/11:$exp2_sysroot/usr/bin"
export LIBRARY_PATH="$exp2_sysroot/usr/lib/gcc/aarch64-linux-gnu/11:$exp2_sysroot/usr/lib/aarch64-linux-gnu"
export CC="$exp2_sysroot/usr/bin/gcc --sysroot=$exp2_sysroot"
export CXX="$exp2_sysroot/usr/bin/g++ --sysroot=$exp2_sysroot"
