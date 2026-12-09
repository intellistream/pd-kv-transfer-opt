#!/usr/bin/env bash

exp2_runtime=/var/tmp/exp2-state-turnover-20261208/runtime
exp2_vendor="$exp2_runtime/cann/vendor/usr/local"
exp2_ascend="$exp2_vendor/Ascend"
exp2_cann="$exp2_ascend/cann-9.1.0"

if [ ! -r "$exp2_runtime/cann/cann-image-ready" ] || [ ! -d "$exp2_cann/lib64" ]; then
    printf 'Verified experiment CANN tree is unavailable under %s.\n' "$exp2_cann" >&2
    return 1
fi
if [ ! -x "$exp2_runtime/venv-ascend/bin/python" ]; then
    printf 'Verified experiment Python environment is unavailable.\n' >&2
    return 1
fi

exp2_atb="$exp2_ascend/nnal/atb/latest/atb/cxx_abi_1"
exp2_driver=/usr/local/Ascend/driver/lib64
exp2_rdma="$exp2_runtime/rdma-sysroot"
export ASCEND_HOME_PATH="$exp2_cann"
export ASCEND_TOOLKIT_HOME="$exp2_cann"
export ASCEND_AICPU_PATH="$exp2_cann"
export ASCEND_OPP_PATH="$exp2_cann/opp"
export ATB_HOME_PATH="$exp2_atb"
export PATH="$exp2_runtime/venv-ascend/bin:$exp2_cann/bin:$exp2_cann/tools/ccec_compiler/bin:$exp2_cann/tools/profiler/bin:$PATH"
export LD_LIBRARY_PATH="$exp2_vendor/python3.12.13/lib:$exp2_cann/lib64:$exp2_cann/lib64/plugin/opskernel:$exp2_cann/lib64/plugin/nnengine:$exp2_cann/opp/built-in/op_impl/ai_core/tbe/op_tiling:$exp2_atb/lib:$exp2_driver:$exp2_driver/common:$exp2_driver/driver:$exp2_rdma/usr/lib/aarch64-linux-gnu:$exp2_rdma/lib/aarch64-linux-gnu"
export PYTHONPATH="$exp2_cann/python/site-packages:$exp2_cann/opp/built-in/op_impl/ai_core/tbe"
export PYTHONDONTWRITEBYTECODE=1
