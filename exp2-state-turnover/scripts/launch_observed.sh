#!/usr/bin/env bash
set -euo pipefail
if (( $# != 4 )); then
    printf 'Usage: %s RUNTIME_DIR INSTANCE PREVIOUS_EVIDENCE NEW_EVIDENCE\n' "$0" >&2
    exit 2
fi
base=$1
instance=$2
previous=$3
output=$4
work="$base/exp2-a1-config"
venv="$base/venv-abi-diagnostic"
case "$instance" in
    P0) role=prefill; port=8100 ;;
    P1) role=prefill; port=8101 ;;
    D0) role=decode; port=8200 ;;
    D1) role=decode; port=8201 ;;
    *) exit 2 ;;
esac
test ! -f "$output/service.pid"
mkdir -p "$output/ascend" "$output/trace" "$output/vllm-cache"
previous_pid=$(<"$previous/service.pid")
read -r pid pgid sid < <(ps -p "$previous_pid" -o pid=,pgid=,sid=)
[[ "$pid" == "$previous_pid" && "$pgid" == "$pid" && "$sid" == "$pid" ]]
tr '\0' '\n' < "/proc/$pid/cmdline" > "$output/previous-cmdline.txt"
grep -Fxq "$venv/bin/vllm" "$output/previous-cmdline.txt"
grep -Fxq "$port" "$output/previous-cmdline.txt"
grep -Fq '"engine_id": "'"$instance"'"' "$output/previous-cmdline.txt"
previous_triton=$(tr '\0' '\n' < "/proc/$pid/environ" | grep '^TRITON_CACHE_DIR=')
source "$base/activate_environment.sh"
read -r cards physical_map hash < <("$venv/bin/python" - "$work/configs" "$work/scripts" "$instance" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

config_dir, script_dir, instance = sys.argv[1:]
sys.path.insert(0, script_dir)
from native_config import instance_settings

root = Path(config_dir)
_, _, cards, _ = instance_settings(root, instance)
digest = hashlib.sha256()
for path in sorted(root.glob('*.yaml')):
    digest.update(path.name.encode())
    digest.update(path.read_bytes())
physical = [card['physical_id'] for card in cards]
print(','.join(map(str, physical)), json.dumps(dict(enumerate(physical)), separators=(',', ':')), digest.hexdigest())
PY
)
kill -TERM -- "-$pid"
for i in {1..30}; do
    if ! ps -o stat= -g "$pid" | grep -qv '^Z'; then break; fi
    sleep 1
done
if ps -o stat= -g "$pid" | grep -qv '^Z'; then
    printf 'Previous experiment session %s remains alive\n' "$pid" >&2
    exit 1
fi
IFS=, read -ra mapped_cards <<< "$cards"
idle=$(npu-smi info)
for physical in "${mapped_cards[@]}"; do
    grep -Fq "No running processes found in NPU $physical" <<< "$idle"
done
export PATH="$venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS='ignore::SyntaxWarning,ignore::FutureWarning'
export CC="$base/runtime-toolchain/exp2-cc" CXX="$base/runtime-toolchain/exp2-cxx"
export ASCEND_PROCESS_LOG_PATH="$output/ascend" VLLM_CACHE_ROOT="$output/vllm-cache"
export TRITON_CACHE_DIR="${previous_triton#*=}"
export EXP2_TRACE_DIR="$output/trace" EXP2_TRACE_ROLE="$role" EXP2_TRACE_INSTANCE="$instance"
export EXP2_TRACE_CONFIG_HASH="$hash" EXP2_TRACE_PHYSICAL_DEVICES="$physical_map"
export EXP2_TRACE_DEVICE_FORWARD=1
printf '%s\n' "$hash" > "$output/config.sha256"
ulimit -c 0
nohup setsid "$venv/bin/python" -u "$work/scripts/native_config.py" "$work/configs" "$instance" serve "$output" > "$output/serve.log" 2>&1 </dev/null &
printf '%s\n' "$!" > "$output/service.pid"
printf '%s latency observer enabled on physical cards %s, PID %s\n' "$instance" "$cards" "$!"
