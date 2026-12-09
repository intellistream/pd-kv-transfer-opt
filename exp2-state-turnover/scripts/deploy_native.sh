#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then
    printf 'Usage: %s RUNTIME_DIR [P0|P1|D0|D1]\n' "$0" >&2
    exit 2
fi
base=$1
case "$2" in P0|P1|D0|D1) ;; *) exit 2;; esac
source "$base/activate_environment.sh"
venv="$base/venv-abi-diagnostic"
work="$base/exp2-a1-config"
instance=$2
evidence="$work/evidence/$instance"
pidfile="$evidence/service.pid"
log="$evidence/serve.log"
export PATH="$venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS='ignore::SyntaxWarning,ignore::FutureWarning'
export CC="$base/runtime-toolchain/exp2-cc" CXX="$base/runtime-toolchain/exp2-cxx"
test -x "$CXX"
ulimit -c 0
read -r host port < <("$venv/bin/python" - "$evidence/resolved_config.json" <<'PY'
import json, re, subprocess, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
assert not cfg["conflicts"], cfg["conflicts"]
allocated = {card["physical_id"] for card in cfg["cards"]}
observed = subprocess.check_output(["npu-smi", "info"], text=True)
idle = {int(number) for number in re.findall(r"No running processes found in NPU (\d+)", observed)}
assert allocated <= idle, f"Required idle NPU {allocated}, idle at launch {idle}"
print(cfg["requested_cli"]["host"], cfg["requested_cli"]["port"])
PY
)
if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    printf 'Existing instance PID %s\n' "$(cat "$pidfile")"
    exit 1
fi
if [[ -f "$log" ]]; then mv -- "$log" "$log.$(date -u +%Y%m%dT%H%M%SZ)"; fi
mkdir -p "$evidence/ascend" "$evidence/triton-cache"
export ASCEND_PROCESS_LOG_PATH="$evidence/ascend" TRITON_CACHE_DIR="$evidence/triton-cache"
nohup setsid "$venv/bin/python" -u "$work/scripts/native_config.py" "$work/configs" "$instance" serve "$evidence" >"$log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" > "$pidfile"
printf 'instance=%s pid=%s host=%s port=%s\n' "$instance" "$pid" "$host" "$port"
wait_for_api() {
  "$venv/bin/python" - "$host" "$port" "$pid" <<'PY'
import os, sys, time, urllib.request
host, port, pid = sys.argv[1:]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
deadline = time.monotonic() + 570
while time.monotonic() < deadline:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        raise SystemExit("API server exited during startup")
    try:
        with opener.open(f"http://{host}:{port}/health", timeout=3) as resp:
            if resp.status == 200:
                print("HTTP /health 200")
                break
    except OSError:
        time.sleep(3)
else:
    raise SystemExit("API server readiness timed out")
PY
}
status=0
wait_for_api || status=$?
tail -80 "$log"
exit "$status"
