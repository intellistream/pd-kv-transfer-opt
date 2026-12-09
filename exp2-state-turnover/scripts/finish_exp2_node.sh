#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    printf 'Usage: %s RUNTIME_DIR RUN_ID [112|180] [readback|profile|archive|stop]\n' "$0" >&2
    exit 2
fi
base=$1
run_id=$2
node=$3
action=$4
[[ "$run_id" =~ ^exp2-a1-formal-[0-9]{8}-r[0-9]+$ ]]
case "$node" in
    112) instances=(P0 P1); proxies=(pair0 pair1); host=host-192-168-0-84 ;;
    180) instances=(D0 D1); proxies=(); host=host-192-168-0-6 ;;
    *) exit 2 ;;
esac
[[ "$(hostname)" == "$host" ]]
source "$base/activate_environment.sh"
root="$base/exp2-a1-config/evidence"
live="$root/calibration-on-r2"
run="$root/$run_id"
mkdir -p "$run"
read -ra cards < <(python3 - "$live" "${instances[@]}" <<'PY'
import json
from pathlib import Path
import sys

base, *instances = sys.argv[1:]
devices = [row['physical_id'] for instance in instances
           for row in json.loads((Path(base) / instance / 'device_mapping.json').read_text())]
assert len(devices) == len(set(devices)) == 4
print(*devices)
PY
)
[[ ${#cards[@]} == 4 ]]

service_group() {
    local name=$1
    local folder="$live/$name" expected pid actual pgid sid
    pid=$(cat "$folder/service.pid")
    read -r actual pgid sid < <(ps -p "$pid" -o pid=,pgid=,sid=)
    [[ "$actual" == "$pid" && "$pgid" == "$pid" && "$sid" == "$pid" ]]
    case "$name" in
        pair0|pair1) expected="$folder/exp2_native_proxy.py" ;;
        *) expected="$base/venv-abi-diagnostic/bin/vllm"
           grep -Fq '"engine_id": "'"$name"'"' < <(tr '\0' '\n' < "/proc/$pid/cmdline") ;;
    esac
    grep -Fxq "$expected" < <(tr '\0' '\n' < "/proc/$pid/cmdline")
    printf '%s\n' "$pid"
}

case "$action" in
    readback)
        date -u '+%Y-%m-%dT%H:%M:%S.%NZ' > "$run/finish-utc.txt"
        npu-smi info > "$run/finish-npu-smi.txt"
        for card in "${cards[@]}"; do hccn_tool -i "$card" -stat -g > "$run/finish-port-$card.txt"; done
        ;;
    profile)
        name=${instances[0]}
        folder="$live/$name"
        pgid=$(service_group "$name")
        smi=$(npu-smi info)
        workers=()
        for rank in 0 1; do
            worker=$(sed -n "s/^.*(Worker_TP$rank pid=\([0-9]\+\)).*$/\1/p" "$folder/serve.log" | sort -u)
            [[ "$worker" =~ ^[0-9]+$ && "$(ps -p "$worker" -o pgid= | xargs)" == "$pgid" ]]
            grep -qE "\| ${cards[rank]} +0 +\| +$worker +\|" <<< "$smi"
            workers+=("$worker")
        done
        profile="$run/msprof"
        mkdir "$profile"
        targets=$(IFS=,; printf '%s' "${workers[*]}")
        printf '%s\n' "$targets" > "$profile/worker-pids.txt"
        nohup setsid timeout 150s msprof --pid="$targets" --duration=70 --ascendcl=on --runtime-api=on --task-time=on \
            --output="$profile" >"$profile/collector.log" 2>&1 < /dev/null &
        printf '%s\n' "$!" > "$profile/collector.pid"
        printf 'msprof targets %s deadline %s\n' "$targets" "$(date -u -d '+70 seconds' +%FT%TZ)"
        ;;
    archive)
        paths=("$run_id/finish-utc.txt" "$run_id/finish-npu-smi.txt" instrumentation-r2)
        for card in "${cards[@]}"; do paths+=("$run_id/finish-port-$card.txt"); done
        if [[ -d "$run/msprof" ]]; then paths+=("$run_id/msprof"); fi
        if [[ -f "$run/stop-receipt.txt" ]]; then paths+=("$run_id/stop-receipt.txt" "$run_id/stopped-npu-smi.txt"); fi
        for name in "${instances[@]}" "${proxies[@]}"; do
            for file in trace serve.log proxy.log launch_commands.txt proxy.patch environment_variables.json \
                        device_mapping.json config.sha256; do
                if [[ -e "$live/$name/$file" ]]; then paths+=("calibration-on-r2/$name/$file"); fi
            done
        done
        final="$run/raw-$node.tar.gz"
        test ! -e "$final"
        tar -czf "$final.partial" -C "$root" "${paths[@]}"
        mv -- "$final.partial" "$final"
        sha256sum "$final"
        ;;
    stop)
        groups=()
        for name in "${proxies[@]}" "${instances[@]}"; do groups+=("$(service_group "$name")"); done
        for pgid in "${groups[@]}"; do kill -TERM -- "-$pgid"; done
        for _ in {1..30}; do
            active=0
            for pgid in "${groups[@]}"; do
                if ps -g "$pgid" -o stat= | grep -qv '^Z'; then active=1; fi
            done
            if (( active == 0 )); then break; fi
            sleep 1
        done
        if (( active != 0 )); then printf 'Experiment service still running\n' >&2; exit 1; fi
        npu-smi info > "$run/stopped-npu-smi.txt"
        for card in "${cards[@]}"; do grep -Fq "No running processes found in NPU $card" "$run/stopped-npu-smi.txt"; done
        printf '%s stopped experiment sessions %s\n' "$(date -u +%FT%TZ)" "${groups[*]}" > "$run/stop-receipt.txt"
        ;;
    *) exit 2 ;;
esac
