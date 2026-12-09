#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$1
replay_python=$2
cd "$root"
test ! -e matrix-completed.txt

deadline=$((SECONDS + 720))
while true; do
    ready=1
    for engine in 192.168.0.84:8100 192.168.0.84:8101 192.168.0.6:8200 192.168.0.6:8201; do
        if ! curl --noproxy '*' -fsS --max-time 3 "http://$engine/health" > /dev/null 2>&1 ||
            ! curl --noproxy '*' -fsS --max-time 3 "http://$engine/metrics" 2>/dev/null |
                awk '/^vllm:.*[Oo]ffload/{ok=1} END{exit !ok}'; then
            ready=0
        fi
    done
    if (( ready )); then break; fi
    if (( SECONDS >= deadline )); then exit 21; fi
    sleep 5
done

for arm in B1 B2 B3; do
    mkdir -p "$arm"
    date -Iseconds > "$arm/process-started.txt"
    result=0
    "$replay_python" -u code/replay.py . code/a1_workload.yaml "$arm" \
        --run-id "${root##*/}" --reset-external > "$arm/process.log" 2>&1 || result=$?
    printf '%s\n' "$result" > "$arm/process.exit"
    if (( result )); then exit "$result"; fi
done
date -Iseconds > matrix-completed.txt
