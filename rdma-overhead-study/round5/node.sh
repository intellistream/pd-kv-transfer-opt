set -e; R=/var/tmp/rdma-overhead-r5-20261216-r1; F=/root/pd-kv-transfer/runs/rdma-overhead-agentperf-20261211-r1/code; T=/root/pd-kv-transfer/runs/rdma-overhead-r3-20261214-r1/code; M=/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B; K=/var/tmp/exp2-c-20261209-r1/packages; V=/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic; 
set -eu
cd "$R"
export LD_LIBRARY_PATH=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["LD_LIBRARY_PATH"])' "$F/environment.json")
py=$V/bin/python
role=$1
if [ "$2" = init ]; then
  tail -c 280 recover.log
  cp "$T/start_trace_mirror.py" code/
  cp "$T/../hosts.private.json" hosts.json
  $py code/generate_launch.py "$T/../launch.private.json" launch.json
  if ! test -d packages; then
    cp -aL "$K" packages
    $py code/apply_teacher_forcing_patch.py "$R/packages"
  fi
  if [ "$role" = P ]; then
    cp "$T/exp2_native_proxy.py" code/
    $py code/patch_round3_proxy.py code/exp2_native_proxy.py
  fi
  tail -7 "$T/start_trace_mirror.py"
  exit
fi
export R5_ARM=$2 R5_RATIO=${3:-0}
test -f "$M/.rdma-study-model-ready.json"
P_IP=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["prefill_host"])' hosts.json)
root=$R/$2
$py code/start_node.py "$role" launch.json "$F/environment.json" "$root" "$R/code" --hosts "$R/hosts.json"
if [ "$role" = P ]; then
  $py code/start_proxies.py "$root" "$R/code" "$F/environment.json" --hosts "$R/hosts.json"
fi
nohup setsid python3 code/sample_resources.py "$root" --store-url http://$P_IP:41862/metrics </dev/null >"$root/sample.log" 2>&1 &
echo $! >"$root/sample.pid"
python3 code/start_trace_mirror.py "$root" "$R/mirror-$2" >"$R/mirror-$2.json"
