set -eu
base=/root/pd-kv-transfer/runs
R=$base/rdma-overhead-r6-20261217-r1
B=$base/rdma-overhead-r2-20261211-r1
T=$base/rdma-overhead-r3-20261214-r1/code
old=$base/rdma-overhead-r4-20261215-r1
py=$base/exp1-swe-taskflow-20261208-r1/.venv/bin/python
H=$B/private-environments/hosts.private.json
P_IP=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["prefill_host"])' "$H")
D_IP=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["decode_host"])' "$H")
C=$R/$1
cd "$C"
if [ "$2" = check ]; then
  for f in teacher_forcing_manifest.json teacher_forcing_ids.jsonl.zst prompt_ids.jsonl.zst; do ln -sf "$old/$f" .; done
  python3 - "$old" <<'PY'
import sys,json
m=json.load(open(sys.argv[1]+"/replay_manifest.json"))
m["admission"]["global"]=12; m["timing"]["formal_seconds"]=600
for d in (m["runs"]["B3"],m["reserve_sessions"]):
    for k in list(d):
        if k not in [f"pair{i}" for i in range(4)]: del d[k]
json.dump(m,open("replay_manifest.json","w"))
PY
  for node in 112 180; do
    ip=$P_IP
    if [ $node = 180 ]; then ip=$D_IP; fi
    nohup setsid python3 ../code/trace_mirror.py pull --host "$ip" --descriptor mirror/$node.json --destination nodes-v2/$node --status mirror/$node.status --stop-file mirror/stop --interval 2 </dev/null >mirror/$node.log 2>&1 &
    echo $! >mirror/$node.pid
  done
  for i in {1..35}; do
    count=0
    for h in $P_IP:810{0..3} $D_IP:820{0..3}; do
      if curl --noproxy '*' --max-time 3 -fs http://$h/health >/dev/null; then count=$((count+1)); fi
    done
    [ $count = 8 ] && break
    sleep 20
  done
  if [ $count != 8 ]; then echo "ready $count"; tail -n 4 mirror/*.log nodes-v2/*/[PD]0/serve.log; exit 1; fi
  $py ../code/verify_turns.py "$C" "$H" >check.log
  sleep 12
  $py ../code/verify_store.py "$C" check
  grep -h '"dual_load"' nodes-v2/180/D*/trace/*.jsonl | cut -c1-190 | tail -3
  exit
fi
test -f check_store_verification.json
$py ../code/run_teacher_forced_replay.py "$C" --round3-code "$T" --source-replay-code "$B/runner-code" --hosts "$H" --warmup-verification "$C/warmup_store_verification.json" >formal.log 2>&1 &
pid=$!
echo $pid >formal.pid
while ! grep -qs warmup_store_verification_wait B3/client.jsonl; do kill -0 $pid || { tail formal.log; exit 1; }; sleep 15; done
sleep 12
$py ../code/verify_store.py "$C" warmup
wait $pid
sleep 15
touch mirror/stop
tail -c 400 formal.log
