"""Verify one mixed-load request completed on both ranks before D ready."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("node_root", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--policy", choices=("local-first", "bandwidth-aware"), default="local-first")
args = parser.parse_args()
events = []
markers = tuple('"' + name + '"' for name in (
    "dual_path_plan", "dram_job_planned", "dram_dma_complete", "decode_kv_ready",
    "kv_child_recving_finished", "kv_load_ready", "transfer_api_return"))
for path in sorted((args.node_root / "D0/trace").glob("events-*.jsonl")):
    for line in path.open(encoding="utf-8"):
        if '"event_type"' not in line or not any(marker in line for marker in markers):
            continue
        try:
            events.append((path.name, json.loads(line)))
        except json.JSONDecodeError:
            continue
plans = [e for _, e in events if e.get("event_type") == "dual_path_plan"
         and e.get("policy") == args.policy and "smoke-2" in e.get("request_id", "")
         and e.get("h2d_tokens", 0) > 0 and e.get("rdma_tokens", 0) > 0]
if not plans:
    raise RuntimeError("mixed correctness plan missing")
plan = max(plans, key=lambda e: e["timestamp_monotonic_ns"])
if args.policy == "bandwidth-aware" and not plan["h2d_tokens"] < plan["local_hit_tokens"]:
    raise RuntimeError("bandwidth-aware check did not assign a local hit to RDMA")
ident = plan["request_id"]
job = next(e["job_id"] for _, e in events if e.get("event_type") == "dram_job_planned"
           and e.get("request_id") == ident and e.get("direction") == "H2D")
completions = [(path, e) for path, e in events if e.get("event_type") == "dram_dma_complete"
               and e.get("direction") == "H2D" and e.get("job_id") == job]
if {e.get("rank_id") for _, e in completions} != {0, 1}:
    raise RuntimeError("H2D completion missing on a TP rank")
ready = next(e for _, e in events if e.get("event_type") == "decode_kv_ready" and e.get("request_id") == ident)
ranks = []
for path, completion in completions:
    children = [e for file, e in events if file == path and e.get("request_id") == ident
                and e.get("event_type") == "kv_child_recving_finished"]
    names = {e.get("connector") for e in children}
    rank_ready = [e for file, e in events if file == path and e.get("request_id") == ident
                  and e.get("event_type") == "kv_load_ready"]
    rdma = [e for file, e in events if file == path and e.get("request_id") == ident
            and e.get("event_type") == "transfer_api_return" and e.get("status") == 0]
    if not ({"AscendOffloadingConnector", "MooncakeConnector"} <= names and len(rank_ready) == 1 and rdma):
        raise RuntimeError(f"missing child completion on rank {completion['rank_id']}")
    last = max(completion["timestamp_monotonic_ns"], rank_ready[0]["timestamp_monotonic_ns"],
               max(e["timestamp_monotonic_ns"] for e in rdma))
    if last > ready["timestamp_monotonic_ns"]:
        raise RuntimeError("D became ready before a required rank completed")
    ranks.append({"rank": completion["rank_id"], "h2d_complete_ns": completion["timestamp_monotonic_ns"],
                  "rdma_complete_ns": max(e["timestamp_monotonic_ns"] for e in rdma),
                  "rank_ready_ns": rank_ready[0]["timestamp_monotonic_ns"]})
result = {"h2d_tokens": plan["h2d_tokens"], "rdma_tokens": plan["rdma_tokens"],
          "remote_coverage_verified": plan["remote_coverage_verified"],
          "decode_ready_ns": ready["timestamp_monotonic_ns"], "ranks": ranks}
args.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
