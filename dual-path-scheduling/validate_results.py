"""Audit policy plans and rank-level completion order for completed requests."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from analyze import identifier


parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
args = parser.parse_args()
root = args.root.resolve(strict=True)
with (root / "analysis/requests.csv").open(newline="", encoding="utf-8") as stream:
    complete = {r["request_id"] for r in csv.DictReader(stream) if r["status"] == "complete"}
kinds = ("dual_path_plan", "kv_load_selected", "kv_child_recving_finished", "kv_load_ready", "decode_kv_ready")
markers = tuple('"' + k + '"' for k in kinds)
plans = Counter()
errors = Counter()
selected, mixed_plans, children, rank_ready, ready = (defaultdict(list) for _ in range(5))
for engine in ("D0", "D1"):
    for path in (root / "nodes/180" / engine / "trace").glob("events-*.jsonl"):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if '"event_type"' not in line or not any(marker in line for marker in markers):
                    continue
                e = json.loads(line)
                ident = identifier(e.get("request_id"))
                if ident not in complete:
                    continue
                kind, stamp = e.get("event_type"), e["timestamp_monotonic_ns"]
                key = (engine, ident)
                if kind == "dual_path_plan":
                    arm = ident.split("-")[1]
                    expected = {"A": "remote-only", "B": "local-first", "C": "bandwidth-aware"}[arm]
                    plans[arm] += 1
                    if e.get("policy") != expected:
                        errors["wrong_policy"] += 1
                    if e.get("h2d_tokens", 0) + e.get("rdma_tokens", 0) != e.get("total_tokens"):
                        errors["token_coverage"] += 1
                    if e.get("h2d_tokens", 0) > e.get("local_hit_tokens", 0):
                        errors["local_hit_overclaim"] += 1
                    if e.get("rdma_tokens", 0) and not e.get("remote_coverage_verified"):
                        errors["unverified_remote"] += 1
                    if arm == "A" and e.get("h2d_tokens", 0):
                        errors["A_initial_local"] += 1
                    if e.get("h2d_tokens", 0) and e.get("rdma_tokens", 0):
                        mixed_plans[key].append(stamp)
                elif kind == "kv_load_selected":
                    selected[key].append((stamp, e.get("connector", "")))
                elif kind == "kv_child_recving_finished":
                    children[engine, ident, path.name].append((stamp, e.get("connector", "")))
                elif kind == "kv_load_ready":
                    rank_ready[engine, ident, path.name].append(stamp)
                elif kind == "decode_kv_ready":
                    ready[key].append(stamp)
audited, missing = 0, []
for key, selections in selected.items():
    if key not in mixed_plans:
        continue
    plan_time = min(mixed_plans[key])
    local = sorted(t for t, c in selections if "Offloading" in c and t >= plan_time)
    remote = sorted(t for t, c in selections if "Mooncake" in c and t >= plan_time)
    if not local or not remote:
        continue
    first = min(local[0], remote[0])
    d_ready = next((x for x in sorted(ready[key]) if x >= first), None)
    if d_ready is None:
        missing.append({"request_id": key[1], "reason": "no D-ready event"})
        continue
    valid_files = 0
    for worker in {k[2] for k in children if k[:2] == key}:
        events = [(t, c) for t, c in children[(*key, worker)] if first <= t <= d_ready]
        worker_ready = [t for t in rank_ready[(*key, worker)] if first <= t <= d_ready]
        if (worker_ready and any("Offloading" in c for _, c in events)
                and any("Mooncake" in c for _, c in events)
                and max(t for t, _ in events) <= min(worker_ready)):
            valid_files += 1
    if valid_files == 2:
        audited += 1
    else:
        missing.append({"request_id": key[1], "reason": f"observed {valid_files} of 2 rank barriers"})
result = {"plan_probes": dict(plans), "plan_errors": dict(errors),
          "mixed_request_barriers_verified": audited, "mixed_request_barriers_missing": missing}
(root / "analysis/validation.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({**result, "mixed_request_barriers_missing": len(missing)}))
