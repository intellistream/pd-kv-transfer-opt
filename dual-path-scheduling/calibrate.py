"""Initialize C from measured D-rank A RDMA and B H2D task payload rates."""
import argparse
import json
from pathlib import Path
import statistics


def read_events(root):
    wanted = tuple('"' + name + '"' for name in (
        "dram_job_planned", "dram_dma_submitted", "dram_dma_complete",
        "transfer_api_enter", "transfer_api_return"))
    for engine in ("D0", "D1"):
        for path in sorted((root / engine / "trace").glob("*.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if '"event_type"' not in line or not any(marker in line for marker in wanted):
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a writer may still be appending the last line
                    yield engine, event


parser = argparse.ArgumentParser()
parser.add_argument("node_root", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
events = list(read_events(args.node_root))
plans, h_start, r_start = {}, {}, {}
for engine, event in events:
    kind = event.get("event_type")
    if kind == "dram_job_planned":
        plans[engine, event["job_id"]] = event.get("request_id", "")
    elif kind == "dram_dma_submitted" and event.get("direction") == "H2D":
        h_start[engine, event["rank_id"], event["job_id"]] = event
    elif kind == "transfer_api_enter":
        r_start[event["transfer_id"]] = event
h_rates, r_rates = [], []
for engine, event in events:
    kind = event.get("event_type")
    if kind == "dram_dma_complete" and event.get("direction") == "H2D":
        ident = plans.get((engine, event["job_id"]), "")
        start = h_start.get((engine, event["rank_id"], event["job_id"]))
        if "dualpath-B-" not in ident or "-measured-" not in ident or not start:
            continue
        elapsed = event["timestamp_monotonic_ns"] - start["h2d_begin_ns"]
        if elapsed > 0 and event.get("transfer_bytes", 0) > 0:
            h_rates.append(event["transfer_bytes"] * 1e9 / elapsed)
    elif (kind == "transfer_api_return" and isinstance(event.get("status"), int)
          and event["status"] >= 0):
        ident = event.get("request_id", "")
        start = r_start.get(event.get("transfer_id"))
        if "dualpath-A-" not in ident or "-measured-" not in ident or not start:
            continue
        elapsed = event["timestamp_monotonic_ns"] - start["timestamp_monotonic_ns"]
        if elapsed > 0 and event.get("transfer_bytes", 0) > 0:
            r_rates.append(event["transfer_bytes"] * 1e9 / elapsed)
if not h_rates or not r_rates:
    raise RuntimeError(f"insufficient formal A/B samples: H2D={len(h_rates)} RDMA={len(r_rates)}")
bandwidth = {"sources": ["remote-only", "local-first"],
             "h2d_bytes_per_s": statistics.median(h_rates),
             "rdma_bytes_per_s": statistics.median(r_rates),
             "h2d_samples": len(h_rates), "rdma_samples": len(r_rates),
             "method": "median per-rank payload bytes / observed completion time"}
payload = {"generation": 3, "policy": "bandwidth-aware", "bandwidth": bandwidth}
temporary = args.output.with_name(args.output.name + ".new")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
temporary.replace(args.output)
print(json.dumps(payload, indent=2))
