"""Compare two completed arms before the third arm is available."""
import json
from pathlib import Path
from statistics import median
import sys


def read(path):
    starts, ends = {}, {}
    for line in path.open(encoding="utf-8"):
        e = json.loads(line)
        if e["event"] == "sent" and e.get("phase") == "measured":
            starts[e["request_id"]] = e
        elif e["event"] == "finished":
            ends[e["request_id"]] = e
    rows = {}
    for key, start in starts.items():
        end = ends.get(key, {})
        if end.get("status") != "complete" or not end.get("first_token_ns"):
            continue
        count = end["output_count"]
        rows[start["source_id"]] = {
            "ttft_ms": (end["first_token_ns"] - end["request_start_ns"]) / 1e6,
            "e2e_ms": (end["monotonic_ns"] - end["request_start_ns"]) / 1e6,
            "tpot_ms": ((end["last_token_ns"] - end["first_token_ns"]) / (count - 1) / 1e6
                        if count > 1 else None),
        }
    return rows


a, b = (read(Path(path)) for path in sys.argv[1:3])
common = a.keys() & b.keys()
result = {"paired_requests": len(common)}
for field in ("ttft_ms", "tpot_ms", "e2e_ms"):
    diffs = [b[key][field] - a[key][field] for key in common
             if a[key][field] is not None and b[key][field] is not None]
    result[field + "_b_minus_a_p50"] = median(diffs) if diffs else None
print(json.dumps(result))
