"""Recover A/B P-side network samples using their original clock calibration."""
import argparse
from pathlib import Path
import json

from analyze import csv_write, records, summary


parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("historical_root", type=Path)
args = parser.parse_args()
root = args.root.resolve(strict=True)
historical = args.historical_root.resolve(strict=True)
clock = min(records(historical / "clock-112-before.jsonl"), key=lambda e: e["roundtrip_ns"])
offset = (clock["offset_lower_ns"] + clock["offset_upper_ns"]) // 2
windows = {}
for arm in "AB":
    phases = {e["event"]: e["wall_ns"] for e in records(root / arm / "B3/client.jsonl")
              if e.get("event") in ("formal_started", "submission_stopped")}
    windows[arm] = (phases["formal_started"], phases["submission_stopped"])
rows = []
previous = {}
samples = []
for path in sorted((root / "historical-p-ports").glob("ports*.jsonl")):
    samples.extend(records(path))
for sample in sorted(samples, key=lambda e: e["wall_ns"]):
    stamp = sample["wall_ns"] - offset
    rates = {"tx_gbps": 0.0, "rx_gbps": 0.0}
    good = 0
    for port in sample["ports"]:
        counters = port.get("counters")
        if not counters:
            continue
        previous_port = previous.get(port["port"])
        previous[port["port"]] = port
        if not previous_port:
            continue
        duration = (port["monotonic_ns"] - previous_port["monotonic_ns"]) / 1e9
        if duration <= 0:
            continue
        delta = {direction: counters[f"mac_{direction}_total_oct_num"] -
                 previous_port["counters"][f"mac_{direction}_total_oct_num"]
                 for direction in ("tx", "rx")}
        if min(delta.values()) < 0:
            continue
        good += 1
        for direction in ("tx", "rx"):
            rates[direction + "_gbps"] += delta[direction] * 8 / duration / 1e9
    arm = next((a for a, (start, stop) in windows.items() if start <= stamp < stop), None)
    if arm and good == 4:
        rows.append({"arm": arm, "node": "112", "wall_ns": stamp, **rates})
out = root / "analysis"
out.mkdir(exist_ok=True)
csv_write(out / "historical_p_ports.csv", rows)
result = {arm: {direction: summary(row[direction] for row in rows if row["arm"] == arm)
                for direction in ("tx_gbps", "rx_gbps")} for arm in "AB"}
result["clock_uncertainty_ms"] = (clock["offset_upper_ns"] - clock["offset_lower_ns"]) / 2e6
result["scope"] = "all P-side port traffic, not RDMA-only; original A/B sampling and clock"
(out / "historical_p_ports_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
