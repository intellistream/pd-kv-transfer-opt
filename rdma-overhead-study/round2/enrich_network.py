"""Add window-level port-counter distributions to an existing analysis."""
import argparse
import csv
import json
from pathlib import Path

from analyze_rdma import distribution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    path = args.analysis / "summary.json"
    summary = json.loads(path.read_text())
    with (args.analysis / "network.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    start = summary["formal_start_wall_ns"]
    end = start + 1800 * 1_000_000_000
    summary["network_formal_eight_port_gbps"] = {
        f"{side}_{direction}": distribution([
            float(row[field]) for row in rows if row["side"] == side
            and start <= int(row["wall_ns"]) < end and row[field]])
        for side, direction, field in (("P", "TX", "tx_gbps"), ("D", "RX", "rx_gbps"))
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)
    print(json.dumps(summary["network_formal_eight_port_gbps"], indent=2))


if __name__ == "__main__":
    main()
