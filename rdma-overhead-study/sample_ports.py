"""Record RoCE port counters without changing hardware configuration."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import time


COUNTERS = {"mac_tx_total_oct_num", "mac_rx_total_oct_num", "mac_rx_pfc_pkt_num",
            "mac_tx_pfc_pkt_num", "roce_tx_cnp_pkt_num", "roce_new_pkt_rty_num"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    with (args.root / "ports.jsonl").open("x", buffering=1) as output:
        while not (args.root / "stop-ports").exists():
            round_start = time.monotonic()
            records = []
            for port in range(8):
                before = time.time_ns()
                try:
                    process = subprocess.run(["hccn_tool", "-i", str(port), "-stat", "-g"],
                                             capture_output=True, text=True, timeout=12)
                except subprocess.TimeoutExpired:
                    records.append({"port": port, "wall_start_ns": before,
                                    "wall_end_ns": time.time_ns(), "error": "timeout"})
                    continue
                after = time.time_ns()
                counters = {k: int(v) for k, v in re.findall(
                    r"^\s*([a-z][a-z0-9_]*):\s*(\d+)\s*$", process.stdout, re.M) if k in COUNTERS}
                records.append({"port": port, "wall_start_ns": before, "wall_end_ns": after,
                                "returncode": process.returncode, "counters": counters})
            output.write(json.dumps({"wall_ns": time.time_ns(), "ports": records}, separators=(",", ":")) + "\n")
            time.sleep(max(0, args.interval - (time.monotonic() - round_start)))


if __name__ == "__main__":
    main()
