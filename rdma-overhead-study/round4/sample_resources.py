"""Sample all eight HCCN ports and the shared Mooncake Store metrics endpoint."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request


COUNTERS = {"mac_tx_total_oct_num", "mac_rx_total_oct_num", "mac_rx_pfc_pkt_num",
            "mac_tx_pfc_pkt_num", "roce_tx_cnp_pkt_num", "roce_new_pkt_rty_num"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--store-url", required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    mapping = (args.root / "npu-mapping.txt").read_text()
    ports = sorted({int(value) for value in re.findall(r"^\s*(\d+)\s+0\s+\d+\s+Ascend 910B2\s*$", mapping, re.M)})
    if len(ports) != 8:
        raise RuntimeError(f"expected eight physical ports from NPU map, got {ports}")
    with (args.root / "ports.jsonl").open("x", buffering=1) as out, \
         (args.root / "store-metrics.jsonl").open("x", buffering=1) as store:
        while not (args.root / "stop-ports").exists():
            tick = time.monotonic()
            samples = []
            for port in ports:
                started = time.time_ns()
                try:
                    result = subprocess.run(["hccn_tool", "-i", str(port), "-stat", "-g"],
                                            capture_output=True, text=True, timeout=8)
                    values = {k: int(v) for k, v in re.findall(
                        r"^\s*([a-z][a-z0-9_]*):\s*(\d+)\s*$", result.stdout, re.M) if k in COUNTERS}
                    samples.append({"port": port, "wall_start_ns": started,
                                    "wall_end_ns": time.time_ns(), "returncode": result.returncode,
                                    "counters": values})
                except subprocess.TimeoutExpired:
                    samples.append({"port": port, "wall_start_ns": started, "error": "timeout"})
            out.write(json.dumps({"wall_ns": time.time_ns(), "ports": samples}) + "\n")
            try:
                with urllib.request.urlopen(args.store_url, timeout=1) as response:
                    metrics = response.read().decode()
                store.write(json.dumps({"wall_ns": time.time_ns(), "metrics": metrics}) + "\n")
            except Exception as error:
                store.write(json.dumps({"wall_ns": time.time_ns(), "error": str(error)}) + "\n")
            time.sleep(max(0, args.interval - (time.monotonic() - tick)))


if __name__ == "__main__":
    main()
