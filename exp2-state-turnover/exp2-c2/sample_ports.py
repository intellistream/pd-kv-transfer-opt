"""Sample device MAC counters at 1 Hz on the two authorized experiment nodes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import signal
import socket
import subprocess
import time


DEVICES = {"host-192-168-0-84": (4, 5, 3, 6), "host-192-168-0-6": (0, 1, 2, 7)}
COUNTERS = re.compile(r"^(mac_(?:rx|tx)_total_oct_num):\s*(\d+)$", re.MULTILINE)


def sample(device):
    begin = time.monotonic_ns()
    wall = time.time_ns()
    try:
        result = subprocess.run(
            ["hccn_tool", "-i", str(device), "-stat", "-g"],
            capture_output=True, text=True, timeout=0.85, check=True,
        )
        counters = {name: int(value) for name, value in COUNTERS.findall(result.stdout)}
        if len(counters) != 2:
            raise ValueError("Missing MAC counter")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"port": device, "wall_ns": wall, "error": str(error)}
    elapsed = time.monotonic_ns() - begin
    return {"port": device, "wall_ns": wall + elapsed // 2, "monotonic_ns": begin + elapsed // 2,
            "sample_ns": elapsed, "counters": counters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    host = socket.gethostname()
    devices = DEVICES[host]
    running = True

    def stop(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    start = time.monotonic()
    tick = start
    with args.output.open("x", encoding="utf-8", buffering=1) as log, ThreadPoolExecutor(4) as pool:
        while running and time.monotonic() - start < 4300:
            wall = time.time_ns()
            log.write(json.dumps({"host": host, "wall_ns": wall, "ports": list(pool.map(sample, devices))}) + "\n")
            tick += 1
            if time.monotonic() >= tick:
                tick = start + int(time.monotonic() - start) + 1
            time.sleep(max(0, tick - time.monotonic()))


if __name__ == "__main__":
    main()
