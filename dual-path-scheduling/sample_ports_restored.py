"""Sample the currently assigned NPU network counters once per second."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

output, devices = Path(sys.argv[1]), json.loads(sys.argv[2])
if len(devices) != 4 or len(set(devices)) != 4 or not all(isinstance(x, int) for x in devices):
    raise ValueError("expected four assigned NPU devices")
pattern = re.compile(r"^(mac_(?:rx|tx)_total_oct_num):\s*(\d+)$", re.MULTILINE)
running = True


def stop(*_):
    global running
    running = False


def sample(device):
    begin, wall = time.monotonic_ns(), time.time_ns()
    try:
        result = subprocess.run(["hccn_tool", "-i", str(device), "-stat", "-g"],
                                capture_output=True, text=True, timeout=.85, check=True)
        counters = {name: int(value) for name, value in pattern.findall(result.stdout)}
        if len(counters) != 2:
            raise ValueError("missing MAC counter")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"port": device, "wall_ns": wall, "error": str(error)}
    elapsed = time.monotonic_ns() - begin
    return {"port": device, "wall_ns": wall + elapsed // 2, "monotonic_ns": begin + elapsed // 2,
            "sample_ns": elapsed, "counters": counters}


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
origin = tick = time.monotonic()
with output.open("x", encoding="utf-8", buffering=1) as stream, ThreadPoolExecutor(4) as pool:
    while running:
        stream.write(json.dumps({"host": socket.gethostname(), "wall_ns": time.time_ns(),
                                 "ports": list(pool.map(sample, devices))}) + "\n")
        tick += 1
        if time.monotonic() >= tick:
            tick = origin + int(time.monotonic() - origin) + 1
        time.sleep(max(0, tick - time.monotonic()))
