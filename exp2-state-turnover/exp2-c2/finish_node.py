"""Stop a completed EXP2-C.2 node and write release receipts."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
from urllib.request import ProxyHandler, build_opener


NODES = {
    "host-192-168-0-84": ("192.168.0.84", {"P0": 8100, "P1": 8101}),
    "host-192-168-0-6": ("192.168.0.6", {"D0": 8200, "D1": 8201}),
}


def proc(pid, name):
    return [part.decode() for part in Path(f"/proc/{pid}/{name}").read_bytes().split(b"\0") if part]


def group(pid):
    result = subprocess.run(["ps", "-o", "pid=,stat=", "-g", str(pid)],
                            check=False, capture_output=True, text=True)
    return [int(row.split()[0]) for row in result.stdout.splitlines()
            if not row.split()[1].startswith("Z")]


def idle(host, port):
    with build_opener(ProxyHandler({})).open(f"http://{host}:{port}/metrics", timeout=5) as response:
        text = response.read().decode()
    counts = re.findall(r"^vllm:num_requests_(?:running|waiting)\{[^\n]*\}\s+([\d.]+)$", text, re.M)
    if len(counts) != 2 or any(float(value) for value in counts):
        raise RuntimeError(f"{host}:{port} is not idle: {counts}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    host, engines = NODES[socket.gethostname()]
    plans = {}
    cards = set()
    for name, port in engines.items():
        (root / f"{name}-final-idle.metrics").write_text(idle(host, port))
        pid = int((root / name / "service.pid").read_text())
        launch = json.loads((root / name / "launch_config.json").read_text())
        if os.getsid(pid) != pid or proc(pid, "cmdline") != launch["argument_vector"]:
            raise RuntimeError(f"{name}: service identity changed")
        plans[name] = (pid, group(pid))
        cards.update(int(card["physical_id"]) for card in launch["device_mapping"])
    if "P0" in engines:
        for index in (0, 1):
            name = f"pair{index}"
            pid = int((root / name / "service.pid").read_text())
            argv = proc(pid, "cmdline")
            if (os.getsid(pid) != pid or not any(Path(arg).name == "exp2_native_proxy.py" for arg in argv)
                    or argv[argv.index("--port") + 1] != str(8000 + index)):
                raise RuntimeError(f"{name}: proxy identity changed")
            plans[name] = (pid, group(pid))
    sample_pid = int((root / "ports.pid").read_text())
    if group(sample_pid):
        if os.getsid(sample_pid) != sample_pid:
            raise RuntimeError("sampler identity changed")
        os.kill(sample_pid, signal.SIGTERM)
    for pid, members in plans.values():
        if group(pid) != members:
            raise RuntimeError(f"process group changed before stop: {pid}")
    for pid, _ in plans.values():
        os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + 45
    while any(group(pid) for pid, _ in plans.values()) and time.monotonic() < deadline:
        time.sleep(1)
    for pid, known in plans.values():
        remains = group(pid)
        if not set(remains) <= set(known):
            raise RuntimeError(f"unexpected process appeared in group {pid}: {remains}")
        if remains:
            os.killpg(pid, signal.SIGKILL)
    deadline = time.monotonic() + 30
    while any(group(pid) for pid, _ in plans.values()) and time.monotonic() < deadline:
        time.sleep(1)
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    (root / "npu-smi-final.txt").write_text(smi)
    released = all(f"No running processes found in NPU {card} " in smi for card in cards)
    receipt = {
        "services_exited": not any(group(pid) for pid, _ in plans.values()),
        "sampler_exited": not group(sample_pid),
        "devices_released": released,
        "physical_cards": sorted(cards),
    }
    (root / "shutdown.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if not all(receipt[key] for key in ("services_exited", "sampler_exited", "devices_released")):
        raise RuntimeError(receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
