"""Release only the completed EXP2-C services and collect shutdown receipts."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess

from deploy import NODES, proc, process_group, stop_previous, validate_idle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    host, engines = NODES[socket.gethostname()]
    plans = {}
    for name, port in engines.items():
        out = root / name
        (out / "final-idle.metrics").write_text(validate_idle(f"http://{host}:{port}"))
        pid = int((out / "service.pid").read_text())
        launched = json.loads((out / "launch_config.json").read_bytes())["argument_vector"]
        if os.getsid(pid) != pid or proc(pid, "cmdline") != launched:
            raise RuntimeError(f"{name}: process identity differs from EXP2-C launch")
        plans[name] = (pid, process_group(pid))
    if "P0" in engines:
        for j in range(2):
            name = f"pair{j}"
            out = root / name
            pid = int((out / "service.pid").read_text())
            cwd = Path(f"/proc/{pid}/cwd").resolve(strict=True)
            argv = proc(pid, "cmdline")
            if (os.getsid(pid) != pid or cwd != root
                    or not any(Path(arg).name == "exp2_native_proxy.py" for arg in argv)
                    or argv[argv.index("--port") + 1] != str(8000 + j)):
                raise RuntimeError(f"{name}: process identity differs from EXP2-C proxy")
            plans[name] = (pid, process_group(pid))
    sampler = int((root / "ports.pid").read_text())
    if process_group(sampler):
        cwd = Path(f"/proc/{sampler}/cwd").resolve(strict=True)
        argv = proc(sampler, "cmdline")
        if os.getsid(sampler) != sampler or cwd != root or "code/sample_ports.py" not in argv:
            raise RuntimeError("Port sampler identity differs from EXP2-C launch")
        os.kill(sampler, signal.SIGTERM)
    stop_previous(plans, "EXP2-C")
    cards = [card["physical_id"] for name in engines for card in
             json.loads((root / f"{name}-device_mapping.json").read_text())]
    for card in cards:
        readback = subprocess.check_output(["hccn_tool", "-i", str(card), "-shaping", "-g"], text=True)
        (root / f"final-shaping-{card}.txt").write_text(readback)
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    (root / "npu-smi-final.txt").write_text(smi)
    free = all(f"No running processes found in NPU {card} " in smi for card in cards)
    (root / "shutdown.json").write_text(json.dumps({
        "engines_and_proxies_exited": True, "devices_released": free,
        "sampler_exited": not process_group(sampler),
    }, indent=2))
    if not free:
        raise RuntimeError("Device release receipt incomplete after service shutdown")


if __name__ == "__main__":
    main()
