"""Stop only the services recorded by this experiment and capture a receipt."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def members(pgid):
    result = subprocess.run(["ps", "-o", "pid=,stat=", "-g", str(pgid)],
                            capture_output=True, text=True, check=False)
    return {int(parts[0]) for line in result.stdout.splitlines()
            if len(parts := line.split()) >= 2 and not parts[1].startswith("Z")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    receipt = []
    tracked = {}
    for prefix in ("P", "D", "pair"):
        for rank in range(8):
            directory = args.root / f"{prefix}{rank}"
            if not (directory / "service.pid").exists():
                continue
            pid = int((directory / "service.pid").read_text())
            active = members(pid)
            if not active:
                receipt.append({"instance": directory.name, "pid": pid, "result": "already_stopped"})
                continue
            for member in active:
                proc = Path("/proc") / str(member)
                try:
                    env = (proc / "environ").read_bytes().split(b"\0")
                    marker = f"EXP2_TRACE_INSTANCE={directory.name}".encode()
                    if marker not in env or os.getpgid(member) != pid:
                        raise RuntimeError(f"unverified member {member} in group {pid}")
                except FileNotFoundError:
                    continue
            os.killpg(pid, signal.SIGTERM)
            tracked[pid] = (directory.name, active)
    deadline = time.monotonic() + 45
    while tracked and time.monotonic() < deadline:
        for pid in list(tracked):
            if not members(pid):
                name, _ = tracked.pop(pid)
                receipt.append({"instance": name, "pid": pid, "result": "terminated"})
        time.sleep(.5)
    for pid, (name, before) in tracked.items():
        remaining = members(pid)
        if not remaining <= before:
            raise RuntimeError(f"group {pid} gained unverified members")
        if remaining:
            os.killpg(pid, signal.SIGKILL)
        receipt.append({"instance": name, "pid": pid, "result": "killed_after_timeout", "members": sorted(remaining)})
    if (args.root / "master.pid").exists():
        pid = int((args.root / "master.pid").read_text())
        proc = Path("/proc") / str(pid)
        if proc.exists():
            env = (proc / "environ").read_bytes().split(b"\0")
            expected = f"MOONCAKE_CONFIG_PATH={args.root / 'store.json'}".encode()
            if expected not in env:
                raise RuntimeError("unverified Store Master process")
            os.killpg(pid, signal.SIGTERM)
            receipt.append({"instance": "master", "pid": pid, "result": "termination_sent"})
    (args.root / "stop-ports").touch()
    time.sleep(2)
    smi = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=30)
    (args.root / "npu-after.txt").write_text(smi.stdout)
    shaper = {}
    for rank in sorted(map(int, json.loads((args.root / "shaper-before.json").read_text()))):
        readback = subprocess.run(["npc-hccn-shaper", "get", "-i", str(rank)],
                                  capture_output=True, text=True, timeout=20)
        shaper[str(rank)] = {"returncode": readback.returncode, "readback": readback.stdout.strip()}
    (args.root / "shaper-after.json").write_text(json.dumps(shaper, indent=2) + "\n")
    idle = [rank for rank in sorted(map(int, shaper)) if f"No running processes found in NPU {rank} " in smi.stdout]
    result = {"instances": receipt, "idle_devices": idle, "npu_smi_returncode": smi.returncode,
              "port_shaper_readback": shaper,
              "npu_smi": smi.stdout}
    (args.root / "shutdown.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"instances": receipt, "idle_devices": idle}))


if __name__ == "__main__":
    main()
