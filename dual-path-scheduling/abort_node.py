"""Stop only process groups belonging to a failed experiment launch."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import deploy

root = Path(sys.argv[1]).resolve(strict=True)
host = socket.gethostname()
_, engines = deploy.NODES[host]
names = list(engines) + (["pair0", "pair1"] if "P0" in engines else [])
targets = []
for name in names:
    pidfile = root / name / "service.pid"
    if not pidfile.exists():
        continue
    pid = int(pidfile.read_text())
    proc = Path(f"/proc/{pid}")
    if not proc.exists():
        continue
    argv = [x.decode() for x in (proc / "cmdline").read_bytes().split(b"\0") if x]
    if not argv:
        continue
    if os.getsid(pid) != pid:
        raise RuntimeError(f"{name}: wrong process session")
    if name.startswith(("P", "D")):
        expected = json.loads((root / name / "launch_config.json").read_text())["argument_vector"]
        if argv != expected:
            raise RuntimeError(f"{name}: process identity mismatch")
    elif not any(str(root / name / "exp2_native_proxy.py") == x for x in argv):
        raise RuntimeError(f"{name}: proxy identity mismatch")
    targets.append((name, pid))
sampler_file = root / "ports.pid"
if sampler_file.exists():
    pid = int(sampler_file.read_text())
    proc = Path(f"/proc/{pid}")
    if proc.exists():
        argv = [x.decode() for x in (proc / "cmdline").read_bytes().split(b"\0") if x]
        if argv and os.getsid(pid) == pid and str(root / "code/sample_ports.py") in argv:
            targets.append(("ports", pid))
        elif argv:
            raise RuntimeError("sampler identity mismatch")
for _, pid in targets:
    os.killpg(pid, signal.SIGTERM)
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    alive = []
    for _, pid in targets:
        states = subprocess.run(["ps", "-o", "stat=", "-g", str(pid)],
                                capture_output=True, text=True).stdout.splitlines()
        if any(line.strip() and not line.strip().startswith("Z") for line in states):
            alive.append(pid)
    if not alive:
        break
    time.sleep(1)
else:
    raise RuntimeError(f"process groups did not exit: {alive}")
smi = subprocess.check_output(["npu-smi", "info"], text=True)
(root / "failed-run-npu-smi-final.txt").write_text(smi)
(root / "failed-run-shutdown.json").write_text(json.dumps({"terminated": targets}, indent=2) + "\n")
print(json.dumps({"terminated": targets}), flush=True)
