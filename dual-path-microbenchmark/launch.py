"""Start independent rank workers from the archived experiment environment."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

root, role = Path(sys.argv[1]).resolve(strict=True), sys.argv[2]
port = int(sys.argv[3]) if role == "destination" else None
expected_host = {"source": "host-192-168-0-84", "destination": "host-192-168-0-6"}[role]
if socket.gethostname() != expected_host:
    raise RuntimeError("unexpected experiment node")
assigned = sorted(int(m.group(1)) for p in Path("/dev").glob("davinci*")
                  if (m := re.fullmatch(r"davinci(\d+)", p.name)))
if len(assigned) != 4:
    raise RuntimeError("expected four assigned NPU devices")
smi = subprocess.check_output(["npu-smi", "info"], text=True)
if any(f"No running processes found in NPU {card} " not in smi for card in assigned):
    raise RuntimeError("an assigned device is in use")
device_file = root / "physical-devices.json"
if device_file.exists() and json.loads(device_file.read_text()) != assigned:
    raise RuntimeError("physical devices changed since the prior completed trials")
if not device_file.exists():
    device_file.write_text(json.dumps(assigned) + "\n")
receipt = root / ("npu-smi-before.txt" if not (root / "npu-smi-before.txt").exists()
                  else f"npu-smi-restart-{__import__('time').time_ns()}.txt")
receipt.write_text(smi)
python = "/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic/bin/python"
for rank, card in enumerate(assigned):
    prefix = ("P" if role == "source" else "D") + str(rank // 2)
    environment = (Path("/var/tmp/exp2-b-20261209-r1") / prefix / "environment_variables.json"
                   if role == "source" else
                   Path("/root/pd-kv-transfer/restore-inputs-20261210") / prefix / "environment_variables.json")
    saved = json.loads(environment.read_text())
    env = {key: val for key, val in saved.items() if isinstance(val, str)
           and key != "python_executable" and not key.startswith(("EXP2", "DUAL_PATH"))}
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(rank)
    env["PYTHONPATH"] = "/var/tmp/exp2-c-20261209-r1/packages"
    env["PYTHONNOUSERSITE"] = "1"
    host = "192.168.0.84" if role == "source" else "192.168.0.6"
    argv = [python, "-u", str(root / "code/worker.py"), role, str(root), str(rank), str(card), host]
    if port:
        argv += ["--port", str(port)]
    with (root / f"{role}-{rank}.log").open("ab") as log:
        log.write(b"\n--- worker launch ---\n")
        log.flush()
        pid = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True).pid
    (root / f"{role}-{rank}.pid").write_text(str(pid) + "\n")
    print(role, rank, "started", flush=True)
