"""Launch a prepared, mirrored node and its existing 1 Hz port sampler."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve(strict=True)
plans = json.loads((root / "run-plan.json").read_text())
for name, plan in plans.items():
    out = root / name
    with (out / "serve.log").open("xb") as log:
        pid = subprocess.Popen(plan["argv"], env=plan["env"], stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True).pid
    (out / "service.pid").write_text(f"{pid}\n")
    print(name, pid, flush=True)
devices = json.loads((root / "physical-devices.json").read_text())
with (root / "ports.log").open("xb") as log:
    pid = subprocess.Popen([sys.executable, str(root / "code/sample_ports_restored.py"),
                            str(root / "ports.jsonl"), json.dumps(devices)],
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           start_new_session=True).pid
(root / "ports.pid").write_text(f"{pid}\n")
print("sampler", pid, flush=True)
