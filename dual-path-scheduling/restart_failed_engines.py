"""Restart exited engine launchers without truncating mirrored logs."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve(strict=True)
plans = json.loads((root / "run-plan.json").read_text())
for name in sys.argv[2:]:
    if name not in plans or name not in {"P0", "P1", "D0", "D1"}:
        raise ValueError(name)
    directory = root / name
    old_pid = int((directory / "service.pid").read_text())
    process = Path(f"/proc/{old_pid}/stat")
    if process.exists() and process.read_text().split(") ", 1)[1][0] != "Z":
        raise RuntimeError(f"{name} still running: {old_pid}")
    with (directory / "serve.log").open("ab") as log:
        log.write(b"\n--- restarting after environment restoration ---\n")
        log.flush()
        pid = subprocess.Popen(plans[name]["argv"], env=plans[name]["env"],
                               stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True).pid
    (directory / "service.pid").write_text(f"{pid}\n")
    print(name, pid, flush=True)
