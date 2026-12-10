"""Continue the unchanged 1 Hz sampler in a new file between arms."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path(sys.argv[1]).resolve(strict=True)
pid_path = root / "ports.pid"
pid = int(pid_path.read_text())
proc = Path(f"/proc/{pid}")
script = root / "code/sample_ports.py"
if proc.exists():
    argv = [part.decode() for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
    if argv:
        if os.getsid(pid) != pid or str(script) not in argv or str(root / "ports.jsonl") not in argv:
            raise RuntimeError("sampler identity does not match experiment")
        os.killpg(pid, signal.SIGTERM)
        for _ in range(50):
            if not proc.exists() or (proc / "stat").read_text().split()[2] == "Z":
                break
            time.sleep(.1)
        else:
            raise RuntimeError("original sampler did not exit")
output = root / "ports.part2.jsonl"
if output.exists():
    raise FileExistsError(output)
(root / "ports.part1.pid").write_text(str(pid) + "\n")
with (root / "ports.part2.log").open("xb") as log:
    new_pid = subprocess.Popen([sys.executable, str(script), str(output)], cwd=root,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True).pid
temp = root / "ports.pid.new"
temp.write_text(str(new_pid) + "\n")
temp.replace(pid_path)
print(f"continued port sampler: {pid} -> {new_pid}")
