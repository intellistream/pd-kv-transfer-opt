"""Start one persistent CPU-side trace mirror client."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("node", choices=("112", "180"))
parser.add_argument("host")
args = parser.parse_args()
root = args.root.resolve(strict=True)
private = root / "mirror-private"
descriptor = private / f"{args.node}.json"
if not descriptor.is_file():
    raise FileNotFoundError(descriptor)
pid_file = root / f"mirror-{args.node}.pid"
if pid_file.exists():
    raise FileExistsError(pid_file)
dest = root / "nodes" / args.node
dest.mkdir(parents=True, exist_ok=True)
with (root / f"mirror-{args.node}.log").open("xb") as log:
    process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("trace_mirror.py")),
                                "pull", "--host", args.host, "--descriptor", str(descriptor),
                                "--destination", str(dest), "--status", str(root / f"mirror-{args.node}.status"),
                                "--stop-file", str(root / f"mirror-{args.node}.stop")],
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
pid_file.write_text(str(process.pid) + "\n")
print(f"mirror client {args.node} started", flush=True)
