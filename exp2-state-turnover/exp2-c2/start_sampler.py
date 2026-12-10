"""Start the node-local 1 Hz MAC counter sampler for the active C.2 run."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
args = parser.parse_args()
root = args.root.resolve(strict=True)
code = Path(__file__).resolve().parent
script = code / "sample_ports.py"
if not script.exists():
    raise RuntimeError(f"missing {script}")
stdout = (root / "ports.log").open("xb")
process = subprocess.Popen(
    [sys.executable, str(script), str(root / "ports.jsonl")],
    cwd=root, stdin=subprocess.DEVNULL, stdout=stdout,
    stderr=subprocess.STDOUT, start_new_session=True,
)
(root / "ports.pid").write_text(str(process.pid) + "\n")
print(process.pid)
