"""Launch the clock calibration server used by the CPU-side sampler."""

import argparse
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("address")
parser.add_argument("label")
args = parser.parse_args()
root = args.root.resolve(strict=True)
challenge = secrets.token_hex(32)
stdout = (root / f"clock-{args.label}-server.log").open("wb")
process = subprocess.Popen([
    sys.executable, str(Path(__file__).resolve().parent / "measure_clock.py"),
    args.address, challenge, "--samples", "24",
], stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True)
(root / f"clock-{args.label}-server.pid").write_text(str(process.pid) + "\n")
deadline = time.monotonic() + 10
while time.monotonic() < deadline:
    lines = (root / f"clock-{args.label}-server.log").read_text(errors="replace").splitlines()
    if lines:
        descriptor = {"port": int(lines[0]), "challenge": challenge, "address": args.address,
                      "server_pid": process.pid}
        (root / f"clock-{args.label}-descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n")
        print(json.dumps(descriptor))
        raise SystemExit(0)
    if process.poll() is not None:
        raise RuntimeError((root / f"clock-{args.label}-server.log").read_text(errors="replace"))
    time.sleep(.2)
raise TimeoutError("clock server did not start")
