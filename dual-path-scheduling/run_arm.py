"""Run one frozen 32-session replay in its own arm directory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

MANIFEST = "2ae978072f51eaa399613973878dccb6aeee9562df106c9e277ea588e1dc0920"

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("arm", choices=("A", "B", "C"))
args = parser.parse_args()
root = args.root.resolve(strict=True)
if hashlib.sha256((root / "replay_manifest.json").read_bytes()).hexdigest() != MANIFEST:
    raise RuntimeError("frozen replay manifest changed")
checks = [json.loads((root / f"correctness-{p}2/correctness.json").read_text()) for p in ("a", "b")]
for check in checks:
    if any(check[name]["output_tokens"] != 4 for name in ("first", "second")):
        raise RuntimeError("service correctness check did not complete")
if checks[0]["second"]["output_ids_sha256"] != checks[1]["second"]["output_ids_sha256"]:
    raise RuntimeError("remote and local service checks returned different tokens")
if args.arm == "C":
    check = json.loads((root / "correctness-c2/correctness.json").read_text())
    if (check["second"]["output_tokens"] != 4 or
            check["second"]["output_ids_sha256"] != checks[0]["second"]["output_ids_sha256"]):
        raise RuntimeError("bandwidth-aware service check differs from remote-only")
run = root / args.arm
run.mkdir()
for name in ("code", "prompt_ids.jsonl.zst", "replay_manifest.json"):
    (run / name).symlink_to(root / name, target_is_directory=(name == "code"))
cmd = [sys.executable, "-u", str(root / "code/replay.py"), str(run),
       str(root / "code/a1_workload.yaml"), "B3", "--run-id", "dualpath-" + args.arm,
       "--reset-external"]
(run / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
with (run / "process.log").open("x") as stream:
    status = subprocess.run(cmd, cwd=root / "code", stdout=stream, stderr=subprocess.STDOUT).returncode
(run / "process.exit").write_text(str(status) + "\n")
if status != 0:
    raise SystemExit(status)
print(f"arm {args.arm} completed")
