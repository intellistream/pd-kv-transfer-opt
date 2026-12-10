"""Prepare and detached-launch the single EXP2-C.2 B3 formal replay."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone


PYTHON = Path("/root/pd-kv-transfer/runs/exp1-swe-taskflow-20261208-r1/.venv/bin/python")


def prepare(source, root):
    root.mkdir()
    (root / "code").mkdir()
    (root / "baseline").mkdir()
    for name in ("replay_manifest.json", "legal_requests.jsonl", "prompt_ids.jsonl.zst",
                 "EXP2_C_REPORT.md"):
        shutil.copyfile(source / name, root / name)
    for name in ("replay.py", "prepare_replay.py", "a1_workload.yaml"):
        shutil.copyfile(source / "code" / name, root / "code" / name)
    metadata = {
        "run_id": root.name,
        "source_run": source.name,
        "baseline_run": "exp2-c-20261209-r1",
        "arm": "B3",
        "sessions": 32,
        "formal_window_seconds": 600,
        "repeat_count": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256": __import__("hashlib").sha256(
            (source / "replay_manifest.json").read_bytes()
        ).hexdigest(),
    }
    (root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def child(root):
    (root / "B3").mkdir()
    stdout = (root / "matrix-process.log").open("xb")
    command = [
        str(PYTHON), "-u", str(root / "code/replay.py"), str(root),
        str(root / "code/a1_workload.yaml"), "B3",
        "--run-id", root.name, "--reset-external",
    ]
    process = subprocess.run(command, cwd=root / "code", stdout=stdout,
                             stderr=subprocess.STDOUT)
    (root / "B3/process.exit").write_text(str(process.returncode) + "\n")
    if process.returncode == 0 and (root / "B3/client.jsonl").exists():
        (root / "matrix-completed.txt").write_text(
            datetime.now(timezone.utc).isoformat() + "\n"
        )
    return process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    root = args.root.resolve()
    if args.child:
        raise SystemExit(child(root))
    prepare(source, root)
    stdout = (root / "launcher.log").open("xb")
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), str(source), str(root), "--child"],
        stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (root / "matrix.pid").write_text(str(process.pid) + "\n")
    (root / "process-started.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    print(process.pid)


if __name__ == "__main__":
    main()
