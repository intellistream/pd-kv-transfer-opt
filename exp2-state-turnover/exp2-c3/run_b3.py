"""Run the single 32-session C.3 replay from the frozen C.2 workload."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


MANIFEST_SHA256 = "2ae978072f51eaa399613973878dccb6aeee9562df106c9e277ea588e1dc0920"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    manifest = hashlib.sha256((root / "replay_manifest.json").read_bytes()).hexdigest()
    if manifest != MANIFEST_SHA256:
        raise ValueError("C.2 workload manifest differs")
    correctness = json.loads((root / "correctness/correctness.json").read_text())
    if any(correctness[round_name]["output_tokens"] != 4 for round_name in ("first", "second")):
        raise ValueError("Two-round service check did not return the requested tokens")
    (root / "B3").mkdir()
    with (root / "matrix-process.log").open("x") as log:
        result = subprocess.run(
            [sys.executable, "-u", str(root / "code/replay.py"), str(root),
             str(root / "code/a1_workload.yaml"), "B3",
             "--run-id", root.name, "--reset-external"],
            cwd=root / "code", stdout=log, stderr=subprocess.STDOUT,
        )
    (root / "B3/process.exit").write_text(f"{result.returncode}\n")
    if result.returncode == 0 and (root / "B3/client.jsonl").is_file():
        (root / "matrix-completed.txt").write_text("B3 complete\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
