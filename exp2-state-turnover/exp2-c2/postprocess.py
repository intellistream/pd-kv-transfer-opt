"""Extract node evidence and run the EXP2-C.2 CPU analysis pipeline."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile


PYTHON = Path("/root/pd-kv-transfer/runs/exp1-swe-taskflow-20261208-r1/.venv/bin/python")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("c_baseline", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if not (root / "matrix-completed.txt").exists():
        raise RuntimeError("formal replay is incomplete")
    nodes = root / "nodes"
    nodes.mkdir(exist_ok=True)
    for label in ("112", "180"):
        archive = root / f"node-{label}.tar.gz"
        output = nodes / label
        if output.exists():
            continue
        output.mkdir()
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(output, filter="data")
    baseline = root / "baseline"
    baseline.mkdir(exist_ok=True)
    for name in ("requests.csv", "throughput.csv"):
        destination = baseline / name
        if not destination.exists():
            shutil.copyfile(args.c_baseline / "analysis" / name, destination)
    commands = [
        [str(PYTHON), "-u", "code/analyze.py", "."],
        [str(PYTHON), "-u", "code/analyze_turnover.py", "."],
        [str(PYTHON), "-u", "code/plot.py", "."],
    ]
    logs = []
    for command in commands:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True)
        logs.append({"command": command[2:], "exit": result.returncode,
                     "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]})
        if result.returncode:
            (root / "postprocess-error.json").write_text(__import__("json").dumps(logs, indent=2) + "\n")
            raise RuntimeError(f"analysis command failed: {command[2:]}")
    public = root / "public-evidence"
    if public.exists():
        raise FileExistsError(public)
    subprocess.run([str(PYTHON), "-u", "code/publish.py", ".", "public-evidence"],
                   cwd=root, check=True)
    subprocess.run(["tar", "-czf", "public-evidence.tar.gz", "-C", "public-evidence", "."],
                   cwd=root, check=True)
    evidence = {
        "run_id": root.name,
        "node_archives": {f"node-{label}.tar.gz": digest(root / f"node-{label}.tar.gz")
                          for label in ("112", "180")},
        "published_archive_sha256": digest(root / "public-evidence.tar.gz"),
        "commands": logs,
    }
    (root / "postprocess.json").write_text(__import__("json").dumps(evidence, indent=2) + "\n")
    print(__import__("json").dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
