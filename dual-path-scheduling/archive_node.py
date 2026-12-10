"""Archive current and failed node runs, excluding compilation caches."""
import argparse
import hashlib
from pathlib import Path
import tarfile


parser = argparse.ArgumentParser()
parser.add_argument("current", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--failed", type=Path, action="append", default=[])
args = parser.parse_args()
current = args.current.resolve(strict=True)
if args.output.exists():
    raise FileExistsError(args.output)


def include(info):
    names = Path(info.name).parts
    return None if any(name in {"vllm-cache", "__pycache__", "relay"} for name in names) else info


def add_run(archive, source, prefix):
    for name in ("code", "P0", "P1", "D0", "D1", "pair0", "pair1"):
        path = source / name
        if path.exists():
            archive.add(path, arcname=f"{prefix}{name}", filter=include)
    for path in sorted(source.iterdir()):
        if path.is_file() and (path.name.startswith(("ports.", "npu-smi", "shutdown", "failed-run-", "barrier-"))
                               or path.name == "policy.json"):
            archive.add(path, arcname=f"{prefix}{path.name}", filter=include)


with tarfile.open(args.output, "x:gz", compresslevel=6) as archive:
    add_run(archive, current, "")
    for failed in args.failed:
        failed = failed.resolve(strict=True)
        add_run(archive, failed, f"failed-attempts/{failed.name}/")
digest = hashlib.sha256()
with args.output.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
print(f"{args.output}\t{args.output.stat().st_size}\t{digest.hexdigest()}")
