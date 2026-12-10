"""Hash selected node evidence or verify its CPU mirror after services stop."""
import argparse
import hashlib
import json
from pathlib import Path

from trace_mirror import files


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("receipt", type=Path)
parser.add_argument("--verify", action="store_true")
args = parser.parse_args()
root = args.root.resolve(strict=True)
if args.verify:
    expected = json.loads(args.receipt.read_text())
    actual = {p.relative_to(root).as_posix(): digest(p) for p in files(root)}
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        changed = sorted(key for key in actual.keys() & expected.keys() if actual[key] != expected[key])
        raise RuntimeError(f"mirror mismatch: missing={missing}, extra={extra}, changed={changed}")
    print(f"verified {len(actual)} mirrored files")
else:
    manifest = {p.relative_to(root).as_posix(): digest(p) for p in files(root)}
    args.receipt.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"hashed {len(manifest)} source files")
