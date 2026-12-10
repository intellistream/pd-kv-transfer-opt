"""Create the node-private evidence archive for EXP2-C.2 without caches."""

import argparse
import hashlib
from pathlib import Path
import socket
import tarfile


LABEL = {"host-192-168-0-84": "112", "host-192-168-0-6": "180"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    label = LABEL[socket.gethostname()]
    output = root / f"node-{label}.tar.gz"
    if output.exists():
        raise FileExistsError(output)
    excluded = {"vllm-cache", "__pycache__"}
    with tarfile.open(output, "w:gz", compresslevel=6) as archive:
        for name in ("code", "P0", "P1", "D0", "D1", "pair0", "pair1"):
            path = root / name
            if path.exists():
                archive.add(path, arcname=name,
                            filter=lambda info: None if Path(info.name).name in excluded else info)
        for path in sorted(root.iterdir()):
            if not path.is_file() or path == output:
                continue
            if path.name.startswith(("ports.", "npu-smi", "shutdown", "launch", "cache-")):
                archive.add(path, arcname=path.name)
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    print(f"{output}\t{output.stat().st_size}\t{digest.hexdigest()}")


if __name__ == "__main__":
    main()
