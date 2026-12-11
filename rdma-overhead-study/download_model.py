"""Download one pinned model revision, preserving node disk safety headroom."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def file_digest(path, kind, size):
    digest = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "git-sha1":
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--minimum-free-gib", type=int, default=45)
    args = parser.parse_args()
    meta = json.loads(args.manifest.read_text())
    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".rdma-study-model.json"
    identity = {"repo": meta["repo"], "revision": meta["revision"]}
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise RuntimeError("existing model directory belongs to a different revision")
    if not marker.exists() and any(destination.iterdir()):
        raise RuntimeError("refusing to populate an existing nonempty model directory")
    marker.write_text(json.dumps(identity) + "\n")
    minimum = args.minimum_free_gib * 2**30
    for spec in meta["files"]:
        target = destination / spec["name"]
        partial = destination / (spec["name"] + ".partial")
        if target.exists():
            if target.stat().st_size != spec["size"] or file_digest(target, spec["kind"], spec["size"]) != spec["digest"]:
                raise RuntimeError(f"existing model file failed verification: {target.name}")
            print(f"verified existing {target.name}", flush=True)
            continue
        if shutil.disk_usage(destination).free < minimum:
            raise RuntimeError("model disk is below the configured free-space reserve")
        url = f"https://hf-mirror.com/{meta['repo']}/resolve/{meta['revision']}/{spec['name']}"
        print(f"downloading {spec['name']} ({spec['size']} bytes)", flush=True)
        process = subprocess.Popen(["curl", "--fail", "--location", "--silent", "--show-error",
                                    "--retry", "4", "--connect-timeout", "30", "--speed-limit", "1024",
                                    "--speed-time", "120", "--continue-at", "-", "--output", str(partial), url])
        while process.poll() is None:
            if shutil.disk_usage(destination).free < minimum:
                process.terminate()
                process.wait(timeout=20)
                raise RuntimeError("download stopped to preserve free-space reserve")
            time.sleep(2)
        if process.returncode:
            raise RuntimeError(f"download failed: {spec['name']}, exit {process.returncode}")
        if partial.stat().st_size != spec["size"] or file_digest(partial, spec["kind"], spec["size"]) != spec["digest"]:
            raise RuntimeError(f"downloaded file failed verification: {spec['name']}")
        os.replace(partial, target)
        print(f"verified {spec['name']}", flush=True)
    (destination / ".rdma-study-model-ready.json").write_text(json.dumps(identity) + "\n")
    print("model revision verified", flush=True)


if __name__ == "__main__":
    main()
