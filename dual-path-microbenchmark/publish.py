"""Create a shareable evidence bundle while keeping node internals private."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
root, out = args.root.resolve(strict=True), args.destination.resolve()
if out.exists():
    raise FileExistsError(out)
out.mkdir(parents=True)
for name in ("trials.jsonl", "ratios.json", "complete.json"):
    shutil.copyfile(root / name, out / name)
for name in ("analysis", "figures"):
    shutil.copytree(root / name, out / name)
manifest = {
    "experiment": "h2d-rdma-aggregation",
    "npu": "Ascend 910B2", "source_ranks": 4, "destination_ranks": 4,
    "transport": "Mooncake Ascend Direct sync read",
    "host_memory": "pinned page-first DRAM",
    "h2d": "transfer_kv_dim_exchange / aclrtMemcpy2dAsync",
    "continuous_h2d": "one 2-D DMA per GiB, 256 contiguous rows of 4 MiB",
    "kv_layout": {"components": 96, "bytes_per_component_page": 131072,
                  "bytes_per_logical_block": 12582912, "mapping": "deterministic shuffled destination pages"},
    "sizes_gib_per_rank": [12, 24, 36], "warmups_per_group": 1, "formal_trials_per_group": 5,
    "timing": "earliest rank start to last rank completion; preparation and full verification excluded",
    "verification": "full transferred buffer compared after all four ranks complete",
    "node_archives_sha256": {node: digest(root / f"node-{node}.tar.gz") for node in ("112", "180")},
    "note": "Node archives, machine configuration and process logs remain in the CPU workspace.",
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
files = sorted(path for path in out.rglob("*") if path.is_file())
(out / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in files), encoding="utf-8")
print(f"published {len(files)} evidence files")
