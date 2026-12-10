"""Publish partial derived results and hashes after an interrupted run."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1]).resolve(strict=True)
dest = Path(sys.argv[2]).resolve()
if dest.exists():
    raise FileExistsError(dest)
dest.mkdir(parents=True)
shutil.copytree(root / "interrupted-analysis", dest / "analysis")
shutil.copytree(root / "interrupted-figures", dest / "figures")
shutil.copyfile(root / "bandwidth-calibration.json", dest / "bandwidth-calibration.json")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


manifest = {
    "experiment": "dual-path-scheduling", "status": "interrupted",
    "replay_manifest_sha256": sha(root / "replay_manifest.json"),
    "p_node_archive_sha256": sha(root / "node-112.tar.gz"),
    "client_log_sha256": {arm: sha(root / arm / "B3/client.jsonl") for arm in "ABC"},
    "d_node_archive": None,
    "limitations": ["C formal window incomplete", "D-side raw traces unavailable after pod eviction",
                    "A contains 4 observed same-request H2D restorations after preemption"],
}
(dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
paths = sorted(p for p in dest.rglob("*") if p.is_file())
(dest / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(dest).as_posix()}\n" for p in paths),
                                 encoding="utf-8")
print(f"published {len(paths)} partial evidence files")
