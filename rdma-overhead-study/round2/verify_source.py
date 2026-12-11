"""Verify that dataset viewer shards still match the pinned source objects."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("sampler", args.source / "scripts/sample_trajectories.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    manifest = json.loads((args.source / "source_manifest.json").read_text())
    converted = mod.request(f"{mod.VIEWER}/parquet", params={"dataset": mod.DATASET}).json()
    if converted["pending"] or converted["failed"]:
        raise ValueError("viewer conversion is incomplete")
    indexed = {(x["config"], x["split"], x["filename"]): x for x in converted["parquet_files"]}

    def verify(item):
        key = (item["condition"], item["model"], item["viewer_file"])
        other = mod.identity(indexed[key]["url"])
        if (other["size"], other["sha256"]) != (item["size"], item["sha256"]):
            raise ValueError(f"viewer shard differs from pinned source: {item['file']}")
        return item["file"]

    with ThreadPoolExecutor(max_workers=8) as executor:
        checked = list(executor.map(verify, manifest["shards"]))
    out = {"dataset": mod.DATASET, "revision": mod.REVISION,
           "viewer_shards_matching_pinned_sha256": len(checked)}
    (args.source / "viewer_verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
