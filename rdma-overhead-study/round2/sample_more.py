"""Extend the existing pinned SWE-TaskFlow sample without duplicating tasks."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, default=400)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("swe_sample", args.root / "scripts" / "sample_trajectories.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sample = json.loads((args.root / "sample_manifest.json").read_text())
    source = json.loads((args.root / "source_manifest.json").read_text())
    if source["revision"] != module.REVISION or sample["seed"] != module.SEED:
        raise ValueError("source dataset identity or sampling seed changed")
    shards = {item["file"]: item for item in source["shards"]}
    strata = source["candidate_order"]
    used = Counter("/".join((row["condition"], row["model"]))
                   for row in sample["selected"] + sample["rejected"])
    tasks = {row["instance_id"] for row in sample["selected"]}
    directory = args.root / "raw" / "trajectories"

    def fetch(entry):
        try:
            response = module.request(
                f"{module.VIEWER}/rows",
                params=dict(dataset=module.DATASET, config=entry["condition"],
                            split=entry["model"], offset=entry["viewer_row"], length=1))
            document = response.json()
            item, = document["rows"]
            if (item["row_idx"] != entry["viewer_row"] or item["truncated_cells"]
                    or document["partial"]):
                raise ValueError("viewer row is incomplete")
            row = item["row"]
            if any(row[key] != entry[key] for key in ("condition", "model", "run")):
                raise ValueError("viewer identity differs from pinned source")
            return row, "viewer_rows", len(response.content)
        except (KeyError, ValueError, module.requests.RequestException):
            row, transferred = module.parquet_row(entry, shards[entry["shard"]])
            return row, "pinned_parquet", transferred

    with ThreadPoolExecutor(max_workers=16) as executor:
        while len(sample["selected"]) < args.count:
            batch = []
            for offset in range(3):
                for key in strata:
                    position = used[key] + offset
                    if position < len(sample["candidate_offsets"][key]):
                        entry = sample["candidate_offsets"][key][position]
                        batch.append((key, entry, executor.submit(fetch, entry)))
            if not batch:
                print("All pinned candidate offsets were exhausted", flush=True)
                break
            for key, original, future in batch:
                if len(sample["selected"]) >= args.count:
                    break
                row, mode, transferred = future.result()
                if (any(row[k] != original[k] for k in ("condition", "model", "run"))
                        or len(json.loads(row["messages"])) != row["n_messages"]):
                    raise ValueError("retrieved trajectory failed identity or completeness checks")
                used[key] += 1
                entry = original | {k: row[k] for k in module.KEYS} | {
                    "raw_retrieval": mode, "raw_bytes_transferred": transferred}
                if row["instance_id"] in tasks or not row.get("api_calls"):
                    reason = "duplicate_task" if row["instance_id"] in tasks else "no_recorded_calls"
                    sample["rejected"].append(entry | {"reason": reason})
                else:
                    index = len(sample["selected"]) + 1
                    target = directory / f"{index:03d}.json"
                    payload = module.canonical(row) + b"\n"
                    temp = target.with_suffix(".partial")
                    temp.write_bytes(payload)
                    temp.replace(target)
                    sample["selected"].append(entry | {
                        "selection_position": index, "raw_file": target.name,
                        "raw_sha256": hashlib.sha256(payload).hexdigest()})
                    tasks.add(row["instance_id"])
                    print(f"Sample {index:03d} {key} {mode}", flush=True)
                module.write_json(args.root / "sample_manifest.json", sample)
    sample["sampling_extension"] = {"target": args.count, "selected": len(sample["selected"]),
                                    "candidate_offsets_exhausted": len(sample["selected"]) < args.count}
    module.write_json(args.root / "sample_manifest.json", sample)
    print(f"Archived {len(sample['selected'])} independent source tasks", flush=True)


if __name__ == "__main__":
    main()
