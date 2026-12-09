"""Read just the pinned sample index and selected SWE-TaskFlow trajectories."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re
import time

import pyarrow.parquet as pq
import requests


DATASET = "JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories"
REVISION = "a5ec6ad8428715a689ee62cf7cef82334773c958"
HUB = f"https://huggingface.co/datasets/{DATASET}"
VIEWER = "https://datasets-server.huggingface.co"
SEED = 42
KEYS = ("condition", "model", "run", "instance_id", "status", "resolved", "api_calls", "trial_name")


def request(url, *, method="GET", **options):
    for attempt in range(4):
        try:
            response = requests.request(method, url, timeout=(15, 90), **options)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            if attempt == 3 or (error.response is not None and error.response.status_code == 429):
                raise
            time.sleep(1.5 ** attempt)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


class HttpRange(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0
        self.bytes_read = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, where=0):
        self.position = (0, self.position, self.size)[where] + offset
        if self.position < 0:
            raise ValueError("Negative Parquet read offset")
        return self.position

    def readinto(self, buffer):
        start = self.position
        end = min(start + len(buffer), self.size) - 1
        if end < start:
            return 0
        with request(self.url, headers={"Range": f"bytes={start}-{end}"}, stream=True) as response:
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise IOError(f"Range read was not honored: {expected}")
            content = response.content
        if len(content) != end - start + 1:
            raise IOError("Incomplete Parquet range")
        buffer[:len(content)] = content
        self.position += len(content)
        self.bytes_read += len(content)
        return len(content)


def identity(url):
    headers = request(url, method="HEAD", allow_redirects=False).headers
    return dict(size=int(headers["x-linked-size"]), sha256=headers["x-linked-etag"].strip('"'),
                repository_commit=headers["x-repo-commit"])


def check_shard(pair):
    file, converted = pair
    source_url = f"{HUB}/resolve/{REVISION}/{file}"
    original = identity(source_url)
    mirror = identity(converted["url"])
    assert original["repository_commit"] == REVISION
    assert (original["size"], original["sha256"]) == (mirror["size"], mirror["sha256"]), file
    return original | {"file": file, "url": source_url, "viewer_file": converted["filename"],
                       "viewer_commit": mirror["repository_commit"], "rows": 700,
                       "condition": converted["config"], "model": converted["split"]}


def make_sample(root):
    dataset = request(f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}").json()
    source_paths = {item["rfilename"] for item in dataset["siblings"]}
    assert dataset["sha"] == REVISION and not dataset.get("gated") and not dataset.get("private")
    index = request(f"{VIEWER}/parquet", params={"dataset": DATASET}).json()
    assert not index["pending"] and not index["failed"]
    files = sorted(index["parquet_files"], key=lambda item: (item["config"], item["split"], item["filename"]))
    shards = []
    for mirror in files:
        part = int(Path(mirror["filename"]).stem)
        file = f"data/{mirror['config']}/{mirror['split']}-run{part + 1}.parquet"
        assert file in source_paths
        shards.append((file, mirror))
    assert len(shards) == 36
    with ThreadPoolExecutor(max_workers=12) as executor:
        source_meta = list(executor.map(check_shard, shards))
    population = defaultdict(list)
    for metadata in source_meta:
        population[metadata["condition"], metadata["model"]].append(metadata)
    assert len(population) == 12 and all(len(files) == 3 for files in population.values())
    randomizer = random.Random(SEED)
    order = sorted(population)
    randomizer.shuffle(order)
    candidates = {}
    for key in order:
        files = population[key]
        offsets = randomizer.sample(range(2100), k=50)
        candidates["/".join(key)] = [dict(condition=key[0], model=key[1], run=i//700+1, viewer_row=i,
                                            shard=files[i//700]["file"], row_in_shard=i%700) for i in offsets]
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    readme = request(f"{HUB}/raw/{REVISION}/README.md").content
    (raw / "upstream-README.md").write_bytes(readme)
    write_json(root / "source_manifest.json", dict(
        dataset=DATASET, revision=REVISION, public=True, source=f"{HUB}/tree/{REVISION}",
        companion_task_revision="5d13d3f8b2bb6d44e123c4ba4962104d7d10de66",
        readme_sha256=hashlib.sha256(readme).hexdigest(), population_rows=25200,
        shards=source_meta, candidate_order=["/".join(key) for key in order]))
    return {"seed": SEED, "method": "Random offsets per published model × condition, round-robin quotas, one run per task and at least one recorded API call", "candidate_offsets": candidates,
            "selected": [], "rejected": []}


def parquet_row(entry, shard):
    target = entry["row_in_shard"]
    with io.BufferedReader(HttpRange(shard["url"], shard["size"]), buffer_size=8192) as reader:
        parquet = pq.ParquetFile(reader, pre_buffer=True)
        for index in range(parquet.num_row_groups):
            rows = parquet.metadata.row_group(index).num_rows
            if target < rows:
                table = parquet.read_row_group(index, use_threads=False)
                return table.slice(target, 1).to_pylist()[0], reader.raw.bytes_read
            target -= rows
    raise ValueError("Selected row is outside the pinned Parquet file")


def read_selected(sample, source, end, root):
    shards = {s["file"]: s for s in source["shards"]}
    directory = root / "raw" / "trajectories"
    directory.mkdir(parents=True, exist_ok=True)

    strata = source["candidate_order"]
    used = Counter("/".join((row["condition"], row["model"])) for row in sample["selected"] + sample["rejected"])
    tasks = {row["instance_id"] for row in sample["selected"]}

    def fetch(entry):
        fetch_mode = "viewer_rows"
        total_bytes = 0
        try:
            response = request(f"{VIEWER}/rows", params=dict(dataset=DATASET, config=entry["condition"],
                               split=entry["model"], offset=entry["viewer_row"], length=1))
            total_bytes += len(response.content)
            document = response.json()
            item, = document["rows"]
            if item["row_idx"] != entry["viewer_row"] or item["truncated_cells"] or document["partial"]:
                raise ValueError("Viewer result is incomplete")
            row = item["row"]
            if any(row[key] != entry[key] for key in ("condition", "model", "run")):
                raise ValueError("Viewer and pinned Parquet disagree")
        except (KeyError, ValueError, requests.RequestException):
            row, transferred = parquet_row(entry, shards[entry["shard"]])
            total_bytes += transferred
            fetch_mode = "pinned_parquet"
        assert all(row[k] == entry[k] for k in ("condition", "model", "run"))
        assert len(json.loads(row["messages"])) == row["n_messages"]
        return row, fetch_mode, total_bytes

    with ThreadPoolExecutor(max_workers=10) as executor:
        while len(sample["selected"]) < end:
            start = len(sample["selected"])
            slots = [strata[i % len(strata)] for i in range(start, min(end, start + len(strata)))]
            pending = {key: executor.submit(fetch, sample["candidate_offsets"][key][used[key]]) for key in slots}
            for key in slots:
                while True:
                    entry = sample["candidate_offsets"][key][used[key]]
                    row, mode, transferred = pending[key].result()
                    used[key] += 1
                    entry = entry | {k: row[k] for k in KEYS} | {"raw_retrieval": mode, "raw_bytes_transferred": transferred}
                    if row["instance_id"] not in tasks and row["api_calls"] and row["api_calls"] > 0:
                        index = len(sample["selected"]) + 1
                        recorded = directory / f"{index:03d}.json"
                        payload = canonical(row) + b"\n"
                        temp = recorded.with_suffix(".partial")
                        temp.write_bytes(payload)
                        temp.replace(recorded)
                        sample["selected"].append(entry | dict(selection_position=index, raw_file=recorded.name,
                                                             raw_sha256=hashlib.sha256(payload).hexdigest()))
                        tasks.add(row["instance_id"])
                        write_json(root / "sample_manifest.json", sample)
                        print(f"Sample {index:03d} {key} {mode}", flush=True)
                        break
                    reason = "duplicate_task" if row["instance_id"] in tasks else "no_recorded_calls"
                    sample["rejected"].append(entry | {"reason": reason})
                    pending[key] = executor.submit(fetch, sample["candidate_offsets"][key][used[key]])


def inspect(root, selection):
    evidence = []
    for entry in selection:
        row = json.loads((root / "raw" / "trajectories" / entry["raw_file"]).read_bytes())
        messages = json.loads(row["messages"])
        config = json.loads(row["agent_config"])
        responses = [m for m in messages if m.get("object") == "response" or ("output" in m and "usage" in m)]
        tools = [m for m in messages if m.get("type") == "function_call_output"]
        evidence.append(dict(selection_position=entry["selection_position"], condition=row["condition"],
                             model=row["model_name"], agent_type=config.get("agent_type"),
                             model_type=config.get("model_type"), responses=len(responses), reported_calls=row["api_calls"],
                             record_classes=dict(Counter(m.get("type") or m.get("role") or m.get("object") or "other" for m in messages)),
                             response_output_types=dict(Counter(item["type"] for m in responses for item in m.get("output") or [])),
                             response_timestamps=dict(Counter(key for m in responses for key in ("created_at", "completed_at") if m.get(key) is not None)),
                             tool_extra_keys=dict(Counter(field for m in tools for field in (m.get("extra") or {}))),
                             provider_tools=sum(bool(m.get("tools")) for m in responses)))
    write_json(root / "raw" / "pilot-schema.json", evidence)
    print(json.dumps(evidence, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("pilot", "formal"))
    args = parser.parse_args()
    manifest = args.root / "sample_manifest.json"
    sample = json.loads(manifest.read_bytes()) if manifest.exists() else make_sample(args.root)
    source = json.loads((args.root / "source_manifest.json").read_bytes())
    assert source["revision"] == REVISION and sample["seed"] == SEED
    write_json(manifest, sample)
    end = 8 if args.mode == "pilot" else 100
    read_selected(sample, source, end, args.root)
    write_json(manifest, sample)
    if args.mode == "pilot":
        inspect(args.root, sample["selected"][:end])
    print(f"Archived {end} selected trajectories from {source['revision']}", flush=True)


if __name__ == "__main__":
    main()
