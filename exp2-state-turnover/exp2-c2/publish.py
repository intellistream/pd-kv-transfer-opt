"""Export experiment evidence suitable for the project Git repository."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from analyze import lines
from analyze_turnover import ENGINES, LAYOUT, formal_windows


EVENT_FIELDS = {
    "event_type", "request_id", "timestamp_monotonic_ns", "timestamp_wall_ns", "engine_id",
    "rank_id", "job_id", "direction", "transfer_bytes", "duration_ms", "descriptor_count",
    "device_start_ms", "device_end_ms", "wait_ns", "fence_start_ns", "status",
    "capacity_bytes", "blocks", "capacity_blocks", "occupied_blocks", "pending_write_blocks",
    "evictable_blocks", "selected_tokens", "connector", "batch_id", "device_duration_ms",
    "scheduled_tokens", "cache_hit_tokens", "remote_cache_tokens", "connector_index",
    "token_offset", "token_count", "remaining_connectors",
}
EVENT_NAMES = {
    "dram_capacity", "dram_cache_reset", "dram_pool_sample", "dram_blocks_evicted",
    "dram_job_planned", "dram_dma_submitted", "dram_dma_complete", "dram_dma_fence",
    "transfer_api_enter", "transfer_api_return", "transfer_queue_enter", "kv_load_selected",
    "kv_load_planned", "kv_child_recving_finished", "kv_load_ready", "kv_release_only_recving",
    "kv_nonselected_recving_ignored", "decode_cache_lookup", "transfer_completion_consumed",
    "prefill_queue_enter", "prefill_scheduled", "prefill_kv_ready", "prefill_wait_remote_kv_start",
    "decode_queue_enter", "decode_wait_remote_kv_start", "decode_kv_ready", "decode_scheduled",
    "prefill_request_finished", "decode_request_finished",
}


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(data)
    return sha256.hexdigest()


def export_events(root, target):
    with gzip.open(target, "wt", encoding="utf-8") as stream:
        for node, engines in LAYOUT.items():
            for engine in engines:
                if engine not in ENGINES:
                    continue
                for file in sorted((root / "nodes" / node / engine / "trace").glob("events-*.jsonl")):
                    for event in lines(file):
                        kind = event["event_type"]
                        if kind not in EVENT_NAMES and not kind.endswith("_forward_device_span"):
                            continue
                        item = {key: val for key, val in event.items() if key in EVENT_FIELDS and val is not None}
                        if event.get("device_clock"):
                            item["device_clock"] = f"{engine}-rank-{event['rank_id']}"
                        if "batch_id" in item:
                            item["batch_id"] = item["batch_id"].rsplit(":", 1)[-1]
                        if event.get("transfer_id"):
                            fields = event["transfer_id"].split(":")
                            item["transfer_id"] = ":".join((fields[0], fields[1], fields[-1]))
                        stream.write(json.dumps(item, separators=(",", ":")) + "\n")


def config_summary(root):
    summary = {}
    for node, engines in LAYOUT.items():
        for engine in engines:
            if engine not in ENGINES:
                continue
            launch = json.loads((root / "nodes" / node / engine / "launch_config.json").read_bytes())
            config = launch["connector_config"]
            summary[engine] = {
                "HBM_blocks_including_null": launch["hbm_blocks"],
                "connector_module_path": config.get("kv_connector_module_path"),
                "connectors_in_priority_order": [
                    {"name": part["kv_connector"], "role": part["kv_role"]}
                    | ({"local_cache_settings": part["kv_connector_extra_config"]}
                       if part["kv_connector"] == "OffloadingConnector" else {})
                    for part in config["kv_connector_extra_config"]["connectors"]
                ],
            }
    return summary


def copy_task_table(source, destination):
    with source.open(encoding="utf-8", newline="") as rows, destination.open(
        "w", encoding="utf-8", newline=""
    ) as output:
        reader = csv.DictReader(rows)
        writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row.get("device_clock"):
                row["device_clock"] = f"{row['engine']}-rank-{row['rank']}"
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not (args.run / "matrix-completed.txt").exists():
        raise RuntimeError("Evidence requires the completed formal matrix")
    args.output.mkdir()
    for folder, names in (
        ("analysis", ("comparison.csv", "state_turnover.csv", "resources_with_dram.csv",
                      "matched_c_c2.csv", "task_events.csv", "throughput.csv", "latency.csv",
                      "evidence.json", "turnover_evidence.json", "write_overlap_by_request.csv",
                      "request_sources.csv", "source_summary.csv", "concurrent_sources.csv")),
        ("figures", tuple(p.name for p in sorted((args.run / "figures").glob("figure*")))),
    ):
        (args.output / folder).mkdir()
        for name in names:
            src, dst = args.run / folder / name, args.output / folder / name
            if name == "task_events.csv":
                copy_task_table(src, dst)
            else:
                shutil.copyfile(src, dst)
    export_events(args.run, args.output / "state_events.jsonl.gz")
    manifest = {
        "run_id": args.run.name, "formal_windows_wall_ns": formal_windows(args.run),
        "hbm_block_tokens": 128, "context_tokens": 131072, "TP": 2, "YaRN_factor": 4.0,
        "source_manifest_sha256": digest(args.run / "replay_manifest.json"),
        "runtime_configuration": config_summary(args.run),
        "raw_sources_sha256": {f"node-{node}.tar.gz": digest(args.run / f"node-{node}.tar.gz") for node in LAYOUT},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files = sorted(p for p in args.output.rglob("*") if p.is_file())
    receipts = "".join(f"{digest(p)}  {p.relative_to(args.output).as_posix()}\n" for p in files)
    (args.output / "SHA256SUMS").write_text(receipts, encoding="utf-8")


if __name__ == "__main__":
    main()
