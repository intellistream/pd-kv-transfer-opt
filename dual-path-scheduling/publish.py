"""Publish derived evidence without prompts, generated tokens or host secrets."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil


KINDS = {
    "dual_path_plan", "kv_load_planned", "kv_load_selected", "kv_child_recving_finished",
    "kv_load_ready", "kv_nonselected_recving_ignored", "decode_wait_remote_kv_start",
    "decode_kv_ready", "dram_job_planned", "dram_dma_submitted", "dram_dma_complete",
    "h2d_dim_exchange_issued", "transfer_queue_enter", "transfer_api_enter", "transfer_api_return",
    "transfer_rank_done", "transfer_completion_consumed", "decode_request_finished",
}
FIELDS = {
    "engine_id", "instance_role", "event_type", "request_id", "rank_id", "timestamp_monotonic_ns",
    "transfer_id", "job_id", "direction", "transfer_bytes", "duration_ms", "status", "connector",
    "connector_index", "token_offset", "token_count", "selected_tokens", "load_async",
    "remaining_connectors", "policy", "hbm_tokens", "total_tokens", "local_hit_tokens", "h2d_tokens",
    "rdma_tokens", "remote_coverage_verified", "h2d_available_at", "rdma_available_at", "p_ready_at",
    "predicted_h2d_finish", "predicted_rdma_finish", "h2d_backend", "h2d_begin_ns", "h2d_api_ms",
    "remote_cache_tokens", "cache_ready_tokens", "descriptor_count",
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("destination", type=Path)
parser.add_argument("--available-d-arms", default="ABC")
parser.add_argument("--historical-node-112", type=Path)
args = parser.parse_args()
if not set(args.available_d_arms) <= set("ABC"):
    raise ValueError("unknown arm in D trace availability")
root = args.root.resolve(strict=True)
destination = args.destination.resolve()
if destination.exists():
    raise FileExistsError(destination)
destination.mkdir(parents=True)
for name in ("analysis", "figures"):
    shutil.copytree(root / name, destination / name)
if (root / "bandwidth-calibration.json").exists():
    shutil.copyfile(root / "bandwidth-calibration.json", destination / "bandwidth-calibration.json")
with gzip.open(destination / "state_events.jsonl.gz", "wt", encoding="utf-8") as output:
    markers = tuple('"' + name + '"' for name in KINDS)
    for node, engines in (("112", ("P0", "P1")), ("180", ("D0", "D1"))):
        for engine in engines:
            for index, path in enumerate(sorted((root / "nodes" / node / engine / "trace").glob("events-*.jsonl"))):
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if '"event_type"' not in line or not any(marker in line for marker in markers):
                            continue
                        event = json.loads(line)
                        if event.get("event_type") not in KINDS:
                            continue
                        ident = event.get("request_id", "")
                        if (not ("dualpath-" in ident or ident == "offload")
                                and event.get("event_type") not in {"dram_dma_submitted", "dram_dma_complete",
                                                                    "h2d_dim_exchange_issued"}):
                            continue
                        clean = {key: event[key] for key in FIELDS if key in event}
                        if clean.get("transfer_id"):
                            clean["transfer_id"] = hashlib.sha256(
                                str(clean["transfer_id"]).encode()).hexdigest()[:24]
                        clean["trace_stream"] = f"{engine}-stream{index}"
                        output.write(json.dumps(clean, separators=(",", ":")) + "\n")
manifest = {
    "experiment": "dual-path-scheduling", "policies": {"A": "remote-only", "B": "local-first",
                                                           "C": "bandwidth-aware"},
    "session_count": 32, "formal_seconds": 600, "warmup_seconds": 300, "drain_seconds": 120,
    "replay_manifest_sha256": digest(root / "replay_manifest.json"),
    "node_archives": {name: digest(root / name) for name in ("node-112.tar.gz", "node-180.tar.gz")},
    "d_trace_available_by_arm": {arm: arm in args.available_d_arms for arm in "ABC"},
    "client_trace_sha256": {arm: digest(root / arm / "B3/client.jsonl") for arm in "ABC"},
    "note": "Raw prompts, generated token IDs, full device captures and launch environment stay in CPU archive.",
}
if args.historical_node_112:
    manifest["historical_node_112_sha256"] = digest(args.historical_node_112)
if set(args.available_d_arms) != set("ABC"):
    manifest["comparison_limit"] = ("C used replacement D devices; unavailable historical D traces "
                                    "cannot establish zero transfer or overlap.")
(destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
paths = sorted(p for p in destination.rglob("*") if p.is_file())
(destination / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(destination).as_posix()}\n"
                                                  for p in paths), encoding="utf-8")
print(f"published {len(paths)} evidence files")
