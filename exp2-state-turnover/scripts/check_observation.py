"""Verify that the CPU samples join to both rank transfers and the native scheduler."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import statistics
from tempfile import TemporaryDirectory

from latency_components import metrics


def clock_ranges(paths):
    ip_domains = {"192.168.0.84": "host-192-168-0-84", "192.168.0.6": "host-192-168-0-6"}
    by_host = defaultdict(list)
    for path in paths:
        samples = read_jsonl(path)
        fastest = min(samples, key=lambda row: row["roundtrip_ns"])
        by_host[ip_domains[fastest["remote_host"]]].append(fastest)
    return {
        host: (min(row["offset_lower_ns"] for row in samples), max(row["offset_upper_ns"] for row in samples))
        for host, samples in by_host.items()
    }


def canonical_id(identifier):
    match = re.fullmatch(r"cmpl-(.*)-0-[0-9a-f]{8}", identifier or "")
    return match[1] if match else identifier


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def index_trace(db, paths, request_ids):
    db.execute("CREATE TABLE events(request_id TEXT, event TEXT)")
    for path in paths:
        def relevant_lines():
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.endswith("\n"):
                        raise ValueError(f"Incomplete JSONL line in {path}")
                    event = json.loads(line)
                    identifier = canonical_id(event["request_id"])
                    if identifier in request_ids:
                        yield identifier, line

        db.executemany("INSERT INTO events VALUES (?, ?)", relevant_lines())
    db.execute("CREATE INDEX event_request_ids ON events(request_id)")


def validate(request, events, require_device=False, clocks=None):
    event_counts = defaultdict(list)
    for event in events:
        event_counts[event["event_type"]].append(event)
    problems = []
    versions = {event.get("config_hash") for entries in event_counts.values() for event in entries}
    if versions and versions != {None} and versions != {request["config_hash"]}:
        problems.append("server/client configuration hash mismatch")
    for role in ("prefill", "decode"):
        lookups = event_counts[f"{role}_cache_lookup"]
        if not lookups or any(entry.get("cache_hit_tokens") != 0 for entry in lookups):
            problems.append(f"missing or nonzero {role} local cache count")
    if event_counts["request_preempted"]:
        problems.append("scheduler preemption")
    for name in (
        "proxy_request_arrival", "prefill_request_send", "prefill_response_received", "decode_request_send",
        "proxy_first_token_forwarded", "decode_wait_remote_kv_start", "transfer_completion_consumed",
        "decode_kv_ready",
    ):
        if len(event_counts[name]) != 1:
            problems.append(f"{name} occurred {len(event_counts[name])} times")

    start = {e["transfer_id"]: e for e in event_counts["transfer_api_enter"]}
    end = {e["transfer_id"]: e for e in event_counts["transfer_api_return"]}
    if len(end) != 2 or start.keys() != end.keys() or {e["rank_id"] for e in end.values()} != {0, 1}:
        problems.append("missing rank transfer interval")
    if any(not isinstance(entry.get("status"), int) or entry["status"] < 0 for entry in end.values()):
        problems.append("failed transfer")
    consumed = event_counts["transfer_completion_consumed"]
    ready = event_counts["decode_kv_ready"]
    if end and consumed and ready:
        dependent = list(end.values()) + consumed + ready
        if len({event["clock_domain"] for event in dependent}) != 1 or (
            max(e["timestamp_monotonic_ns"] for e in end.values()) > consumed[0]["timestamp_monotonic_ns"]
            or consumed[0]["timestamp_monotonic_ns"] > ready[0]["timestamp_monotonic_ns"]
        ):
            problems.append("Decode consumed or used state out of order")
    generated = sum(e["output_tokens"] for e in event_counts["decode_token_generated"])
    if generated != request["output_tokens"]:
        problems.append(f"Decode emitted {generated} engine tokens but client received {request['output_tokens']}")
    bytes_moved = sum(e.get("transfer_bytes") or 0 for e in end.values())
    if not bytes_moved:
        problems.append("empty KV transfer")
    elapsed = None
    if start and end:
        elapsed = (max(e["timestamp_monotonic_ns"] for e in end.values())
                   - min(e["timestamp_monotonic_ns"] for e in start.values())) / 1e6
    duration_by_role = {}
    for role in ("prefill", "decode"):
        spans = event_counts[f"{role}_forward_device_span"]
        results = {e["batch_id"]: e for e in spans if e.get("device_duration_ms") is not None}
        submits = event_counts[f"{role}_forward_submit"]
        if results and submits and {e["batch_id"] for e in submits} == results.keys():
            ranks = defaultdict(float)
            for entry in results.values():
                ranks[entry["rank_id"]] += entry["device_duration_ms"]
            if ranks.keys() == {0, 1}:
                duration_by_role[role] = dict(sorted(ranks.items()))
        if require_device and role not in duration_by_role:
            problems.append(f"incomplete {role} device forward spans")
    if not request["valid"]:
        problems.append("client validity failed")
    chunks = request["token_chunks"]
    boundaries = [chunk["monotonic_ns"] for chunk in chunks]
    intervals = [(current - previous) / 1e6 for previous, current in zip(boundaries, boundaries[1:])]
    if request.get("timestamp_granularity") != "token":
        intervals = []
    return metrics(request, event_counts, duration_by_role, clocks) | {
        "request_id": request["request_id"], "pair": request["pair"], "input_tokens": request["input_tokens"],
        "output_tokens": request["output_tokens"], "kind": request["kind"], "seed": request["seed"],
        "ordinal": request["ordinal"], "request_sent_ns": request["request_sent_ns"],
        "last_token_ns": boundaries[-1] if boundaries else None, "itl_ms": intervals,
        "response_finished_ns": request.get("response_finished_ns"),
        "ttft_ms": request.get("ttft_ms"),
        "ttst_ms": request.get("ttst_ms"), "tpot_ms": request.get("tpot_ms"), "e2e_ms": request.get("e2e_ms"),
        "transfer_payload_bytes": bytes_moved, "transfer_api_window_ms": elapsed,
        "forward_device_span_ms_by_role_and_rank": duration_by_role,
        "valid": not problems, "issues": problems,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("client", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("server_traces", nargs="+", type=Path)
    parser.add_argument("--require-device", action="store_true")
    parser.add_argument("--clock", action="append", type=Path, default=[])
    args = parser.parse_args()
    requests = read_jsonl(args.client)
    result = []
    clocks = clock_ranges(args.clock)
    with TemporaryDirectory(dir=args.output.parent, prefix=".trace-index-") as temp_dir:
        db = sqlite3.connect(Path(temp_dir) / "trace.db")
        try:
            index_trace(db, args.server_traces, {r["request_id"] for r in requests})
            with args.output.open("x", encoding="utf-8") as file:
                for request in requests:
                    entries = db.execute("SELECT event FROM events WHERE request_id = ?", (request["request_id"],))
                    sample = validate(request, map(lambda row: json.loads(row[0]), entries), args.require_device, clocks)
                    result.append(sample)
                    file.write(json.dumps(sample, separators=(",", ":")) + "\n")
        finally:
            db.close()
    valid = [r for r in result if r["valid"]]
    measured = [r for r in valid if r["kind"] == "measured"] or valid
    summary = {"total": len(result), "valid": len(valid), "failed": len(result)-len(valid)}
    for key in ("e2e_ms", "ttft_ms", "ttst_ms", "tpot_ms", "transfer_api_window_ms"):
        values = [r[key] for r in measured if r[key] is not None]
        if values:
            summary[key + "_median"] = statistics.median(values)
    print(json.dumps(summary, indent=2))
    for item in result:
        if not item["valid"]:
            print(item["request_id"], item["issues"])
    if len(valid) != len(result):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
