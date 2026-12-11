"""Freeze independent SWE-TaskFlow session segments for an eight-pair replay."""

import argparse
from array import array
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import sys

import zstandard


CONTEXT = 131072
BLOCK = 128
BYTES_PER_TOKEN = 147456  # Qwen3-8B BF16, 36 layers, 8 KV heads, head dimension 128, TP1.
SEED = 42


def read_rows(path):
    if path.suffix == ".zst":
        with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(
            source, read_across_frames=True
        ) as stream, io.TextIOWrapper(stream, encoding="utf-8") as text:
            yield from map(json.loads, text)
    else:
        with path.open(encoding="utf-8") as text:
            yield from map(json.loads, text)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_bytes(ids):
    result = array("I", ids)
    if sys.byteorder == "big":
        result.byteswap()
    return result.tobytes()


def legal(row):
    return row["reference_output_token_count"] > 0 and row["context_total_tokens"] <= CONTEXT


def candidates_by_session(sessions, grouped):
    result = {}
    for sid, rows in grouped.items():
        info = sessions[sid]
        if info["recorded_model_calls"] != info["source_reported_model_calls"]:
            continue
        rows.sort(key=lambda row: row["round_id"])
        if [row["round_id"] for row in rows] != list(range(1, len(rows) + 1)):
            continue
        segments, current = [], []
        for row in rows:
            if not legal(row) or (current and (
                current[-1]["next_request_dependency"] != row["request_id"] or
                row["parent_request_id"] != current[-1]["request_id"]
            )):
                if current:
                    segments.append(current)
                current = []
            if legal(row):
                current.append(row)
        if current:
            segments.append(current)
        choices = []
        for segment in segments:
            for index, row in enumerate(segment):
                part = segment[index:]
                if (49152 <= row["input_token_count"] <= 65536 and len(part) >= 2 and
                        sum(item["input_token_count"] >= 49152 for item in part) >= 2):
                    choices.append(part)
                    break
        if choices:
            # Favor retaining a contiguous source history, without generating copies.
            result[sid] = max(choices, key=lambda part: (min(len(part), 8), len(part)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("processed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sessions", type=int, default=80)
    args = parser.parse_args()
    if args.sessions <= 0 or args.sessions % 8:
        raise ValueError("the initial session count must be a positive multiple of eight")
    identity = json.loads((args.processed / "identity.json").read_text())
    if identity["tensor_parallel_size"] != 1 or identity["context_tokens"] != CONTEXT:
        raise ValueError("unexpected workload tokenizer configuration")
    infos = {row["session_id"]: row for row in read_rows(args.processed / "sessions.jsonl")}
    grouped = defaultdict(list)
    for row in read_rows(args.processed / "request_metrics.jsonl"):
        grouped[row["session_id"]].append(row)
    if len(infos) != identity["sampled_independent_trajectories"] or set(infos) != set(grouped):
        raise ValueError("reconstructed session inventory is incomplete")
    options = candidates_by_session(infos, grouped)
    if len(options) < args.sessions:
        raise ValueError(f"only {len(options)} independent sessions satisfy the replay criteria")
    order = sorted(options)
    random.Random(SEED).shuffle(order)
    # Prefer sustained real sessions whose observed rounds fall in the target
    # range; keep each source segment intact and retain every other candidate.
    sustained = [sid for sid in order if len(options[sid]) >= 8]
    if len(sustained) >= args.sessions:
        sustained.sort(key=lambda sid: (
            sum(49152 <= row["input_token_count"] <= 65536 for row in options[sid]) / len(options[sid]),
            len(options[sid])), reverse=True)
        initial = sustained[:args.sessions]
    else:
        initial = order[:args.sessions]
    initial_set = set(initial)
    reserve = [sid for sid in order if sid not in initial_set]
    peak = lambda sid: max(math.ceil(row["context_total_tokens"] / BLOCK) for row in options[sid])
    initial_pairs = {f"pair{i}": [] for i in range(8)}
    for sid in sorted(initial, key=peak, reverse=True):
        pair = min((p for p in initial_pairs if len(initial_pairs[p]) < args.sessions // 8),
                   key=lambda p: (sum(peak(item) for item in initial_pairs[p]), p))
        initial_pairs[pair].append(sid)
    reserve_pairs = {p: [] for p in initial_pairs}
    for sid in reserve:
        pair = min(reserve_pairs, key=lambda p: (len(reserve_pairs[p]), p))
        reserve_pairs[pair].append(sid)
    gaps = [r["response_to_next_start_seconds"] for rows in grouped.values() for r in rows
            if legal(r) and r["response_to_next_start_seconds"] is not None
            and r["response_to_next_start_seconds"] >= 0]
    median_gap = statistics.median(gaps)
    keys = ("request_id", "round_id", "parent_request_id", "next_request_dependency",
            "input_token_count", "reference_output_token_count", "data_quality_flags",
            "previous_input_lcp_tokens", "previous_context_lcp_tokens", "estimated_logical_kv_bytes")
    plan, wanted = {}, {}
    for pair in initial_pairs:
        for sid in initial_pairs[pair] + reserve_pairs[pair]:
            rounds = []
            for index, row in enumerate(options[sid]):
                original = row["response_to_next_start_seconds"]
                wait = 0 if index == 0 else median_gap if original is None else max(0, original)
                item = {k: row[k] for k in keys} | {
                    "recorded_wait_seconds": original, "wait_seconds": wait,
                    "wait_source": "session_start" if index == 0 else "missing_median" if original is None else "observed",
                    "resident_blocks": math.ceil(row["context_total_tokens"] / BLOCK),
                }
                rounds.append(item)
                wanted[item["request_id"]] = item
            plan[sid] = {"pair": pair, "task_id": infos[sid]["task_id"], "rounds": rounds,
                         "first_source_round": rounds[0]["round_id"], "peak_resident_blocks": peak(sid)}
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / "prompt_ids.jsonl.zst"
    pending = set(wanted)
    with archive.open("xb") as out, zstandard.ZstdCompressor(level=3).stream_writer(out, closefd=False) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8") as sink:
        for row in read_rows(args.processed / "requests.jsonl.zst"):
            ident = row["request_id"]
            if ident not in pending:
                continue
            item, ids = wanted[ident], row["input_token_ids"]
            if any(item[k] != row[k] for k in keys) or len(ids) != item["input_token_count"]:
                raise ValueError(f"reconstructed request metadata differs: {ident}")
            item["token_ids_uint32le_sha256"] = hashlib.sha256(token_bytes(ids)).hexdigest()
            sink.write(json.dumps([ident, ids], separators=(",", ":")) + "\n")
            pending.remove(ident)
    if pending:
        raise ValueError(f"{len(pending)} selected requests are missing")
    runs = {p: {"initial_sessions": ids,
                "initial_block_sum": sum(plan[sid]["rounds"][0]["resident_blocks"] for sid in ids),
                "sum_of_session_peak_blocks": sum(peak(sid) for sid in ids)}
            for p, ids in initial_pairs.items()}
    manifest = {"seed": SEED, "context_limit": CONTEXT, "block_tokens": BLOCK,
                "kv_bytes_per_token_per_rank": BYTES_PER_TOKEN,
                "selection": "Independent continuous source segments beginning at 48–64K; prefer at least eight rounds and a high fraction of observed rounds in that range, with all other candidates reserved.",
                "workload": {"source_sessions": len(infos), "candidate_sessions": len(options),
                             "initial_sessions": len(initial), "reserve_sessions": len(reserve)},
                "timing": {"warmup_seconds": 60, "formal_seconds": 1800, "drain_seconds": 120,
                           "launch_interval_seconds": 1, "missing_wait_median_seconds": median_gap},
                "source_sha256": {name: sha256(args.processed / name) for name in (
                    "requests.jsonl.zst", "request_metrics.jsonl", "sessions.jsonl", "identity.json")},
                "prompt_archive_sha256": sha256(archive), "runs": {"B3": runs},
                "sessions": plan, "reserve_sessions": reserve_pairs}
    (args.output / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"workload": manifest["workload"], "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
