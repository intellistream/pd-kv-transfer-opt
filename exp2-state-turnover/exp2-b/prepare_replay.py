"""Freeze nested EXP2-B session plans from the full EXP1 token archive."""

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
SEED = 42
STRATA = ((16384, 32768), (32768, 65536), (65536, CONTEXT))
RUNS = {"B1": 4, "B2": 8, "B3": 16}
INITIAL_STRATA = (0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0)


def read_rows(path):
    if path.suffix == ".zst":
        with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(
            source, read_across_frames=True
        ) as stream, io.TextIOWrapper(stream, encoding="utf-8") as lines:
            yield from map(json.loads, lines)
    else:
        with path.open(encoding="utf-8") as lines:
            yield from map(json.loads, lines)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_bytes(tokens):
    values = array("I", tokens)
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


def save(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def legal(row):
    return row["reference_output_token_count"] > 0 and row["context_total_tokens"] <= CONTEXT


def export_legal_history(source, root):
    manifest = json.loads((root / "replay_manifest.json").read_bytes())
    archive = source / "requests.jsonl.zst"
    if sha256(archive) != manifest["source_sha256"][archive.name]:
        raise ValueError("EXP1 archive differed from the frozen replay source")
    out = root / "requests-128k.jsonl.zst"
    if out.exists():
        raise FileExistsError(out)
    partial = root / "requests-128k.jsonl.zst.partial"
    exported = 0
    with partial.open("xb") as target, zstandard.ZstdCompressor(level=3).stream_writer(
        target, closefd=False
    ) as compressed, io.TextIOWrapper(compressed, encoding="utf-8") as stream:
        for row in read_rows(archive):
            if legal(row):
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                exported += 1
    if exported != manifest["workload"]["legal_calls"]:
        raise ValueError("128K legal export differed from the frozen count")
    partial.replace(out)
    save(root / "legal-history-export.json", {
        "requests": exported, "max_context_tokens": CONTEXT, "source_sha256": sha256(archive),
        "file": out.name, "sha256": sha256(out),
    })


def segments(rows):
    part = []
    for row in rows:
        if not legal(row):
            if part:
                yield part
            part = []
            continue
        if part and (part[-1]["next_request_dependency"] != row["request_id"]
                     or row["parent_request_id"] != part[-1]["request_id"]):
            yield part
            part = []
        part.append(row)
    if part:
        yield part


def choose_sessions(by_session, sessions):
    rng = random.Random(SEED)
    options = {}
    for sid in sorted(by_session):
        info = sessions[sid]
        rows = by_session[sid]
        if len(rows) != info["source_reported_model_calls"] or len(rows) != info["recorded_model_calls"]:
            continue
        if [row["round_id"] for row in rows] != list(range(1, len(rows) + 1)):
            continue
        if any(right["parent_request_id"] != left["request_id"]
               or left["next_request_dependency"] != right["request_id"]
               for left, right in zip(rows, rows[1:])):
            continue
        choices = defaultdict(list)
        for part in segments(rows):
            for offset, row in enumerate(part[:-1]):
                if row["round_id"] == 1:
                    continue
                for index, (lo, hi) in enumerate(STRATA):
                    if lo <= row["input_token_count"] < hi:
                        choices[index].append(part[offset:])
        for stratum, candidates in choices.items():
            maximum = min(8, max(map(len, candidates)))
            options.setdefault(sid, {})[stratum] = rng.choice(
                [part for part in candidates if len(part) >= maximum]
            )

    order = list(options)
    rng.shuffle(order)
    # Match scarce strata first using augmenting paths, preserving unique sessions
    # and exactly the same stratum counts for each fixed pair at each load.
    slots = [(pair, index, stratum) for pair in range(2) for index, stratum in enumerate(INITIAL_STRATA)]
    pools = {stratum: sorted(
        (sid for sid in order if stratum in options[sid]),
        key=lambda sid: -min(8, len(options[sid][stratum])),
    ) for stratum in range(len(STRATA))}
    owners = {}

    def assign(slot, seen):
        for sid in pools[slot[2]]:
            if sid in seen:
                continue
            seen.add(sid)
            if sid not in owners or assign(owners[sid], seen):
                owners[sid] = slot
                return True
        return False

    for slot in sorted(slots, key=lambda item: len(pools[item[2]])):
        if not assign(slot, set()):
            raise ValueError(f"Cannot fill balanced nested sets. Unique candidates by stratum: "
                             f"{[len(pool) for pool in pools.values()]}")
    by_slot = {slot: sid for sid, slot in owners.items()}
    initial = {f"pair{pair}": [
        (by_slot[(pair, index, stratum)], stratum)
        for index, stratum in enumerate(INITIAL_STRATA)
    ] for pair in range(2)}
    reserves = {"pair0": [], "pair1": []}
    for stratum, pool in pools.items():
        for sid in pool:
            if sid in owners:
                continue
            pair = min(reserves, key=lambda p: (
                sum(selected == stratum for _, selected in reserves[p]), len(reserves[p])
            ))
            reserves[pair].append((sid, stratum))
            owners[sid] = (pair, -1, stratum)
    for reserve in reserves.values():
        rng.shuffle(reserve)
    return options, initial, reserves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--export-legal-history", action="store_true",
                        help="Publish full legal input histories from the already frozen source")
    args = parser.parse_args()
    source = args.processed
    if args.export_legal_history:
        export_legal_history(source, args.run)
        return
    sessions = {row["session_id"]: row for row in read_rows(source / "sessions.jsonl")}
    by_session = defaultdict(list)
    for row in read_rows(source / "request_metrics.jsonl"):
        by_session[row["session_id"]].append(row)
    if set(by_session) != set(sessions) or len(sessions) != 100 or sum(map(len, by_session.values())) != 4120:
        raise ValueError("EXP1 did not contain the expected 100 sessions and 4,120 requests")
    for rows in by_session.values():
        rows.sort(key=lambda row: row["round_id"])
    gaps = [row["response_to_next_start_seconds"] for rows in by_session.values() for row in rows
            if legal(row) and row["response_to_next_start_seconds"] is not None
            and row["response_to_next_start_seconds"] >= 0]
    median_gap = statistics.median(gaps)
    candidates, initial, reserves = choose_sessions(by_session, sessions)
    keys = ("request_id", "round_id", "parent_request_id", "next_request_dependency",
            "input_token_count", "reference_output_token_count", "data_quality_flags",
            "previous_input_lcp_tokens", "previous_context_lcp_tokens", "estimated_logical_kv_bytes")
    plan = {}
    selected_ids = {}
    for pair in initial:
        for sid, stratum in initial[pair] + reserves[pair]:
            rounds = []
            for index, row in enumerate(candidates[sid][stratum]):
                original = row["response_to_next_start_seconds"]
                wait = 0 if index == 0 else median_gap if original is None else max(0, original)
                reason = ("session_start" if index == 0 else "missing_median" if original is None
                          else "negative_clamped" if original < 0 else "observed")
                item = {key: row[key] for key in keys} | {
                    "recorded_wait_seconds": original, "wait_seconds": wait, "wait_source": reason,
                    "resident_blocks": math.ceil(row["context_total_tokens"] / BLOCK),
                }
                rounds.append(item)
                selected_ids[item["request_id"]] = item
            plan[sid] = {"pair": pair, "stratum": STRATA[stratum], "rounds": rounds,
                         "task_id": sessions[sid]["task_id"],
                         "peak_resident_blocks": max(item["resident_blocks"] for item in rounds)}
    args.run.mkdir(parents=True, exist_ok=True)
    prompts_path = args.run / "prompt_ids.jsonl.zst"
    archive_path = source / "requests.jsonl.zst"
    remaining = set(selected_ids)
    legal_ids = set()
    with prompts_path.open("wb") as target, zstandard.ZstdCompressor(level=3).stream_writer(
        target, closefd=False
    ) as compressed, io.TextIOWrapper(compressed, encoding="utf-8") as output:
        for row in read_rows(archive_path):
            ident = row["request_id"]
            if legal(row):
                legal_ids.add(ident)
            if ident not in selected_ids:
                continue
            item = selected_ids[ident]
            if not legal(row) or any(item[key] != row[key] for key in keys):
                raise ValueError(f"Metadata differed for {ident}")
            tokens = row["input_token_ids"]
            if len(tokens) != item["input_token_count"]:
                raise ValueError(f"Invalid input length for {ident}")
            item["token_ids_uint32le_sha256"] = hashlib.sha256(token_bytes(tokens)).hexdigest()
            output.write(json.dumps([ident, tokens], separators=(",", ":")) + "\n")
            remaining.remove(ident)
    expected_legal = {row["request_id"] for rows in by_session.values() for row in rows if legal(row)}
    if remaining or legal_ids != expected_legal:
        raise ValueError("Full token archive did not match the replay ledger")
    with (args.run / "legal_requests.jsonl").open("w", encoding="utf-8") as output:
        for sid, rows in sorted(by_session.items()):
            for row in rows:
                if legal(row):
                    output.write(json.dumps({key: row[key] for key in keys} | {"session_id": sid}) + "\n")
    run_plan = {}
    for run, count in RUNS.items():
        run_plan[run] = {}
        for pair, pool in initial.items():
            active = [sid for sid, _ in pool[:count]]
            run_plan[run][pair] = {
                "initial_sessions": active,
                "initial_block_sum": sum(plan[sid]["rounds"][0]["resident_blocks"] for sid in active),
                "sum_of_session_peak_blocks": sum(plan[sid]["peak_resident_blocks"] for sid in active),
            }
    manifest = {
        "seed": SEED, "context_limit": CONTEXT, "block_tokens": BLOCK,
        "selection": "Exact source call counts and consecutive dependencies. Seeded stratum assignment "
                     "prioritizes up to eight contiguous legal calls, including the entry call.",
        "workload": {"sessions": len(sessions), "calls": sum(map(len, by_session.values())),
                     "legal_calls": len(legal_ids), "candidate_sessions": len(candidates)},
        "timing": {"warmup_seconds": 300, "formal_seconds": 600, "drain_seconds": 120,
                   "launch_interval_seconds": 2, "missing_wait_median_seconds": median_gap},
        "source_sha256": {name: sha256(source / name)
                          for name in ("requests.jsonl.zst", "request_metrics.jsonl", "sessions.jsonl")},
        "prompt_archive_sha256": sha256(prompts_path), "runs": run_plan, "sessions": plan,
        "reserve_sessions": {pair: [sid for sid, _ in reserve] for pair, reserve in reserves.items()},
    }
    save(args.run / "replay_manifest.json", manifest)
    print(json.dumps({key: manifest[key] for key in ("workload", "timing", "runs")}, indent=2))


if __name__ == "__main__":
    main()
