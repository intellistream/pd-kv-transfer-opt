"""Estimate distinct logical prefix blocks and reuse distance from frozen inputs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_swe_replay import BLOCK, BYTES_PER_TOKEN, read_rows, token_bytes


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("--hbm-blocks", type=int, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.replay / "replay_manifest.json").read_text())
    initial = {sid for pair in manifest["runs"]["B3"].values() for sid in pair["initial_sessions"]}
    planned_rows = [row for sid in initial for row in manifest["sessions"][sid]["rounds"]]
    lengths = [row["input_token_count"] for row in planned_rows]
    reusable = [row["previous_context_lcp_tokens"] / row["input_token_count"]
                for row in planned_rows if row["previous_context_lcp_tokens"] is not None
                and row["input_token_count"]]
    wanted = {}
    for sid in initial:
        for index, row in enumerate(manifest["sessions"][sid]["rounds"]):
            wanted[row["request_id"]] = (sid, index)
    histories = {}
    for ident, ids in read_rows(args.replay / "prompt_ids.jsonl.zst"):
        if ident not in wanted:
            continue
        chain = bytes(16)
        encoded = token_bytes(ids)
        blocks = []
        for pos in range(0, len(ids) // BLOCK * BLOCK, BLOCK):
            chain = hashlib.blake2b(chain + encoded[pos * 4:(pos + BLOCK) * 4], digest_size=16).digest()
            blocks.append(chain)
        histories[wanted[ident]] = blocks
    if len(histories) != len(wanted):
        raise ValueError("initial-session prompt inventory is incomplete")

    report = {}
    for pair, config in manifest["runs"]["B3"].items():
        sessions = config["initial_sessions"]
        first = set().union(*(set(histories[(sid, 0)]) for sid in sessions))
        all_hashes = set()
        ordering = []
        for index in range(max(len(manifest["sessions"][sid]["rounds"]) for sid in sessions)):
            for sid in sessions:
                blocks = histories.get((sid, index))
                if blocks is not None:
                    ordering.extend(blocks)
                    all_hashes.update(blocks)

        # An exact stack distance over an explicitly hypothetical round-robin
        # interleaving. This is not a prediction of observed request timing.
        tree = [0] * (len(ordering) + 1)
        last = {}
        distinct = 0
        distances = []

        def update(i, delta):
            while i < len(tree):
                tree[i] += delta
                i += i & -i

        def prefix(i):
            total = 0
            while i:
                total += tree[i]
                i -= i & -i
            return total

        for pos, block in enumerate(ordering, 1):
            old = last.get(block)
            if old is None:
                distinct += 1
            else:
                distances.append(distinct - prefix(old))
                update(old, -1)
            update(pos, 1)
            last[block] = pos
        report[pair] = {
            "initial_sessions": len(sessions),
            "first_request_distinct_full_blocks": len(first),
            "first_request_working_set_gib": len(first) * BLOCK * BYTES_PER_TOKEN / (1 << 30),
            "first_request_working_set_over_hbm": len(first) / args.hbm_blocks,
            "all_selected_rounds_distinct_full_blocks": len(all_hashes),
            "hbm_capacity_blocks": args.hbm_blocks,
            "round_robin_reaccess_count": len(distances),
            "round_robin_reuse_distance_blocks_p50": percentile(distances, .5),
            "round_robin_reuse_distance_blocks_p95": percentile(distances, .95),
            "round_robin_reaccesses_beyond_capacity": sum(d >= args.hbm_blocks for d in distances),
        }
    result = {
        "method": ("Full 128-token prefix blocks deduplicated by chained token hashes. "
                   "Reuse distance uses a hypothetical round-robin interleaving and "
                   "does not model actual completion times or observed cache state."),
        "pairs": report,
        "initial_session_planned_requests": len(planned_rows),
        "planned_input_tokens_p50": percentile(lengths, .5),
        "planned_input_tokens_p95": percentile(lengths, .95),
        "planned_reference_prefix_reuse_p50": percentile(reusable, .5),
        "planned_missing_waits_filled_by_median":
            sum(row["wait_source"] == "missing_median" for row in planned_rows),
        "median_first_request_working_set_over_hbm":
            statistics.median(row["first_request_working_set_over_hbm"] for row in report.values()),
    }
    path = args.replay / "offline_workingset.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
