"""Summarize observed latency, achieved coverage and request-matched pair differences."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics as stats


LENGTHS = (2048, 4096, 8192, 16384, 30720)
CORE = (
    "prefill_device_forward_ms", "decode_device_forward_ms", "transfer_api_window_ms",
    "exposed_read_api_ms", "decode_remote_wait_ms", "ttft_ms", "ttst_ms", "client_to_decode_ready_ms",
    "e2e_ms", "transfer_payload_bytes", "aggregate_payload_gbps", "e2e_other_unattributed_ms",
    "ready_other_unattributed_ms", "rank_completion_skew_ms", "transfer_queue_to_enter_ms",
    "transfer_return_to_consumed_ms", "rank_0_api_ms", "rank_1_api_ms",
    "rank_0_payload_bytes", "rank_1_payload_bytes", "rank_0_payload_gbps", "rank_1_payload_gbps",
)
RATIO_BASE = ("ttft_ms", "ttst_ms", "client_to_decode_ready_ms", "e2e_ms")


def records(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def description(values):
    return dict(n=len(values), mean=stats.mean(values), p50=stats.median(values),
                stddev=stats.stdev(values) if len(values) > 1 else None)


def metrics(sample):
    exposed = sample.get("exposed_read_api_ms")
    for base in RATIO_BASE:
        duration = sample.get(base)
        sample[f"state_share_{base}_pct"] = 100 * exposed / duration if exposed is not None and duration else None
        wait = sample.get("decode_remote_wait_ms")
        sample[f"remote_wait_share_{base}_pct"] = 100 * wait / duration if wait is not None and duration else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("joined", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("clients", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    clients = {row["request_id"]: row for source in args.clients for row in records(source)}
    groups = defaultdict(list)
    failures = Counter()
    intake_rejections = Counter()
    samples = records(args.joined)
    assert {s["request_id"] for s in samples} == clients.keys(), "Expected one client record for every joined sample"
    for sample in samples:
        if sample["kind"] != "measured":
            continue
        key = sample["pair"], sample["input_tokens"]
        if sample["valid"]:
            metrics(sample)
            groups[key].append(sample)
        else:
            error = clients[sample["request_id"]].get("error", "")
            if "Connection refused" in error and sample["output_tokens"] == 0:
                intake_rejections[key] += 1
            else:
                failures[key] += 1
    all_points = [(pair, length) for pair in ("pair0", "pair1") for length in LENGTHS]
    coverage = [dict(pair=pair, input_tokens=length, valid=len(groups[pair, length]),
                     failed=failures[pair, length], stopped_before_admission=intake_rejections[pair, length])
                for pair, length in all_points]
    all_metrics = CORE + tuple(f"{numerator}_{base}_pct" for numerator in ("state_share", "remote_wait_share")
                               for base in RATIO_BASE)
    write_csv(args.output / "coverage.csv", coverage)
    summary = []
    for pair, length in all_points:
        group = groups[pair, length]
        for metric in all_metrics:
            values = [row[metric] for row in group if row.get(metric) is not None]
            if values:
                summary.append(dict(pair=pair, input_tokens=length, metric=metric, point_n=len(group), **description(values)))
    write_csv(args.output / "mean-p50-stddev.csv", summary)

    comparisons = []
    for length in LENGTHS:
        accepted = [
            {clients[row["request_id"]]["input_sha256"]: row for row in groups[pair, length]}
            for pair in ("pair0", "pair1")
        ]
        repeated = sorted(accepted[0].keys() & accepted[1].keys())
        for metric in all_metrics:
            pairs = [(accepted[0][key][metric], accepted[1][key][metric]) for key in repeated
                     if accepted[0][key].get(metric) is not None and accepted[1][key].get(metric) is not None]
            if not pairs:
                continue
            p0, p1 = zip(*pairs, strict=True)
            delta = [b - a for a, b in pairs]
            comparisons.append(dict(input_tokens=length, metric=metric, n=len(pairs),
                                    pair0_mean=stats.mean(p0), pair1_mean=stats.mean(p1),
                                    pair0_p50=stats.median(p0), pair1_p50=stats.median(p1),
                                    **{f"delta_{key}": value for key, value in description(delta).items() if key != "n"}))
    if comparisons:
        write_csv(args.output / "matched-pair-comparison.csv", comparisons)
    print(json.dumps({"coverage": coverage, "valid": sum(row["valid"] for row in coverage),
                      "failed": sum(row["failed"] for row in coverage),
                      "intake_rejections": sum(row["stopped_before_admission"] for row in coverage)}, indent=2))


if __name__ == "__main__":
    main()
