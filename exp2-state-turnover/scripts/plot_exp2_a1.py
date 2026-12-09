"""Summarize measured EXP2-A.1 samples and render the six report figures."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics as stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def percentile(samples, proportion):
    values = sorted(samples)
    index = (len(values) - 1) * proportion
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def describe(samples):
    return dict(n=len(samples), mean=stats.mean(samples), median=stats.median(samples),
                stddev=stats.stdev(samples) if len(samples) > 1 else None,
                **{f"p{int(q * 100)}": percentile(samples, q) for q in (0.5, 0.9, 0.95, 0.99)})


def csv_rows(path, data):
    if data:
        fields = list(dict.fromkeys(key for row in data for key in row))
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)


def finish(figure, path):
    figure.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def lines(groups, panels, path, exploratory=False):
    figure, axes = plt.subplots(len(panels), 2, figsize=(11, 3.6 * len(panels)), sharey="row",
                                squeeze=False, layout="constrained")
    rows = []
    for column, pair in enumerate(sorted({pair for pair, _ in groups})):
        lengths = sorted(length for group_pair, length in groups if group_pair == pair)
        for row, (ylabel, fields) in enumerate(panels):
            ax = axes[row][column]
            for key, label in fields:
                x_axis, values, bottoms, tops = [], [], [], []
                for length in lengths:
                    samples = [r[key] for r in groups[pair, length] if r.get(key) is not None]
                    if not samples:
                        continue
                    summary = describe(samples)
                    x = lengths.index(length)
                    middle = summary["median"]
                    x_axis.append(x)
                    values.append(middle)
                    spread = summary["stddev"] or 0.0
                    bottoms.append(min(middle, spread) if exploratory else middle - percentile(samples, 0.25))
                    tops.append(spread if exploratory else percentile(samples, 0.75) - middle)
                    rows.append(dict(pair=pair, input_tokens=length, metric=key,
                                     display_low=middle - bottoms[-1], display_high=middle + tops[-1], **summary))
                if values:
                    ax.errorbar(x_axis, values, yerr=[bottoms, tops], fmt="o-", capsize=3, label=label)
            ax.set(ylim=(0, None), ylabel=ylabel, xlabel="Input tokens", title=pair)
            ax.set_xticks(range(len(lengths)), [f"{n:,}\nn={len(groups[pair, n])}" for n in lengths])
            ax.grid(axis="y", alpha=0.25)
            if ax.has_data():
                ax.legend(frameon=False, fontsize=8)
    figure.suptitle("Medians and one standard deviation" if exploratory else "Medians and interquartile ranges")
    csv_rows(path.with_suffix(".csv"), rows)
    finish(figure, path)


def breakdown(groups, path):
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7), squeeze=False, layout="constrained")
    common = [("proxy_ms", "Proxy/frontend"), ("prefill_queue_ms", "Prefill queue"),
              ("prefill_device_forward_ms", "Prefill model forward"), ("exposed_read_api_ms", "KV read API on wait path")]
    modes = [
        ("client_to_decode_ready_ms", common + [("decode_alloc_ms", "Decode allocation"),
                                                ("ready_other_unattributed_ms", "Other/unattributed")]),
        ("e2e_ms", common + [("decode_alloc_and_queue_ms", "Decode allocation/queue"),
                             ("decode_device_forward_ms", "Decode model forward"),
                             ("e2e_other_unattributed_ms", "Other/unattributed")]),
    ]
    rows = []
    for column, pair in enumerate(sorted({pair for pair, _ in groups})):
        lengths = sorted(length for group_pair, length in groups if group_pair == pair)
        for row, (metric, fields) in enumerate(modes):
            ax = axes[row][column]
            full = {}
            for length in lengths:
                samples = [r for r in groups[pair, length] if r.get(metric) is not None and r.get(fields[-1][0]) is not None]
                if samples:
                    full[length] = samples
            bottom = [0.0] * len(full)
            for key, label in fields:
                heights = []
                for length, samples in full.items():
                    available = [r[key] for r in samples if r.get(key) is not None]
                    # Missing parts already remain in ``other`` in the request rows.
                    height = sum(available) / len(samples)
                    heights.append(height)
                    rows.append(dict(pair=pair, input_tokens=length, target=metric, component=key,
                                     n=len(samples), observed=len(available), mean_ms=height))
                ax.bar(range(len(full)), heights, bottom=bottom, label=label)
                bottom = [b + h for b, h in zip(bottom, heights, strict=True)]
            errors = []
            for length, samples in full.items():
                values = [sample[metric] for sample in samples]
                variation = stats.stdev(values) if len(values) > 1 else 0
                errors.append(variation)
                rows.append(dict(pair=pair, input_tokens=length, target=metric, component="total",
                                 n=len(values), observed=len(values), mean_ms=stats.mean(values), stddev_ms=variation))
            if full:
                ax.errorbar(range(len(full)), bottom, yerr=errors, fmt="none", color="black", capsize=3)
            else:
                ax.text(0.5, 0.5, "Timing unavailable", transform=ax.transAxes, ha="center")
            ax.set_xticks(range(len(full)), [f"{n:,}\nn={len(full[n])}" for n in full])
            ax.set(ylim=(0, None), ylabel="Mean latency (ms)", xlabel="Input tokens",
                   title=f"{pair} · {'E2E' if metric == 'e2e_ms' else 'Decode-ready'}")
            if full:
                ax.legend(frameon=False, fontsize=7)
    figure.suptitle("Per-request latency components and end-to-end standard deviation")
    csv_rows(path.with_suffix(".csv"), rows)
    finish(figure, path)


def timeline(groups, path):
    lengths = sorted(length for pair, length in groups if pair == "pair0")
    selected_lengths = dict.fromkeys((lengths[0], lengths[len(lengths) // 2], lengths[-1]))
    figure, axes = plt.subplots(len(selected_lengths), figsize=(11, 3.5 * len(selected_lengths)), squeeze=False, layout="constrained")
    rows = []
    for ax, length in zip(axes[:, 0], selected_lengths, strict=True):
        samples = [r for r in groups["pair0", length] if r.get("timeline")]
        if not samples:
            ax.text(0.5, 0.5, "Aligned timeline unavailable", transform=ax.transAxes, ha="center")
            continue
        typical = stats.median(r["e2e_ms"] for r in samples)
        sample = min(samples, key=lambda r: abs(r["e2e_ms"] - typical))
        phases = {"Client": [[0, sample["e2e_ms"], 0]], **sample["timeline"]}
        for index, (name, spans) in enumerate(phases.items()):
            for start, stop, error in spans:
                if start == stop:
                    ax.errorbar(start, index, xerr=error, fmt="o", color=f"C{index % 10}")
                else:
                    ax.barh(index, stop - start, left=start, color=f"C{index % 10}")
                rows.append(dict(request_id=sample["request_id"], input_tokens=length, phase=name,
                                 start_ms=start, end_ms=stop, clock_offset_error_ms=error))
        ax.set_yticks(range(len(phases)), list(phases))
        # A small pre-zero margin accommodates the clock error interval at ingress.
        ax.set(xlabel="Time since client send (ms)", title=f"Pair 0 · {length:,} tokens · median E2E sample")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
    csv_rows(path.with_suffix(".csv"), rows)
    finish(figure, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    groups, runs = defaultdict(list), defaultdict(list)
    with args.samples.open(encoding="utf-8") as file:
        for line in file:
            sample = json.loads(line)
            if sample["kind"] != "measured":
                continue
            group = (sample["pair"], sample["input_tokens"])
            runs[group + (sample["seed"],)].append(sample)
            if not sample["valid"]:
                continue
            for name in ("ttft_ms", "ttst_ms", "client_to_decode_ready_ms", "e2e_ms"):
                delay = sample.get(name)
                exposed = sample.get("exposed_read_api_ms")
                sample[f"ratio_{name}"] = 100 * exposed / delay if exposed is not None and delay and exposed <= delay else None
            groups[group].append(sample)
    if not groups:
        raise ValueError("No valid measured samples")
    rows = []
    repeat_metrics = []
    include = ("ttft_ms", "ttst_ms", "tpot_ms", "e2e_ms", "client_to_decode_ready_ms", "decode_remote_wait_ms",
               "transfer_api_window_ms", "rank_completion_skew_ms", "aggregate_payload_gbps", "exposed_read_api_ms")
    for (pair, length, seed), samples in sorted(runs.items()):
        valid = [sample for sample in samples if sample["valid"]]
        if valid:
            first = min(sample["request_sent_ns"] for sample in samples)
            last = max(sample["last_token_ns"] for sample in valid)
            makespan = (last - first) / 1e9
            tokens = sum(sample["output_tokens"] for sample in valid)
            rate = tokens / makespan
        else:
            makespan, tokens, rate = None, 0, None
        rows.append(dict(pair=pair, input_tokens=length, seed=seed, attempts=len(samples),
                         succeeded=len(valid), failed=len(samples) - len(valid), output_tokens=tokens,
                         makespan_s=makespan, throughput_tokens_s=rate))
        for metric in include:
            values = [sample[metric] for sample in valid if sample.get(metric) is not None]
            if values:
                repeat_metrics.append(dict(pair=pair, input_tokens=length, seed=seed, metric=metric, **describe(values)))
    csv_rows(args.directory / "repeat-throughput.csv", rows)
    pair_comparisons = []
    throughput_by_point = {(row["pair"], row["input_tokens"], row["seed"]): row for row in rows}
    for (pair, length, seed), left in throughput_by_point.items():
        if pair != "pair0" or (right := throughput_by_point.get(("pair1", length, seed))) is None:
            continue
        p0, p1 = left["throughput_tokens_s"], right["throughput_tokens_s"]
        pair_comparisons.append({
            "input_tokens": length, "seed": seed,
            "pair0_output_tokens": left["output_tokens"], "pair1_output_tokens": right["output_tokens"],
            "pair0_makespan_s": left["makespan_s"], "pair1_makespan_s": right["makespan_s"],
            "pair0_throughput_tokens_s": p0, "pair1_throughput_tokens_s": p1,
            "pair1_relative_throughput_pct": 100 * (p1 / p0 - 1) if p0 and p1 else None,
        })
    csv_rows(args.directory / "paired-throughput.csv", pair_comparisons)
    attempts = [sample for population in runs.values() for sample in population]
    passed = [sample for population in groups.values() for sample in population]
    first = min(sample["request_sent_ns"] for sample in attempts)
    last = max(sample["last_token_ns"] for sample in passed)
    seconds = (last - first) / 1e9
    outputs = sum(sample["output_tokens"] for sample in passed)
    totals = dict(attempted=len(attempts), succeeded=len(passed), failed=len(attempts) - len(passed),
                  output_tokens=outputs, makespan_s=seconds, output_throughput_tokens_s=outputs / seconds,
                  makespan_scope="First measured send through last measured token, including intervening warmups")
    (args.directory / "summary.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
    csv_rows(args.directory / "repeat-statistics.csv", repeat_metrics)
    across_repeats = defaultdict(list)
    for row in repeat_metrics:
        across_repeats[row["pair"], row["input_tokens"], row["metric"]].append(row["mean"])
    repeat_intervals = []
    for (pair, length, metric), means in sorted(across_repeats.items()):
        if len(means) == 3:
            # Two-sided Student t interval across the three repeat means (df=2).
            center = stats.mean(means)
            radius = 4.302653 * stats.stdev(means) / math.sqrt(3)
            repeat_intervals.append(dict(pair=pair, input_tokens=length, metric=metric, mean=center,
                                         ci95_lower=center - radius, ci95_upper=center + radius, repeats=len(means)))
    csv_rows(args.directory / "repeat-mean-confidence-intervals.csv", repeat_intervals)
    csv_rows(args.directory / "token-intervals.csv", [
        dict(pair=pair, input_tokens=length, requests=len(rows), **describe(intervals))
        for (pair, length), rows in sorted(groups.items())
        if (intervals := [delay for row in rows for delay in row.get("itl_ms", ())])
    ])
    csv_rows(args.directory / "statistics.csv", [
        dict(pair=pair, input_tokens=length, metric=metric, **describe(values))
        for (pair, length), rows in sorted(groups.items())
        for metric in include
        if (values := [row[metric] for row in rows if row.get(metric) is not None])
    ])
    breakdown(groups, args.directory / "01-latency-breakdown")
    lines(groups, [("Latency (ms)", [("prefill_device_forward_ms", "Prefill model forward"),
                                     ("transfer_api_window_ms", "Rank read window"), ("exposed_read_api_ms", "Read on wait path")])],
          args.directory / "02-transfer-vs-prefill", args.exploratory)
    lines(groups, [("Exposed read share (%)", [("ratio_ttft_ms", "TTFT"), ("ratio_ttst_ms", "TTST"),
                                             ("ratio_client_to_decode_ready_ms", "Decode-ready"),
                                             ("ratio_e2e_ms", "E2E")])], args.directory / "03-transfer-share", args.exploratory)
    lines(groups, [("Payload (bytes)", [("transfer_payload_bytes", "Actual aggregate"), ("theoretical_kv_bytes", "Theoretical aggregate"),
                                       ("rank_0_payload_bytes", "Rank 0"), ("rank_1_payload_bytes", "Rank 1")]),
                   ("Latency (ms)", [("transfer_api_window_ms", "Aggregate"), ("rank_0_api_ms", "Rank 0"), ("rank_1_api_ms", "Rank 1")]),
                   ("Effective payload (Gbps)", [("aggregate_payload_gbps", "Aggregate"), ("rank_0_payload_gbps", "Rank 0"),
                                                  ("rank_1_payload_gbps", "Rank 1")])],
          args.directory / "04-transfer-volume-bandwidth", args.exploratory)
    if args.exploratory:
        return
    if any(pair == "pair0" for pair, _ in groups):
        timeline(groups, args.directory / "05-request-timeline")
    lines(groups, [("Latency (ms)", [("ttst_ms", "TTST"), ("client_to_decode_ready_ms", "Decode-ready"),
                                     ("transfer_api_window_ms", "Transfer API")]),
                   ("Effective payload (Gbps)", [("aggregate_payload_gbps", "Aggregate")])],
          args.directory / "06-per-pair-consistency")


if __name__ == "__main__":
    main()
