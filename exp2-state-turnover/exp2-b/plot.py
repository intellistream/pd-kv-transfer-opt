"""Render the four EXP2-B figures and their source tables."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import RUNS, STAGES, csv_file


COLORS = {"B1": "#267a77", "B2": "#3767aa", "B3": "#bd5836"}


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    return float(row[key]) if row.get(key) else float("nan")


def save(fig, directory, name):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def cache_and_turnover(rows, timeline, directory):
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"], row["pair"]].append(row)
    summary = []
    for (run, pair), group in groups.items():
        for side in ("P", "D"):
            prefix = side.lower()
            observed = [row for row in group if row.get(f"{prefix}_hit_tokens")]
            denominator = sum(int(row["input_tokens"]) for row in observed)
            evictions = sum(int(float(row.get(f"{side}{pair[-1]}_evictions") or 0))
                            for row in timeline if row["run"] == run)
            entry = {
                "run": run, "pair": pair, "side": side,
                "n": len(observed), "input_tokens_in_observed": denominator,
                "hit_rate": sum(int(row[f"{prefix}_hit_tokens"]) for row in observed) / denominator
                if denominator else None,
                "observed_last_copy_hash_removals": evictions,
                "observed_reclaimed_cached_physical_blocks": sum(
                    int(float(row.get(f"{side}{pair[-1]}_reclaimed_blocks") or 0))
                    for row in timeline if row["run"] == run),
                "evicted_revisited_blocks": sum(int(row[f"{prefix}_evicted_revisited_blocks"]) for row in observed),
                "known_recomputed_tokens": sum(int(row["p_evicted_revisited_blocks"]) * 128 for row in observed)
                if side == "P" else None,
                "scheduled_prefill_tokens": sum(int(row["prefill_scheduled_tokens"]) for row in group)
                if side == "P" else None,
                "observed_post_eviction_transfer_GiB": sum(
                    int(row.get("observed_post_eviction_transfer_bytes") or 0) for row in group
                ) / 2**30 if side == "D" and any(int(row.get("mapped_transfer_bytes") or 0) for row in group) else None,
            }
            summary.append(entry)
    csv_file(directory / "figure1_cache_turnover.csv", summary)
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    keys = [
        ("hit_rate", "Prefix hit fraction"), ("scheduled_prefill_tokens", "Prefill scheduled tokens"),
        ("observed_last_copy_hash_removals", "Last-copy logical hash removals"),
        ("evicted_revisited_blocks", "Evicted blocks revisited"),
        ("known_recomputed_tokens", "Recomputed tokens after eviction"),
        ("observed_post_eviction_transfer_GiB", "Mapped retransfers after eviction (GiB)"),
    ]
    for ax, (key, title) in zip(axes.flat, keys):
        selected = [(row, row[key]) for row in summary if row[key] is not None]
        ax.bar([f"{r['run']} {r['side']}{r['pair'][-1]}" for r, _ in selected],
               [value for _, value in selected], color=[COLORS[r["run"]] for r, _ in selected])
        ax.tick_params(axis="x", rotation=55, labelsize=8)
        ax.set_title(title)
    save(fig, directory, "figure1_cache_turnover")
    return summary


def latency_breakdown(latency, directory):
    shutil.copyfile(latency, directory / "figure2_latency_breakdown.csv")
    rows = [row for row in table(latency) if row["pair"] == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for i, metric in enumerate(STAGES):
        for j, run in enumerate(RUNS):
            candidates = [row for row in rows if row["metric"] == metric
                          and row["input_band"] == "all" and row["run"] == run]
            if candidates:
                axes[0].bar(i + (j - 1) * .25, number(candidates[0], "p50"), width=.23,
                            color=COLORS[run], label=run if i == 0 else None)
    labels = ["P queue", "P forward", "D remote wait", "D allocation", "D ready queue", "D forward"]
    axes[0].set_xticks(range(len(labels)), labels, rotation=28, ha="right")
    axes[0].set_ylabel("P50 duration (ms)")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_title("Observed stages")
    axes[0].legend()
    for run in RUNS:
        points = [row for row in rows if row["run"] == run and row["metric"] == "ttft_ms"
                  and row["input_band"] != "all"]
        order = ["<16K", "16–32K", "32–64K", "64–128K"]
        axes[1].scatter([order.index(row["input_band"]) for row in points],
                        [number(row, "p50") for row in points], label=run, color=COLORS[run])
    axes[1].set_xticks(range(4), order)
    axes[1].set_xlabel("Prompt tokens")
    axes[1].set_ylabel("P50 TTFT (ms)")
    axes[1].set_yscale("log")
    axes[1].legend()
    save(fig, directory, "figure2_latency_breakdown")


def resources(timeline_path, directory):
    shutil.copyfile(timeline_path, directory / "figure3_resource_timeline.csv")
    all_rows = table(timeline_path)
    runs = [run for run in RUNS if any(row["run"] == run for row in all_rows)]
    fig, axes = plt.subplots(5, len(runs), figsize=(4.6 * len(runs), 11), layout="constrained", squeeze=False)
    for i, run in enumerate(runs):
        rows = [row for row in all_rows if row["run"] == run]
        x = [int(row["second"]) for row in rows]
        for engine, color in zip(("P0", "P1", "D0", "D1"), ("#267a77", "#24524f", "#3767aa", "#bd5836")):
            for field, style in (("active_blocks", "-"), ("idle_valid_blocks", ":")):
                axes[0, i].plot(x, [number(row, f"{engine}_{field}") for row in rows],
                                linestyle=style, lw=.85, color=color, label=engine if style == "-" else None)
            axes[2, i].plot(x, [number(row, f"{engine}_mean_batch_size") for row in rows], lw=.7, color=color)
        for port in (3, 4, 5, 6):
            axes[1, i].plot(x, [number(row, f"tx{port}_Gbps") for row in rows], alpha=.42, lw=.65)
        for port in (0, 1, 2, 7):
            axes[1, i].plot(x, [number(row, f"rx{port}_Gbps") for row in rows], ":", alpha=.45, lw=.65)
        for name, style in (("tx", "-"), ("rx", "--")):
            axes[1, i].plot(x, [number(row, f"aggregate_{name}_Gbps") for row in rows],
                            style, lw=.8, label=name.upper())
        axes[1, i].legend()
        for field in ("active_sessions", "inflight"):
            axes[3, i].plot(x, [number(row, field) for row in rows], lw=.85, label=field)
        axes[3, i].plot(x, [sum(number(row, f"{engine}_num_requests_waiting")
                                for engine in ("P0", "P1", "D0", "D1")) for row in rows],
                        lw=.75, color="#bd5836", label="Engine waiting")
        axes[3, i].legend()
        axes[4, i].plot(x, [float(row.get("remote_wait_entries") or 0) for row in rows],
                        lw=.75, color="#3767aa", label="D remote-wait entries")
        axes[4, i].plot(x, [sum(float(row.get(f"{engine}_evictions") or 0) for engine in ("P0", "P1", "D0", "D1"))
                            for row in rows], lw=.75, color="#bd5836", label="Last-copy hash removals")
        axes[4, i].legend()
        axes[0, i].set_title(f"{run} · {RUNS[run]} sessions")
        axes[0, i].legend(ncol=2, fontsize=8)
        axes[4, i].set_xlabel("Formal window (s)")
    for row, label in enumerate(("Active / idle blocks", "MAC rate (Gbps)", "Mean batch size",
                                 "Sessions / requests", "Events per second")):
        axes[row, 0].set_ylabel(label)
    save(fig, directory, "figure3_resource_timeline")


def state_loss(rows, directory):
    fields = ("run", "source_id", "pair", "input_tokens", "output_budget", "d_hit_tokens",
              "d_evicted_revisited_blocks", "observed_post_eviction_transfer_bytes",
              "ttft_ms", "decode_ready_ms", "tpot_ms")
    selected = [{key: row.get(key) for key in fields} | {
        "d_prefix_miss_tokens": int(row["input_tokens"]) - int(row["d_hit_tokens"])
    } for row in rows if row.get("d_hit_tokens")]
    csv_file(directory / "figure4_state_loss.csv", selected)
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    measures = (("d_prefix_miss_tokens", "D prefix miss (tokens)", 1),
                ("d_evicted_revisited_blocks", "D evicted blocks revisited", 1),
                ("observed_post_eviction_transfer_bytes", "Mapped D retransfers (GiB)", 2**30))
    for j, (feature, label, scale) in enumerate(measures):
        for i, metric in enumerate(("ttft_ms", "decode_ready_ms", "tpot_ms")):
            axis = axes[j, i]
            for run in RUNS:
                group = [row for row in selected if row["run"] == run]
                axis.scatter([number(row, feature) / scale for row in group],
                             [number(row, metric) for row in group],
                             s=11, alpha=.48, color=COLORS[run], label=run)
            axis.set_xlabel(label)
            axis.set_ylabel(metric.replace("_ms", "").replace("_", " ").upper() + " (ms)")
    axes[0, 0].legend()
    save(fig, directory, "figure4_state_loss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    analysis = args.root / "analysis"
    figure = args.root / "figures"
    figure.mkdir(exist_ok=True)
    rows = [row for row in table(analysis / "requests.csv")
            if row["status"] == "complete" and row["phase"] == "measured"]
    if not rows:
        raise ValueError("No completed formal work to plot")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    cache_and_turnover(rows, table(analysis / "resource_timeline.csv"), figure)
    latency_breakdown(analysis / "latency.csv", figure)
    resources(analysis / "resource_timeline.csv", figure)
    state_loss(rows, figure)


if __name__ == "__main__":
    main()
