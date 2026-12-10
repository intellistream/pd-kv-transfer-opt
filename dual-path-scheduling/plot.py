"""Plot throughput, latency, data paths and observed overlap from CSV evidence."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ARMS = "ABC"
COLORS = {"A": "#4c78a8", "B": "#f58518", "C": "#54a24b"}


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def numeric(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve(strict=True)
    source, out = root / "analysis", root / "figures"
    out.mkdir(exist_ok=True)
    summary = json.loads((source / "summary.json").read_text())
    requests, tasks = rows(source / "requests.csv"), rows(source / "tasks.csv")
    ports = rows(source / "ports.csv") + rows(source / "historical_p_ports.csv")
    paired = rows(source / "paired.csv")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, key, label in zip(axes, ("throughput_tokens_s", "ttft_ms", "tpot_ms", "e2e_ms"),
                              ("Output throughput (token/s)", "TTFT P50 (ms)", "TPOT P50 (ms)", "E2E P50 (ms)")):
        values = [summary[arm][key] if key == "throughput_tokens_s" else summary[arm][key]["p50"] for arm in ARMS]
        ax.bar(list(ARMS), [v or 0 for v in values], color=[COLORS[a] for a in ARMS])
        ax.set_title(label)
        for i, value in enumerate(values):
            if value is not None:
                ax.text(i, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Completed work; C uses replacement D devices")
    fig.tight_layout()
    fig.savefig(out / "overall.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, field, label in zip(axes, ("d_kv_ready_ms", "path_finish_gap_ms", "ttft_ms"),
                                ("D KV ready (ms)", "H2D/RDMA finish gap (ms)", "TTFT (ms)")):
        groups = [[numeric(r, field) for r in requests if r["arm"] == arm and r["status"] == "complete"
                   and numeric(r, field) is not None] for arm in ARMS]
        positions = [i for i, group in enumerate(groups, 1) if group]
        if positions:
            ax.boxplot([groups[i - 1] for i in positions], positions=positions, showfliers=False)
        ax.set_xticks([1, 2, 3], list(ARMS))
        ax.set_title(label)
        for pos, group in enumerate(groups, 1):
            arm = ARMS[pos - 1]
            label = ("trace unavailable" if field != "ttft_ms" and
                     not summary[arm].get("d_raw_trace_available", True) else f"n={len(group)}")
            ax.text(pos, .98, label, ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "readiness.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    dirs = ("H2D", "RDMA", "D2H")
    for i, direction in enumerate(dirs):
        axes[0].bar([j + (i - 1) * .24 for j in range(3)],
                    [(summary[a][direction]["bytes"] or 0) / 2**30
                     if summary[a].get("d_raw_trace_available", True) else float("nan") for a in ARMS], width=.24, label=direction)
        axes[1].bar([j + (i - 1) * .24 for j in range(3)],
                    [(summary[a][direction]["effective_gbps"]["p50"] or 0)
                     if summary[a].get("d_raw_trace_available", True) else float("nan") for a in ARMS], width=.24, label=direction)
    for ax in axes:
        ax.set_xticks(range(3), list(ARMS))
        ax.legend()
    axes[0].set_title("D transfer payload (GiB, both ranks)")
    axes[1].set_title("Per-rank task effective bandwidth P50 (Gbps)")
    for index, arm in enumerate(ARMS):
        if not summary[arm].get("d_raw_trace_available", True):
            for ax in axes:
                ax.text(index, .96, "D trace unavailable", rotation=90, ha="center", va="top",
                        transform=ax.get_xaxis_transform(), fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "transfer.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    for ax, arm in zip(axes, ARMS):
        group = [p for p in ports if p["arm"] == arm]
        start = min((float(p["wall_ns"]) for p in group), default=0)
        for node, direction in (("112", "tx_gbps"), ("180", "rx_gbps")):
            values = [p for p in group if p["node"] == node]
            if values:
                ax.plot([(float(p["wall_ns"]) - start) / 1e9 for p in values],
                        [float(p[direction]) for p in values], label=f"{node} {direction[:2].upper()}", linewidth=.8)
        ax.set_title(f"{arm}: port rates")
        ax.set_xlabel("Seconds from first sample")
        if group:
            ax.legend(fontsize=7)
        else:
            ax.text(.5, .5, "No port samples", transform=ax.transAxes, ha="center")
    axes[0].set_ylabel("Gbps (four ports, sampled)")
    fig.tight_layout()
    fig.savefig(out / "network.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, arm in enumerate(ARMS):
        if not summary[arm].get("d_raw_trace_available", True):
            axes[0].text(i, .96, "trace unavailable", rotation=90, ha="center", va="top",
                         transform=axes[0].get_xaxis_transform(), fontsize=7)
            continue
        selected = [t for t in tasks if t["arm"] == arm and t["direction"] == "H2D"]
        groups = [[numeric(t, "effective_gbps") for t in selected
                   if (numeric(t, "other_request_rdma_overlap_ms") or 0) > 0] ,
                  [numeric(t, "effective_gbps") for t in selected
                   if not (numeric(t, "other_request_rdma_overlap_ms") or 0)]]
        vals = [sum(g) / len(g) if g else 0 for g in groups]
        axes[0].bar([i - .17, i + .17], vals, width=.34, color=["#b279a2", "#72b7b2"])
        for j, group in enumerate(groups):
            axes[0].text(i + (-.17 if j == 0 else .17), vals[j], f"n={len(group)}", ha="center", va="bottom", fontsize=7)
    axes[0].set_xticks(range(3), list(ARMS))
    axes[0].set_title("H2D mean bandwidth: overlap / no overlap")
    axes[0].set_ylabel("Gbps; observational")
    fields = ("ttft_ms_delta", "tpot_ms_delta", "e2e_ms_delta", "d_kv_ready_ms_delta")
    groups = [[numeric(p, field) for p in paired if p["left"] == "B" and p["right"] == "C"
               and numeric(p, field) is not None] for field in fields]
    positions = [i for i, group in enumerate(groups, 1) if group]
    if positions:
        axes[1].boxplot([groups[i - 1] for i in positions], positions=positions, showfliers=False)
    axes[1].axhline(0, color="black", linewidth=.6)
    axes[1].set_xticks(range(1, 5), ["TTFT", "TPOT", "E2E", "D ready"])
    axes[1].set_title("Paired C − B (replacement D devices)")
    fig.tight_layout()
    fig.savefig(out / "overlap_and_paired.png", dpi=180)
    plt.close(fig)
    print("figures written to", out)


if __name__ == "__main__":
    main()
