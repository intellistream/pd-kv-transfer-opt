"""Plot observed RDMA and request metrics from the finalized analysis."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def number(row, key):
    return float(row[key]) if row.get(key) not in (None, "") else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    root = args.analysis
    summary = json.loads((root / "summary.json").read_text())
    req = [row for row in table(root / "requests.csv") if row["phase"] == "measured" and row["status"] == "complete"]
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    metrics = summary["metrics"]
    bars = [("TTFT", "ttft_ms"), ("P queue", "prefill_queue_ms"),
            ("D RDMA wait", "rdma_wait_ms"), ("RDMA API exposed", "rdma_api_exposed_ms")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = [(metrics[key]["p50"] / 1000 if metrics[key]["p50"] is not None else float("nan"))
               for _, key in bars]
    ax.bar([x[0] for x in bars], plotted, color=["#395b81", "#8fb1cc", "#f2a65a", "#dc6445"])
    ax.set_yscale("log")
    for i, value in enumerate(plotted):
        if value == value and value > 0:
            ax.text(i, value * 1.12, f"{value * 1000:.2f} ms", ha="center", fontsize=9)
    ax.set_ylabel("P50 latency (s, log scale)")
    ax.set_title("Request latency and observed intervals")
    ax.text(0, -.22, "Intervals may overlap; bars are not additive.", transform=ax.transAxes, fontsize=9)
    fig.tight_layout(); fig.savefig(figures / "latency_intervals.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    values = [(number(r, "rdma_bytes"), number(r, "rdma_api_window_ms"), number(r, "rdma_gbps")) for r in req]
    values = [v for v in values if None not in v and v[0] > 0 and v[1] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter([v[0]/2**30 for v in values], [v[1] for v in values], s=9, alpha=.45)
    axes[0].set(xlabel="RDMA payload (GiB/request)", ylabel="API window (ms)", title="RDMA payload and time")
    axes[1].scatter([v[0]/2**30 for v in values], [v[2] for v in values], s=9, alpha=.45, color="#dc6445")
    axes[1].set(xlabel="RDMA payload (GiB/request)", ylabel="Effective bandwidth (Gbps)", title="Per-request RDMA throughput")
    fig.tight_layout(); fig.savefig(figures / "rdma_volume_bandwidth.png", dpi=180); plt.close(fig)

    wall_start = summary["formal_start_wall_ns"]
    network = table(root / "network.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    for side, key, label in (("P", "tx_gbps", "P TX"), ("D", "rx_gbps", "D RX")):
        data = [((int(r["wall_ns"])-wall_start)/1e9, number(r, key)) for r in network if r["side"] == side and number(r, key) is not None]
        data = [(t, v) for t, v in data if 0 <= t <= 600]
        if data:
            ax.plot([t for t, _ in data], [v for _, v in data], label=label, linewidth=1)
    ax.set(xlabel="Time since formal start (s)", ylabel="Eight-port sum (Gbps)", title="Port counters on each node")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "network_timeline.png", dpi=180); plt.close(fig)

    hits = summary["hbm_token_hits"]
    cache_values = [hits["p"]["hbm_hit_fraction"], hits["d"]["hbm_hit_fraction"],
                    summary["d_dram_ready_fraction_of_checked_chunks"]]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(["P HBM tokens", "D HBM tokens", "D DRAM checked chunks"],
           [v * 100 if v is not None else float("nan") for v in cache_values],
           color=["#395b81", "#72a5b3", "#dc6445"])
    ax.set(ylabel="Hit fraction (%)", ylim=(0, 100), title="Observed cache hits")
    ax.text(0, -.25, "DRAM checks exclude unobserved tail blocks; denominator differs from HBM.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout(); fig.savefig(figures / "cache_coverage.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    bars = [("Observed", "e2e_ms"), ("1.5× RDMA", "e2e_if_rdma_1_5x_ms"), ("2× RDMA", "e2e_if_rdma_2x_ms")]
    fig, ax = plt.subplots(figsize=(7, 4))
    eligible = [r for r in req if all(number(r, key) is not None for _, key in bars)]
    values = [statistics.median(number(r, key) for r in eligible)/1000 if eligible else float("nan")
              for _, key in bars]
    ax.bar([x[0] for x in bars], values, color=["#395b81", "#72a5b3", "#a9c6a3"])
    for i, value in enumerate(values):
        if value == value:
            ax.text(i, value, f"{value:.3f} s", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("P50 E2E latency (s)")
    ax.set_title(f"Fixed-queue sensitivity estimate (n={len(eligible)})")
    ax.text(0, -.2, "Estimates hold non-RDMA time and queues fixed.", transform=ax.transAxes, fontsize=9)
    fig.tight_layout(); fig.savefig(figures / "e2e_speedup_sensitivity.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    print("figures written to", figures)


if __name__ == "__main__":
    main()
