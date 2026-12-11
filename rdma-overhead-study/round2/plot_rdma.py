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
    parser.add_argument("--previous-summary", type=Path)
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

    segments = [("Client / outside proxy", "client_outside_proxy_ms"),
                ("Proxy before P", "proxy_before_prefill_ms"),
                ("P request turnaround", "proxy_prefill_turnaround_ms"),
                ("Proxy between stages", "proxy_between_stages_ms"),
                ("D request to first token", "proxy_decode_to_first_token_ms")]
    complete = []
    for row in req:
        parts = [number(row, key) for _, key in segments]
        ttft = number(row, "ttft_ms")
        if None not in parts and ttft is not None and abs(sum(parts) - ttft) < 1:
            complete.append(parts)
    fig, ax = plt.subplots(figsize=(10, 2.9))
    if complete:
        offset = 0
        colors = ["#b6c7d2", "#8fb1cc", "#395b81", "#d9b789", "#dc6445"]
        for i, ((label, _), color) in enumerate(zip(segments, colors)):
            value = statistics.mean(row[i] for row in complete) / 1000
            ax.barh(["Mean TTFT"], [value], left=offset, label=label, color=color)
            offset += value
        ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.27))
    else:
        ax.text(.5, .5, "No fully correlated TTFT intervals", ha="center", transform=ax.transAxes)
    ax.set_xlabel("Seconds")
    ax.set_title(f"Non-overlapping proxy intervals (n={len(complete)})")
    fig.tight_layout()
    fig.savefig(figures / "ttft_proxy_breakdown.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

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
        data = [(t, v) for t, v in data if 0 <= t <= 1800]
        if data:
            ax.plot([t for t, _ in data], [v for _, v in data], label=label, linewidth=1)
    ax.set(xlabel="Time since formal start (s)", ylabel="Eight-port sum (Gbps)", title="Port counters on each node")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "network_timeline.png", dpi=180); plt.close(fig)

    dma = [r for r in table(root / "dma_tasks.csv")
           if r["phase"] == "measured" and r["kind"] == "H2D" and r["engine"].startswith("P")]
    points = [(number(r, "bytes"), number(r, "device_ms"), number(r, "enqueue_to_submit_ms")) for r in dma]
    points = [p for p in points if p[0] is not None and p[1] is not None and p[1] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if points:
        axes[0].scatter([p[0] / 2**30 for p in points], [p[1] for p in points], s=10, alpha=.5)
        axes[1].scatter([p[0] / 2**30 for p in points], [p[0] * 8 / p[1] / 1e6 for p in points],
                        s=10, alpha=.5)
    else:
        for ax in axes:
            ax.text(.5, .5, "No measured P H2D completion observed", ha="center", transform=ax.transAxes)
    axes[0].set(xlabel="P H2D payload (GiB)", ylabel="Device time (ms)")
    axes[1].set(xlabel="P H2D payload (GiB)", ylabel="Payload / device time (Gbps)")
    fig.suptitle("P-side DRAM restoration")
    fig.tight_layout()
    fig.savefig(figures / "p_h2d_restore.png", dpi=180)
    plt.close(fig)

    port_path = root / "network_ports.csv"
    if port_path.exists():
        ports = table(port_path)
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        for ax, side, key in ((axes[0], "P", "tx_gbps"), (axes[1], "D", "rx_gbps")):
            for port in range(8):
                points = [((int(r["wall_ns"]) - wall_start) / 1e9, number(r, key))
                          for r in ports if r["side"] == side
                          and int(r["physical_port"]) == port and number(r, key) is not None]
                points = [(t, value) for t, value in points if 0 <= t <= 1800]
                if points:
                    ax.plot([p[0] for p in points], [p[1] for p in points],
                            linewidth=.8, label=f"port {port}")
            ax.set_ylabel(f"{side} {'TX' if side == 'P' else 'RX'} (Gbps)")
            ax.legend(ncol=4, fontsize=8)
        axes[-1].set_xlabel("Time since formal start (s)")
        fig.suptitle("Physical port bandwidth")
        fig.tight_layout()
        fig.savefig(figures / "network_per_port.png", dpi=180)
        plt.close(fig)

    hits = summary["hbm_token_hits"]
    cache_values = [hits["p"]["hbm_hit_fraction"], hits["d"]["hbm_hit_fraction"],
                    summary["d_dram_ready_fraction_of_checked_chunks"]]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(["P HBM tokens", "D HBM tokens", "D DRAM disabled"],
           [v * 100 if v is not None else float("nan") for v in cache_values],
           color=["#395b81", "#72a5b3", "#dc6445"])
    ax.set(ylabel="Hit fraction (%)", ylim=(0, 100), title="Observed cache hits")
    ax.text(0, -.25, "D DRAM caching is disabled; HBM fractions are token-weighted.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout(); fig.savefig(figures / "cache_coverage.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    samples = table(root / "cache_samples.csv")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    series = [(axes[0], "prefill_pool_sample", "P", "P HBM occupancy"),
              (axes[1], "decode_pool_sample", "D", "D HBM occupancy"),
              (axes[2], "dram_pool_sample", "P", "P DRAM occupancy")]
    for ax, kind, prefix, title in series:
        for rank in range(8):
            points = []
            for row in samples:
                if row["event_type"] != kind or row["engine"] != f"{prefix}{rank}":
                    continue
                stamp, capacity = number(row, "reference_wall_ns"), number(row, "capacity_blocks")
                if stamp is None or not capacity:
                    continue
                occupied = (number(row, "occupied_blocks") if kind == "dram_pool_sample" else
                            (number(row, "active_blocks") or 0) + (number(row, "idle_valid_blocks") or 0))
                if occupied is None:
                    continue
                t = (stamp - wall_start) / 1e9
                if 0 <= t <= 1800:
                    points.append((t, occupied / capacity * 100))
            if points:
                ax.plot([p[0] for p in points], [p[1] for p in points], linewidth=.8, label=f"{prefix}{rank}")
        ax.set(ylabel="Occupancy (%)", ylim=(0, 105), title=title)
        if ax.lines:
            ax.legend(ncol=4, fontsize=8, loc="lower right")
    axes[-1].set_xlabel("Time since formal start (s)")
    fig.tight_layout()
    fig.savefig(figures / "cache_occupancy_timeline.png", dpi=180)
    plt.close(fig)

    bars = [("Observed", "e2e_ms"), ("1.53× RDMA", "e2e_if_rdma_1_53x_ms"),
            ("1.63× RDMA", "e2e_if_rdma_1_63x_ms")]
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

    if args.previous_summary:
        previous = json.loads(args.previous_summary.read_text())
        comparisons = [
            ("TTFT P50 (s)", "ttft_ms", 1000),
            ("RDMA exposed P50 (ms)", "rdma_api_exposed_ms", 1),
            ("RDMA payload P50 (GiB)", "rdma_bytes", 2**30),
            ("RDMA / TTFT P50 (%)", "rdma_exposed_ttft_ratio", .01),
        ]
        fig, axes = plt.subplots(1, len(comparisons), figsize=(13, 3.5))
        for ax, (title, field, divisor) in zip(axes, comparisons):
            values = [item["metrics"][field]["p50"] for item in (previous, summary)]
            values = [v / divisor if v is not None else float("nan") for v in values]
            ax.bar(["40 sessions", "80 sessions"], values, color=["#8fb1cc", "#dc6445"])
            ax.set_title(title)
        fig.suptitle("Different workload and cache settings; descriptive comparison")
        fig.tight_layout()
        fig.savefig(figures / "previous_round_comparison.png", dpi=180)
        plt.close(fig)

    print("figures written to", figures)


if __name__ == "__main__":
    main()
