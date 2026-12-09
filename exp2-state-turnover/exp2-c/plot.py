"""Build EXP2-C's five figure groups with their underlying CSVs."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import csv_file, distribution
from analyze_turnover import ENGINES, FORMAL, KINDS, number, table


COLORS = {"EXP2-B": "#64748B", "EXP2-C": "#006C67", "H2D": "#376BAD",
          "RDMA": "#596B78", "D2H": "#BC5636"}
ENGINE_COLORS = dict(zip(ENGINES, ("#20827F", "#264D66", "#AF5A39", "#935379")))


def values(row, key):
    v = number(row, key)
    return float("nan") if v is None else v


def save(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def overall(analysis, output):
    name = "figure1_overall_performance"
    file = analysis / "comparison.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    rows = table(file)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), layout="constrained")
    metrics = (("output_tokens_per_second_including_drain", "Output throughput (token/s)"),
               ("ttft_ms_p50", "TTFT P50 (ms)"), ("tpot_ms_p50", "TPOT P50 (ms)"),
               ("e2e_ms_p50", "E2E P50 (ms)"))
    for a, (metric, label) in zip(axes.flat, metrics):
        for j, experiment in enumerate(("EXP2-B", "EXP2-C")):
            group = {r["run"]: r for r in rows if r["experiment"] == experiment}
            a.bar([i+(j-.5)*.35 for i in range(3)],
                  [values(group.get(arm, {}), metric) for arm in FORMAL], width=.34,
                  label=experiment, color=COLORS[experiment])
        a.set_ylabel(label)
        a.set_xticks(range(3), ("8 sessions", "16 sessions", "32 sessions"))
        if metric != "output_tokens_per_second_including_drain":
            a.set_yscale("log")
    axes[0, 0].legend()
    save(fig, output, name)


def turnover(analysis, output):
    name = "figure2_state_turnover"
    file = analysis / "state_turnover.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    rows = {(r["run"], r["engine"], r["kind"]): r for r in table(file)}
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.8), layout="constrained", sharex=True)
    for c, arm in enumerate(FORMAL):
        for a, (key, label) in zip(axes[:, c], (
            ("rank_tasks", "Rank tasks"), ("GiB", "Payload (GiB)"), ("execute_ms_p50", "Task P50 (ms)")
        )):
            for j, kind in enumerate(KINDS):
                selected = [rows.get((arm, engine, kind), {}) for engine in ENGINES]
                a.bar([i+(j-1)*.24 for i in range(4)], [values(row, key) for row in selected],
                      width=.23, color=COLORS[kind], label=kind)
            a.set_yscale("symlog", linthresh=0.1 if key == "execute_ms_p50" else 1)
            if c == 0:
                a.set_ylabel(label)
            a.set_xticks(range(4), ENGINES)
        axes[0, c].set_title(f"{arm} · {8 * 2**c} sessions")
    axes[0, 0].legend()
    save(fig, output, name)


def latency(analysis, output):
    name = "figure3_latency_breakdown"
    file = analysis / "comparison.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    rows = table(file)
    stages = (("p_queue_excluding_dram_ms", "P queue excl. restore"), ("p_forward_ms", "P forward"),
              ("p_dram_wait_ms", "P restore wait"), ("d_dram_wait_ms", "D restore wait"),
              ("d_rdma_wait_ms", "D handoff wait"), ("d_allocation_ms", "D allocation"),
              ("d_queue_after_ready_ms", "D ready queue"), ("d_forward_ms", "D forward"),
              ("proxy_ms", "Proxy dispatch"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for axis, arm in zip(axes, FORMAL):
        for j, row in enumerate(r for r in rows if r["run"] == arm):
            baseline = {"d_rdma_wait_ms": "remote_wait_ms", "p_queue_excluding_dram_ms": "p_queue_ms"}
            metrics = [baseline.get(field, field) if row["experiment"] == "EXP2-B" else field
                       for field, _ in stages]
            axis.barh([i + (j-.5)*.35 for i in range(len(stages))],
                      [values(row, f"{field}_p50") for field in metrics],
                      height=.34, label=row["experiment"], color=COLORS[row["experiment"]])
        axis.set_yticks(range(len(stages)), [label for _, label in stages])
        axis.invert_yaxis()
        axis.set_title(arm)
        axis.set_xlabel("Per-stage P50 (ms)")
        axis.set_xscale("symlog", linthresh=1)
    axes[0].legend()
    save(fig, output, name)


def resources(analysis, output):
    name = "figure4_resource_timeline"
    file = analysis / "resources_with_dram.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    all_rows = table(file)
    runs = [arm for arm in FORMAL if any(row["run"] == arm for row in all_rows)]
    fig, axes = plt.subplots(5, len(runs), figsize=(5*len(runs), 10), layout="constrained", squeeze=False)
    for c, arm in enumerate(runs):
        rows = [row for row in all_rows if row["run"] == arm]
        x = [int(row["second"]) for row in rows]
        for engine, color in ENGINE_COLORS.items():
            hbm = [values(row, f"{engine}_active_blocks") + values(row, f"{engine}_idle_valid_blocks") for row in rows]
            axes[0, c].plot(x, hbm, lw=.75, color=color, label=engine)
            axes[1, c].plot(x, [values(row, f"{engine}_dram_occupied_blocks") for row in rows], lw=.75, color=color)
        for key, label in (("aggregate_tx_Gbps", "P MAC TX"), ("aggregate_rx_Gbps", "D MAC RX")):
            axes[2, c].plot(x, [values(row, key) for row in rows], lw=.7, label=label)
        for side in ("P", "D"):
            for direction in ("H2D", "D2H"):
                key = f"{side}_{direction}_completion_bucket_Gbps"
                axes[3, c].plot(x, [values(row, key) for row in rows], lw=.75,
                                ls="-" if side == "D" else "--", color=COLORS[direction],
                                label=f"{side} {direction}")
        for engine in ("D0", "D1"):
            axes[4, c].plot(x, [values(row, f"{engine}_mean_batch_size") for row in rows], lw=.75,
                            color=ENGINE_COLORS[engine], label=f"{engine} forward batch")
        for row in (0, 2, 3, 4):
            axes[row, c].legend(fontsize=7, ncol=2, loc="upper right")
        axes[0, c].set_title(arm)
        axes[4, c].set_xlabel("Formal window (s)")
    labels = ("HBM valid + active blocks", "DRAM occupied blocks", "RDMA MAC (Gbps)",
              "DMA completion payload (Gb/s)", "D mean batch size")
    for i, label in enumerate(labels):
        axes[i, 0].set_ylabel(label)
    save(fig, output, name)


def interference(analysis, output):
    name = "figure5_task_interference_overlap"
    tasks = [row for row in table(analysis / "task_events.csv") if row["request_phase"] == "measured"
             and row["request_status"] == "complete" and row["kind"] in ("H2D", "D2H")]
    timings = defaultdict(list)
    for row in tasks:
        overlap = number(row, "device_compute_overlap_ms")
        group = "unknown" if overlap is None else "overlap" if overlap > 0 else "no overlap"
        timings[(row["run"], row["engine"][0], row["kind"], group)].append(row)
    cohorts = [{
        "run": run, "role": role, "kind": kind, "compute_overlap": group,
        **{f"{name}_{stat}": val for name in (
            "execute_ms", "payload_Gbps", "device_compute_overlap_ms", "other_dma_overlap_ms",
            "rdma_api_overlap_upper_ms", "fence_wait_ms", "enqueue_to_submit_ms")
           for stat, val in distribution(number(r, name) for r in sample).items()},
    } for (run, role, kind, group), sample in sorted(timings.items())]
    csv_file(output / (name + ".csv"), cohorts)
    per_request = table(analysis / "write_overlap_by_request.csv")
    shutil.copyfile(analysis / "write_overlap_by_request.csv", output / "figure5_request_tpot.csv")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8), layout="constrained")
    for col, arm in enumerate(FORMAL):
        axis = axes[0, col]
        for direction in ("H2D", "D2H"):
            subset = [row for row in tasks if row["run"] == arm and row["kind"] == direction
                      and row.get("device_compute_overlap_ms") and float(row["execute_ms"]) > 0]
            axis.scatter([float(row["device_compute_overlap_ms"]) / float(row["execute_ms"]) for row in subset],
                         [values(row, "payload_Gbps") for row in subset], s=8, alpha=.42,
                         color=COLORS[direction], label=direction)
        axis.set_title(arm)
        axis.set_xlabel("Same-rank DMA fraction overlapping model forward")
        axis = axes[1, col]
        for pair, color in (("pair0", "#285C83"), ("pair1", "#B65D37")):
            group = [r for r in per_request if r["run"] == arm and r["pair"] == pair]
            axis.scatter([values(r, "d2h_device_compute_overlap_ms_sum_across_ranks") for r in group],
                         [values(r, "tpot_ms") for r in group], s=8, alpha=.45, label=pair, color=color)
        axis.set_xlabel("Request's D2H / forward overlap (rank-ms)")
        axis.set_xscale("symlog", linthresh=1)
    axes[0, 0].set_ylabel("DMA effective bandwidth (Gbps)")
    axes[1, 0].set_ylabel("TPOT (ms)")
    axes[0, 0].legend()
    axes[1, 0].legend()
    save(fig, output, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    analysis, output = args.root / "analysis", args.root / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    for draw in (overall, turnover, latency, resources, interference):
        draw(analysis, output)


if __name__ == "__main__":
    main()
