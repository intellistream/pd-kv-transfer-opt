"""Build the five EXP2-C.2 figure groups and their CSV sources."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import csv_file, distribution
from analyze_turnover import ENGINES, FORMAL, KINDS, number, table


COLORS = {"EXP2-C": "#64748B", "EXP2-C.2": "#006C67",
          "H2D": "#376BAD", "RDMA": "#596B78", "D2H": "#BC5636"}
ENGINE_COLORS = dict(zip(ENGINES, ("#20827F", "#264D66", "#AF5A39", "#935379")))


def values(row, key):
    value = number(row, key)
    return float("nan") if value is None else value


def save(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def overall(analysis, output):
    name = "figure1_overall_performance"
    file = analysis / "comparison.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    rows = table(file)
    metrics = (("output_tokens_per_second_including_drain", "Output throughput (token/s)"),
               ("ttft_ms_p50", "TTFT P50 (ms)"), ("tpot_ms_p50", "TPOT P50 (ms)"),
               ("e2e_ms_p50", "E2E P50 (ms)"))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), layout="constrained")
    cohorts = ("EXP2-C", "EXP2-C.2")
    for axis, (metric, label) in zip(axes.flat, metrics):
        for index, cohort in enumerate(cohorts):
            row = next((row for row in rows if row["experiment"] == cohort and row["run"] == "B3"), {})
            axis.bar(index, values(row, metric), width=.58,
                     color=COLORS[cohort], label=cohort)
            axis.text(index, values(row, metric), f"{values(row, metric):.2f}",
                      ha="center", va="bottom", fontsize=8)
        axis.set_xticks(range(2), cohorts)
        axis.set_ylabel(label)
        if metric != "output_tokens_per_second_including_drain":
            axis.set_yscale("log")
    axes[0, 0].legend(frameon=False)
    save(fig, output, name)


def turnover(analysis, output):
    name = "figure2_state_turnover"
    file = analysis / "state_turnover.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    rows = {(row["run"], row["engine"], row["kind"]): row for row in table(file)}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), layout="constrained")
    panels = (("rank_tasks", "Rank tasks"), ("GiB", "Payload (GiB)"),
              ("execute_ms_p50", "Task P50 (ms)"))
    for axis, (field, label) in zip(axes, panels):
        for index, kind in enumerate(KINDS):
            selected = [rows.get(("B3", engine, kind), {}) for engine in ENGINES]
            axis.bar([i + (index - 1) * .25 for i in range(4)], [values(row, field) for row in selected],
                     width=.24, color=COLORS[kind], label=kind)
        axis.set_xticks(range(4), ENGINES)
        axis.set_ylabel(label)
        if field == "execute_ms_p50":
            axis.set_yscale("symlog", linthresh=.1)
    axes[0].legend(frameon=False)
    save(fig, output, name)


def latency(analysis, output):
    name = "figure3_latency_breakdown"
    file = analysis / "comparison.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    rows = table(file)
    stages = (("p_queue_excluding_dram_ms", "P queue excl. restore"),
              ("p_dram_wait_ms", "P restore wait"), ("p_forward_ms", "P forward"),
              ("d_allocation_ms", "D allocation"), ("d_dram_wait_ms", "D restore wait"),
              ("d_rdma_wait_ms", "D handoff wait"), ("d_forward_ms", "D forward"),
              ("proxy_ms", "Proxy dispatch"))
    fig, axis = plt.subplots(figsize=(10, 5.6), layout="constrained")
    for index, cohort in enumerate(("EXP2-C", "EXP2-C.2")):
        row = next((row for row in rows if row["experiment"] == cohort and row["run"] == "B3"), {})
        axis.barh([i + (index - .5) * .34 for i in range(len(stages))],
                  [values(row, field + "_p50") for field, _ in stages], height=.32,
                  color=COLORS[cohort], label=cohort)
    axis.set_yticks(range(len(stages)), [label for _, label in stages])
    axis.set_xlabel("P50 contribution interpreted from measured stages (ms)")
    axis.set_xscale("symlog", linthresh=1)
    axis.legend(frameon=False)
    save(fig, output, name)


def resources(analysis, output):
    name = "figure4_resource_timeline"
    file = analysis / "resources_with_dram.csv"
    shutil.copyfile(file, output / (name + ".csv"))
    rows = [row for row in table(file) if row["run"] == "B3"]
    x = [values(row, "second") for row in rows]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    for engine in ENGINES:
        axes[0].plot(x, [values(row, f"{engine}_idle_valid_blocks") + values(row, f"{engine}_active_blocks")
                         for row in rows], lw=.8, color=ENGINE_COLORS[engine], label=engine)
        axes[1].plot(x, [values(row, f"{engine}_dram_occupied_blocks") for row in rows],
                     lw=.8, color=ENGINE_COLORS[engine], label=engine)
    for key, label in (("aggregate_tx_Gbps", "P MAC TX"), ("aggregate_rx_Gbps", "D MAC RX")):
        axes[2].plot(x, [values(row, key) for row in rows], lw=.8, label=label)
    axes[0].set_ylabel("HBM valid + active blocks")
    axes[1].set_ylabel("DRAM occupied blocks")
    axes[2].set_ylabel("Bidirectional NIC (Gbps)")
    axes[2].set_xlabel("Formal window (s)")
    for axis in axes:
        axis.legend(frameon=False, ncol=4, fontsize=8)
    save(fig, output, name)


def interference(analysis, output):
    name = "figure5_task_interference_overlap"
    tasks = [row for row in table(analysis / "task_events.csv")
             if row["request_phase"] == "measured" and row["request_status"] == "complete"]
    concurrent = table(analysis / "concurrent_sources.csv") if (analysis / "concurrent_sources.csv").exists() else []
    per_request = table(analysis / "write_overlap_by_request.csv")
    cohorts = defaultdict(list)
    for row in tasks:
        overlap = number(row, "device_compute_overlap_ms")
        group = "unknown" if overlap is None else "overlap" if overlap > 0 else "no overlap"
        cohorts[(row["engine"][0], row["kind"], group)].append(row)
    summary = [{
        "role": role, "kind": kind, "compute_overlap": group,
        **{f"{field}_{stat}": value for field in (
            "execute_ms", "payload_Gbps", "device_compute_overlap_ms",
            "other_dma_overlap_ms", "rdma_api_overlap_upper_ms", "enqueue_to_submit_ms")
           for stat, value in distribution(number(row, field) for row in sample).items()},
    } for (role, kind, group), sample in sorted(cohorts.items())]
    csv_file(output / (name + ".csv"), summary)
    shutil.copyfile(analysis / "write_overlap_by_request.csv", output / "figure5_request_tpot.csv")
    if concurrent:
        shutil.copyfile(analysis / "concurrent_sources.csv", output / "figure5_same_request_h2d_rdma.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), layout="constrained")
    for kind in ("H2D", "D2H"):
        subset = [row for row in tasks if row["kind"] == kind
                  and number(row, "device_compute_overlap_ms") is not None and (number(row, "execute_ms") or 0) > 0]
        axes[0, 0].scatter(
            [number(row, "device_compute_overlap_ms") / number(row, "execute_ms") for row in subset],
            [number(row, "payload_Gbps") for row in subset], s=10, alpha=.45,
            color=COLORS[kind], label=kind)
    axes[0, 0].set_xlabel("DMA execution overlapping model forward")
    axes[0, 0].set_ylabel("Effective bandwidth (Gbps)")
    axes[0, 0].legend(frameon=False)
    for pair, color in (("pair0", "#285C83"), ("pair1", "#B65D37")):
        group = [row for row in per_request if row["pair"] == pair]
        axes[0, 1].scatter([values(row, "d2h_device_compute_overlap_ms_sum_across_ranks") for row in group],
                           [values(row, "tpot_ms") for row in group], s=10, alpha=.45,
                           label=pair, color=color)
    axes[0, 1].set_xlabel("Request D2H/forward overlap (rank-ms)")
    axes[0, 1].set_ylabel("TPOT (ms)")
    axes[0, 1].set_xscale("symlog", linthresh=1)
    axes[0, 1].legend(frameon=False)

    if concurrent:
        ratios = [number(row, "h2d_rdma_overlap_fraction") for row in concurrent]
        ratios = [value for value in ratios if value is not None]
        axes[1, 0].hist(ratios, bins=20, color="#006C67", alpha=.8)
        axes[1, 0].set_xlabel("Same-request H2D/RDMA overlap fraction")
        axes[1, 0].set_ylabel("Requests")
    else:
        axes[1, 0].text(.5, .5, "No request carried both H2D and RDMA", ha="center", va="center")
        axes[1, 0].set_axis_off()

    for index, kind in enumerate(KINDS):
        selected = [number(row, "execute_ms") for row in tasks
                    if row["kind"] == kind and row["request_status"] == "complete"]
        selected = [value for value in selected if value is not None]
        if selected:
            axes[1, 1].boxplot(selected, positions=[index], widths=.5, patch_artist=True,
                               boxprops={"facecolor": COLORS[kind], "alpha": .65})
    axes[1, 1].set_xticks(range(3), KINDS)
    axes[1, 1].set_ylabel("Rank-task execution time (ms)")
    axes[1, 1].set_yscale("symlog", linthresh=.1)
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
