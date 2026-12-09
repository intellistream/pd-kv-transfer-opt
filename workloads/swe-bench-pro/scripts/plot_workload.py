"""Render the EXP1 figures and publish their source tables."""

import argparse
import csv
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from analyze_workload import LABELS, label, output, read_lines


COLORS = ("#28586f", "#00866e", "#bd643b", "#766ea7")


def plot_cdf(axis, values, name, color):
    values = sorted(values)
    if values:
        axis.step(values, [(i + 1) / len(values) for i in range(len(values))], where="post",
                  label=f"{name} (n={len(values):,})", color=color, linewidth=1.5)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(0, 1.01)


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    stats = root / "statistics"
    sessions = read_lines(root / "processed/sessions.jsonl")
    requests = read_lines(root / "processed/request_metrics.jsonl")
    for r in requests:
        r["input_bin"] = label(r["input_token_count"])
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.axisbelow":True, "pdf.fonttype":42})

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    x = [r["recorded_model_calls"] for r in sessions]
    plot_cdf(ax, x, "Agent sessions", COLORS[0])
    middle = statistics.median(x)
    ax.axvline(middle, color=COLORS[2], linestyle="--", label=f"P50: {middle:g} calls")
    ax.set(xlabel="Recorded model calls per session", ylabel="Cumulative share", title="Session interaction length")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=.18)
    path = directory / "01-session-interaction-length"
    output(path.with_suffix(".csv"), ({k:r[k] for k in ("session_id","recorded_model_calls","source_reported_model_calls")} for r in sessions))
    save(fig, path)

    fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
    fields = ("input_token_count", "reference_output_token_count", "context_total_tokens")
    for i, (key, name) in enumerate(zip(fields,("Input", "Observable output", "Input plus output"),strict=True)):
        plot_cdf(ax, [max(1,r[key]) for r in requests], name, COLORS[i])
    ax.axvline(32768, color="#4a4a4a", linewidth=1.0, linestyle="--", label="32,768-token serving limit")
    ax.set(xscale="log", xlabel="Tokens per request (log scale)", ylabel="Cumulative share", title="Request input and output lengths")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=.18)
    path = directory / "02-input-output-lengths"
    output(path.with_suffix(".csv"), ({k:r[k] for k in ("request_id",*fields,"context_limit_eligible")} for r in requests))
    save(fig, path)

    ordered = sorted(sessions, key=lambda s:(s["recorded_model_calls"],s["session_id"]))
    representatives = [ordered[round((len(ordered)-1)*q)] for q in (.1,.5,.9)]
    fig, axes = plt.subplots(1,3,figsize=(11,3.7),sharey=True,layout="constrained")
    source = []
    for ax, session, name in zip(axes, representatives, ("P10", "P50", "P90"), strict=True):
        rr = [r for r in requests if r["session_id"]==session["session_id"]]
        rounds = [r["round_id"] for r in rr]
        for i, (key, series) in enumerate((("input_token_count","Input"),("previous_input_lcp_tokens","Shared prefix"),("changed_suffix_tokens","Changed suffix"))):
            ax.plot(rounds, [r[key] for r in rr], label=series, color=COLORS[i], lw=1.45)
        ax.axhline(32768, color="#555555", ls="--", linewidth=.8)
        ax.set(xlabel="Recorded round", title=f"{name} by call count · {len(rr)} calls")
        ax.grid(axis="y",alpha=.18)
        source.extend(dict(representative=name, **{k:r[k] for k in ("session_id","request_id","round_id","input_token_count",
                                                               "previous_input_lcp_tokens","changed_suffix_tokens")}) for r in rr)
    axes[0].set_ylabel("Tokens")
    axes[0].set_ylim(0, max(32768, max(row["input_token_count"] for row in source)) * 1.04)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Context evolution within representative sessions")
    path = directory / "03-context-evolution"
    output(path.with_suffix(".csv"),source)
    save(fig,path)

    fig, axes = plt.subplots(1,2,figsize=(10.7,3.9),layout="constrained")
    ratios = [("potential_prefix_reuse_ratio","Adjacent input LCP"),
              ("potential_context_reuse_ratio","Prior input plus output"), ("block_aligned_reuse_ratio","128-token blocks")]
    successors = [r for r in requests if r["parent_request_id"] is not None]
    for i,(field,name) in enumerate(ratios):
        plot_cdf(axes[0],[r[field] for r in successors],name,COLORS[i])
        marks = [(j,[r[field] for r in successors if r["input_bin"]==bucket]) for j,bucket in enumerate(LABELS)]
        valid = [(j,statistics.median(values)) for j,values in marks if values]
        if valid:
            axes[1].plot([j for j,_ in valid],[v for _,v in valid],marker="o",color=COLORS[i],label=name,ms=4)
    axes[0].set(xlim=(0,1.01),xlabel="Potentially reusable share",ylabel="Cumulative share",title="Distribution across adjacent turns")
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set_xticks(range(len(LABELS)),[f"{bucket}\n{sum(r['input_bin']==bucket for r in successors)}" for bucket in LABELS], fontsize=8)
    axes[1].set(ylim=(0,1.04),xlabel="Input length and sample count",title="Median by input length")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    for ax in axes:ax.grid(axis="y",alpha=.18)
    path=directory/"04-potential-prefix-reuse"
    output(path.with_suffix(".csv"),({k:r[k] for k in ("request_id","input_bin",*(field for field,_ in ratios))} for r in successors))
    save(fig,path)

    fig, ax = plt.subplots(figsize=(7.6,4.2),layout="constrained")
    with (stats/"kv-working-set.csv").open(encoding="utf-8") as file:
        ws=list(csv.DictReader(file))
    for i,(cohort,name) in enumerate((("observed_all_lengths","All observed lengths"),("replayable_32k_prefix","32K replay prefixes"),
                                     ("complete_32k_sessions","Complete 32K sessions"))):
        pop=[r for r in ws if r["cohort"]==cohort]
        sizes=[int(r["sessions"]) for r in pop]
        ax.plot(sizes,[float(r["p50_gib_per_rank"]) for r in pop],marker="o",color=COLORS[i],label=name)
        ax.fill_between(sizes,[float(r["p10_gib_per_rank"]) for r in pop],[float(r["p90_gib_per_rank"]) for r in pop],color=COLORS[i],alpha=.13)
    for color,role in zip(("#272727","#777777"),("prefill","decode"),strict=True):
        capacity=float(ws[0][f"{role}_gib_per_rank"])
        ax.axhline(capacity,ls="--",lw=1,color=color,label=f"{role.capitalize()} KV capacity {capacity:.1f} GiB")
    ax.set(xticks=(4,8,16,32,64),ylim=(0,None),xlabel="Sessions assumed resident",ylabel="KV per TP rank (GiB)",
           title="Hypothetical concurrent session peaks")
    ax.legend(frameon=False,fontsize=8)
    ax.grid(axis="y",alpha=.18)
    path=directory/"05-kv-working-set"
    output(path.with_suffix(".csv"),ws)
    save(fig,path)

    timing_fields = (("request_start_gap_seconds","Adjacent provider starts"),
                     ("source_reported_provider_span_seconds","Provider created → completed"),
                     ("agent_tool_phase_proxy_seconds","Agent return → last tool record"))
    timed=[r for r in requests if r["original_request_timestamp"] is not None]
    if timed:
        fig, ax = plt.subplots(figsize=(7.6,3.8),layout="constrained")
        for i,(field,name) in enumerate(timing_fields):
            plot_cdf(ax,[r[field] for r in timed if r[field] is not None],name,COLORS[i])
        ax.set(xscale="symlog", xlabel="Seconds within the same session (symlog scale)",ylabel="Cumulative share",
               title="Recorded model and tool-event intervals")
        ax.set_xlim(left=0)
        ax.grid(axis="y",alpha=.18)
        ax.legend(frameon=False,fontsize=8,loc="lower right")
        path=directory/"06-recorded-intervals"
        output(path.with_suffix(".csv"),({k:r[k] for k in ("request_id","source_model",*(f for f,_ in timing_fields))} for r in timed))
        save(fig,path)


if __name__ == "__main__":
    main()
