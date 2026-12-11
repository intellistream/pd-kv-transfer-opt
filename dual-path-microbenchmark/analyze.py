"""Analyze verified four-rank measurements and plot aggregate bandwidth."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev


def stats(values):
    values = list(values)
    return {"n": len(values), "mean": mean(values) if values else None,
            "p50": median(values) if values else None,
            "stdev": stdev(values) if len(values) > 1 else None}


def key(row):
    return (row["layout"], row["size_gib_per_rank"], row["mode"], row["requested_ratio"], row["trial"])


def read_verified(path):
    transfers, checks = {}, set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("event") == "verified":
                if row.get("rank_count") != 4:
                    raise ValueError("verification did not cover four ranks")
                checks.add(key(row))
            elif row.get("verification") == "pending":
                if key(row) in transfers:
                    raise ValueError(f"duplicate transfer receipt: {key(row)}")
                transfers[key(row)] = row
    if checks - transfers.keys():
        raise ValueError("verification without matching transfer receipt")
    return [transfers[k] for k in transfers if k in checks], len(transfers.keys() - checks)


def path_stats(rows, path):
    elapsed, bandwidth, finish, overlap, skew = [], [], [], [], []
    for row in rows:
        active = [r[path] for r in row["ranks"] if r[path]["bytes"]]
        if not active:
            continue
        begin, end = min(x["start_ns"] for x in active), max(x["end_ns"] for x in active)
        elapsed.append((end - begin) / 1e6)
        finish.append((end - row["cluster_start_ns"]) / 1e6)
        bandwidth.append(sum(x["bytes"] for x in active) * 8 / (end - begin))
        for rank in row["ranks"]:
            h, r = rank["h2d"], rank["rdma"]
            if h["bytes"] and r["bytes"]:
                overlap.append(max(0, min(h["end_ns"], r["end_ns"]) - max(h["start_ns"], r["start_ns"])) / 1e6)
                skew.append(abs(h["start_ns"] - r["start_ns"]) / 1e6)
    return {"path_elapsed_ms": stats(elapsed), "finish_from_cluster_start_ms": stats(finish),
            "path_gbps": stats(bandwidth), "same_rank_host_overlap_ms": stats(overlap),
            "same_rank_start_skew_ms": stats(skew)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    rows, unverified = read_verified(root / "trials.jsonl")
    if unverified or len(rows) != 132:
        raise ValueError(f"expected 132 verified trials, got {len(rows)} with {unverified} unverified")
    ratios = json.loads((root / "ratios.json").read_text())
    groups = defaultdict(list)
    for row in rows:
        if not row["warmup"]:
            groups[(row["layout"], row["size_gib_per_rank"], row["mode"], row["requested_ratio"])].append(row)
    if len(groups) != 22 or any(len(group) != 5 for group in groups.values()):
        raise ValueError("formal sample matrix is incomplete")
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    summaries = []
    for (layout, size, mode, ratio), group in sorted(groups.items()):
        item = {"layout": layout, "size_gib_per_rank": size, "mode": mode, "requested_ratio": ratio,
                "actual_ratio": group[0]["actual_ratio"], "n": len(group),
                "selected": mode != "C" or ratio == ratios[layout]["chosen_ratio"],
                "completion_ms": stats(r["completion_ms"] for r in group),
                "cluster_gbps": stats(r["cluster_gbps"] for r in group),
                "h2d": path_stats(group, "h2d"), "rdma": path_stats(group, "rdma")}
        summaries.append(item)
    comparisons = []
    for layout in ("contiguous", "kv-pages"):
        for size in (12, 24, 36):
            choice = {r["mode"]: r for r in summaries if r["layout"] == layout
                      and r["size_gib_per_rank"] == size and r["selected"]}
            if set(choice) != {"A", "B", "C"}:
                raise ValueError("missing selected comparison")
            a, b, c = (choice[k] for k in ("A", "B", "C"))
            independent = a["cluster_gbps"]["mean"] + b["cluster_gbps"]["mean"]
            comparisons.append({"layout": layout, "size_gib_per_rank": size,
                                "local_ratio": c["actual_ratio"],
                                "rdma_ms": a["completion_ms"]["mean"],
                                "h2d_ms": b["completion_ms"]["mean"],
                                "mixed_ms": c["completion_ms"]["mean"],
                                "rdma_gbps": a["cluster_gbps"]["mean"],
                                "h2d_gbps": b["cluster_gbps"]["mean"],
                                "mixed_gbps": c["cluster_gbps"]["mean"],
                                "speedup_vs_rdma": a["completion_ms"]["mean"] / c["completion_ms"]["mean"],
                                "fraction_of_independent_sum": c["cluster_gbps"]["mean"] / independent,
                                "gap_gbps": independent - c["cluster_gbps"]["mean"]})
    report = {"verified_trials": len(rows), "formal_groups": len(groups), "ratios": ratios,
              "groups": summaries, "comparisons": comparisons}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "comparisons.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row_index, layout in enumerate(("contiguous", "kv-pages")):
        data = [x for x in comparisons if x["layout"] == layout]
        for j, (name, color) in enumerate((("rdma_gbps", "#4c78a8"), ("h2d_gbps", "#f58518"),
                                           ("mixed_gbps", "#54a24b"))):
            axes[row_index, 0].bar([i + (j - 1) * .23 for i in range(3)],
                                   [x[name] for x in data], width=.23, label=name.replace("_gbps", ""), color=color)
        axes[row_index, 0].set_xticks(range(3), [str(x["size_gib_per_rank"]) for x in data])
        axes[row_index, 0].set_title(layout + " · aggregate bandwidth")
        axes[row_index, 0].set_ylabel("Gbps")
        axes[row_index, 0].legend()
        axes[row_index, 1].plot([x["size_gib_per_rank"] for x in data],
                                [x["speedup_vs_rdma"] for x in data], marker="o")
        axes[row_index, 1].axhline(1, color="gray", linewidth=.7)
        axes[row_index, 1].set_xticks([12, 24, 36])
        axes[row_index, 1].set_title(layout + " · mixed / RDMA speedup")
        axes[row_index, 1].set_xlabel("GiB per rank")
        axes[row_index, 1].set_ylabel("Speedup (×)")
    fig.tight_layout()
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures/aggregate.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, layout in zip(axes, ("contiguous", "kv-pages")):
        candidates = [x for x in summaries if x["layout"] == layout and
                      x["size_gib_per_rank"] == 24 and x["mode"] == "C"]
        candidates.sort(key=lambda x: x["actual_ratio"])
        ax.plot([x["actual_ratio"] * 100 for x in candidates],
                [x["completion_ms"]["mean"] for x in candidates], marker="o")
        for item in candidates:
            ax.annotate("selected" if item["selected"] else "",
                        (item["actual_ratio"] * 100, item["completion_ms"]["mean"]))
        ax.set_title(layout + " · 24 GiB/rank")
        ax.set_xlabel("Actual H2D share (%)")
        ax.set_ylabel("Completion time (ms)")
    fig.tight_layout()
    fig.savefig(root / "figures/ratio_selection.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, layout in zip(axes, ("contiguous", "kv-pages")):
        selected = [x for x in summaries if x["layout"] == layout and x["mode"] == "C" and x["selected"]]
        selected.sort(key=lambda x: x["size_gib_per_rank"])
        for path, color in (("h2d", "#f58518"), ("rdma", "#4c78a8")):
            ax.plot([x["size_gib_per_rank"] for x in selected],
                    [x[path]["finish_from_cluster_start_ms"]["mean"] for x in selected],
                    marker="o", label=path.upper(), color=color)
        ax.set_title(layout + " · path finish")
        ax.set_xlabel("GiB per rank")
        ax.set_ylabel("Finish from cluster start (ms)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(root / "figures/path_finish.png", dpi=180)
    plt.close(fig)
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
