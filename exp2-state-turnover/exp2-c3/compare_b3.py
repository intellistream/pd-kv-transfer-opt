"""Summarize complete and matched B3 samples from C, C.2 and C.3."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from analyze_h2d import read_csv


LATENCY = (
    "ttft_ms", "tpot_ms", "e2e_ms", "p_queue_ms", "p_queue_excluding_dram_ms",
    "p_forward_ms", "p_dram_wait_ms", "d_dram_wait_ms", "d_rdma_wait_ms",
    "d_allocation_ms", "d_queue_after_ready_ms", "d_forward_ms", "proxy_ms",
)


def selected(path):
    return {row["source_id"]: row for row in read_csv(path)
            if row["run"] == "B3" and row["phase"] == "measured"
            and row["status"] == "complete"}


def values(rows, name):
    return [float(row[name]) for row in rows if row.get(name) not in (None, "")]


def summarize_turnover(path):
    groups = defaultdict(list)
    for row in read_csv(path):
        if row["request_phase"] == "measured" and row["request_status"] == "complete":
            groups[row["engine"][0], row["kind"]].append(row)
    result = {}
    for (role, kind), rows in sorted(groups.items()):
        result.setdefault(role, {})[kind] = {
            "jobs": len(rows),
            "bytes": sum(int(row["bytes"]) for row in rows),
            "p50": {key: median(observed) for key in
                    ("execute_ms", "enqueue_to_submit_ms", "payload_Gbps")
                    if (observed := values(rows, key))},
            "overlap": {
                key: {"observed": len(observed), "nonzero": sum(value > 0 for value in observed),
                      "p50_ms": median(observed)}
                for key in ("device_compute_overlap_ms", "other_dma_overlap_ms",
                            "rdma_api_overlap_upper_ms")
                if (observed := values(rows, key))
            },
        }
    return result


def summarize(root):
    directories = {"C": root / "baseline", "C.2": root / "c2-baseline", "C.3": root / "analysis"}
    cohorts = {name: selected(path / "requests.csv") for name, path in directories.items()}
    result = {}
    for name, path in directories.items():
        window, = [row for row in read_csv(path / "throughput.csv") if row["run"] == "B3"]
        rows = cohorts[name].values()
        result[name] = {
            "throughput": window,
            "latency_p50_ms": {metric: median(sample) for metric in LATENCY
                               if (sample := values(rows, metric))},
            "rdma_payload_bytes": sum(values(rows, "payload_bytes")),
            "host_cache_hit_tokens": {
                phase: sum(values(rows, f"{phase}_dram_hit_tokens")) for phase in ("p", "d")
            },
        }
    latest = cohorts["C.3"]
    paired = {}
    for baseline in ("C", "C.2"):
        common = latest.keys() & cohorts[baseline].keys()
        elapsed = {}
        for name in ("ttft_ms", "tpot_ms", "e2e_ms", "payload_bytes"):
            delta = [float(latest[i][name]) - float(cohorts[baseline][i][name])
                     for i in common if latest[i].get(name) and cohorts[baseline][i].get(name)]
            if delta:
                elapsed[name] = {"n": len(delta), "median_delta": median(delta), "sum_delta": sum(delta)}
        paired[baseline] = {"matched": len(common), "differences": elapsed}
    return {
        "runs": result,
        "matched_c3_minus_baseline": paired,
        "rank_tasks": {name: summarize_turnover(directories[name] / "task_events.csv")
                       for name in ("C.2", "C.3")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    (args.root / "analysis/c3_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
