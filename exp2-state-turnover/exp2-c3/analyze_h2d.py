"""Join C.3 packing, submission and completion to the C.2 rank-job analysis."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def events(root):
    names = {"dram_dma_submitted", "h2d_dim_exchange_issued", "dram_dma_complete"}
    found = defaultdict(dict)
    for path in root.glob("nodes/*/[PD][01]/trace/events-*.jsonl"):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["event_type"] in names and row.get("direction") == "H2D":
                    key = (row["engine_id"], str(row["rank_id"]), str(row["job_id"]))
                    found[key][row["event_type"]] = row
    return found


def complete_measured(row):
    return row["request_phase"] == "measured" and row["request_status"] == "complete"


def collect(root):
    by_job = events(root)
    output = []
    for task in read_csv(root / "analysis/task_events.csv"):
        if task["kind"] != "H2D" or not complete_measured(task):
            continue
        key = tuple(task[name] for name in ("engine", "rank", "job"))
        group = by_job[key]
        submit = group["dram_dma_submitted"]
        issued = group["h2d_dim_exchange_issued"]
        done = group["dram_dma_complete"]
        if submit["h2d_backend"] != "sgl-dim-exchange" or int(task["bytes"]) != submit["transfer_bytes"]:
            raise ValueError(f"Unexpected transfer identity for {key}")
        elapsed = (done["timestamp_monotonic_ns"] - submit["h2d_begin_ns"]) / 1e6
        output.append(task | {
            "pack_ms": submit["h2d_pack_ms"],
            "scratch_wait_ms": submit["h2d_scratch_wait_ms"],
            "api_ms": issued["h2d_api_ms"],
            "worker_to_observed_done_ms": elapsed,
            "effective_Gbps_including_pack": int(task["bytes"]) * 8e-6 / elapsed,
        })
    if {row["engine"] for row in output} != {"P0", "P1", "D0", "D1"}:
        raise ValueError("The measured cohort must exercise H2D in all four instances")
    return output


def h2d_summary(rows):
    result = {}
    for role in ("P", "D"):
        subset = [row for row in rows if row["engine"].startswith(role)]
        fields = ("pack_ms", "api_ms", "scratch_wait_ms", "execute_ms",
                  "worker_to_observed_done_ms", "effective_Gbps_including_pack",
                  "payload_Gbps", "other_dma_overlap_ms", "rdma_api_overlap_upper_ms",
                  "device_compute_overlap_ms")
        stats = {}
        for field in fields:
            values = [float(row[field]) for row in subset if row.get(field) not in ("", None)]
            if values:
                stats[field] = {"p50": median(values), "n": len(values),
                                "nonzero": sum(value > 0 for value in values)}
        result[role] = {"jobs": len(subset), "bytes": sum(int(row["bytes"]) for row in subset),
                        "metrics": stats}
    return result


def baseline_h2d(root):
    timed = defaultdict(list)
    for row in read_csv(root / "c2-baseline/task_events.csv"):
        if row["kind"] != "H2D" or not complete_measured(row):
            continue
        submit = row["wall_submit_ns"]
        if not submit or not row["wall_complete_observed_ns"]:
            continue
        milliseconds = (int(row["wall_complete_observed_ns"]) - int(submit)) / 1e6
        if milliseconds > 0:
            timed[row["engine"][0]].append(int(row["bytes"]) * 8e-6 / milliseconds)
    return {role: {"n": len(values), "worker_observed_Gbps_p50": median(values)}
            for role, values in timed.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = collect(args.root)
    output = args.root / "analysis"
    with (output / "h2d_job_stages.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"C.3": h2d_summary(rows), "C.2": baseline_h2d(args.root)}
    (output / "h2d_inclusive.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
