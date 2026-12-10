"""Publish valid client-only A/B results and describe the interrupted C arm."""
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(sys.argv[1]).resolve(strict=True)
analysis, figures = root / "interrupted-analysis", root / "interrupted-figures"
analysis.mkdir(exist_ok=True)
figures.mkdir(exist_ok=True)


def stats(values):
    values = [x for x in values if x is not None]
    return {"n": len(values), "mean": mean(values) if values else None,
            "p50": median(values) if values else None,
            "stdev": stdev(values) if len(values) > 1 else None}


def read_arm(arm):
    path = root / arm / "B3/client.jsonl"
    events = [json.loads(line) for line in path.open(encoding="utf-8")]
    plans = [e for e in events if e["event"] == "planned"]
    starts = [e for e in events if e["event"] == "formal_started"]
    stops = [e for e in events if e["event"] == "submission_stopped"]
    sent = {e["request_id"]: e for e in events if e["event"] == "sent" and e.get("phase") == "measured"}
    ends = {e["request_id"]: e for e in events if e["event"] == "finished" and e["request_id"] in sent}
    rows = []
    for ident, begin in sent.items():
        end = ends.get(ident, {})
        n = end.get("output_count", 0)
        ok = end.get("status") == "complete"
        first, last, launch = end.get("first_token_ns"), end.get("last_token_ns"), end.get("request_start_ns")
        rows.append({"arm": arm, "source_id": begin["source_id"], "status": end.get("status", "unfinished"),
                     "output_tokens": n,
                     "ttft_ms": (first - launch) / 1e6 if ok and first and launch else None,
                     "tpot_ms": (last - first) / (n - 1) / 1e6 if ok and first and last and n > 1 else None,
                     "e2e_ms": (end["monotonic_ns"] - launch) / 1e6 if ok and launch else None})
    complete = [e for e in ends.values() if e["status"] == "complete"]
    last = max((e["monotonic_ns"] for e in complete), default=None)
    planned = plans[0]["formal_start_monotonic_ns"] if plans else None
    elapsed = (last - planned) / 1e9 if last and planned else None
    tokens = sum(len(e["ids"]) for e in events if e["event"] == "tokens" and e["request_id"] in sent
                 and last is not None and planned <= e["received_ns"] <= last)
    status = {"submitted": len(sent), "complete": len(complete),
              "failed": sum(e.get("status") == "failed" for e in ends.values()),
              "unfinished": len(sent) - len(ends) + sum(e.get("status") == "unfinished" for e in ends.values()),
              "formal_window_complete": bool(stops),
              "last_logged_formal_elapsed_s": ((events[-1]["wall_ns"] - starts[0]["wall_ns"]) / 1e9
                                                if starts else None)}
    if arm in "AB":
        if not stops or not any(e["event"] == "drain_finished" for e in events):
            raise RuntimeError(f"{arm} did not complete and drain")
        status.update(output_tokens=tokens, elapsed_s=elapsed, throughput_tokens_s=tokens / elapsed,
                      **{field: stats(r[field] for r in rows if r["status"] == "complete")
                         for field in ("ttft_ms", "tpot_ms", "e2e_ms")})
    return status, rows


results, table = {}, []
for arm in "ABC":
    results[arm], rows = read_arm(arm)
    table.extend(rows)
results["A"]["d_h2d_after_preemption_requests_observed"] = 4
results["limitations"] = ["D-side raw traces were on the evicted container ephemeral storage",
                          "C did not complete its 600-second window",
                          "A included 4 requests with D-side H2D after preemption"]
with (analysis / "request_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
paired = {}
a = {r["source_id"]: r for r in table if r["arm"] == "A" and r["status"] == "complete"}
b = {r["source_id"]: r for r in table if r["arm"] == "B" and r["status"] == "complete"}
common = a.keys() & b.keys()
paired["n"] = len(common)
for field in ("ttft_ms", "tpot_ms", "e2e_ms"):
    paired[field + "_b_minus_a"] = stats(b[key][field] - a[key][field] for key in common
                                           if b[key][field] is not None and a[key][field] is not None)
results["paired"] = paired
(analysis / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

fig, axes = plt.subplots(1, 4, figsize=(13, 3.7))
for ax, field, title in zip(axes, ("throughput_tokens_s", "ttft_ms", "tpot_ms", "e2e_ms"),
                            ("Output throughput (token/s)", "TTFT P50 (s)", "TPOT P50 (ms)", "E2E P50 (s)")):
    values = [results[arm][field] if field == "throughput_tokens_s" else results[arm][field]["p50"] for arm in "AB"]
    if field in ("ttft_ms", "e2e_ms"):
        values = [value / 1000 for value in values]
    ax.bar(["A", "B"], values, color=["#4c78a8", "#f58518"])
    ax.set_title(title)
    for i, value in enumerate(values):
        ax.text(i, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
fig.suptitle("One completed run per arm; C interrupted")
fig.tight_layout()
fig.savefig(figures / "ab_overall.png", dpi=180)
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(10, 4))
fields = ("ttft_ms", "tpot_ms", "e2e_ms")
groups = [[b[key][field] - a[key][field] for key in common
           if b[key][field] is not None and a[key][field] is not None] for field in fields]
for ax, field, values in zip(axes, fields, groups):
    is_seconds = field in ("ttft_ms", "e2e_ms")
    shown = [value / 1000 for value in values] if is_seconds else values
    ax.boxplot([shown], showfliers=False)
    ax.set_xticks([1], [field.split("_")[0].upper()])
    ax.axhline(0, color="black", linewidth=.7)
    ax.set_ylabel("B minus A (s)" if is_seconds else "B minus A (ms)")
    ax.set_title(f"n={len(values)}")
fig.suptitle(f"Paired requests, n={len(common)}; C unavailable")
fig.tight_layout()
fig.savefig(figures / "ab_paired.png", dpi=180)
plt.close(fig)
print(json.dumps(results, indent=2))
