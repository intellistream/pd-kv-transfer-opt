"""Reconcile the interrupted cohort and decode completion tail. Standard library only."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ID = re.compile(r"dualpath-C-B3-pair[01]-\d+-42-measured-\d+(?!\d)")
WAIT = "decode_wait_remote_kv_start"
READY = "decode_kv_ready"
DONE = "decode_request_finished"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(root, name):
    folder = HERE.parent / root
    path = folder / name
    hashes = {p: h for h, p in (s.split() for s in (folder / "SHA256SUMS").read_text().splitlines())}
    check(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name], name)
    if name.endswith(".gz"):
        return path
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream)) if name.endswith(".csv") else json.load(stream)


def index(rows, arm):
    subset = [r for r in rows if r["arm"] == arm]
    result = {r["source_id"]: r for r in subset}
    check(len(result) == len(subset) and "" not in result, "duplicate/missing source ID")
    return result


def compare(x, y, keys):
    out = {}
    for field in ("ttft_ms", "tpot_ms", "e2e_ms"):
        diffs = [float(x[k][field]) - float(y[k][field]) for k in keys]
        out[field] = dict(median_delta=round(median(diffs), 6),
                          lower=sum(d < 0 for d in diffs), tied=diffs.count(0))
    return out


def rate(count, elapsed, formal, cap, complete):
    if not complete or not 0 < elapsed <= formal + cap:
        return None
    return dict(elapsed_s=elapsed, nominal_drain_s=round(max(0, elapsed - formal), 9),
                completed_requests=count, requests_per_s=round(count / elapsed, 8))


def phases(events):
    seq = sorted(events)
    kinds = [k for _, k in seq]
    check(len(seq) >= 3 and kinds == [WAIT, READY] * (len(seq) // 2) + [DONE],
          "invalid wait, ready, finish sequence")
    return [t for t, _ in seq]


def tail(path, arms, nominal):
    by_id = {r["request_id"]: r for r in arms["C"].values()}
    check(len(by_id) == len(arms["C"]), "duplicate C ID")
    events = defaultdict(list)
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if b"decode_" not in line:
                continue
            e = json.loads(line)
            tag = e["event_type"]
            match = ID.search(e.get("request_id") or "")
            if not match or tag not in (WAIT, READY, DONE):
                continue
            key = match.group()
            check(e["engine_id"] == by_id[key]["d_engine"], "engine mismatch")
            events[key].append((e["timestamp_monotonic_ns"], tag))
    check(events.keys() == by_id.keys(), "missing event stream")
    seq = {k: phases(v) for k, v in events.items()}
    for k, times in seq.items():
        check(times[:2] == [int(by_id[k][col]) for col in ("d_ready_start_ns", "d_ready_end_ns")],
              "first ready interval mismatch")
    order = sorted(seq, key=lambda k: seq[k][-1], reverse=True)
    last = order[0]
    end = seq[last][-1]
    last_source = by_id[last]["source_id"]
    latest_ready = max(v[-2] for v in seq.values())
    out = dict(finished=len(seq), ready_events=sum(len(v) // 2 for v in seq.values()),
               repeated_wait_requests=sum(len(v) > 3 for v in seq.values()),
               seconds_since_final_ready_any=(end-latest_ready)/1e9,
               requests_finishing_after_final_ready=sum(v[-1] > latest_ready for v in seq.values()),
               last_finish_lead_over_penultimate_s=(end-seq[order[1]][-1])/1e9,
               final_request=dict(output_tokens=int(by_id[last]["output_tokens"]),
                                  also_in=[a for a in "AB" if last_source in arms[a]],
                                  final_wait_ms=(seq[last][-2]-seq[last][-3])/1e6,
                                  post_ready_s=(end-seq[last][-2])/1e9))
    windows = []
    # All boundaries are relative to the last D event, never a client clock.
    for width in (30, nominal-5, nominal, nominal+5):
        ids = [k for k in seq if end-seq[k][-1] < round(width*1e9)]
        windows.append(dict(width_s=round(width, 9), finishes=len(ids),
                            common_ABC=sum(all(by_id[k]["source_id"] in arms[a] for a in "AB")
                                           for k in ids),
                            whole_request_tokens=sum(int(by_id[k]["output_tokens"]) for k in ids),
                            ready_events=sum(end-t < round(width*1e9)
                                             for v in seq.values() for t in v[1:-1:2])))
    out["D_end_relative_windows"] = windows
    return out


def audit():
    old, new = "results-interrupted", "results"
    early = read(old, "analysis/request_metrics.csv")
    full = read(new, "analysis/requests.csv")
    m0, m1 = (read(folder, "manifest.json") for folder in (old, new))
    check(m0["replay_manifest_sha256"] == m1["replay_manifest_sha256"], "plan drift")
    s0, s1 = (read(folder, "analysis/summary.json") for folder in (old, new))
    arms = {a: index(full, a) for a in "ABC"}
    for a in "AB":
        check(m0["client_log_sha256"][a] == m1["client_trace_sha256"][a], "changed control")
        before = index(early, a)
        check(before.keys() == arms[a].keys() and all(
            all(arms[a][k][col] == value for col, value in row.items())
            for k, row in before.items()), "control rows differ")
        check(s0[a]["formal_window_complete"] and s0[a]["elapsed_s"] == s1[a]["elapsed_s"],
              "control time mismatch")
    check(m0["client_log_sha256"]["C"] != m1["client_trace_sha256"]["C"], "same C log")
    arms["I"] = index(early, "C")
    counts = Counter(r["status"] for r in arms["I"].values())
    check(sum(counts.values()) == s0["C"]["submitted"] and
          all(counts[k] == s0["C"][k] for k in ("complete", "failed", "unfinished"))
          and not s0["C"]["formal_window_complete"], "interruption mismatch")
    rates = {}
    for a in "ABC":
        r = s1[a]
        n = len(arms[a])
        check(n == r["submitted"] == r["complete"] and
              all(v["status"] == "complete" for v in arms[a].values()), "noncompletion")
        rates[a] = rate(n, r["elapsed_s"], m1["formal_seconds"], m1["drain_seconds"], True)
        check(rates[a] is not None, "drain cap exceeded")
    rates["I"] = rate(counts["complete"], s0["C"]["last_logged_formal_elapsed_s"],
                      m1["formal_seconds"], m1["drain_seconds"], s0["C"]["formal_window_complete"])
    common = set.intersection(*({k for k, r in x.items() if r["status"] == "complete"}
                                for x in arms.values()))
    check(common and all(len({x[k]["output_tokens"] for x in arms.values()}) == 1
                         for k in common), "output lengths differ")
    selection = {}
    for status in sorted(counts):
        keys = [k for k, r in arms["I"].items() if r["status"] == status and k in arms["C"]]
        selection[status] = dict(matched_to_C=len(keys), C_median_output_tokens=median(
            int(arms["C"][k]["output_tokens"]) for k in keys))
    return dict(client=rates, interrupted_counts=counts, on_recovered_C=selection,
                four_way_common=len(common), distinct_common_sessions=len({
                    arms["C"][k]["session_id"] for k in common}),
                paired={x+"-"+y: compare(arms[x], arms[y], common)
                        for x, y in ("IA", "CA", "IB", "CB", "CI")},
                recovered_D=tail(read(new, "state_events.jsonl.gz"), arms,
                                 rates["C"]["nominal_drain_s"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = audit()
    if args.check:
        check(data == json.loads((HERE / "completion.json").read_text()), "report drift")
        print("PASS: two archives, completion cohorts and decode tail")
    else:
        print(json.dumps(data, indent=2, allow_nan=False))
