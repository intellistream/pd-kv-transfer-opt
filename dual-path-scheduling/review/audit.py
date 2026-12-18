"""Offline cohort and transfer audit of the published dual-path experiment."""
import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results"
FILES = ("manifest.json", "analysis/requests.csv", "analysis/summary.json",
         "analysis/path_pairs.csv", "analysis/validation.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    hashes = {name: digest for digest, name in
              (line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines())}
    data = {}
    for name in FILES:
        path = ROOT / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name], name)
        with path.open(encoding="utf-8", newline="") as stream:
            data[name] = list(csv.DictReader(stream)) if name.endswith(".csv") else json.load(stream)
    return [data[k] for k in FILES]


def tokens(rows, keys):
    return sum(int(rows[k]["output_tokens"]) for k in keys)


def compare(x, y, ids):
    # y minus x, always on the same source IDs for all three metrics.
    result = {"n": len(ids)}
    for col in ("session_id", "pair", "input_tokens", "output_tokens"):
        result[col + "_mismatches"] = sum(x[k][col] != y[k][col] for k in ids)
    for col in ("ttft_ms", "tpot_ms", "e2e_ms"):
        diffs = [float(y[k][col]) - float(x[k][col]) for k in ids]
        result[col] = {"median_delta": round(median(diffs), 6),
                       "lower": sum(d < 0 for d in diffs), "tied": diffs.count(0)}
    return result


def audit():
    manifest, rows, stats, paths, validation = load()
    arms = {a: {} for a in "ABC"}
    for row in rows:
        arm, key = row["arm"], row["source_id"]
        require(key and key not in arms[arm] and row["status"] == "complete", key)
        arms[arm][key] = row

    totals = {}
    for a, records in arms.items():
        s = stats[a]
        n = len(records)
        t = s["elapsed_s"]
        count = tokens(records, records)
        require(n == s["submitted"] == s["complete"] and not s["failed"]
                and not s["unfinished"], a + " coverage")
        require(count == s["output_tokens"] == s["completed_request_output_tokens"]
                and isclose(count / t, s["throughput_tokens_s"]), a + " throughput")
        totals[a] = dict(requests=n, output_tokens=count, elapsed_s=t,
                         beyond_formal_s=round(t - manifest["formal_seconds"], 9),
                         tokens_s=round(count / t, 6),
                         distinct_session_ids=len({r["session_id"] for r in records.values()}))

    common = set.intersection(*(set(v) for v in arms.values()))
    out = {"arms": totals, "manifest_session_count": manifest["session_count"],
           "common_output_tokens": {a: tokens(v, common) for a, v in arms.items()},
           "comparisons": {}}
    for a, b in ("AC", "BC", "AB"):
        x, y = arms[a], arms[b]
        both = x.keys() & y.keys()
        pair = compare(x, y, both)
        pair["all_three"] = compare(x, y, common)
        for k in (a, b):
            r = arms[k]
            pair[k] = dict(matched_tokens=tokens(r, both), unmatched_n=len(r) - len(both),
                           unmatched_tokens=tokens(r, r.keys() - both))
        pair["rate_change_pct"] = round(100 * (stats[b]["throughput_tokens_s"] /
                                               stats[a]["throughput_tokens_s"] - 1), 6)
        out["comparisons"][b + "-" + a] = pair

    require(manifest["d_trace_available_by_arm"] == {"A": False, "B": False, "C": True},
            "unexpected trace availability")
    c = arms["C"].values()
    mixed = {r["request_id"] for r in c if int(r["h2d_bytes"]) and int(r["rdma_bytes"])}
    pairs = {(p["request_id"], p["rank"]) for p in paths if p["arm"] == "C"}
    require(len(pairs) == len(paths) and pairs == {(k, j) for k in mixed for j in "01"},
            "missing or duplicate mixed path ranks")
    require(len(mixed) == validation["mixed_request_barriers_verified"]
            and not validation["mixed_request_barriers_missing"], "barrier count")
    payload = {}
    for kind in ("H2D", "RDMA", "D2H"):
        size = sum(int(r[kind.lower() + "_bytes"]) for r in c)
        require(size == stats["C"][kind]["bytes"], kind)
        payload[kind] = size
    out["decode_payload_bytes"] = {"A": None, "B": None, "C": payload}
    out["C_mixed"] = dict(requests=len(mixed), rank_pairs=len(pairs),
                          zero_host_overlap_pairs=sum(float(p["overlap_upper_ms"]) == 0
                                                      for p in paths))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare to archived audit.json")
    args = parser.parse_args()
    report = audit()
    if args.check:
        require(report == json.loads((HERE / "audit.json").read_text()), "audit drift")
        print("PASS: 5 checksums, cohort accounting, throughput, rank pairs and audit.json")
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
