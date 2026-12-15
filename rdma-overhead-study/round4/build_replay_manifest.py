"""Expand the third-round replay pool to 80 sessions over eight fixed pairs."""

import argparse
import hashlib
import json
from pathlib import Path


def peak(manifest, sid):
    return manifest["sessions"][sid]["peak_resident_blocks"]


def build(source):
    source = json.loads(json.dumps(source))
    old_pairs = list(source["runs"]["B3"])
    if len(old_pairs) != 4 or any(len(source["runs"]["B3"][pair]["initial_sessions"]) != 10
                                  for pair in old_pairs):
        raise ValueError("the source replay must contain four groups with ten initial sessions")

    groups = {f"pair{i}": [] for i in range(8)}
    for index, old_pair in enumerate(old_pairs):
        old = source["runs"]["B3"][old_pair]["initial_sessions"]
        groups[f"pair{2*index}"].extend(old[:5])
        groups[f"pair{2*index+1}"].extend(old[5:])

    initial = {sid for values in groups.values() for sid in values}
    candidates = [sid for pair in source["reserve_sessions"].values() for sid in pair
                  if sid not in initial]
    if len(candidates) < 40 or len(source["sessions"]) < 151:
        raise ValueError("the source replay lacks 40 independent replacement candidates")
    candidates.sort(key=lambda sid: (peak(source, sid), sid), reverse=True)
    load = {pair: sum(peak(source, sid) for sid in values) for pair, values in groups.items()}
    for sid in candidates[:40]:
        target = min((pair for pair, values in groups.items() if len(values) < 10),
                     key=lambda pair: (load[pair], pair))
        groups[target].append(sid)
        load[target] += peak(source, sid)
    if any(len(values) != 10 for values in groups.values()):
        raise ValueError("initial session balancing did not produce ten per pair")

    initial = {sid for values in groups.values() for sid in values}
    reserve_candidates = [sid for sid in source["sessions"] if sid not in initial]
    reserve_candidates.sort(key=lambda sid: (peak(source, sid), sid), reverse=True)
    reserves = {pair: [] for pair in groups}
    reserve_load = dict(load)
    for sid in reserve_candidates:
        target = min(groups, key=lambda pair: (len(reserves[pair]), reserve_load[pair], pair))
        reserves[target].append(sid)
        reserve_load[target] += peak(source, sid)
    for pair in groups:
        for sid in groups[pair] + reserves[pair]:
            source["sessions"][sid]["pair"] = pair

    source["runs"] = {"B3": {pair: {"initial_sessions": values,
                                  "initial_block_sum": sum(
                                      source["sessions"][sid]["rounds"][0]["resident_blocks"]
                                      for sid in values),
                                  "sum_of_session_peak_blocks": sum(peak(source, sid) for sid in values)}
                       for pair, values in groups.items()}}
    source["reserve_sessions"] = reserves
    source["workload"].update(initial_sessions=80,
                              reserve_sessions=len(source["sessions"]) - 80)
    source["admission"] = {"per_pair": 3, "global": 24, "policy": "oldest_ready"}
    source["timing"].update(warmup_policy="one_teacher_forced_request_per_initial_session",
                             formal_seconds=1800, drain_seconds=120)
    source["selection"] = (
        "Retain the 40 third-round initial sessions, split each former pair across two new pairs, "
        "add 40 distinct reserve sessions by greedy peak-block balancing, and distribute all other "
        "sessions across eight fixed-affinity pairs."
    )
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    source = build(json.loads(raw))
    source["round3_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(source, output, indent=2)
        output.write("\n")
    print(json.dumps({"initial_per_pair": {
        pair: len(row["initial_sessions"]) for pair, row in source["runs"]["B3"].items()},
        "reserves_per_pair": {pair: len(rows) for pair, rows in source["reserve_sessions"].items()},
        "sessions": len(source["sessions"])}, indent=2))


if __name__ == "__main__":
    main()
