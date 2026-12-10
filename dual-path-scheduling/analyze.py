"""Analyze the three arms and D-side transfer evidence after archival."""
import argparse
from collections import defaultdict
import csv
import json
import re
from pathlib import Path
from statistics import mean, median, stdev


IDENT = re.compile(r"dualpath-[ABC]-B3-pair[01]-\d+-42-(?:warmup|measured)-\d+")


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def identifier(value):
    match = IDENT.search(value or "")
    return match.group(0) if match else None


def csv_write(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def summary(values):
    values = [x for x in values if x is not None]
    return {"n": len(values), "mean": mean(values) if values else None,
            "p50": median(values) if values else None,
            "stdev": stdev(values) if len(values) > 1 else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--available-d-arms", default="ABC",
                        help="arms whose D-side raw traces are available")
    args = parser.parse_args()
    available_d = set(args.available_d_arms)
    if not available_d <= set("ABC"):
        raise ValueError("unknown arm in D-side trace availability")
    root = args.root.resolve(strict=True)
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    requests, results, windows = {}, {}, {}
    for arm in "ABC":
        log = root / arm / "B3/client.jsonl"
        planned, sent, finished, chunks, samples = None, {}, {}, [], defaultdict(list)
        for event in records(log):
            if event["event"] == "planned":
                planned = event["formal_start_monotonic_ns"]
            elif event["event"] in ("formal_started", "submission_stopped"):
                windows.setdefault(arm, {})[event["event"]] = event["wall_ns"]
            elif event["event"] == "engine_sample":
                value = event.get("metrics", {}).get("num_preemptions_total")
                if isinstance(value, (int, float)):
                    samples[event["engine"]].append((event["wall_ns"], value))
            elif event["event"] == "sent" and event["phase"] == "measured":
                sent[event["request_id"]] = event
            elif event["event"] == "finished":
                finished[event["request_id"]] = event
            elif event["event"] == "tokens":
                chunks.append((event["request_id"], event["received_ns"], len(event["ids"])))
        complete = []
        for ident, start in sent.items():
            finish = finished.get(ident, {})
            n = finish.get("output_count", 0)
            first, last = finish.get("first_token_ns"), finish.get("last_token_ns")
            start_ns = finish.get("request_start_ns")
            ok = finish.get("status") == "complete"
            row = {"arm": arm, "request_id": ident, "source_id": start["source_id"],
                   "session_id": start["session_id"], "pair": start["pair"],
                   "input_tokens": start["input_tokens"], "status": finish.get("status", "unfinished"),
                   "output_tokens": n, "ttft_ms": (first - start_ns) / 1e6 if ok and first and start_ns else None,
                   "tpot_ms": (last - first) / (n - 1) / 1e6 if ok and n > 1 and first and last else None,
                   "e2e_ms": (finish["monotonic_ns"] - start_ns) / 1e6 if ok and start_ns else None}
            requests[ident] = row
            if ok:
                complete.append((row, finish))
        last_done = max((f["monotonic_ns"] for _, f in complete), default=None)
        elapsed = (last_done - planned) / 1e9 if last_done and planned is not None else None
        complete_tokens = sum(row["output_tokens"] for row, _ in complete)
        tokens = sum(count for ident, stamp, count in chunks
                     if ident in sent and last_done is not None and planned <= stamp <= last_done)
        results[arm] = {"submitted": len(sent), "complete": len(complete),
                        "failed": sum(finished.get(i, {}).get("status") == "failed" for i in sent),
                        "unfinished": sum(finished.get(i, {}).get("status", "unfinished") == "unfinished" for i in sent),
                        "output_tokens": tokens, "completed_request_output_tokens": complete_tokens,
                        "elapsed_s": elapsed,
                        "throughput_tokens_s": tokens / elapsed if elapsed and elapsed > 0 else None,
                        **{key: summary(row[key] for row, _ in complete)
                           for key in ("ttft_ms", "tpot_ms", "e2e_ms")}}
        start_wall = windows.get(arm, {}).get("formal_started")
        results[arm]["preemptions_formal_and_drain"] = {}
        for engine, observations in samples.items():
            period = [value for stamp, value in observations if start_wall is not None and stamp >= start_wall]
            if len(period) >= 2:
                results[arm]["preemptions_formal_and_drain"][engine] = period[-1] - period[0]

    events = []
    trace_kinds = ("dram_job_planned", "dram_dma_submitted", "dram_dma_complete",
                   "transfer_queue_enter", "transfer_api_enter", "transfer_api_return",
                   "decode_wait_remote_kv_start", "decode_kv_ready", "dual_path_plan", "kv_load_selected")
    markers = tuple('"' + kind + '"' for kind in trace_kinds)
    for engine in ("D0", "D1"):
        for path in (root / "nodes/180" / engine / "trace").glob("events-*.jsonl"):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if '"event_type"' in line and any(marker in line for marker in markers):
                        events.append((engine, json.loads(line)))
    plans, plan_times, dma, remote, remote_queues = {}, {}, {}, {}, defaultdict(list)
    waits, ready, tasks = defaultdict(list), defaultdict(list), []
    policy_probes, selected_at = defaultdict(list), {}
    for engine, event in events:
        kind, ident = event.get("event_type"), identifier(event.get("request_id"))
        if kind == "dram_job_planned":
            plans[engine, event["job_id"]] = ident
            plan_times[engine, event["job_id"]] = event["timestamp_monotonic_ns"]
        elif kind == "dram_dma_submitted":
            dma[engine, event["rank_id"], event["job_id"]] = event
        elif kind == "transfer_api_enter":
            remote[event["transfer_id"]] = event
        elif kind == "transfer_queue_enter" and ident:
            remote_queues[engine, ident, event.get("rank_id")].append(event["timestamp_monotonic_ns"])
        elif kind == "decode_wait_remote_kv_start" and ident:
            waits[engine, ident].append(event["timestamp_monotonic_ns"])
        elif kind == "decode_kv_ready" and ident:
            ready[engine, ident].append(event["timestamp_monotonic_ns"])
        elif kind == "dual_path_plan" and ident and event.get("policy") == "bandwidth-aware":
            policy_probes[engine, ident].append(event)
        elif kind == "kv_load_selected" and ident:
            key = (engine, ident)
            stamp = event["timestamp_monotonic_ns"]
            selected_at[key] = min(stamp, selected_at.get(key, stamp))
    for engine, event in events:
        kind = event.get("event_type")
        if kind == "dram_dma_complete":
            start = dma.get((engine, event["rank_id"], event["job_id"]))
            ident = plans.get((engine, event["job_id"]))
            direction = event["direction"]
            start_ns = start.get("h2d_begin_ns", start["timestamp_monotonic_ns"]) if start else None
        elif kind == "transfer_api_return" and isinstance(event.get("status"), int) and event["status"] >= 0:
            start = remote.get(event.get("transfer_id"))
            ident = identifier(event.get("request_id"))
            direction = "RDMA"
            start_ns = start["timestamp_monotonic_ns"] if start else None
        else:
            continue
        if ident not in requests or not start_ns:
            continue
        end_ns = event["timestamp_monotonic_ns"]
        payload = event.get("transfer_bytes", 0)
        elapsed_ms = (end_ns - start_ns) / 1e6
        if elapsed_ms <= 0:
            continue
        if direction == "RDMA":
            queued = [ns for ns in remote_queues.get((engine, ident, event.get("rank_id")), []) if ns <= start_ns]
            queue_ns = max(queued) if queued else None
        else:
            queue_ns = plan_times.get((engine, event["job_id"]))
        tasks.append({"arm": requests[ident]["arm"], "request_id": ident, "engine": engine,
                      "rank": event.get("rank_id"), "direction": direction, "bytes": payload,
                      "start_ns": start_ns, "end_ns": end_ns, "elapsed_ms": elapsed_ms,
                      "queue_ms": (start_ns - queue_ns) / 1e6 if queue_ns and queue_ns <= start_ns else None,
                      "effective_gbps": payload * 8 / (elapsed_ms * 1e6)})
    for (engine, ident), starts in waits.items():
        if ident not in requests:
            continue
        ends = sorted(ready.get((engine, ident), []))
        matches = [(s, next((e for e in ends if e >= s), None)) for s in sorted(starts)]
        durations = [(e - s) / 1e6 for s, e in matches if e is not None]
        if durations:
            requests[ident]["d_kv_ready_ms"] = durations[0]
            first_start, first_end = next((s, e) for s, e in matches if e is not None)
            requests[ident]["d_ready_start_ns"] = first_start
            requests[ident]["d_ready_end_ns"] = first_end
            requests[ident]["d_engine"] = engine
            selected = selected_at.get((engine, ident))
            candidates = [p for p in policy_probes.get((engine, ident), [])
                          if selected is not None and p["timestamp_monotonic_ns"] <= selected]
            if candidates:
                p = max(candidates, key=lambda e: e["timestamp_monotonic_ns"])
                predicted = max(p["predicted_h2d_finish"], p["predicted_rdma_finish"]) - p["p_ready_at"]
                actual = first_end / 1e9 - p["p_ready_at"]
                requests[ident]["predicted_ready_ms"] = predicted * 1000
                requests[ident]["observed_from_plan_ms"] = actual * 1000
                requests[ident]["prediction_error_ms"] = (actual - predicted) * 1000
    by_request = defaultdict(list)
    for task in tasks:
        by_request[task["request_id"]].append(task)
    path_pairs = []
    for ident, row in requests.items():
        relevant = by_request[ident]
        for direction in ("H2D", "RDMA", "D2H"):
            subset = [task for task in relevant if task["direction"] == direction]
            row[direction.lower() + "_bytes"] = (sum(task["bytes"] for task in subset)
                                                 if row["arm"] in available_d else None)
        row["a_local_restore_after_preemption"] = (
            row["h2d_bytes"] > 0 if row["arm"] == "A" and "A" in available_d
            else None if row["arm"] == "A" else False)
        h = [task for task in relevant if task["direction"] == "H2D"]
        r = [task for task in relevant if task["direction"] == "RDMA"]
        if h and r:
            row["h2d_first_start_ns"] = min(t["start_ns"] for t in h)
            row["rdma_first_start_ns"] = min(t["start_ns"] for t in r)
            row["h2d_last_end_ns"] = max(t["end_ns"] for t in h)
            row["rdma_last_end_ns"] = max(t["end_ns"] for t in r)
            row["path_finish_gap_ms"] = abs(max(t["end_ns"] for t in h) - max(t["end_ns"] for t in r)) / 1e6
            for rank in sorted({t["rank"] for t in h} & {t["rank"] for t in r}):
                hs = [t for t in h if t["rank"] == rank]
                rs = [t for t in r if t["rank"] == rank]
                h_begin, h_end = min(t["start_ns"] for t in hs), max(t["end_ns"] for t in hs)
                r_begin, r_end = min(t["start_ns"] for t in rs), max(t["end_ns"] for t in rs)
                window = max(h_end, r_end) - min(h_begin, r_begin)
                overlap = max(0, min(h_end, r_end) - max(h_begin, r_begin))
                payload = sum(t["bytes"] for t in hs + rs)
                path_pairs.append({"arm": row["arm"], "request_id": ident, "rank": rank,
                                   "h2d_start_ns": h_begin, "h2d_end_ns": h_end,
                                   "rdma_start_ns": r_begin, "rdma_end_ns": r_end,
                                   "overlap_upper_ms": overlap / 1e6,
                                   "finish_gap_ms": abs(h_end - r_end) / 1e6,
                                   "combined_payload_bytes": payload,
                                   "combined_payload_gbps": payload * 8 / window if window else None})
    # Report observed same-rank overlaps with another request as correlation,
    # counting interval unions so simultaneous peers are not double counted.
    remote_by_rank = defaultdict(list)
    for task in tasks:
        if task["direction"] == "RDMA":
            remote_by_rank[task["engine"], task["rank"]].append(task)
    for task in tasks:
        if task["direction"] != "H2D":
            continue
        spans = sorted((max(task["start_ns"], other["start_ns"]),
                        min(task["end_ns"], other["end_ns"]))
                       for other in remote_by_rank[task["engine"], task["rank"]]
                       if other["request_id"] != task["request_id"]
                       and other["start_ns"] < task["end_ns"] and other["end_ns"] > task["start_ns"])
        length, end = 0, None
        for begin, stop in spans:
            if end is None or begin > end:
                length += stop - begin
                end = stop
            elif stop > end:
                length += stop - end
                end = stop
        task["other_request_rdma_overlap_ms"] = length / 1e6
    for ident, row in requests.items():
        if "d_ready_start_ns" not in row:
            continue
        start, stop, engine = row["d_ready_start_ns"], row["d_ready_end_ns"], row["d_engine"]
        spans = sorted((max(start, task["start_ns"]), min(stop, task["end_ns"]))
                       for task in tasks if task["direction"] == "RDMA" and task["engine"] == engine
                       and task["request_id"] != ident and task["start_ns"] < stop and task["end_ns"] > start)
        length, end = 0, None
        for begin, finish in spans:
            if end is None or begin > end:
                length += finish - begin
                end = finish
            elif finish > end:
                length += finish - end
                end = finish
        row["other_request_rdma_during_ready_ms"] = length / 1e6
    for arm in "ABC":
        completed = [r for r in requests.values() if r["arm"] == arm and r["status"] == "complete"]
        results[arm]["d_raw_trace_available"] = arm in available_d
        results[arm]["d_kv_ready_ms"] = summary(r.get("d_kv_ready_ms") for r in completed)
        results[arm]["prediction_error_ms"] = summary(r.get("prediction_error_ms") for r in completed)
        results[arm]["path_finish_gap_ms"] = summary(r.get("path_finish_gap_ms") for r in completed)
        pairs = [p for p in path_pairs if p["arm"] == arm and requests[p["request_id"]]["status"] == "complete"]
        results[arm]["path_pairs"] = {"rank_pairs": len(pairs),
                                      "overlap_upper_ms": summary(p["overlap_upper_ms"] for p in pairs),
                                      "combined_payload_gbps": summary(p["combined_payload_gbps"] for p in pairs)}
        h2d = [t for t in tasks if t["arm"] == arm and t["direction"] == "H2D"]
        results[arm]["h2d_with_other_request_rdma"] = {
            "tasks": len(h2d), "overlap_tasks": sum(t.get("other_request_rdma_overlap_ms", 0) > 0 for t in h2d),
            "overlap_ms": summary(t.get("other_request_rdma_overlap_ms") for t in h2d)}
        results[arm]["other_request_rdma_during_ready"] = {
            "requests": sum("other_request_rdma_during_ready_ms" in r for r in completed),
            "overlap_requests": sum(r.get("other_request_rdma_during_ready_ms", 0) > 0 for r in completed),
            "overlap_ms": summary(r.get("other_request_rdma_during_ready_ms") for r in completed),
            "ttft_with_overlap_ms": summary(r["ttft_ms"] for r in completed
                                            if r.get("other_request_rdma_during_ready_ms", 0) > 0),
            "ttft_without_overlap_ms": summary(r["ttft_ms"] for r in completed
                                               if "other_request_rdma_during_ready_ms" in r
                                               and r["other_request_rdma_during_ready_ms"] == 0)}
        if arm not in available_d:
            # Missing raw traces do not establish that no overlap occurred.
            results[arm]["path_pairs"]["rank_pairs"] = None
            results[arm]["h2d_with_other_request_rdma"]["tasks"] = None
            results[arm]["h2d_with_other_request_rdma"]["overlap_tasks"] = None
            results[arm]["other_request_rdma_during_ready"]["requests"] = None
            results[arm]["other_request_rdma_during_ready"]["overlap_requests"] = None
        if arm == "A":
            if arm in available_d:
                exceptions = [r for r in completed if r["a_local_restore_after_preemption"]]
                results[arm]["preemption_local_restore"] = {
                    "requests": len(exceptions), "h2d_bytes": sum(r["h2d_bytes"] for r in exceptions)}
            else:
                results[arm]["preemption_local_restore"] = None
        for direction in ("H2D", "RDMA", "D2H"):
            group = [t for t in tasks if t["arm"] == arm and t["direction"] == direction
                     and requests[t["request_id"]]["status"] == "complete"]
            results[arm][direction] = {"tasks": len(group) if arm in available_d else None,
                                       "bytes": sum(t["bytes"] for t in group) if arm in available_d else None,
                                       "effective_gbps": summary(t["effective_gbps"] for t in group),
                                       "queue_ms": summary(t["queue_ms"] for t in group)}
    paired = []
    for left, right in (("A", "B"), ("B", "C")):
        a = {r["source_id"]: r for r in requests.values() if r["arm"] == left and r["status"] == "complete"}
        b = {r["source_id"]: r for r in requests.values() if r["arm"] == right and r["status"] == "complete"}
        for source in sorted(a.keys() & b.keys()):
            row = {"source_id": source, "left": left, "right": right}
            row["a_local_restore_after_preemption"] = a[source].get("a_local_restore_after_preemption", False)
            for field in ("ttft_ms", "tpot_ms", "e2e_ms", "d_kv_ready_ms", "rdma_bytes"):
                x, y = a[source].get(field), b[source].get(field)
                row[field + "_delta"] = y - x if x is not None and y is not None else None
            paired.append(row)
    csv_write(output / "requests.csv", list(requests.values()))
    csv_write(output / "tasks.csv", tasks)
    csv_write(output / "path_pairs.csv", path_pairs)
    csv_write(output / "paired.csv", paired)
    paired_summary = {}
    for left, right in (("A", "B"), ("B", "C")):
        group = [p for p in paired if p["left"] == left and p["right"] == right]
        clean = ([p for p in group if not p["a_local_restore_after_preemption"]]
                 if left == "A" and "A" in available_d else None)
        paired_summary[f"{right}_minus_{left}"] = {
            "pairs": len(group), "pairs_excluding_a_preemption_h2d": len(clean) if clean is not None else None,
            "all": {field: summary(p[field + "_delta"] for p in group)
                    for field in ("ttft_ms", "tpot_ms", "e2e_ms", "d_kv_ready_ms", "rdma_bytes")},
            "excluding_a_preemption_h2d": {
                field: summary(p[field + "_delta"] for p in clean)
                for field in ("ttft_ms", "tpot_ms", "e2e_ms", "d_kv_ready_ms", "rdma_bytes")}
                if clean is not None else None,
        }
    (output / "paired_summary.json").write_text(json.dumps(paired_summary, indent=2) + "\n")
    port_rows = []
    clock_alignment = {}
    for node in ("112", "180"):
        offsets = []
        bounds = []
        for phase in ("before", "after"):
            path = root / f"clock-{node}-{phase}.jsonl"
            if path.exists():
                sample = min(records(path), key=lambda e: e["roundtrip_ns"])
                offsets.append((sample["offset_lower_ns"] + sample["offset_upper_ns"]) // 2)
                bounds.append((sample["offset_lower_ns"], sample["offset_upper_ns"]))
        if not offsets:
            continue
        offset = sum(offsets) // len(offsets)
        clock_alignment[node] = {"samples": len(bounds), "offset_ns": offset,
                                 "max_endpoint_uncertainty_ms": max(
                                     max(abs(offset - lo), abs(hi - offset)) for lo, hi in bounds) / 1e6}
        paths = sorted((root / "nodes" / node).glob("ports*.jsonl"))
        if not paths:
            continue
        previous = {}
        samples = (sample for path in paths for sample in records(path))
        for sample in samples:
            rates = {"tx_gbps": 0.0, "rx_gbps": 0.0}
            good = 0
            for port in sample["ports"]:
                counters = port.get("counters")
                if not counters:
                    continue
                key = port["port"]
                prev = previous.get(key)
                previous[key] = port
                if not prev:
                    continue
                dt = (port["monotonic_ns"] - prev["monotonic_ns"]) / 1e9
                if dt <= 0:
                    continue
                delta = {direction: counters[f"mac_{direction}_total_oct_num"] -
                         prev["counters"][f"mac_{direction}_total_oct_num"] for direction in ("tx", "rx")}
                if min(delta.values()) < 0:
                    continue
                good += 1
                for direction in ("tx", "rx"):
                    rates[direction + "_gbps"] += delta[direction] * 8 / dt / 1e9
            stamp = sample["wall_ns"] - offset
            arm = next((k for k, bounds in windows.items()
                        if bounds.get("formal_started", stamp + 1) <= stamp < bounds.get("submission_stopped", 0)), None)
            if arm and good == 4:
                port_rows.append({"arm": arm, "node": node, "wall_ns": stamp, **rates})
    csv_write(output / "ports.csv", port_rows)
    (output / "clock_alignment.json").write_text(json.dumps(clock_alignment, indent=2) + "\n")
    for arm in "ABC":
        results[arm]["ports"] = {node: {direction: summary(r[direction] for r in port_rows
                                                            if r["arm"] == arm and r["node"] == node)
                                       for direction in ("tx_gbps", "rx_gbps")}
                                 for node in ("112", "180")}
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
