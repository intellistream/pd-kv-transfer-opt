"""Measure native Ascend KV offload and compare the frozen EXP2-B replay."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from analyze import LAYOUT, csv_file, distribution, lines, offsets, rate


KINDS = ("H2D", "RDMA", "D2H")
ENGINES = ("P0", "P1", "D0", "D1")
FORMAL = ("B3",)
GIB = 2**30


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def prefix(ident):
    ident = ident.removeprefix("cmpl-")
    parts = ident.split("-")
    return "-".join(parts[:10]) if len(parts) >= 10 and parts[:2] in (["exp2", "c"], ["exp2", "c2"]) else None


def number(row, name):
    value = row.get(name)
    return float(value) if value not in ("", None) else None


def merged(spans):
    result = []
    for left, right in sorted(spans):
        if right <= left:
            continue
        if result and left <= result[-1][1]:
            result[-1][1] = max(result[-1][1], right)
        else:
            result.append([left, right])
    return result


def interval_index(spans):
    spans = merged(spans)
    return [end for _, end in spans], spans


def intersection(start, end, index):
    stops, spans = index
    total = 0.0
    position = bisect_right(stops, start)
    while position < len(spans) and spans[position][0] < end:
        a, b = spans[position]
        total += max(0.0, min(end, b) - max(start, a))
        position += 1
    return total


def capture(root):
    selected = {"dram_job_planned", "dram_dma_submitted", "dram_dma_complete", "dram_dma_fence",
                "dram_cache_reset", "dram_capacity", "dram_pool_sample", "dram_blocks_evicted",
                "transfer_queue_enter", "transfer_api_enter", "transfer_api_return",
                "prefill_request_finished", "decode_request_finished",
                "kv_load_planned", "kv_load_selected", "kv_child_recving_finished",
                "kv_load_ready", "kv_release_only_recving", "kv_nonselected_recving_ignored",
                "decode_cache_lookup", "transfer_completion_consumed"}
    common = {"event_type", "engine_id", "host_id", "request_id",
              "timestamp_monotonic_ns", "timestamp_wall_ns", "rank_id", "device_clock"}
    attributes = {"job_id", "direction", "transfer_id", "transfer_bytes", "duration_ms", "wait_ns",
                  "fence_start_ns", "device_start_ms", "device_end_ms", "descriptor_count", "status",
                  "occupied_blocks", "capacity_blocks", "pending_write_blocks", "evictable_blocks",
                  "blocks", "capacity_bytes", "pinned", "connector", "connector_index",
                  "token_offset", "token_count", "selected_tokens", "remaining_connectors",
                  "cache_hit_tokens"}
    events = []
    batches = {}
    for node, engines in LAYOUT.items():
        for engine in engines:
            if engine not in ENGINES:
                continue
            paths = (root / "nodes" / node / engine / "trace").glob("events-*.jsonl")
            for path in paths:
                for event in lines(path):
                    kind = event["event_type"]
                    if kind in selected:
                        events.append({k: v for k, v in event.items() if k in common or k in attributes})
                    if kind.endswith("_forward_device_span") and event.get("device_clock"):
                        key = (event["device_clock"], event["batch_id"])
                        batches[key] = {
                            k: event[k] for k in ("device_clock", "device_start_ms", "device_end_ms",
                                                  "host_id", "timestamp_wall_ns", "engine_id")
                        }
    return sorted(events, key=lambda event: event["timestamp_wall_ns"]), list(batches.values())


def formal_windows(root):
    windows = {}
    for arm in FORMAL:
        path = root / arm / "client.jsonl"
        if path.exists():
            observed = {row["event"]: row["wall_ns"] for row in lines(path)
                        if row["event"] in ("formal_started", "submission_stopped")}
            if len(observed) == 2:
                windows[arm] = (observed["formal_started"], observed["submission_stopped"])
    return windows


def measure(events, batches, windows, clock, requests):
    plans, submitted, rdma_start, queued, finished = {}, {}, {}, {}, {}
    fences = defaultdict(int)
    for item in events:
        kind, engine, rank = (item[key] for key in ("event_type", "engine_id", "rank_id"))
        if kind == "dram_job_planned":
            plans[engine, item["job_id"]] = item
        if kind == "dram_dma_submitted":
            submitted[engine, rank, item["job_id"]] = item
        if kind == "dram_dma_fence":
            fences[engine, rank, item["job_id"]] += item["wait_ns"]
        if kind == "transfer_api_enter":
            rdma_start[item["transfer_id"]] = item
        if kind == "transfer_queue_enter":
            key = (engine, item["request_id"], rank)
            queued.setdefault(key, item)
        if kind.endswith("_request_finished"):
            finished[engine, prefix(item["request_id"])] = item["timestamp_monotonic_ns"]

    def wall(event):
        return event["timestamp_wall_ns"] - clock.get(event["host_id"], (0, None))[0]

    def active_arm(stamp):
        return next((arm for arm, (start, end) in windows.items() if start <= stamp < end), None)

    compute = defaultdict(list)
    for event in batches:
        compute[event["device_clock"]].append((event["device_start_ms"], event["device_end_ms"]))
    compute = {key: interval_index(value) for key, value in compute.items()}
    rows = []
    for event in events:
        engine, rank, kind = (event[key] for key in ("engine_id", "rank_id", "event_type"))
        is_dma = kind == "dram_dma_complete"
        is_rdma = kind == "transfer_api_return" and isinstance(event["status"], int) and event["status"] >= 0
        if not (is_dma or is_rdma):
            continue
        start, queue, device = None, None, None
        job = event.get("job_id")
        if is_dma:
            plan = plans.get((engine, job))
            start = submitted.get((engine, rank, job))
            device = event.get("device_clock")
            direction = event["direction"]
            ident = prefix(plan["request_id"]) if plan else None
            queue = plan
            duration = event["duration_ms"]
        else:
            direction = "RDMA"
            ident = prefix(event["request_id"])
            start = rdma_start.get(event["transfer_id"])
            queue = queued.get((engine, event["request_id"], rank))
            duration = (event["timestamp_monotonic_ns"] - start["timestamp_monotonic_ns"]) / 1e6 if start else None
        stamp = wall(start if start else event)
        observed = requests.get(ident, {})
        write_when = None
        if direction == "D2H" and start and ident:
            done_ns = finished.get((engine, ident))
            if done_ns is not None:
                if start["timestamp_monotonic_ns"] >= done_ns:
                    write_when = "submitted_after_request_finish"
                elif event["timestamp_monotonic_ns"] <= done_ns:
                    write_when = "completed_before_request_finish"
                else:
                    write_when = "submitted_before_observed_after_finish"
        submit_delay = (start["timestamp_monotonic_ns"] - queue["timestamp_monotonic_ns"]) / 1e6 \
            if queue and start and start["timestamp_monotonic_ns"] >= queue["timestamp_monotonic_ns"] else None
        rows.append({
            "engine": engine, "rank": rank, "kind": direction, "request_id": ident,
            "run": observed.get("run"), "request_phase": observed.get("phase"),
            "request_status": observed.get("status"), "activity_window": active_arm(stamp),
            "job": job, "bytes": event.get("transfer_bytes"), "execute_ms": duration,
            "enqueue_to_submit_ms": submit_delay, "fence_wait_ms": fences.get((engine, rank, job), 0) / 1e6
            if is_dma else None,
            "payload_Gbps": rate(event["transfer_bytes"] * 8 / 1e6, duration),
            "wall_submit_ns": stamp if start else None, "wall_complete_observed_ns": wall(event),
            "device_clock": device, "device_start_ms": event.get("device_start_ms"),
            "device_end_ms": event.get("device_end_ms"), "write_phase": write_when,
        })
    dma_by_device, rdma_by_rank = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for row in rows:
        if row["device_clock"] and row["device_start_ms"] is not None:
            dma_by_device[row["device_clock"]][row["kind"]].append((row["device_start_ms"], row["device_end_ms"]))
        if row["kind"] == "RDMA" and row["wall_submit_ns"] is not None:
            rdma_by_rank[row["engine"], row["rank"]].append((
                row["wall_submit_ns"] / 1e6, row["wall_complete_observed_ns"] / 1e6))
    dma_by_device = {device: {direction: interval_index(value) for direction, value in directions.items()}
                     for device, directions in dma_by_device.items()}
    rdma_by_rank = {key: interval_index(value) for key, value in rdma_by_rank.items()}
    empty = ([], [])
    for row in rows:
        origin = row["device_clock"]
        if origin and row["device_start_ms"] is not None:
            span = (row["device_start_ms"], row["device_end_ms"])
            row["device_compute_overlap_ms"] = min(row["execute_ms"], intersection(*span, compute.get(origin, empty)))
            other = "D2H" if row["kind"] == "H2D" else "H2D"
            row["other_dma_overlap_ms"] = intersection(*span, dma_by_device[origin].get(other, empty))
        if row["kind"] != "RDMA" and row["wall_submit_ns"] is not None:
            span = (row["wall_submit_ns"] / 1e6, row["wall_complete_observed_ns"] / 1e6)
            candidate = intersection(*span, rdma_by_rank.get((row["engine"], row["rank"]), empty))
            row["rdma_api_overlap_upper_ms"] = min(candidate, row["execute_ms"])
    return rows


def resource_rows(resources, events, tasks, windows, clock):
    mapping = {(row["run"], int(row["second"])): dict(row) for row in resources}
    for item in events:
        if item["event_type"] != "dram_pool_sample":
            continue
        wall = item["timestamp_wall_ns"] - clock.get(item["host_id"], (0, None))[0]
        for run, (start, end) in windows.items():
            target = mapping.get((run, (wall - start) // 1_000_000_000)) if start <= wall < end else None
            if target is not None:
                for name in ("occupied_blocks", "capacity_blocks", "pending_write_blocks"):
                    target[f"{item['engine_id']}_dram_{name}"] = item[name]
    for row in mapping.values():
        for direction in KINDS:
            for side in ("P", "D"):
                row[f"{side}_{direction}_completion_bucket_Gbps"] = 0.0
    for task in tasks:
        wall = task["wall_complete_observed_ns"]
        for run, (start, end) in windows.items():
            target = mapping.get((run, (wall - start) // 1_000_000_000)) if start <= wall < end else None
            if target is not None:
                name = f"{task['engine'][0]}_{task['kind']}_completion_bucket_Gbps"
                target[name] += task["bytes"] * 8e-9
    return list(mapping.values())


def compare(root, requests):
    base = table(root / "baseline" / "requests.csv")
    throughput = {cohort: {row["run"]: row for row in table(path)} for cohort, path in (
        ("EXP2-C", root / "baseline" / "throughput.csv"),
        ("EXP2-C.2", root / "analysis" / "throughput.csv"),
    )}
    series = []
    for cohort, rows in (("EXP2-C", base), ("EXP2-C.2", requests)):
        for arm, run in throughput[cohort].items():
            selected = [row for row in rows if row["run"] == arm and row["phase"] == "measured"
                        and row["status"] == "complete"]
            values = {name: distribution(number(row, name) for row in selected) for name in (
                "ttft_ms", "tpot_ms", "e2e_ms", "p_queue_ms", "p_queue_excluding_dram_ms", "proxy_ms",
                "p_forward_ms", "d_forward_ms",
                "p_dram_wait_ms", "d_dram_wait_ms", "d_rdma_wait_ms", "remote_wait_ms",
                "d_allocation_ms", "d_queue_after_ready_ms")}
            entry = {"experiment": cohort} | run | {
                f"{metric}_{stat}": value for metric, stats in values.items() for stat, value in stats.items()
            }
            for stage in ("p", "d"):
                counts = sum(int(row["input_tokens"]) for row in selected)
                entry[f"{stage}_hbm_hit_fraction"] = rate(sum(number(row, f"{stage}_hit_tokens") or 0
                                                            for row in selected), counts)
                entry[f"{stage}_dram_hit_fraction"] = rate(sum(number(row, f"{stage}_dram_hit_tokens") or 0
                                                             for row in selected), counts) if cohort == "EXP2-C.2" else None
                entry[f"{stage}_evicted_revisited"] = sum(number(row, f"{stage}_evicted_revisited_blocks") or 0
                                                          for row in selected)
            entry["d_later_restore_tokens"] = sum(number(row, "d_dram_after_first_ready_tokens") or 0
                                                   for row in selected) if cohort == "EXP2-C.2" else None
            for key in ("prefill_scheduled_tokens", "payload_bytes", "observed_post_eviction_transfer_bytes"):
                entry[key] = sum(number(row, key) or 0 for row in selected)
            entry["p_known_recomputed_tokens"] = sum(
                (number(row, "p_evicted_recomputed_full_block_tokens") or 0) if cohort == "EXP2-C.2"
                else (number(row, "p_evicted_revisited_blocks") or 0) * 128
                for row in selected
            )
            series.append(entry)
    matching = {(row["run"], row["source_id"]): row for row in base
                if row["status"] == "complete" and row["phase"] == "measured"}
    pairs = []
    for row in requests:
        old = matching.get((row["run"], row["source_id"]))
        if old and row["status"] == "complete" and row["phase"] == "measured":
            pair = {key: row[key] for key in ("run", "pair", "source_id", "input_tokens", "output_budget")}
            for field in ("ttft_ms", "tpot_ms", "e2e_ms", "prefill_scheduled_tokens", "payload_bytes"):
                a, b = number(old, field), number(row, field)
                pair[f"delta_{field}"] = b - a if a is not None and b is not None else None
            pairs.append(pair)
    return series, pairs


def request_sources(events, requests):
    by_request = {row["request_id"]: row for row in requests}
    grouped = defaultdict(lambda: {
        "plans": {}, "child_completions": 0, "ready_events": 0,
        "release_only_events": 0, "ignored_nonselected_events": 0,
        "hbm_hit_tokens": 0, "engine": None,
    })
    for item in events:
        kind = item["event_type"]
        ident = prefix(item.get("request_id") or "")
        if ident is None:
            continue
        row = grouped[(ident, item["engine_id"])]
        row["engine"] = item["engine_id"]
        connector = item.get("connector") or ""
        if kind == "kv_load_planned":
            # Scheduler lookups may repeat before allocation. The last plan is
            # the one associated with the allocated token range.
            row["plans"][connector] = int(item.get("token_count") or 0)
        elif kind == "kv_child_recving_finished":
            row["child_completions"] += 1
        elif kind == "kv_load_ready":
            row["ready_events"] += 1
        elif kind == "kv_release_only_recving":
            row["release_only_events"] += 1
        elif kind == "kv_nonselected_recving_ignored":
            row["ignored_nonselected_events"] += 1
        elif kind == "decode_cache_lookup":
            row["hbm_hit_tokens"] = max(row["hbm_hit_tokens"], int(item.get("cache_hit_tokens") or 0))
    result = []
    for (ident, engine), sources in sorted(grouped.items()):
        request = by_request.get(ident)
        if request is None or request["phase"] != "measured" or request["status"] != "complete":
            continue
        preemptions = int(number(request, "preemptions") or 0)
        lcp = int(number(request, "generated_context_lcp_tokens") or 0)
        category = ("same_request_preemption" if preemptions else
                    "cross_round_restore" if lcp else "initial_remote_load")
        h2d = sum(tokens for connector, tokens in sources["plans"].items() if "Offloading" in connector)
        rdma = sum(tokens for connector, tokens in sources["plans"].items() if "Mooncake" in connector)
        result.append({
            "run": request["run"], "request_id": ident, "pair": request["pair"],
            "engine": engine, "engine_role": "D" if engine.startswith("D") else "P",
            "input_tokens": int(request["input_tokens"]), "generated_context_lcp_tokens": lcp,
            "preemptions": preemptions, "source_category": category,
            "hbm_hit_tokens": sources["hbm_hit_tokens"],
            "h2d_tokens": h2d, "rdma_tokens": rdma,
            "same_request_h2d_and_rdma": bool(h2d and rdma),
            "plan_connectors": len(sources["plans"]),
            **{key: sources[key] for key in (
                "child_completions", "ready_events", "release_only_events",
                "ignored_nonselected_events")},
        })
    return result


def source_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["run"], row["engine_role"], row["source_category"])].append(row)
    result = []
    for (run, role, category), group in sorted(grouped.items()):
        result.append({
            "run": run, "engine_role": role, "source_category": category, "requests": len(group),
            "same_request_h2d_and_rdma": sum(row["same_request_h2d_and_rdma"] for row in group),
            "h2d_tokens": sum(row["h2d_tokens"] for row in group),
            "rdma_tokens": sum(row["rdma_tokens"] for row in group),
            "hbm_hit_tokens": sum(row["hbm_hit_tokens"] for row in group),
            "ready_events": sum(row["ready_events"] for row in group),
            "release_only_events": sum(row["release_only_events"] for row in group),
            "ignored_nonselected_events": sum(row["ignored_nonselected_events"] for row in group),
        })
    return result


def concurrent_source_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        if (row["request_id"] and row["run"] in FORMAL and row["request_phase"] == "measured"
                and row["request_status"] == "complete"):
            grouped[row["request_id"]].append(row)
    result = []
    for ident, group in grouped.items():
        by_kind = defaultdict(list)
        for row in group:
            by_kind[row["kind"]].append(row)
        if not by_kind["H2D"] or not by_kind["RDMA"]:
            continue
        h2d_execute = sum(row["execute_ms"] or 0 for row in by_kind["H2D"])
        # Per-rank overlap is already capped to the H2D task duration. Summing
        # those capped values preserves rank separation and avoids counting the
        # same interval twice when H2D/RDMA tasks overlap each other.
        overlap = sum(row["rdma_api_overlap_upper_ms"] or 0 for row in by_kind["H2D"])
        result.append({
            "request_id": ident,
            "h2d_rank_tasks": len(by_kind["H2D"]), "rdma_rank_tasks": len(by_kind["RDMA"]),
            "h2d_bytes": sum(row["bytes"] or 0 for row in by_kind["H2D"]),
            "rdma_bytes": sum(row["bytes"] or 0 for row in by_kind["RDMA"]),
            "h2d_execute_ms_sum_across_ranks": h2d_execute,
            "rdma_execute_ms_sum_across_ranks": sum(row["execute_ms"] or 0 for row in by_kind["RDMA"]),
            "h2d_rdma_overlap_ms": overlap,
            "h2d_rdma_overlap_fraction": overlap / h2d_execute if h2d_execute else None,
        })
    return result


def summarize_tasks(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["run"] in FORMAL and row["request_phase"] == "measured" and row["request_status"] == "complete":
            grouped[row["run"], row["engine"], row["kind"]].append(row)
    return [{
        "run": run, "engine": engine, "kind": direction,
        "rank_tasks": len(group), "requests": len({row["request_id"] for row in group}),
        "GiB": sum(row["bytes"] for row in group) / GIB,
        "fence_ms": sum(row["fence_wait_ms"] or 0 for row in group),
        **{f"{field}_{stat}": value for field in (
            "execute_ms", "enqueue_to_submit_ms", "payload_Gbps", "device_compute_overlap_ms",
            "other_dma_overlap_ms", "rdma_api_overlap_upper_ms")
           for stat, value in distribution(row.get(field) for row in group).items()},
    } for (run, engine, direction), group in sorted(grouped.items())]


def interference_rows(tasks, requests):
    decode_writes = defaultdict(list)
    for task in tasks:
        if task["kind"] == "D2H" and task["engine"].startswith("D") and task["request_id"]:
            decode_writes[task["request_id"]].append(task)
    result = []
    for request in requests:
        if request["phase"] != "measured" or request["status"] != "complete":
            continue
        jobs = decode_writes.get(request["request_id"], [])
        counted = [job for job in jobs if job.get("device_compute_overlap_ms") is not None]
        result.append({k: request[k] for k in ("run", "pair", "input_tokens", "output_budget", "tpot_ms")} | {
            "writes_with_device_timing": len(counted),
            "writes_analyzed": len(jobs),
            "d2h_device_compute_overlap_ms_sum_across_ranks": sum(job["device_compute_overlap_ms"] for job in counted)
            if counted else None,
            "d2h_bytes": sum(job["bytes"] for job in jobs),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    analysis = root / "analysis"
    requests = table(analysis / "requests.csv")
    events, batches = capture(root)
    windows = formal_windows(root)
    clock = offsets(root)
    tasks = measure(events, batches, windows, clock, {row["request_id"]: row for row in requests})
    resources = resource_rows(table(analysis / "resource_timeline.csv"), events, tasks, windows, clock)
    comparison, matched = compare(root, requests)
    summary = summarize_tasks(tasks)
    sources = request_sources(events, requests)
    source_rows = source_summary(sources)
    concurrent = concurrent_source_rows(tasks)
    csv_file(analysis / "task_events.csv", tasks)
    csv_file(analysis / "state_turnover.csv", summary)
    csv_file(analysis / "resources_with_dram.csv", resources)
    csv_file(analysis / "comparison.csv", comparison)
    csv_file(analysis / "matched_c_c2.csv", matched)
    csv_file(analysis / "write_overlap_by_request.csv", interference_rows(tasks, requests))
    csv_file(analysis / "request_sources.csv", sources)
    csv_file(analysis / "source_summary.csv", source_rows)
    csv_file(analysis / "concurrent_sources.csv", concurrent)
    write_phases = Counter((row["run"], row["engine"], row["write_phase"] or "unobserved") for row in tasks
                           if row["kind"] == "D2H" and row["request_phase"] == "measured")
    (analysis / "turnover_evidence.json").write_text(json.dumps({
        "capacity": [{k: row[k] for k in ("engine_id", "rank_id", "capacity_bytes", "blocks", "pinned")}
                     for row in events if row["event_type"] == "dram_capacity"],
        "reset_events": dict(Counter(row["engine_id"] for row in events if row["event_type"] == "dram_cache_reset")),
        "evicted_dram_blocks": dict(Counter({engine: sum(row["blocks"] for row in events
            if row["event_type"] == "dram_blocks_evicted" and row["engine_id"] == engine)
            for engine in ENGINES})),
        "writes_by_request_phase": [list(key) + [n] for key, n in sorted(write_phases.items())],
        "source_summary": source_rows,
        "same_request_h2d_rdma": len(concurrent),
        "ready_completion_events": dict(Counter(
            row["engine_id"] for row in events if row["event_type"] == "kv_load_ready"
        )),
        "nonselected_recving_ignored": sum(
            row["event_type"] == "kv_nonselected_recving_ignored" for row in events
        ),
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
