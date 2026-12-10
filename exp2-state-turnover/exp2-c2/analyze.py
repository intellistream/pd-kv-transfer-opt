"""Join EXP2-B client, scheduler, connector and 1 Hz device evidence."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean


RUNS = {"B1": 8, "B2": 16, "B3": 32}
BLOCK = 128
BLOCK_BYTES = BLOCK * 48 * 8 * 128 * 2 * 2
LAYOUT = {"112": ("P0", "P1", "pair0", "pair1"), "180": ("D0", "D1")}
TRACE_FIELDS = {
    "timestamp_monotonic_ns", "timestamp_wall_ns", "clock_domain", "host_id", "input_sha256",
    "cache_hit_tokens", "allocated", "rank_id", "batch_id", "device_duration_ms", "status",
    "transfer_id", "transfer_bytes", "prefill_block_ids", "decode_block_ids",
    "scheduled_tokens", "logical_hashes", "resident_beyond_contiguous_hit", "evicted_and_missing",
    "connector", "selected_tokens", "instance_role",
    "job_id", "direction", "remote_cache_tokens",
}
REQUEST_EVENTS = {
    "prefill_queue_enter", "prefill_scheduled", "prefill_forward_device_span",
    "prefill_kv_metadata_ready", "prefill_request_arrival", "prefill_block_lookup", "prefill_request_preempted",
    "decode_scheduled", "decode_wait_remote_kv_start", "decode_queue_enter", "decode_forward_device_span",
    "decode_block_lookup", "decode_kv_ready", "decode_kv_allocation_start", "decode_kv_allocation_complete",
    "decode_request_arrival", "decode_request_preempted", "transfer_queue_enter", "transfer_api_enter",
    "transfer_api_return",
    "prefill_kv_released", "decode_kv_released", "prefill_request_finished", "decode_request_finished",
    "kv_load_selected", "prefill_wait_remote_kv_start", "prefill_kv_ready",
    "dram_job_planned", "kv_load_planned", "kv_child_recving_finished", "kv_load_ready",
    "kv_release_only_recving", "kv_nonselected_recving_ignored", "decode_cache_lookup",
    "transfer_completion_consumed",
    "proxy_request_arrival", "prefill_request_send", "prefill_response_received", "decode_request_send",
}
STAGES = ("p_queue_ms", "p_forward_ms", "remote_wait_ms", "d_allocation_ms",
          "d_queue_after_ready_ms", "d_forward_ms")
PERFORMANCE = ("ttft_ms", "ttst_ms", "decode_ready_ms", "e2e_ms", "tpot_ms", "mean_itl_ms",
               *STAGES, "read_window_ms", "transfer_queue_ms", "rank_skew_ms", "payload_gbps",
               "state_share_ttft", "state_share_ready", "state_share_e2e", "exposed_read_api_ms")


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def csv_file(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def offsets(root):
    values = {}
    for node, host in (("112", "host-192-168-0-84"), ("180", "host-192-168-0-6")):
        endpoints = []
        for phase in ("before", "after"):
            path = root / f"clock-{node}-{phase}.jsonl"
            if path.exists() and path.stat().st_size:
                sample = min(lines(path), key=lambda row: row["roundtrip_ns"])
                endpoints.append((sample["offset_lower_ns"], sample["offset_upper_ns"]))
        if endpoints:
            lo = min(bound[0] for bound in endpoints)
            hi = max(bound[1] for bound in endpoints)
            values[host] = ((lo + hi) // 2, (hi - lo) / 2e6)
    return values


def read_trace(root):
    requests, pool = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    identity = defaultdict(lambda: defaultdict(list))
    noncapacity = defaultdict(set)
    dma_jobs = defaultdict(list)
    batches = defaultdict(dict)
    translated = re.compile(r"^(exp2-(?:b|c|c2)-\d{8}-r\d+-\w+-pair[01]-\d+-42-\w+-\d+)")
    for node, engines in LAYOUT.items():
        for engine in engines:
            events = (event for path in (root / "nodes" / node / engine / "trace").glob("events-*.jsonl")
                      for event in lines(path))
            for event in events:
                kind = event["event_type"]
                if kind == "request_preempted" and event.get("instance_role") in ("prefill", "decode"):
                    kind = f"{event['instance_role']}_{kind}"
                if kind in ("prefill_pool_sample", "decode_pool_sample"):
                    pool[engine].append(event)
                if kind.endswith("_pool_delta"):
                    evictions = 0
                    reclaimed = set()
                    for operation, physical, logical, *details in event["changes"]:
                        if operation == "store":
                            identity[engine][physical].append((event["timestamp_monotonic_ns"], logical))
                        if operation == "evict" and details == [True, "capacity"]:
                            evictions += 1
                        if operation == "evict" and details[-1] == "capacity":
                            reclaimed.add(physical)
                        if operation == "evict" and details == [True, "other"]:
                            noncapacity[engine].add(logical[:-8])
                    if reclaimed:
                        pool[engine].append({
                            "event_type": kind, "evictions": evictions, "reclaimed_blocks": len(reclaimed),
                            "timestamp_wall_ns": event["timestamp_wall_ns"], "host_id": event["host_id"],
                        })
                if kind in REQUEST_EVENTS:
                    if kind == "dram_job_planned" and event["direction"] != "H2D":
                        continue
                    request = event["request_id"].removeprefix("cmpl-")
                    match = translated.match(request)
                    if match:
                        compact = {key: value for key, value in event.items()
                                   if key in TRACE_FIELDS and value is not None}
                        captured = requests[match[1]][kind]
                        if kind != "decode_scheduled" or not captured or requests[match[1]]["decode_request_preempted"]:
                            captured.append(compact)
                if kind == "dram_dma_complete" and event["direction"] == "H2D":
                    dma_jobs[engine, event["job_id"]].append({
                        key: value for key, value in event.items()
                        if key in TRACE_FIELDS and value is not None
                    })
                if kind.endswith("_forward_submit") and event.get("rank_id") == 0:
                    entry = batches[engine].setdefault(event["batch_id"], [{
                        "timestamp_wall_ns": event["timestamp_wall_ns"], "host_id": event["host_id"],
                    }, 0])
                    entry[1] += 1
    for physical_blocks in identity.values():
        for events in physical_blocks.values():
            events.sort()
    for ident, by_event in requests.items():
        for plan in by_event.get("dram_job_planned", ()):
            name = ("P" if plan["instance_role"] == "prefill" else "D") + ident.split("-")[5][-1]
            by_event["dram_load_complete"].extend(dma_jobs.get((name, plan["job_id"]), ()))
    return requests, pool, identity, batches, noncapacity


def duration(left, right):
    if left and right and left["clock_domain"] == right["clock_domain"]:
        delta = right["timestamp_monotonic_ns"] - left["timestamp_monotonic_ns"]
        return delta / 1e6 if delta >= 0 else None


def rate(value, total):
    return value / total if value is not None and total and total > 0 else None


def distribution(values):
    values = sorted(value for value in values if value is not None and math.isfinite(value))
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None}

    def quantile(q):
        position = (len(values) - 1) * q
        lo, hi = math.floor(position), math.ceil(position)
        return values[lo] + (values[hi] - values[lo]) * (position - lo)

    return {"n": len(values), "mean": mean(values), "p50": quantile(.5),
            "p90": quantile(.9), "p95": quantile(.95)}


def request_row(sent, finished, chunks, trace, clock, identity, noncapacity):
    def first(kind):
        return min(trace.get(kind, ()), key=lambda row: row["timestamp_monotonic_ns"], default=None)

    def forwards(side):
        by_rank = defaultdict(dict)
        for event in trace.get(f"{side}_forward_device_span", []):
            if event.get("device_duration_ms") is not None:
                by_rank[event["rank_id"]][event["batch_id"]] = event["device_duration_ms"]
        return max((sum(rows.values()) for rows in by_rank.values()), default=None)

    def client_ms(field):
        value = finished[field]
        return (value - finished["request_start_ns"]) / 1e6 if value is not None else None

    def restore_windows(side):
        key = "timestamp_monotonic_ns"
        completed = defaultdict(list)
        for event in trace.get("dram_load_complete", ()):
            if event["instance_role"] == side:
                completed[event["job_id"]].append(event)
        begins = sorted(trace.get(f"{side}_wait_remote_kv_start", ()), key=lambda row: row[key])
        ends = sorted(trace.get(f"{side}_kv_ready", ()), key=lambda row: row[key])
        results = []
        for start in begins:
            ready = next((end for end in ends if end[key] >= start[key]), None)
            if ready is None:
                continue
            ranks_ready = any({t["rank_id"] for t in events if start[key] <= t[key] <= ready[key]} == {0, 1}
                              for events in completed.values())
            if ranks_ready:
                results.append((start, ready, start is begins[0]))
        return results

    lookups = {side: first(f"{side}_block_lookup") for side in ("prefill", "decode")}
    dfirst = first("decode_scheduled")
    no_read_seen = (lookups["decode"] and not first("decode_wait_remote_kv_start")
                    and not first("transfer_api_enter"))
    dready = first("decode_kv_ready") or (dfirst if no_read_seen else None)
    p_restores = restore_windows("prefill")
    d_restores = restore_windows("decode")
    p_dram_selected = bool(p_restores and p_restores[0][2])
    d_dram_selected = bool(d_restores and d_restores[0][2])
    p_dram_tokens = p_restores[0][0].get("remote_cache_tokens", 0) if p_dram_selected else 0
    d_dram_tokens = d_restores[0][0].get("remote_cache_tokens", 0) if d_dram_selected else 0
    dalloc = [event for event in trace.get("decode_kv_allocation_complete", ()) if event.get("allocated")]
    dalloc = min(dalloc, key=lambda row: row["timestamp_monotonic_ns"], default=None)
    reads = [event for event in trace.get("transfer_api_return", ())
             if isinstance(event.get("status"), int) and event["status"] >= 0]
    start = first("transfer_api_enter")
    read_end = max(reads, key=lambda row: row["timestamp_monotonic_ns"], default=None)
    read_window = duration(start, read_end)
    pmeta = first("prefill_kv_metadata_ready")
    prefill_name = "P" + sent["pair"][-1]
    decode_name = "D" + sent["pair"][-1]
    p_lookup = lookups["prefill"]
    d_lookup = lookups["decode"]
    evicted = {}
    for name, lookup in ((prefill_name, p_lookup), (decode_name, d_lookup)):
        evicted[name] = {index for index in lookup["evicted_and_missing"]
                         if lookup["logical_hashes"][index] not in noncapacity[name]} if lookup else None
    p_covered_tokens = (p_lookup["cache_hit_tokens"] if p_lookup else 0) + p_dram_tokens
    p_recomputed_blocks = (sum(index * BLOCK >= p_covered_tokens for index in evicted[prefill_name])
                           if p_lookup else None)
    byte_categories = Counter()
    if p_lookup and d_lookup and pmeta:
        prefix_positions = {logical: idx for idx, logical in enumerate(p_lookup["logical_hashes"])}
        for read in reads:
            parts = read.get("prefill_block_ids")
            if not parts or len(parts) != 1 or not parts[0]:
                continue
            physical_ids = parts[0]
            if read["transfer_bytes"] != len(physical_ids) * (BLOCK_BYTES // 2):
                continue
            for physical in physical_ids:
                stored = identity[prefill_name][physical]
                idx = bisect_right(stored, (pmeta["timestamp_monotonic_ns"], "z")) - 1
                if idx < 0:
                    continue
                position = prefix_positions.get(stored[idx][1][:-8])
                if position is None:
                    continue
                count = BLOCK_BYTES // 2
                byte_categories["position_mapped"] += count
                history = sent.get("reference_context_lcp_tokens")
                if history is not None and (position + 1) * BLOCK <= history:
                    byte_categories["historical"] += count
                elif history is not None or sent["rounds_index"] == 0:
                    byte_categories["new_to_replay"] += count
                if position in d_lookup["resident_beyond_contiguous_hit"]:
                    byte_categories["resident_copy"] += count
                if position in evicted[decode_name]:
                    byte_categories["after_eviction"] += count
    ttft, ttst, e2e = (client_ms(name) for name in ("first_token_ns", "second_token_ns", "last_token_ns"))
    payload = sum(row["transfer_bytes"] for row in reads)
    remote_wait = duration(first("decode_wait_remote_kv_start"), dready)
    if dready and dready is dfirst and remote_wait is None:
        remote_wait = 0.0
    p_queue_start, p_queue_end = first("prefill_queue_enter"), first("prefill_scheduled")
    p_queue = duration(p_queue_start, p_queue_end)
    p_restore = sum(duration(a, b) for a, b, _ in p_restores) if p_restores else None
    p_queue_other = p_queue
    if p_dram_selected:
        p_queue_other = None
        if p_queue is not None and p_restore is not None:
            p_restore_start, p_restore_end, _ = p_restores[0]
            key = "timestamp_monotonic_ns"
            overlap = min(p_queue_end[key], p_restore_end[key]) - max(p_queue_start[key], p_restore_start[key])
            p_queue_other = p_queue - max(0, overlap) / 1e6
    proxy_parts = (duration(first("proxy_request_arrival"), first("prefill_request_send")),
                   duration(first("prefill_response_received"), first("decode_request_send")))
    exposed_read = None
    if None not in (duration(first("decode_wait_remote_kv_start"), start), duration(read_end, dready)):
        exposed_read = read_window
    ready = ready_error = None
    if dready and dready["clock_domain"] in clock:
        offset, ready_error = clock[dready["clock_domain"]]
        raw = (dready["timestamp_wall_ns"] - offset - sent["wall_ns"]) / 1e6
        if raw >= 0 and (ttft is None or raw <= ttft + ready_error):
            ready = raw
    intervals = [(right["received_ns"] - left["received_ns"]) / 1e6 for left, right in zip(chunks, chunks[1:])]
    completely_token_timed = all(row["count"] == 1 for row in chunks)
    arrivals = {side: first(f"{side}_request_arrival") for side in ("prefill", "decode")}
    hashes_match = all(row and row.get("input_sha256") == sent["sha256"] for row in arrivals.values())
    resumes = 0
    for side in ("prefill", "decode"):
        pauses = sorted(row["timestamp_monotonic_ns"] for row in trace.get(f"{side}_request_preempted", ()))
        scheduled = sorted(row["timestamp_monotonic_ns"] for row in trace.get(f"{side}_scheduled", ()))
        for index, paused in enumerate(pauses):
            after = bisect_right(scheduled, paused)
            next_pause = pauses[index + 1] if index + 1 < len(pauses) else math.inf
            resumes += after < len(scheduled) and scheduled[after] < next_pause
    row = {key: sent[key] for key in (
        "run", "request_id", "pair", "session_id", "source_id", "phase", "round_id", "input_tokens",
        "output_budget", "reference_input_lcp_tokens", "reference_context_lcp_tokens",
        "generated_context_lcp_tokens", "reserve_cold_start",
    )} | {
        "status": finished["status"], "result_phase": finished["result_phase"], "error": finished["reason"],
        "tokens": finished["output_count"], "request_sent_ns": sent["monotonic_ns"],
        "response_finished_ns": finished["monotonic_ns"], "hashes_match": hashes_match,
        "ttft_ms": ttft, "ttst_ms": ttst, "e2e_ms": e2e,
        "tpot_ms": rate(e2e - ttft, finished["output_count"] - 1) if ttft is not None else None,
        "mean_itl_ms": mean(intervals) if intervals and completely_token_timed else None,
        "p_queue_ms": p_queue, "p_queue_excluding_dram_ms": p_queue_other,
        "proxy_ms": sum(proxy_parts) if None not in proxy_parts else None,
        "p_forward_ms": forwards("prefill"), "d_forward_ms": forwards("decode"),
        "d_allocation_ms": duration(first("decode_kv_allocation_start"), dalloc),
        "d_queue_after_ready_ms": duration(dready, dfirst),
        "decode_ready_ms": ready, "decode_ready_error_ms": ready_error,
        "decode_arrival_to_ready_ms": duration(first("decode_queue_enter"), dready),
        "remote_wait_ms": remote_wait, "read_window_ms": read_window, "exposed_read_api_ms": exposed_read,
        "transfer_queue_ms": duration(first("transfer_queue_enter"), start),
        "rank_skew_ms": duration(min(reads, key=lambda row: row["timestamp_monotonic_ns"], default=None), read_end),
        "payload_bytes": payload if reads or d_dram_selected or dready and dready is dfirst else None,
        "payload_gbps": rate(payload * 8 / 1e6, read_window),
        "successful_read_ranks": len({event.get("rank_id") for event in reads}),
        "state_share_ttft": rate(remote_wait, ttft), "state_share_ready": rate(remote_wait, ready),
        "state_share_e2e": rate(remote_wait, e2e),
        "prefill_scheduled_tokens": sum(event["scheduled_tokens"] for event in trace.get("prefill_scheduled", ())),
        "p_hit_tokens": p_lookup["cache_hit_tokens"] if p_lookup else None,
        "d_hit_tokens": d_lookup["cache_hit_tokens"] if d_lookup else None,
        "p_dram_hit_tokens": p_dram_tokens if p_lookup else None,
        "d_dram_hit_tokens": d_dram_tokens if d_lookup else None,
        "p_dram_wait_ms": p_restore,
        "d_dram_wait_ms": sum(duration(a, b) for a, b, _ in d_restores) if d_restores else None,
        "d_dram_after_first_ready_tokens": sum(a.get("remote_cache_tokens", 0) for a, _, initial in d_restores
                                               if not initial),
        "d_rdma_wait_ms": remote_wait if reads else None,
        "first_replayed_round": sent["rounds_index"] == 0,
        "reference_vs_generated_prefix_tokens": (
            max(0, sent["reference_context_lcp_tokens"] - sent["generated_context_lcp_tokens"])
            if None not in (sent["reference_context_lcp_tokens"], sent["generated_context_lcp_tokens"]) else None
        ),
        "p_evicted_revisited_blocks": len(evicted[prefill_name]) if p_lookup else None,
        "p_evicted_recomputed_full_block_tokens": p_recomputed_blocks * BLOCK if p_lookup else None,
        "d_evicted_revisited_blocks": len(evicted[decode_name]) if d_lookup else None,
        "preemptions": sum(len(trace.get(f"{side}_request_preempted", ())) for side in ("prefill", "decode")),
        "resumes_after_preemption": resumes,
        "prefill_finished_status": first("prefill_request_finished").get("status")
        if first("prefill_request_finished") else None,
        "decode_finished_status": first("decode_request_finished").get("status")
        if first("decode_request_finished") else None,
        "prefill_release_seen": bool(first("prefill_kv_released")),
        "decode_release_seen": bool(first("decode_kv_released")),
    }
    if reads:
        row.update(
            mapped_transfer_bytes=byte_categories["position_mapped"],
            historical_transfer_bytes=byte_categories["historical"],
            new_to_replay_transfer_bytes=byte_categories["new_to_replay"],
            observed_resident_copy_transfer_bytes=byte_categories["resident_copy"],
            observed_post_eviction_transfer_bytes=byte_categories["after_eviction"],
            unclassified_transfer_bytes=payload - byte_categories["position_mapped"],
        )
    return row


def summarize(run, client, rows):
    boundary = next(row for row in client if row["event"] == "planned")
    start, stop = boundary["formal_start_monotonic_ns"], boundary["formal_end_monotonic_ns"]
    formal = [row for row in rows if row["phase"] == "measured"]
    valid = [row for row in formal if row["status"] == "complete"]
    finish = max((row["response_finished_ns"] for row in valid), default=None)
    tokens = sum(row["tokens"] for row in valid)
    duration_s = (finish - start) / 1e9 if finish else None
    window_tokens = sum(row["count"] for row in client if row["event"] == "tokens"
                        and start <= row["received_ns"] < stop)
    client_samples = [row for row in client if row["event"] == "client_sample"
                      and start <= row["monotonic_ns"] < stop]
    return {
        "run": run, "target_sessions": RUNS[run], "formal_submitted": len(formal),
        "completed_in_window": sum(row["result_phase"] == "window" for row in valid),
        "completed_in_drain": sum(row["result_phase"] == "drain" for row in valid),
        "warmup_completed_in_window": sum(
            row["phase"] == "warmup" and row["status"] == "complete" and row["result_phase"] == "window"
            for row in rows
        ),
        "failed": sum(row["status"] == "failed" for row in formal),
        "unfinished": sum(row["status"] == "unfinished" for row in formal),
        "output_tokens": tokens, "last_completion_seconds": duration_s,
        "output_tokens_per_second_including_drain": rate(tokens, duration_s),
        "completed_requests_per_second_including_drain": rate(len(valid), duration_s),
        "window_stream_output_tokens_all_cohorts": window_tokens,
        "window_stream_tokens_per_second_all_cohorts": rate(window_tokens, (stop - start) / 1e9),
        "median_active_sessions": distribution(row["active_sessions"] for row in client_samples)["p50"],
        "median_in_flight": distribution(row["in_flight"] for row in client_samples)["p50"],
        "peak_in_flight": max((row["in_flight"] for row in client_samples), default=None),
    }


def client_read(root, run):
    client = []
    for row in lines(root / run / "client.jsonl"):
        if row["event"] == "tokens":
            row["count"] = len(row.pop("ids"))
        client.append(row)
    sent = {row["request_id"]: row for row in client if row["event"] == "sent"}
    final = {row["request_id"]: row for row in client if row["event"] == "finished"}
    chunks = defaultdict(list)
    for row in client:
        if row["event"] == "tokens":
            chunks[row["request_id"]].append(row)
    if final.keys() != sent.keys():
        raise ValueError(f"{run} does not have a completion or cancellation receipt for every request")
    return client, sent, final, chunks


def timeline(root, clients, pool, batches, clock, trace):
    rows = {}
    boundaries = {}
    for run, client in clients.items():
        start = next(row for row in client if row["event"] == "formal_started")["wall_ns"]
        boundaries[run] = start
        for second in range(600):
            rows[run, second] = {"run": run, "second": second}
        for row in client:
            second = (row["wall_ns"] - start) // 1_000_000_000
            target = rows.get((run, second))
            if target is not None and row["event"] == "client_sample":
                target.update(active_sessions=row["active_sessions"], inflight=row["in_flight"])
            if target is not None and row["event"] == "engine_sample":
                target.update({f"{row['engine']}_{key}": value for key, value in row["metrics"].items()
                               if key != "error"})

    def row_at(host, host_wall):
        if host not in clock:
            return None
        wall = host_wall - clock[host][0]
        for run, start in boundaries.items():
            second = (wall - start) // 1_000_000_000
            if 0 <= second < 600:
                return rows[run, second]
        return None

    for node in LAYOUT:
        path = root / "nodes" / node / "ports.jsonl"
        if not path.exists():
            continue
        previous = {}
        direction = "tx" if node == "112" else "rx"
        field = f"mac_{direction}_total_oct_num"
        for sample in lines(path):
            row = row_at(sample["host"], sample["wall_ns"])
            for port in sample["ports"]:
                if "counters" not in port:
                    continue
                number = port["port"]
                prior = previous.get(number)
                previous[number] = port
                if not prior:
                    continue
                delta = port["counters"][field] - prior["counters"][field]
                elapsed = port["monotonic_ns"] - prior["monotonic_ns"]
                if row is not None and delta >= 0 and 0 < elapsed <= 1.5e9:
                    row[f"{direction}{number}_Gbps"] = delta * 8 / elapsed
    for engine, events in pool.items():
        for event in events:
            row = row_at(event["host_id"], event["timestamp_wall_ns"])
            if row is None:
                continue
            if event["event_type"].endswith("_pool_sample"):
                row.update({f"{engine}_{key}": event[key] for key in (
                    "active_blocks", "idle_valid_blocks", "free_blocks", "capacity_blocks")})
            if event["event_type"].endswith("_pool_delta"):
                name = f"{engine}_evictions"
                row[name] = row.get(name, 0) + event["evictions"]
                name = f"{engine}_reclaimed_blocks"
                row[name] = row.get(name, 0) + event["reclaimed_blocks"]
    size = defaultdict(list)
    for engine, data in batches.items():
        for event, count in data.values():
            row = row_at(event["host_id"], event["timestamp_wall_ns"])
            if row is not None:
                size[(row["run"], row["second"], engine)].append(count)
    for (run, second, engine), values in size.items():
        rows[run, second][f"{engine}_mean_batch_size"] = mean(values)
    for events in trace.values():
        for event in events.get("decode_wait_remote_kv_start", ()):
            row = row_at(event["host_id"], event["timestamp_wall_ns"])
            if row is not None:
                row["remote_wait_entries"] = row.get("remote_wait_entries", 0) + 1
    for row in rows.values():
        for direction in ("tx", "rx"):
            values = [value for key, value in row.items() if key.startswith(direction) and key.endswith("_Gbps")]
            if len(values) == 4:
                row[f"aggregate_{direction}_Gbps"] = sum(values)
    return list(rows.values())


def cohort_evidence(run, rows, resources):
    group = [row for row in rows if row["run"] == run]
    series = [row for row in resources if row["run"] == run]
    recurring = [row for row in group if row["reference_context_lcp_tokens"] is not None
                 and row["generated_context_lcp_tokens"] is not None]
    recurring_input = sum(row["input_tokens"] for row in recurring)
    result = {
        "valid": len(group),
        "all_engine_hashes_match": sum(row["hashes_match"] for row in group),
        "recurring_requests": len(recurring),
        "input_tokens": distribution(row["input_tokens"] for row in group),
        "output_tokens": distribution(row["tokens"] for row in group),
        "reference_prefix_fraction": rate(sum(row["reference_context_lcp_tokens"] for row in recurring),
                                          recurring_input),
        "generated_prefix_fraction": rate(sum(row["generated_context_lcp_tokens"] for row in recurring),
                                          recurring_input),
        "latency": {name: distribution(row.get(name) for row in group) for name in PERFORMANCE},
        "payload_bytes": sum(row["payload_bytes"] or 0 for row in group),
        "classified_payload_bytes": sum(row.get("mapped_transfer_bytes") or 0 for row in group),
        "historical_payload_bytes": sum(row.get("historical_transfer_bytes") or 0 for row in group),
        "new_to_replay_payload_bytes": sum(row.get("new_to_replay_transfer_bytes") or 0 for row in group),
        "resident_copy_payload_bytes": sum(row.get("observed_resident_copy_transfer_bytes") or 0 for row in group),
        "evicted_payload_bytes": sum(row.get("observed_post_eviction_transfer_bytes") or 0 for row in group),
        "prefill_scheduled_tokens": sum(row["prefill_scheduled_tokens"] for row in group),
        "preemptions": sum(row["preemptions"] for row in group),
        "resumes_after_preemption": sum(row["resumes_after_preemption"] for row in group),
        "tx_Gbps": distribution(row.get("aggregate_tx_Gbps") for row in series),
        "rx_Gbps": distribution(row.get("aggregate_rx_Gbps") for row in series),
        "tx_peak_Gbps": max((row["aggregate_tx_Gbps"] for row in series if "aggregate_tx_Gbps" in row), default=None),
        "rx_peak_Gbps": max((row["aggregate_rx_Gbps"] for row in series if "aggregate_rx_Gbps" in row), default=None),
        "pairs": {
            pair: {
                "n": sum(row["pair"] == pair for row in group),
                "ttft_ms": distribution(row["ttft_ms"] for row in group if row["pair"] == pair),
                "tpot_ms": distribution(row["tpot_ms"] for row in group if row["pair"] == pair),
                "output_tokens": sum(row["tokens"] for row in group if row["pair"] == pair),
            }
            for pair in ("pair0", "pair1")
        },
    }
    for side in ("p", "d"):
        def hit_fraction(rows):
            observed = [row for row in rows if row[f"{side}_hit_tokens"] is not None]
            return rate(sum(row[f"{side}_hit_tokens"] for row in observed),
                        sum(row["input_tokens"] for row in observed))
        result[f"{side}_hit_fraction"] = hit_fraction(group)
        result[f"{side}_recurring_hit_fraction"] = hit_fraction(recurring)
        result[f"{side}_evicted_revisited"] = sum(row[f"{side}_evicted_revisited_blocks"] or 0 for row in group)
        result[f"{side}_requests_with_evicted_revisit"] = sum(
            (row[f"{side}_evicted_revisited_blocks"] or 0) > 0 for row in group
        )
    result["observed_prefill_recomputed_tokens_after_eviction"] = sum(
        row["p_evicted_recomputed_full_block_tokens"] or 0 for row in group
    )
    result["engines"] = {}
    for engine in ("P0", "P1", "D0", "D1"):
        samples = [row for row in series if f"{engine}_capacity_blocks" in row]
        used = [(row[f"{engine}_active_blocks"] + row[f"{engine}_idle_valid_blocks"])
                / row[f"{engine}_capacity_blocks"] for row in samples]
        result["engines"][engine] = {
            "pool_samples": len(samples),
            "max_active_or_idle_fraction": max(used, default=None),
            "active_blocks": distribution(row[f"{engine}_active_blocks"] for row in samples),
            "idle_valid_blocks": distribution(row[f"{engine}_idle_valid_blocks"] for row in samples),
            "capacity_evictions": sum(row.get(f"{engine}_evictions", 0) for row in series),
            "reclaimed_cached_physical_blocks": sum(row.get(f"{engine}_reclaimed_blocks", 0) for row in series),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    clock = offsets(args.root)
    trace, pool, identity, batches, noncapacity = read_trace(args.root)
    result = args.root / "analysis"
    result.mkdir(exist_ok=True)
    all_rows, run_summary, clients = [], [], {}
    ranks = []
    arms = ["smoke"] if args.smoke_only else ["smoke", *RUNS]
    for run in arms:
        if not (args.root / run / "client.jsonl").exists():
            continue
        if run != "smoke":
            exit_status = args.root / run / "process.exit"
            if not exit_status.exists() or exit_status.read_text(encoding="utf-8").strip() != "0":
                continue
        client, sent, final, chunks = client_read(args.root, run)
        rows = [request_row(row, final[ident], chunks[ident], trace[ident], clock, identity, noncapacity)
                for ident, row in sent.items()]
        if run == "smoke":
            csv_file(result / "smoke.csv", rows)
            continue
        if not any(row["event"] == "drain_finished" for row in client):
            continue
        all_rows.extend(rows)
        for ident, request in sent.items():
            by_event = trace[ident]
            api_starts = {row["transfer_id"]: row for row in by_event["transfer_api_enter"]}
            for read in by_event["transfer_api_return"]:
                ranks.append({"run": run, "pair": request["pair"], "request_id": ident,
                              "phase": request["phase"], "rank": read.get("rank_id"),
                              "transfer_id": read["transfer_id"], "status": read.get("status"),
                              "bytes": read["transfer_bytes"],
                              "api_ms": duration(api_starts.get(read["transfer_id"]), read)})
        run_summary.append(summarize(run, client, rows))
        clients[run] = client
    for row in run_summary:
        row["relative_throughput_vs_B1"] = (
            rate(row["output_tokens_per_second_including_drain"], run_summary[0]["output_tokens_per_second_including_drain"])
            if run_summary[0]["run"] == "B1" else None)
    csv_file(result / "throughput.csv", run_summary)
    csv_file(result / "requests.csv", all_rows)
    csv_file(result / "rank_reads.csv", ranks)
    valid = [row for row in all_rows if row["status"] == "complete" and row["phase"] == "measured"]
    grouped = defaultdict(list)
    for row in valid:
        length = row["input_tokens"]
        band = "<16K" if length < 16384 else "16–32K" if length < 32768 else "32–64K" if length < 65536 else "64–128K"
        for keys in ((row["run"], "all", "all"), (row["run"], row["pair"], "all"), (row["run"], "all", band)):
            grouped[keys].append(row)
    metrics = [{"run": run, "pair": pair, "input_band": band, "metric": metric}
               | distribution(row.get(metric) for row in group)
               for (run, pair, band), group in grouped.items() for metric in PERFORMANCE]
    csv_file(result / "latency.csv", metrics)
    matches = defaultdict(dict)
    for row in valid:
        matches[row["source_id"]][row["run"]] = row
    matched = []
    for source, runs in matches.items():
        for left, right in (("B1", "B2"), ("B1", "B3"), ("B2", "B3")):
            if left not in runs or right not in runs:
                continue
            a, b = runs[left], runs[right]
            matched.append({"source_id": source, "pair": a["pair"], "from_run": left, "to_run": right,
                            "input_tokens": a["input_tokens"], "output_budget": a["output_budget"]}
                           | {f"delta_{key}": b[key] - a[key] if None not in (b[key], a[key]) else None
                              for key in ("ttft_ms", "decode_ready_ms", "tpot_ms", "p_hit_tokens",
                                          "d_hit_tokens", "payload_bytes")})
    csv_file(result / "matched_requests.csv", matched)
    keys = sorted({(row["from_run"], row["to_run"]) for row in matched})
    matched_stats = [
        {"from_run": left, "to_run": right, "metric": metric.removeprefix("delta_")}
        | distribution(row[metric] for row in matched if (row["from_run"], row["to_run"]) == (left, right))
        for left, right in keys for metric in matched[0] if metric.startswith("delta_")
    ]
    csv_file(result / "matched_statistics.csv", matched_stats)
    series = timeline(args.root, clients, pool, batches, clock, trace)
    csv_file(result / "resource_timeline.csv", series)
    (result / "evidence.json").write_text(json.dumps({
        row["run"]: cohort_evidence(row["run"], valid, series) for row in run_summary
    }, indent=2) + "\n", encoding="utf-8")
    work = defaultdict(list)
    for row in lines(args.root / "legal_requests.jsonl"):
        work[row["session_id"]].append(math.ceil(
            (row["input_token_count"] + row["reference_output_token_count"]) / BLOCK))
    csv_file(result / "working_sets.csv", [
        {"session_id": session, "legal_calls": len(blocks), "peak_legal_blocks": max(blocks),
         "p50_legal_blocks": distribution(blocks)["p50"], "peak_logical_bytes": max(blocks) * BLOCK_BYTES}
        for session, blocks in sorted(work.items())
    ])
    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
