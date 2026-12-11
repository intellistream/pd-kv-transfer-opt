"""Join client and native TP1 evidence for the independent RDMA overhead run."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics


BLOCK_TOKENS = 128
TOKEN_BYTES = 147456
REQUEST = re.compile(r"(rdma-overhead-20261211-B3-pair[0-7]-\d+-42-(?:warmup|measured)-\d+)")


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid evidence line in {path}") from error


def duration(left, right):
    if not left or not right or left.get("clock_domain") != right.get("clock_domain"):
        return None
    delta = right["timestamp_monotonic_ns"] - left["timestamp_monotonic_ns"]
    return delta / 1e6 if delta >= 0 else None


def percentile(values, q):
    values = sorted(x for x in values if x is not None and math.isfinite(x))
    if not values:
        return None
    pos = (len(values)-1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi]-values[lo]) * (pos-lo)


def distribution(values):
    values = [x for x in values if x is not None and math.isfinite(x)]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "p50": percentile(values, .5), "stddev": statistics.stdev(values) if len(values) > 1 else None}


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def first(events, name):
    rows = events.get(name, ())
    return min(rows, key=lambda e: e["timestamp_monotonic_ns"], default=None)


def unique_spans(events, name):
    batches = {}
    for event in events.get(name, ()):
        value = event.get("device_duration_ms")
        if value is not None:
            batches[(event.get("rank_id"), event.get("batch_id"))] = value
    return sum(batches.values()) if batches else None


def clipped_union(spans, lo, hi):
    result = []
    for a, b in sorted((max(a, lo), min(b, hi)) for a, b in spans):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return sum(b-a for a, b in result)


def request_row(sent, finished, events):
    def client_ms(key):
        stamp = finished.get(key)
        return (stamp-finished["request_start_ns"]) / 1e6 if stamp is not None else None

    ttft, e2e = client_ms("first_token_ns"), client_ms("last_token_ns")
    count = finished["output_count"]
    starts = {e["transfer_id"]: e for e in events.get("transfer_api_enter", ())}
    transfers, spans = [], []
    for end in events.get("transfer_api_return", ()):
        if not isinstance(end.get("status"), int) or end["status"] < 0:
            continue
        start = starts.get(end["transfer_id"])
        elapsed = duration(start, end)
        if elapsed is not None:
            spans.append((start["timestamp_monotonic_ns"], end["timestamp_monotonic_ns"]))
        transfers.append((start, end, elapsed))
    payload = sum(end.get("transfer_bytes") or 0 for _, end, _ in transfers)
    rdma_first = min((s for s, _, _ in transfers if s),
                     key=lambda e: e["timestamp_monotonic_ns"], default=None)
    rdma_last = max((e for _, e, _ in transfers),
                    key=lambda e: e["timestamp_monotonic_ns"], default=None)
    window = duration(rdma_first, rdma_last)
    queue = duration(first(events, "transfer_queue_enter"), rdma_first)
    wait_start, ready = first(events, "decode_wait_remote_kv_start"), first(events, "decode_kv_ready")
    remote_wait = duration(wait_start, ready)
    exposed = None
    if spans and wait_start and ready and wait_start.get("clock_domain") == ready.get("clock_domain") == rdma_first.get("clock_domain"):
        exposed = clipped_union(spans, wait_start["timestamp_monotonic_ns"], ready["timestamp_monotonic_ns"]) / 1e6
        if ttft is not None and exposed > ttft:
            exposed = None  # Inconsistent clocks or correlation; do not infer a speedup.
    # Snapshot contains full, ready CPU-cache blocks beyond the HBM prefix.
    # Map only when the RDMA payload and destination block count agree.
    p_lookup, d_lookup = first(events, "prefill_block_lookup"), first(events, "decode_block_lookup")
    potential = None
    examined_chunks = ready_chunks = None
    snapshots = [e for e in events.get("dram_remote_only_lookup", ())
                 if e.get("dram_chunk_snapshot") and wait_start and
                 e["timestamp_monotonic_ns"] <= wait_start["timestamp_monotonic_ns"]]
    if snapshots and transfers:
        snap_event = max(snapshots, key=lambda e: e["timestamp_monotonic_ns"])
        snap = snap_event["dram_chunk_snapshot"]
        examined_chunks = max(0, snap["end_chunk"] - snap["first_chunk"])
        ready_chunks = len(set(snap["ready_chunk_indices"]))
        hbm = snap_event["hbm_computed_tokens"]
        blocks = sum(sum(len(group) for group in (end.get("decode_block_ids") or []))
                     for _, end, _ in transfers)
        if (d_lookup and not d_lookup.get("resident_beyond_contiguous_hit") and
                d_lookup.get("cache_hit_tokens") == hbm and
                snap["tokens_per_chunk"] == BLOCK_TOKENS and hbm % BLOCK_TOKENS == 0 and
                payload == blocks * BLOCK_TOKENS * TOKEN_BYTES):
            first_index = hbm // BLOCK_TOKENS
            potential = sum(first_index <= index < first_index + blocks
                            for index in set(snap["ready_chunk_indices"])) * BLOCK_TOKENS * TOKEN_BYTES
    p_queue = duration(first(events, "prefill_queue_enter"), first(events, "prefill_scheduled"))
    p_restore = [e.get("remote_cache_tokens") for e in events.get("prefill_wait_remote_kv_start", ())]
    return {"request_id": sent["request_id"], "source_id": sent["source_id"],
            "session_id": sent["session_id"], "pair": sent["pair"], "phase": sent["phase"],
            "status": finished["status"], "result_phase": finished.get("result_phase"),
            "input_tokens": sent["input_tokens"], "output_tokens": count,
            "response_finished_ns": finished["monotonic_ns"], "ttft_ms": ttft, "e2e_ms": e2e,
            "tpot_ms": (e2e-ttft)/(count-1) if e2e is not None and ttft is not None and count > 1 else None,
            "prefill_queue_ms": p_queue, "prefill_forward_device_ms": unique_spans(events, "prefill_forward_device_span"),
            "decode_forward_device_ms": unique_spans(events, "decode_forward_device_span"),
            "rdma_wait_ms": remote_wait, "rdma_enqueue_to_api_ms": queue,
            "rdma_api_window_ms": window, "rdma_api_exposed_ms": exposed,
            "rdma_bytes": payload if transfers else None,
            "rdma_gbps": payload*8/1e6/window if window and window > 0 else None,
            "rdma_exposed_ttft_ratio": exposed/ttft if exposed is not None and ttft else None,
            "p_hbm_hit_tokens": p_lookup.get("cache_hit_tokens") if p_lookup else None,
            "d_hbm_hit_tokens": d_lookup.get("cache_hit_tokens") if d_lookup else None,
            "d_hbm_resident_beyond_prefix_blocks": len(d_lookup.get("resident_beyond_contiguous_hit") or []) if d_lookup else None,
            "d_hbm_evicted_and_missing_blocks": len(d_lookup.get("evicted_and_missing") or []) if d_lookup else None,
            "p_dram_restored_tokens": (sum(x for x in p_restore if x is not None) if p_lookup else None),
            "d_dram_available_rdma_bytes": potential,
            "d_dram_examined_full_chunks": examined_chunks, "d_dram_ready_full_chunks": ready_chunks,
            "ttft_if_rdma_1_5x_ms": ttft-exposed*(1-1/1.5) if ttft is not None and exposed is not None else None,
            "ttft_if_rdma_2x_ms": ttft-exposed*.5 if ttft is not None and exposed is not None else None,
            "e2e_if_rdma_1_5x_ms": e2e-exposed*(1-1/1.5) if e2e is not None and exposed is not None else None,
            "e2e_if_rdma_2x_ms": e2e-exposed*.5 if e2e is not None and exposed is not None else None}


def load_events(root):
    by_request = defaultdict(lambda: defaultdict(list))
    all_events = []
    wanted = {"prefill_block_lookup", "decode_block_lookup", "prefill_queue_enter", "prefill_scheduled",
              "prefill_forward_device_span", "decode_forward_device_span", "decode_wait_remote_kv_start",
              "decode_kv_ready", "transfer_queue_enter", "transfer_api_enter", "transfer_api_return",
              "dram_remote_only_lookup", "kv_load_selected", "dram_job_planned", "dram_dma_submitted",
              "dram_dma_complete", "dram_capacity", "dram_pool_sample", "dram_blocks_evicted",
              "prefill_wait_remote_kv_start", "prefill_pool_sample", "decode_pool_sample"}
    aggregate_events = {"dram_job_planned", "dram_dma_submitted", "dram_dma_complete", "dram_capacity",
                        "dram_pool_sample", "dram_blocks_evicted", "prefill_pool_sample", "decode_pool_sample"}
    fields = {"event_type", "engine_id", "request_id", "timestamp_monotonic_ns", "timestamp_wall_ns",
              "clock_domain", "rank_id", "batch_id", "device_duration_ms", "transfer_id", "status",
              "transfer_bytes", "decode_block_ids", "hbm_computed_tokens", "dram_chunk_snapshot",
              "cache_hit_tokens", "remote_cache_tokens", "job_id", "direction", "duration_ms",
              "resident_beyond_contiguous_hit", "evicted_and_missing",
              "capacity_blocks", "occupied_blocks", "active_blocks", "idle_valid_blocks", "free_blocks",
              "evictable_blocks", "blocks", "capacity_bytes"}
    for node, prefix in (("112", "P"), ("180", "D")):
        for i in range(8):
            for path in (root / "nodes-r2" / node / f"{prefix}{i}" / "trace").glob("*.jsonl"):
                for event in records(path):
                    kind = event.get("event_type")
                    if kind in ("prefill_pool_delta", "decode_pool_delta"):
                        evictions = sum(1 for op, physical, logical, *details in event.get("changes", ())
                                        if op == "evict" and details and details[-1] == "capacity")
                        if evictions:
                            all_events.append({"event_type": kind, "engine_id": event.get("engine_id"),
                                               "timestamp_wall_ns": event.get("timestamp_wall_ns"),
                                               "blocks": evictions})
                        continue
                    if kind not in wanted:
                        continue
                    match = REQUEST.search(str(event.get("request_id") or ""))
                    if not match and kind not in aggregate_events:
                        continue
                    event = {k: v for k, v in event.items() if k in fields}
                    if kind in aggregate_events:
                        all_events.append(event)
                    if match:
                        by_request[match.group(1)][kind].append(event)
    return by_request, all_events


def tasks(events, requests):
    plans, submits = {}, {}
    for event in events:
        key = (event.get("engine_id"), event.get("job_id"))
        if event.get("event_type") == "dram_job_planned":
            plans[key] = event
        elif event.get("event_type") == "dram_dma_submitted":
            submits[key] = event
    rows = []
    for event in events:
        if event.get("event_type") != "dram_dma_complete":
            continue
        key = (event.get("engine_id"), event.get("job_id"))
        plan, start = plans.get(key), submits.get(key)
        match = REQUEST.search(str(plan.get("request_id") or "")) if plan else None
        ident = match.group(1) if match else None
        request = requests.get(ident, {})
        rows.append({"engine": key[0], "request_id": ident, "phase": request.get("phase"),
                     "kind": event.get("direction"), "bytes": event.get("transfer_bytes"),
                     "device_ms": event.get("duration_ms"), "enqueue_to_submit_ms": duration(plan, start),
                     "wall_submit_ns": start.get("timestamp_wall_ns") if start else None,
                     "wall_complete_ns": event.get("timestamp_wall_ns")})
    return rows


def network(root):
    result = []
    for node, side in (("112", "P"), ("180", "D")):
        calibration = []
        for phase in ("before", "after"):
            clock_path = root / f"clock-{node}-{phase}.jsonl"
            if clock_path.exists() and clock_path.stat().st_size:
                calibration.append(min(records(clock_path), key=lambda row: row["roundtrip_ns"]))
        lower = min((r["offset_lower_ns"] for r in calibration), default=0)
        upper = max((r["offset_upper_ns"] for r in calibration), default=0)
        offset = (lower + upper) // 2
        path = root / "nodes-r2" / node / "ports.jsonl"
        previous = {}
        if not path.exists():
            continue
        for sample in records(path):
            tx, rx, available = 0., 0., 0
            for port in sample["ports"]:
                counters = port.get("counters", {})
                stamp = (port["wall_start_ns"] + port["wall_end_ns"]) // 2
                old = previous.get(port["port"])
                previous[port["port"]] = (stamp, counters)
                if not old or stamp <= old[0] or not all(k in counters and k in old[1] for k in
                                                           ("mac_tx_total_oct_num", "mac_rx_total_oct_num")):
                    continue
                dt = (stamp-old[0])/1e9
                a = counters["mac_tx_total_oct_num"]-old[1]["mac_tx_total_oct_num"]
                b = counters["mac_rx_total_oct_num"]-old[1]["mac_rx_total_oct_num"]
                if a >= 0 and b >= 0:
                    tx += a*8/dt/1e9
                    rx += b*8/dt/1e9
                    available += 1
            result.append({"side": side, "wall_ns": sample["wall_ns"] - offset,
                           "clock_uncertainty_ms": (upper - lower) / 2e6 if calibration else None,
                           "ports_observed": available,
                           "tx_gbps": tx if available == 8 else None, "rx_gbps": rx if available == 8 else None})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", default="analysis-rdma")
    args = parser.parse_args()
    root = args.root
    client = list(records(root / "replay/B3/client.jsonl"))
    planned = next(e for e in client if e["event"] == "planned")
    if not any(e["event"] == "drain_finished" for e in client):
        raise RuntimeError("formal replay has not finished draining")
    sent = {e["request_id"]: e for e in client if e["event"] == "sent"}
    final = {e["request_id"]: e for e in client if e["event"] == "finished"}
    if sent.keys() != final.keys():
        raise ValueError("missing completion or cancellation receipts")
    traces, raw_events = load_events(root)
    rows = [request_row(item, final[ident], traces[ident]) for ident, item in sent.items()]
    valid = [r for r in rows if r["phase"] == "measured" and r["status"] == "complete"]
    beginning = planned["formal_start_monotonic_ns"]
    finish = max((r["response_finished_ns"] for r in valid), default=None)
    elapsed = (finish-beginning)/1e9 if finish else None
    tokens = sum(r["output_tokens"] for r in valid)
    fields = ("ttft_ms", "tpot_ms", "e2e_ms", "prefill_queue_ms", "prefill_forward_device_ms",
              "rdma_wait_ms", "rdma_enqueue_to_api_ms", "rdma_api_window_ms", "rdma_api_exposed_ms",
              "rdma_gbps", "rdma_exposed_ttft_ratio", "p_hbm_hit_tokens", "d_hbm_hit_tokens",
              "p_dram_restored_tokens", "rdma_bytes", "d_dram_available_rdma_bytes",
              "ttft_if_rdma_1_5x_ms", "ttft_if_rdma_2x_ms", "e2e_if_rdma_1_5x_ms", "e2e_if_rdma_2x_ms")
    stats = {field: distribution([r[field] for r in valid]) for field in fields}
    total_rdma = sum(r["rdma_bytes"] for r in valid if r["rdma_bytes"] is not None)
    mapped = [r for r in valid if r["d_dram_available_rdma_bytes"] is not None]
    matched_rdma = sum(r["rdma_bytes"] for r in mapped)
    local_bytes = sum(r["d_dram_available_rdma_bytes"] for r in mapped)
    unchecked = sum(max(0, r["rdma_bytes"] - r["d_dram_examined_full_chunks"] * BLOCK_TOKENS * TOKEN_BYTES)
                    for r in mapped)
    lookup_rows = [r for r in valid if r["d_dram_examined_full_chunks"] is not None]
    checked = sum(r["d_dram_examined_full_chunks"] for r in lookup_rows)
    hits = sum(r["d_dram_ready_full_chunks"] for r in lookup_rows)
    cache_hit = {}
    for side in ("p", "d"):
        observed = [r for r in valid if r[f"{side}_hbm_hit_tokens"] is not None]
        denominator = sum(r["input_tokens"] for r in observed)
        cache_hit[side] = {"requests": len(observed), "input_tokens": denominator,
                           "hbm_hit_tokens": sum(r[f"{side}_hbm_hit_tokens"] for r in observed),
                           "hbm_hit_fraction": sum(r[f"{side}_hbm_hit_tokens"] for r in observed) / denominator
                           if denominator else None}
    summary = {"formal_submitted": sum(r["phase"] == "measured" for r in rows),
               "formal_completed": len(valid),
               "formal_failed": sum(r["phase"] == "measured" and r["status"] == "failed" for r in rows),
               "formal_unfinished": sum(r["phase"] == "measured" and r["status"] == "unfinished" for r in rows),
               "output_tokens": tokens, "elapsed_including_drain_s": elapsed,
               "output_tokens_per_s_including_drain": tokens/elapsed if elapsed else None,
               "rdma_bytes": total_rdma, "mapped_rdma_bytes": matched_rdma,
               "potential_dram_ready_bytes": local_bytes,
               "potential_dram_ready_ratio_of_mapped_rdma": local_bytes/matched_rdma if matched_rdma else None,
               "unchecked_rdma_bytes_upper": unchecked,
               "unchecked_ratio_of_mapped_rdma": unchecked/matched_rdma if matched_rdma else None,
               "d_dram_ready_chunk_lookups": hits, "d_dram_checked_chunk_lookups": checked,
               "d_dram_ready_fraction_of_checked_chunks": hits/checked if checked else None,
               "hbm_token_hits": cache_hit,
               "d_requests_with_resident_beyond_prefix": sum(bool(r["d_hbm_resident_beyond_prefix_blocks"]) for r in valid),
               "d_requests_with_evicted_missing_blocks": sum(bool(r["d_hbm_evicted_and_missing_blocks"]) for r in valid),
               "formal_start_wall_ns": next(e["wall_ns"] for e in client if e["event"] == "formal_started"),
               "metrics": stats, "notes": [
                   "RDMA API time is observed host-side execution; exposed time is its intersection with decode's remote-KV wait.",
                   "Potential DRAM bytes include only checked full ready chunks with validated logical-to-transfer bounds; unchecked bytes are a conservative upper bound for omitted tails.",
                   "The 1.5x/2x TTFT and E2E estimates hold other intervals and queues fixed; they are not measured speedups."]}
    out = root / args.output
    out.mkdir(exist_ok=False)
    write_csv(out / "requests.csv", rows)
    task_rows = tasks(raw_events, sent)
    write_csv(out / "dma_tasks.csv", task_rows)
    write_csv(out / "network.csv", network(root))
    cache_rows = [{"engine": e.get("engine_id"), "event_type": e.get("event_type"),
                   "wall_ns": e.get("timestamp_wall_ns"),
                   "capacity_blocks": e.get("capacity_blocks"),
                   "occupied_blocks": e.get("occupied_blocks"),
                   "active_blocks": e.get("active_blocks"), "idle_valid_blocks": e.get("idle_valid_blocks"),
                   "evictable_blocks": e.get("evictable_blocks"),
                   "free_blocks": e.get("free_blocks"), "blocks": e.get("blocks"),
                   "capacity_bytes": e.get("capacity_bytes")}
                  for e in raw_events if e.get("event_type") in
                  {"dram_capacity", "dram_pool_sample", "dram_blocks_evicted", "prefill_pool_sample", "decode_pool_sample",
                   "prefill_pool_delta", "decode_pool_delta"}]
    write_csv(out / "cache_samples.csv", cache_rows)
    summary["d_h2d_completed_tasks"] = sum(t["kind"] == "H2D" and str(t["engine"]).startswith("D") for t in task_rows)
    summary["d_d2h_completed_tasks"] = sum(t["kind"] == "D2H" and str(t["engine"]).startswith("D") for t in task_rows)
    summary["d_h2d_planned_tasks"] = sum(
        e.get("event_type") == "dram_job_planned" and e.get("direction") == "H2D"
        and str(e.get("engine_id")).startswith("D") for e in raw_events
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "metrics"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
