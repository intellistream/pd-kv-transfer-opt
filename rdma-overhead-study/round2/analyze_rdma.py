"""Join client and native TP1 evidence for the independent RDMA overhead run."""

import argparse
from bisect import bisect_right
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
            "p50": percentile(values, .5), "p95": percentile(values, .95),
            "p99": percentile(values, .99), "stddev": statistics.stdev(values) if len(values) > 1 else None}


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


def request_row(sent, finished, events, identity=None, noncapacity=None, previous_hashes=None):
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
    historical_bytes = new_bytes = capacity_retransmit_bytes = mapped_bytes = cold_bytes = None
    history = sent.get("generated_context_lcp_tokens")
    pmeta = first(events, "prefill_kv_metadata_ready")
    if identity is not None and pmeta and p_lookup and d_lookup:
        block_bytes = BLOCK_TOKENS * TOKEN_BYTES
        positions = {value: i for i, value in enumerate(p_lookup.get("logical_hashes") or ())}
        d_hashes = d_lookup.get("logical_hashes") or ()
        evicted = {i for i in (d_lookup.get("evicted_and_missing") or ())
                   if i < len(d_hashes) and d_hashes[i] not in noncapacity.get("D" + sent["pair"][-1], set())}
        pool = identity.get("P" + sent["pair"][-1], {})
        mapped_bytes = 0
        initial = sent.get("rounds_index") == 0
        can_classify = initial or (history is not None and previous_hashes is not None)
        historical_bytes = new_bytes = capacity_retransmit_bytes = cold_bytes = 0 if can_classify else None
        for _, end, _ in transfers:
            groups = end.get("prefill_block_ids") or []
            if len(groups) != 1 or end.get("transfer_bytes") != len(groups[0]) * block_bytes:
                continue
            for physical in groups[0]:
                versions = pool.get(physical, ())
                index = bisect_right(versions, (pmeta["timestamp_monotonic_ns"], "z")) - 1
                if index < 0:
                    continue
                logical = versions[index][1][:-8]
                position = positions.get(logical)
                if position is None or position >= len(d_hashes) or d_hashes[position] != logical:
                    continue
                mapped_bytes += block_bytes
                if can_classify:
                    if initial:
                        cold_bytes += block_bytes
                    elif logical in previous_hashes or (position + 1) * BLOCK_TOKENS <= history:
                        historical_bytes += block_bytes
                        if position in evicted:
                            capacity_retransmit_bytes += block_bytes
                    elif position * BLOCK_TOKENS >= history:
                        new_bytes += block_bytes
    arrival = first(events, "proxy_request_arrival")
    p_send = first(events, "prefill_request_send")
    p_response = first(events, "prefill_response_received")
    d_send = first(events, "decode_request_send")
    first_forwarded = first(events, "proxy_first_token_forwarded")
    proxy_total = duration(arrival, first_forwarded)
    outside_proxy = (ttft - proxy_total if ttft is not None and proxy_total is not None
                     and ttft >= proxy_total else None)
    return {"request_id": sent["request_id"], "source_id": sent["source_id"],
            "session_id": sent["session_id"], "pair": sent["pair"], "phase": sent["phase"],
            "status": finished["status"], "result_phase": finished.get("result_phase"),
            "input_tokens": sent["input_tokens"], "output_tokens": count,
            "response_finished_ns": finished["monotonic_ns"], "ttft_ms": ttft, "e2e_ms": e2e,
            "tpot_ms": (e2e-ttft)/(count-1) if e2e is not None and ttft is not None and count > 1 else None,
            "prefill_queue_ms": p_queue, "prefill_forward_device_ms": unique_spans(events, "prefill_forward_device_span"),
            "prefill_scheduled_tokens": sum(e.get("scheduled_tokens") or 0 for e in events.get("prefill_scheduled", ()))
                                       if events.get("prefill_scheduled") else None,
            "prefill_remote_restore_wait_ms": duration(first(events, "prefill_wait_remote_kv_start"),
                                                        first(events, "prefill_kv_ready")),
            "prefill_queue_to_restore_wait_ms": duration(first(events, "prefill_queue_enter"),
                                                           first(events, "prefill_wait_remote_kv_start")),
            "prefill_restore_ready_to_first_schedule_ms": duration(first(events, "prefill_kv_ready"),
                                                                    first(events, "prefill_scheduled")),
            "decode_queue_to_first_schedule_ms": duration(first(events, "decode_queue_enter"),
                                                            first(events, "decode_scheduled")),
            "decode_queue_to_remote_wait_ms": duration(first(events, "decode_queue_enter"),
                                                        first(events, "decode_wait_remote_kv_start")),
            "decode_ready_to_first_schedule_ms": duration(first(events, "decode_kv_ready"),
                                                            first(events, "decode_scheduled")),
            "proxy_before_prefill_ms": duration(arrival, p_send),
            "proxy_prefill_turnaround_ms": duration(p_send, p_response),
            "proxy_between_stages_ms": duration(p_response, d_send),
            "proxy_decode_to_first_token_ms": duration(d_send, first_forwarded),
            "proxy_arrival_to_first_token_ms": proxy_total, "client_outside_proxy_ms": outside_proxy,
            "decode_forward_device_ms": unique_spans(events, "decode_forward_device_span"),
            "rdma_wait_ms": remote_wait, "rdma_enqueue_to_api_ms": queue,
            "rdma_api_window_ms": window, "rdma_api_exposed_ms": exposed,
            "rdma_bytes": payload if transfers else None,
            "rdma_position_mapped_bytes": mapped_bytes,
            "rdma_same_session_history_bytes": historical_bytes,
            "rdma_new_to_session_bytes": new_bytes,
            "rdma_initial_session_bytes": cold_bytes,
            "rdma_history_previously_capacity_evicted_missing_bytes": capacity_retransmit_bytes,
            "rdma_gbps": payload*8/1e6/window if window and window > 0 else None,
            "rdma_exposed_ttft_ratio": exposed/ttft if exposed is not None and ttft else None,
            "p_hbm_hit_tokens": p_lookup.get("cache_hit_tokens") if p_lookup else None,
            "p_hbm_evicted_and_missing_blocks": len(p_lookup.get("evicted_and_missing") or []) if p_lookup else None,
            "d_hbm_hit_tokens": d_lookup.get("cache_hit_tokens") if d_lookup else None,
            "d_hbm_resident_beyond_prefix_blocks": len(d_lookup.get("resident_beyond_contiguous_hit") or []) if d_lookup else None,
            "d_hbm_evicted_and_missing_blocks": len(d_lookup.get("evicted_and_missing") or []) if d_lookup else None,
            "p_dram_restored_tokens": (sum(x for x in p_restore if x is not None) if p_lookup else None),
            "p_dram_first_restored_tokens": (next((x for x in p_restore if x is not None), 0) if p_lookup else None),
            "d_dram_available_rdma_bytes": potential,
            "d_dram_examined_full_chunks": examined_chunks, "d_dram_ready_full_chunks": ready_chunks,
            "ttft_if_rdma_1_5x_ms": ttft-exposed*(1-1/1.5) if ttft is not None and exposed is not None else None,
            "ttft_if_rdma_2x_ms": ttft-exposed*.5 if ttft is not None and exposed is not None else None,
            "e2e_if_rdma_1_5x_ms": e2e-exposed*(1-1/1.5) if e2e is not None and exposed is not None else None,
            "ttft_if_rdma_1_53x_ms": ttft-exposed*(1-1/1.53) if ttft is not None and exposed is not None else None,
            "ttft_if_rdma_1_63x_ms": ttft-exposed*(1-1/1.63) if ttft is not None and exposed is not None else None,
            "e2e_if_rdma_1_53x_ms": e2e-exposed*(1-1/1.53) if e2e is not None and exposed is not None else None,
            "e2e_if_rdma_1_63x_ms": e2e-exposed*(1-1/1.63) if e2e is not None and exposed is not None else None,
            "e2e_if_rdma_2x_ms": e2e-exposed*.5 if e2e is not None and exposed is not None else None}


def load_events(root):
    by_request = defaultdict(lambda: defaultdict(list))
    all_events = []
    identity = defaultdict(lambda: defaultdict(list))
    noncapacity = defaultdict(set)
    wanted = {"prefill_block_lookup", "decode_block_lookup", "prefill_queue_enter", "prefill_scheduled",
              "prefill_forward_device_span", "decode_forward_device_span", "decode_wait_remote_kv_start",
              "decode_kv_ready", "transfer_queue_enter", "transfer_api_enter", "transfer_api_return",
              "dram_remote_only_lookup", "kv_load_selected", "dram_job_planned", "dram_dma_submitted",
              "h2d_dim_exchange_issued",
              "dram_dma_complete", "dram_capacity", "dram_pool_sample", "dram_blocks_evicted",
              "prefill_wait_remote_kv_start", "prefill_pool_sample", "decode_pool_sample",
              "prefill_kv_ready", "decode_queue_enter", "decode_scheduled",
              "prefill_kv_metadata_ready", "proxy_request_arrival", "prefill_request_send", "prefill_response_received",
              "decode_request_send", "proxy_first_token_forwarded"}
    aggregate_events = {"dram_job_planned", "dram_dma_submitted", "dram_dma_complete", "dram_capacity",
                        "h2d_dim_exchange_issued",
                        "dram_pool_sample", "dram_blocks_evicted", "prefill_pool_sample", "decode_pool_sample"}
    fields = {"event_type", "engine_id", "request_id", "timestamp_monotonic_ns", "timestamp_wall_ns",
              "clock_domain", "rank_id", "batch_id", "device_duration_ms", "transfer_id", "status",
              "transfer_bytes", "decode_block_ids", "prefill_block_ids", "logical_hashes",
              "hbm_computed_tokens", "dram_chunk_snapshot",
              "cache_hit_tokens", "remote_cache_tokens", "scheduled_tokens", "job_id", "direction", "duration_ms",
              "h2d_begin_ns", "h2d_api_ms", "h2d_backend", "h2d_pack_ms",
              "resident_beyond_contiguous_hit", "evicted_and_missing",
              "capacity_blocks", "occupied_blocks", "active_blocks", "idle_valid_blocks", "free_blocks",
              "evictable_blocks", "blocks", "capacity_bytes"}
    for node, prefix in (("112", "P"), ("180", "D"), ("112", "pair")):
        for i in range(8):
            for path in (root / "nodes-r2" / node / f"{prefix}{i}" / "trace").glob("*.jsonl"):
                for event in records(path):
                    kind = event.get("event_type")
                    if kind in ("prefill_pool_delta", "decode_pool_delta"):
                        engine = event.get("engine_id")
                        for operation, physical, logical, *details in event.get("changes", ()):
                            if prefix == "P" and operation == "store":
                                identity[engine][physical].append((event["timestamp_monotonic_ns"], logical))
                            elif prefix == "D" and operation == "evict" and details == [True, "other"]:
                                noncapacity[engine].add(logical[:-8])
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
    for engine in identity.values():
        for versions in engine.values():
            versions.sort()
    return by_request, all_events, identity, noncapacity


def tasks(events, requests):
    plans, submits, api = {}, {}, {}
    for event in events:
        key = (event.get("engine_id"), event.get("job_id"))
        if event.get("event_type") == "dram_job_planned":
            plans[key] = event
        elif event.get("event_type") == "dram_dma_submitted":
            submits[key] = event
        elif event.get("event_type") == "h2d_dim_exchange_issued":
            api[key] = event
    rows = []
    for event in events:
        if event.get("event_type") != "dram_dma_complete":
            continue
        key = (event.get("engine_id"), event.get("job_id"))
        plan, start = plans.get(key), submits.get(key)
        issued = api.get(key, {})
        match = REQUEST.search(str(plan.get("request_id") or "")) if plan else None
        ident = match.group(1) if match else None
        request = requests.get(ident, {})
        rows.append({"engine": key[0], "request_id": ident, "phase": request.get("phase"),
                     "kind": event.get("direction"), "bytes": event.get("transfer_bytes"),
                     "device_ms": event.get("duration_ms"), "enqueue_to_submit_ms": duration(plan, start),
                     "submit_to_observed_completion_ms": duration(start, event),
                     "h2d_api_ms": issued.get("h2d_api_ms"),
                     "h2d_backend": start.get("h2d_backend") if start else None,
                     "h2d_pack_ms": start.get("h2d_pack_ms") if start else None,
                     "h2d_begin_to_observed_completion_ms":
                         ((event["timestamp_monotonic_ns"] - start["h2d_begin_ns"]) / 1e6
                          if start and start.get("h2d_begin_ns") is not None
                          and start.get("clock_domain") == event.get("clock_domain")
                          and event["timestamp_monotonic_ns"] >= start["h2d_begin_ns"] else None),
                     "wall_submit_ns": start.get("timestamp_wall_ns") if start else None,
                     "wall_complete_ns": event.get("timestamp_wall_ns")})
    return rows


def clock_offset(root, node):
    calibrations = []
    for phase in ("before", "after"):
        path = root / f"clock-{node}-{phase}.jsonl"
        if path.exists() and path.stat().st_size:
            calibrations.append(min(records(path), key=lambda row: row["roundtrip_ns"]))
    if not calibrations:
        return None
    lower = min(row["offset_lower_ns"] for row in calibrations)
    upper = max(row["offset_upper_ns"] for row in calibrations)
    return (lower + upper) // 2


def network(root):
    result = []
    per_port = []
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
                    row = {"side": side, "physical_port": port["port"],
                           "wall_ns": stamp - offset,
                           "clock_uncertainty_ms": (upper - lower) / 2e6 if calibration else None,
                           "tx_gbps": a * 8 / dt / 1e9, "rx_gbps": b * 8 / dt / 1e9}
                    for counter in ("mac_rx_pfc_pkt_num", "mac_tx_pfc_pkt_num",
                                    "roce_tx_cnp_pkt_num", "roce_new_pkt_rty_num"):
                        if counter in counters and counter in old[1]:
                            delta = counters[counter] - old[1][counter]
                            row[counter + "_per_s"] = delta / dt if delta >= 0 else None
                    per_port.append(row)
                    tx += a*8/dt/1e9
                    rx += b*8/dt/1e9
                    available += 1
            result.append({"side": side, "wall_ns": sample["wall_ns"] - offset,
                           "clock_uncertainty_ms": (upper - lower) / 2e6 if calibration else None,
                           "ports_observed": available,
                           "tx_gbps": tx if available == 8 else None, "rx_gbps": rx if available == 8 else None})
    return result, per_port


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
    traces, raw_events, identity, noncapacity = load_events(root)
    seen_by_session = defaultdict(set)
    rows = []
    for ident, item in sorted(sent.items(), key=lambda pair: pair[1]["monotonic_ns"]):
        previous_hashes = seen_by_session[item["session_id"]]
        rows.append(request_row(item, final[ident], traces[ident], identity, noncapacity, previous_hashes))
        lookup = first(traces[ident], "decode_block_lookup")
        if final[ident]["status"] == "complete" and lookup:
            previous_hashes.update(lookup.get("logical_hashes") or ())
    valid = [r for r in rows if r["phase"] == "measured" and r["status"] == "complete"]
    formal_rows = [r for r in rows if r["phase"] == "measured"]
    beginning = planned["formal_start_monotonic_ns"]
    finish = max((r["response_finished_ns"] for r in formal_rows), default=None)
    elapsed = (finish-beginning)/1e9 if finish else None
    tokens = sum(r["output_tokens"] for r in valid)
    all_observed_tokens = sum(r["output_tokens"] for r in formal_rows)
    fields = ("input_tokens", "output_tokens", "ttft_ms", "tpot_ms", "e2e_ms", "prefill_queue_ms", "prefill_forward_device_ms",
              "prefill_scheduled_tokens",
              "prefill_remote_restore_wait_ms", "decode_queue_to_first_schedule_ms",
              "prefill_queue_to_restore_wait_ms", "prefill_restore_ready_to_first_schedule_ms",
              "decode_queue_to_remote_wait_ms",
              "decode_ready_to_first_schedule_ms",
              "proxy_before_prefill_ms", "proxy_prefill_turnaround_ms", "proxy_between_stages_ms",
              "proxy_decode_to_first_token_ms", "proxy_arrival_to_first_token_ms", "client_outside_proxy_ms",
              "rdma_wait_ms", "rdma_enqueue_to_api_ms", "rdma_api_window_ms", "rdma_api_exposed_ms",
              "rdma_gbps", "rdma_exposed_ttft_ratio", "p_hbm_hit_tokens", "d_hbm_hit_tokens",
              "p_dram_restored_tokens", "p_dram_first_restored_tokens", "rdma_bytes", "d_dram_available_rdma_bytes",
              "rdma_position_mapped_bytes", "rdma_same_session_history_bytes", "rdma_new_to_session_bytes",
              "rdma_initial_session_bytes",
              "rdma_history_previously_capacity_evicted_missing_bytes",
              "ttft_if_rdma_1_53x_ms", "ttft_if_rdma_1_63x_ms",
              "e2e_if_rdma_1_53x_ms", "e2e_if_rdma_1_63x_ms",
              "ttft_if_rdma_1_5x_ms", "ttft_if_rdma_2x_ms", "e2e_if_rdma_1_5x_ms", "e2e_if_rdma_2x_ms")
    stats = {field: distribution([r[field] for r in valid]) for field in fields}
    total_rdma = sum(r["rdma_bytes"] for r in valid if r["rdma_bytes"] is not None)
    history_bytes = sum(r["rdma_same_session_history_bytes"] or 0 for r in valid)
    new_bytes = sum(r["rdma_new_to_session_bytes"] or 0 for r in valid)
    cold_bytes = sum(r["rdma_initial_session_bytes"] or 0 for r in valid)
    position_mapped = sum(r["rdma_position_mapped_bytes"] or 0 for r in valid)
    if history_bytes + new_bytes + cold_bytes > total_rdma or position_mapped > total_rdma:
        raise ValueError("logical attribution exceeds observed RDMA bytes")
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
               "observed_output_tokens_including_partial": all_observed_tokens,
               "observed_output_tokens_per_s_including_drain": all_observed_tokens/elapsed if elapsed else None,
               "rdma_bytes": total_rdma, "mapped_rdma_bytes": matched_rdma if mapped else None,
               "logical_position_mapped_rdma_bytes": position_mapped,
               "same_session_history_rdma_bytes": history_bytes,
               "new_to_session_rdma_bytes": new_bytes,
               "initial_session_rdma_bytes": cold_bytes,
               "unclassified_rdma_bytes": total_rdma - history_bytes - new_bytes - cold_bytes,
               "history_previously_capacity_evicted_missing_rdma_bytes_lower_bound":
                   sum(r["rdma_history_previously_capacity_evicted_missing_bytes"] or 0 for r in valid),
               "potential_dram_ready_bytes": local_bytes if mapped else None,
               "potential_dram_ready_ratio_of_mapped_rdma": local_bytes/matched_rdma if matched_rdma else None,
               "unchecked_rdma_bytes_upper": unchecked if mapped else None,
               "unchecked_ratio_of_mapped_rdma": unchecked/matched_rdma if matched_rdma else None,
               "d_dram_ready_chunk_lookups": hits, "d_dram_checked_chunk_lookups": checked,
               "d_dram_ready_fraction_of_checked_chunks": hits/checked if checked else None,
               "hbm_token_hits": cache_hit,
               "d_requests_with_resident_beyond_prefix": sum(bool(r["d_hbm_resident_beyond_prefix_blocks"]) for r in valid),
               "d_requests_with_evicted_missing_blocks": sum(bool(r["d_hbm_evicted_and_missing_blocks"]) for r in valid),
               "p_requests_with_evicted_missing_blocks": sum(bool(r["p_hbm_evicted_and_missing_blocks"]) for r in valid),
               "p_evicted_missing_block_lookups": sum(r["p_hbm_evicted_and_missing_blocks"] or 0 for r in valid),
               "d_evicted_missing_block_lookups": sum(r["d_hbm_evicted_and_missing_blocks"] or 0 for r in valid),
               "formal_start_wall_ns": next(e["wall_ns"] for e in client if e["event"] == "formal_started"),
               "metrics": stats, "notes": [
                   "RDMA API time is observed host-side execution; exposed time is its intersection with decode's remote-KV wait.",
                   "Attribution covers physically mapped blocks; prior completed-session input hashes and the immediately previous generated prefix identify history. Initial-session loads and ambiguous crossing blocks are separate.",
                   "Previously capacity-evicted missing blocks exclude identities with a non-capacity eviction anywhere in the observed run, giving a conservative bound.",
                   "Potential DRAM bytes include only checked full ready chunks with validated logical-to-transfer bounds; unchecked bytes are a conservative upper bound for omitted tails.",
                   "The 1.53x/1.63x TTFT and E2E estimates hold other intervals and queues fixed; they are not measured speedups."]}
    samples = [e for e in client if e.get("event") == "client_sample"
               and planned["formal_start_monotonic_ns"] <= e["monotonic_ns"] < planned["formal_end_monotonic_ns"]]
    active_values = [e["active_sessions"] for e in samples if e.get("active_sessions") is not None]
    summary["formal_active_sessions"] = distribution(active_values) | {
        "minimum": min(active_values) if active_values else None,
        "maximum": max(active_values) if active_values else None,
    }
    summary["formal_in_flight_requests"] = distribution(
        [e["in_flight"] for e in samples if e.get("in_flight") is not None])
    summary["replacement_sessions_started"] = sum(
        e.get("event") == "session_started" and not e.get("initial", True) for e in client)
    summary["reserve_exhaustion_events_by_pair"] = dict(Counter(
        e["pair"] for e in client if e.get("event") == "reserves_exhausted"))
    sensitivity = [r for r in valid if r["ttft_ms"] is not None and r["e2e_ms"] is not None
                   and r["rdma_api_exposed_ms"] is not None]
    paired = {"requests": len(sensitivity)}
    for key in ("ttft_ms", "e2e_ms", "ttft_if_rdma_1_53x_ms", "ttft_if_rdma_1_63x_ms",
                "e2e_if_rdma_1_53x_ms", "e2e_if_rdma_1_63x_ms"):
        paired[key] = distribution([r[key] for r in sensitivity])
    summary["speedup_sensitivity_paired"] = paired
    p_coverage = [r for r in valid if r["p_hbm_hit_tokens"] is not None
                  and r["p_dram_first_restored_tokens"] is not None
                  and 0 <= r["p_hbm_hit_tokens"] <= r["input_tokens"]
                  and 0 <= r["p_dram_first_restored_tokens"] <= r["input_tokens"] - r["p_hbm_hit_tokens"]]
    p_hbm_misses = sum(r["input_tokens"] - r["p_hbm_hit_tokens"] for r in p_coverage)
    p_first_restored = sum(r["p_dram_first_restored_tokens"] for r in p_coverage)
    summary["p_dram_first_restore_coverage"] = {
        "requests": len(p_coverage), "hbm_missing_tokens": p_hbm_misses,
        "restored_tokens": p_first_restored,
        "fraction_of_hbm_missing_tokens": p_first_restored / p_hbm_misses if p_hbm_misses else None,
        "definition": "First observed P DRAM restore tokens divided by HBM-missing input tokens; excluded inconsistent or unobserved requests.",
    }
    out = root / args.output
    out.mkdir(exist_ok=False)
    write_csv(out / "requests.csv", rows)
    task_rows = tasks(raw_events, sent)
    write_csv(out / "dma_tasks.csv", task_rows)
    network_rows, port_rows = network(root)
    write_csv(out / "network.csv", network_rows)
    write_csv(out / "network_ports.csv", port_rows)
    start_wall = summary["formal_start_wall_ns"]
    end_wall = start_wall + 1800 * 1_000_000_000
    summary["network_formal_eight_port_gbps"] = {
        f"{side}_{direction}": distribution([
            row[field] for row in network_rows if row["side"] == side
            and start_wall <= row["wall_ns"] < end_wall and row[field] is not None])
        for side, direction, field in (("P", "TX", "tx_gbps"), ("D", "RX", "rx_gbps"))
    }
    offsets = {"P": clock_offset(root, "112"), "D": clock_offset(root, "180")}
    cache_rows = [{"engine": e.get("engine_id"), "event_type": e.get("event_type"),
                   "wall_ns": e.get("timestamp_wall_ns"),
                   "reference_wall_ns": (e["timestamp_wall_ns"] - offsets[str(e.get("engine_id"))[:1]]
                                         if e.get("timestamp_wall_ns") is not None
                                         and str(e.get("engine_id"))[:1] in offsets
                                         and offsets[str(e.get("engine_id"))[:1]] is not None else None),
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
    formal_start_wall = summary["formal_start_wall_ns"]
    formal_end_wall = formal_start_wall + 1800 * 1_000_000_000
    hbm_evictions = {"P": None, "D": None}
    cache_occupancy = {}
    for side, event_name in (("P", "prefill_pool_sample"), ("D", "decode_pool_sample")):
        offset = offsets[side]
        if offset is None:
            cache_occupancy[side] = distribution([])
            continue
        observed = [e for e in raw_events if e.get("event_type") == event_name
                    and e.get("timestamp_wall_ns") is not None
                    and formal_start_wall <= e["timestamp_wall_ns"] - offset < formal_end_wall]
        values = [(e.get("active_blocks", 0) + e.get("idle_valid_blocks", 0)) / e["capacity_blocks"]
                  for e in observed if e.get("capacity_blocks") and e.get("active_blocks") is not None
                  and e.get("idle_valid_blocks") is not None]
        cache_occupancy[side] = distribution(values)
        delta_type = "prefill_pool_delta" if side == "P" else "decode_pool_delta"
        hbm_evictions[side] = sum(e.get("blocks", 0) for e in raw_events
                                  if e.get("event_type") == delta_type and e.get("timestamp_wall_ns") is not None
                                  and formal_start_wall <= e["timestamp_wall_ns"] - offset < formal_end_wall)
    summary["hbm_occupancy_fraction"] = cache_occupancy
    summary["hbm_capacity_evicted_blocks_in_window"] = hbm_evictions
    p_clock = offsets["P"]
    p_dram_samples = [e for e in raw_events if e.get("event_type") == "dram_pool_sample"
                      and str(e.get("engine_id")).startswith("P") and e.get("timestamp_wall_ns") is not None
                      and p_clock is not None
                      and formal_start_wall <= e["timestamp_wall_ns"] - p_clock < formal_end_wall]
    summary["p_dram_occupancy_fraction"] = distribution([
        e["occupied_blocks"] / e["capacity_blocks"] for e in p_dram_samples
        if e.get("capacity_blocks") and e.get("occupied_blocks") is not None])
    summary["p_dram_evicted_blocks_in_window"] = (sum(
        e.get("blocks", 0) for e in raw_events if e.get("event_type") == "dram_blocks_evicted"
        and str(e.get("engine_id")).startswith("P") and e.get("timestamp_wall_ns") is not None
        and formal_start_wall <= e["timestamp_wall_ns"] - p_clock < formal_end_wall)
        if p_clock is not None else None)
    summary["p_dram_capacity_bytes_by_instance"] = {
        str(e["engine_id"]): e["capacity_bytes"] for e in raw_events
        if e.get("event_type") == "dram_capacity" and str(e.get("engine_id")).startswith("P")
        and e.get("capacity_bytes") is not None}
    p_h2d = [t for t in task_rows if t["kind"] == "H2D" and str(t["engine"]).startswith("P")
             and t["phase"] == "measured"]
    summary["p_h2d_measured"] = {
        "completed_tasks": len(p_h2d),
        "bytes": sum(t["bytes"] or 0 for t in p_h2d),
        "device_ms": distribution([t["device_ms"] for t in p_h2d]),
        "enqueue_to_submit_ms": distribution([t["enqueue_to_submit_ms"] for t in p_h2d]),
        "submit_to_observed_completion_ms": distribution([t["submit_to_observed_completion_ms"] for t in p_h2d]),
        "h2d_begin_to_observed_completion_ms": distribution([t["h2d_begin_to_observed_completion_ms"] for t in p_h2d]),
        "h2d_api_ms": distribution([t["h2d_api_ms"] for t in p_h2d]),
        "h2d_pack_ms": distribution([t["h2d_pack_ms"] for t in p_h2d]),
        "device_gbps": distribution([t["bytes"] * 8 / (t["device_ms"] * 1e6)
                                     for t in p_h2d if t["bytes"] and t["device_ms"] and t["device_ms"] > 0]),
        "observed_completion_gbps": distribution([
            t["bytes"] * 8 / (t["h2d_begin_to_observed_completion_ms"] * 1e6)
            for t in p_h2d if t["bytes"] and t["h2d_begin_to_observed_completion_ms"]
            and t["h2d_begin_to_observed_completion_ms"] > 0]),
    }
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
