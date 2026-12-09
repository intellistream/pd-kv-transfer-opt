"""Derive same-host durations and retain gaps in the EXP2-A.1 critical path."""

from collections import defaultdict


def milliseconds(left, right):
    if not left or not right or left["clock_domain"] != right["clock_domain"]:
        return None
    duration = right["timestamp_monotonic_ns"] - left["timestamp_monotonic_ns"]
    return duration / 1e6 if duration >= 0 else None


def metrics(request, events, by_rank, clock_offsets=None):
    def first(name):
        return min(events.get(name, ()), key=lambda event: event["timestamp_monotonic_ns"], default=None)

    def latest(name):
        return max(events.get(name, ()), key=lambda event: event["timestamp_monotonic_ns"], default=None)

    def interval(start, end):
        return milliseconds(first(start), first(end))

    proxy_before = interval("proxy_request_arrival", "prefill_request_send")
    proxy_between = interval("prefill_response_received", "decode_request_send")
    proxy = proxy_before + proxy_between if None not in (proxy_before, proxy_between) else None
    queue = interval("prefill_queue_enter", "prefill_scheduled")
    prefill_engine = interval("prefill_scheduled", "prefill_kv_metadata_ready")
    wait = interval("decode_wait_remote_kv_start", "decode_kv_ready")
    decode_ready = interval("decode_queue_enter", "decode_kv_ready")
    alloc = interval("decode_kv_allocation_start", "decode_kv_allocation_complete")
    queue_after_ready = interval("decode_kv_ready", "decode_scheduled")
    earliest_read = first("transfer_api_enter")
    latest_read = latest("transfer_api_return")
    transfer_window = milliseconds(earliest_read, latest_read)
    transfer_queue = milliseconds(first("transfer_queue_enter"), earliest_read)
    completion = milliseconds(latest_read, first("transfer_completion_consumed"))
    rank_skew = milliseconds(first("transfer_api_return"), latest_read)
    p_device = max(by_rank["prefill"].values()) if "prefill" in by_rank else None
    d_device = max(by_rank["decode"].values()) if "decode" in by_rank else None

    # All required rank reads must return while this request is blocked in its
    # sole Decode slot. Their envelope excludes queue and completion handling.
    wait_start = first("decode_wait_remote_kv_start")
    ready = first("decode_kv_ready")
    first_token = first("decode_token_generated")
    exposed_read = None
    if (transfer_window is not None and milliseconds(wait_start, earliest_read) is not None
            and milliseconds(latest_read, ready) is not None and milliseconds(ready, first_token) is not None
            and milliseconds(first("decode_kv_allocation_complete"), wait_start) is not None
            and first("proxy_first_token_forwarded")
            and first("proxy_first_token_forwarded").get("token_origin") == "decode"):
        exposed_read = transfer_window

    # Each rank is serial on the observed model-forward stream. To avoid
    # summing parallel ranks, use the longest per-rank sum as a lower bound.
    # Kernel-active duration itself is only available in a profiler capture.
    p_other = prefill_engine - p_device if None not in (prefill_engine, p_device) and prefill_engine >= p_device else None
    decode_service = milliseconds(first("decode_scheduled"), latest("decode_token_generated"))
    if p_other is None:
        p_device = None
    if d_device is not None and (decode_service is None or d_device > decode_service):
        d_device = None

    ready_axis_ms = None
    ready_error_ms = None
    if clock_offsets and ready:
        offset_range = clock_offsets.get(ready["clock_domain"])
        if offset_range:
            low, high = offset_range
            ready_axis_ms = (ready["timestamp_wall_ns"] - (low + high) / 2 - request["request_sent_wall_ns"]) / 1e6
            ready_error_ms = (high - low) / 2e6

    def unattributed(total, parts):
        if total is None:
            return None
        remainder = total - sum(value for value in parts if value is not None)
        return remainder if remainder >= 0 else None

    d_queue_allocation = None if None in (alloc, queue_after_ready) else alloc + queue_after_ready
    e2e_parts = (proxy, queue, p_device, exposed_read, d_queue_allocation, d_device)
    ready_parts = (proxy, queue, p_device, exposed_read, alloc)
    starts = {event["transfer_id"]: event for event in events.get("transfer_api_enter", ())}
    rank_metrics = {}
    for event in events.get("transfer_api_return", ()):
        rank = event["rank_id"]
        elapsed = milliseconds(starts.get(event["transfer_id"]), event)
        rank_metrics[f"rank_{rank}_api_ms"] = elapsed
        rank_metrics[f"rank_{rank}_payload_bytes"] = event["transfer_bytes"]
        rank_metrics[f"rank_{rank}_payload_gbps"] = event["transfer_bytes"] * 8 / (elapsed * 1e6) if elapsed else None
    successful_bytes = sum(event["transfer_bytes"] for event in events.get("transfer_api_return", ())
                           if isinstance(event.get("status"), int) and event["status"] >= 0)

    timeline = defaultdict(list)
    if clock_offsets:
        def append_span(label, start, end):
            if not start or not end:
                return
            clock = start["clock_domain"]
            if clock != end["clock_domain"] or clock not in clock_offsets:
                return
            low, high = clock_offsets[clock]
            zero = (low + high) / 2 + request["request_sent_wall_ns"]
            begin = (start["timestamp_wall_ns"] - zero) / 1e6
            duration = milliseconds(start, end)
            if duration is not None:
                timeline[label].append([begin, begin + duration, (high - low) / 2e6])

        append_span("Proxy", first("proxy_request_arrival"), first("proxy_first_token_forwarded"))
        append_span("Prefill scheduler", first("prefill_queue_enter"), first("prefill_scheduled"))
        append_span("Prefill forward envelope", first("prefill_forward_submit"), latest("prefill_forward_host_return"))
        append_span("Decode allocation", first("decode_kv_allocation_start"), first("decode_kv_allocation_complete"))
        append_span("Decode remote wait", wait_start, ready)
        append_span("Decode ready", ready, ready)
        append_span("Decode forward envelope", first("decode_forward_submit"), latest("decode_forward_host_return"))
        for event in events.get("transfer_api_return", ()):
            append_span(f"Rank {event['rank_id']} read API", starts.get(event["transfer_id"]), event)

    return {
        "proxy_ms": proxy, "prefill_queue_ms": queue, "prefill_other_ms": p_other,
        "prefill_device_forward_ms": p_device, "decode_device_forward_ms": d_device,
        "decode_alloc_ms": alloc, "decode_post_ready_queue_ms": queue_after_ready,
        "decode_alloc_and_queue_ms": d_queue_allocation, "decode_remote_wait_ms": wait,
        "decode_arrival_to_ready_ms": decode_ready, "client_to_decode_ready_ms": ready_axis_ms,
        "client_to_decode_ready_error_ms": ready_error_ms, "rank_completion_skew_ms": rank_skew,
        "transfer_queue_to_enter_ms": transfer_queue, "transfer_return_to_consumed_ms": completion,
        "aggregate_payload_gbps": successful_bytes * 8 / (transfer_window * 1e6) if transfer_window else None,
        "theoretical_kv_bytes": request["input_tokens"] * 48 * 8 * 128 * 2 * 2,
        "exposed_read_api_ms": exposed_read, "e2e_other_unattributed_ms": unattributed(request.get("e2e_ms"), e2e_parts),
        "ready_other_unattributed_ms": unattributed(ready_axis_ms, ready_parts), "timeline": timeline,
    } | rank_metrics
