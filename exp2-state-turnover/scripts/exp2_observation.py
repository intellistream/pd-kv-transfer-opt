"""Buffered EXP2-A.1 request events with explicit clock and device domains."""

import atexit
from collections import deque
import json
import os
from pathlib import Path
import re
import socket
import threading
import time


directory = os.getenv("EXP2_TRACE_DIR")
role = os.getenv("EXP2_TRACE_ROLE")
instance = os.getenv("EXP2_TRACE_INSTANCE")
config_hash = os.getenv("EXP2_TRACE_CONFIG_HASH")
physical_devices = json.loads(os.getenv("EXP2_TRACE_PHYSICAL_DEVICES", "{}"))
device_requested = os.getenv("EXP2_TRACE_DEVICE_FORWARD") == "1"
host = socket.gethostname()
enabled = bool(directory)
pair = {"P0": "pair0", "D0": "pair0", "P1": "pair1", "D1": "pair1"}.get(instance, instance)
_run_id = re.compile(r"^(?:cmpl-)?(.+)-pair[01]-\d+-\d+-(?:smoke|warmup|measured)-\d+")
_event_sequence = 0
_logs = {}
_lock = threading.Lock()
_flush_interval_ns = 1_000_000_000
_last_flush_ns = 0


def flush():
    for stream in _logs.values():
        stream.flush()


atexit.register(flush)


def emit(event_type, request_id, **data):
    if not enabled or not request_id:
        return
    global _event_sequence, _last_flush_ns
    run = _run_id.match(request_id)
    event = {
        "experiment_id": "EXP2-A.1", "run_id": run[1] if run else None,
        "config_hash": config_hash, "pair_id": pair, "request_id": request_id,
        "transfer_id": None, "dependency_ids": None, "host_id": host, "engine_id": instance,
        "instance_role": role, "rank_id": None, "logical_device_id": None,
        "physical_device_id": None, "batch_id": None, "event_type": event_type,
        "timestamp_monotonic_ns": time.monotonic_ns(), "timestamp_wall_ns": time.time_ns(),
        "clock_domain": host, "input_tokens": None, "output_tokens": None, "scheduled_tokens": None,
        "cache_hit_tokens": None, "transfer_bytes": None, "estimated_transfer_bytes": None, "status": None,
    } | data
    if event["physical_device_id"] is None and event["logical_device_id"] is not None:
        event["physical_device_id"] = physical_devices.get(str(event["logical_device_id"]))
    with _lock:
        pid = os.getpid()
        _event_sequence += 1
        event["event_id"] = f"{host}:{pid}:{_event_sequence}"
        stream = _logs.get(pid)
        if stream is None:
            stream = (Path(directory) / f"events-{pid}.jsonl").open("a", encoding="utf-8", buffering=65536)
            _logs[pid] = stream
        stream.write(json.dumps(event, separators=(",", ":")) + "\n")
        now = event["timestamp_monotonic_ns"]
        if now - _last_flush_ns >= _flush_interval_ns or event_type in (
            "prefill_kv_released", "decode_kv_released", "proxy_request_finished", "transfer_rank_done"
        ):
            stream.flush()
            _last_flush_ns = now


def phase(name, request_id, **data):
    if enabled:
        emit(f"{role}_{name}", request_id, **data)


_pending_forwards = deque()
_batch_sequence = 0
_pending_limit = 16


def collect_forwards():
    while _pending_forwards and _pending_forwards[0][1].query():
        start, end, samples = _pending_forwards.popleft()
        duration = start.elapsed_time(end)
        for request_id, fields in samples:
            phase("forward_device_span", request_id, device_duration_ms=duration, **fields)


def begin_forward(npu, scheduled, rank):
    global _batch_sequence
    if not scheduled:
        return None
    _batch_sequence += 1
    batch = f"{host}:{os.getpid()}:{_batch_sequence}"
    samples = [
        (request_id, {"scheduled_tokens": count, "rank_id": rank, "logical_device_id": rank, "batch_id": batch})
        for request_id, count in scheduled.items()
    ]
    for request_id, fields in samples:
        phase("forward_submit", request_id, **fields)
    if not device_requested:
        return None, None, samples
    if len(_pending_forwards) >= _pending_limit:
        for request_id, fields in samples:
            phase("forward_device_span", request_id, status="timing_queue_full", **fields)
        return None, None, samples
    start = npu.Event(enable_timing=True)
    end = npu.Event(enable_timing=True)
    start.record()
    return start, end, samples


def finish_forward(batch):
    if batch is None:
        return
    start, end, samples = batch
    if end is not None:
        end.record()
        _pending_forwards.append((start, end, samples))
    for request_id, fields in samples:
        phase("forward_host_return", request_id, **fields)
