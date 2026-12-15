"""Low-overhead Store and scheduler observations layered over the R3 tracer."""
from __future__ import annotations

import functools
import hashlib
import threading
import time

from vllm import exp2_observation as trace

_context = threading.local()


def _digest(value):
    return hashlib.sha256(str(value).encode("utf-8", "replace")).hexdigest()


def _sizes_total(sizes):
    total = 0
    for row in sizes or ():
        if isinstance(row, (list, tuple)):
            total += sum(int(n) for n in row)
        else:
            total += int(row)
    return total


def install_backend(cls):
    original_init = cls.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        contributes = bool(getattr(self, "_contribute_memory", False))
        trace.emit("store_registered", "store-pool", contributes_memory=contributes,
                   configured_bytes=(int(self.config.global_segment_size) if contributes else 0),
                   local_segment=str(getattr(self, "local_seg", "")),
                   master=str(getattr(self.config, "master_server_address", "")),
                   endpoint_role=trace.role)

    cls.__init__ = init
    for operation in ("get", "put"):
        method = getattr(cls, operation)

        def wrap(original, kind):
            @functools.wraps(original)
            def call(self, keys, addrs, sizes, *args, **kwargs):
                request_id = getattr(_context, "request_id", None) or "store-pool"
                call_id = f"{threading.get_ident()}:{time.monotonic_ns()}"
                key_digests = [_digest(key) for key in keys]
                nbytes = _sizes_total(sizes)
                common = {"kind": kind, "call_id": call_id, "key_sha256": key_digests,
                          "key_count": len(keys), "transfer_bytes": nbytes,
                          "object_source": "not_exposed_by_backend_api"}
                trace.emit("store_api_start", request_id, **common)
                started = time.monotonic_ns()
                try:
                    result = original(self, keys, addrs, sizes, *args, **kwargs)
                except BaseException as error:
                    trace.emit("store_api_complete", request_id, status="exception",
                               error_type=type(error).__name__, duration_ms=(time.monotonic_ns()-started)/1e6,
                               **common)
                    raise
                trace.emit("store_api_complete", request_id, status="returned",
                           duration_ms=(time.monotonic_ns()-started)/1e6,
                           result_codes=([int(x) for x in result] if result is not None else getattr(_context,"codes",None)), **common)
                if keys:
                    audit(self, list(keys), request_id, call_id, kind)
                return result
            return call

        setattr(cls, operation, wrap(method, operation))


def store_get(backend, request_id, keys, addrs, sizes):
    previous = getattr(_context, "request_id", None)
    _context.request_id = request_id
    try:
        return backend.get(keys, addrs, sizes)
    finally:
        _context.request_id = previous


def install_lookup(cls):
    original = cls.get_num_new_matched_tokens

    @functools.wraps(original)
    def lookup(self, request, num_computed_tokens):
        started = time.monotonic_ns()
        result = original(self, request, num_computed_tokens)
        trace.emit("store_lookup", request.request_id, input_tokens=len(request.prompt_token_ids),
                   hbm_hit_tokens=int(num_computed_tokens), store_restore_tokens=int(result[0] or 0),
                   duration_ms=(time.monotonic_ns()-started)/1e6)
        return result

    cls.get_num_new_matched_tokens = lookup

def scheduler_blocked(scheduler,request,reason,**fields):
    if request is None:
        queue=scheduler.waiting or scheduler.skipped_waiting
        if not queue:return
        request=queue.peek_request()
    now=time.monotonic_ns()
    key=(request.request_id,reason)
    recent=getattr(scheduler,'_round3_recent',{})
    if now-recent.get(key,0)<1_000_000_000:return
    recent[key]=now
    if len(recent)>8192:recent={k:v for k,v in recent.items() if now-v<60_000_000_000}
    scheduler._round3_recent=recent
    pool=scheduler.kv_cache_manager.block_pool
    trace.emit('scheduler_blocked',request.request_id,reason=reason,
               free_blocks=pool.get_num_free_blocks(),required_prompt_blocks=(request.num_tokens+127)//128,
               running_requests=len(scheduler.running),waiting_requests=len(scheduler.waiting),**fields)

import queue
_audits = queue.Queue()
_lock = threading.Lock()
_monitor = None


def put_result(res):
    _context.codes = list(map(int, res))


def store_put(backend, req, keys, addrs, sizes, starts, ends):
    _context.request_id = req.req_id
    _context.codes = None
    try:
        trace.emit("store_put_enqueue", req.req_id, starts=starts, ends=ends,
                   prompt_tokens=int(req.num_prompt_tokens),
                   key_sha256=[_digest(k) for k in keys])
        return backend.put(keys, addrs, sizes)
    finally:
        _context.request_id = None


def drain(thread, requests):
    begin = time.monotonic_ns()
    thread.request_queue.join()
    elapsed = (time.monotonic_ns() - begin)/1e6
    for req in requests:
        if req.can_save:
            trace.emit("store_put_drain", req.req_id, token_len=int(req.token_len_chunk),
                       queue_wait_ms=elapsed, start_ns=begin)


def audit(backend, keys, rid, cid, kind):
    global _monitor
    with _lock:
        if _monitor is None:
            _monitor = threading.Thread(target=_inspect, daemon=True)
            _monitor.start()
    _audits.put((backend, keys, rid, cid, kind))


def _inspect():
    while True:
        backend, keys, rid, cid, kind = _audits.get()
        try:
            begin = time.time_ns()
            replicas = backend.store.batch_get_replica_desc(keys)
            by_key = []
            for k in keys:
                endpoints = []
                for r in replicas.get(k, []):
                    if r.is_memory_replica() and r.status.name == "COMPLETE":
                        endpoints.append(str(r.get_memory_descriptor().buffer_descriptor.transport_endpoint))
                by_key.append(endpoints)
            trace.emit("store_replicas", rid, call_id=cid, kind=kind, query_wall_ns=begin,
                       endpoints=by_key)
            trace.flush()
        except Exception as e:
            trace.emit("replica_error", rid, error=str(e)[:220])
