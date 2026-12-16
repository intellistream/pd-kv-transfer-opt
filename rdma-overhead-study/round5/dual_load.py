"""TP1 only. Run inside Mooncake's existing receive/completion fence."""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict

now = time.monotonic_ns
PAGE = 18 << 20
pending = OrderedDict()
worker = None


def select(count, candidates, arm, ratio):
    ordered = sorted(candidates)
    if not 0 <= ratio <= 1 or not set(ordered) <= set(range(count)):
        raise ValueError("invalid split")
    limit = {"A": 0, "B": count, "C": int(count * ratio + .5)}[arm]
    local = ordered[:limit]
    remote = sorted(set(range(count)).difference(local))
    assert len(set(local)) + len(remote) == count == len(local) + len(remote)
    return local, remote


def register(cls):
    init = cls.__init__
    def bind(self, *args, **kwargs):
        global worker, pool
        init(self, *args, **kwargs)
        if os.environ.get("EXP2_TRACE_ROLE") == "decode":
            worker = self
            pool = ThreadPoolExecutor(1, initializer=self.m_store.set_device)
    cls.__init__ = bind


def capture(request, groups):
    if groups:
        ids, = groups
        pending[request.request_id] = ({int(b):i for i,b in enumerate(ids)}, list(request.block_hashes))
        if len(pending) > 512:
            pending.popitem(last=False)


def lookup(rid, dst, log):
    mapping, hashes = pending.pop(rid)
    db = worker.token_database
    backend = worker.m_store
    rows = {s//128:(s,e,k) for s,e,k,_ in db.process_token_key_strings(
        len(hashes)*128, hashes) if e-s == 128}
    log["shape"] = [len(mapping),len(hashes),len(rows),list(mapping)[:3],list(dst)[:3]]
    logical = [mapping[int(b)] for b in dst]
    log["logical"] = logical
    keys = {i:rows[j] for i,j in enumerate(logical) if j in rows}
    log["query_ns"] = now()
    desc = backend.store.batch_get_replica_desc([v[2] for v in keys.values()]) if keys else {}
    log["reply_ns"] = now()
    own = backend.local_seg
    valid, physical, sources = {}, [], {}
    for i,(s,e,k) in keys.items():
        eps = {str(r.get_memory_descriptor().buffer_descriptor.transport_endpoint)
               for r in desc.get(k, []) if r.is_memory_replica() and r.status.name == "COMPLETE"}
        here = {ep for ep in eps if ep.split(":")[0] == own.split(":")[0]}
        if here:
            physical.append(i)
        if here and len(here) == len(eps) == 1:
            a,z,b = db.prepare_value(s,e,[],block_id=dst[i])
            if b == dst[i] and sum(z) == PAGE:
                valid[i] = (k,a,z)
                sources[i] = "self" if own in here else "peer"
    log.update(physical=physical, sources=sources, lookup_done_ns=now())
    return valid


def get(rid, local, rows, log):
    from observations import _context
    _context.request_id = rid
    try:
        k,a,z = map(list, zip(*(rows[i] for i in local)))
        log["get_ns"] = now()
        result = worker.m_store.get(k,a,z)
        log["get_end_ns"] = now()
        if result is not None and len(result) == len(local):
            return [i for i,r in zip(local,result) if int(r) >= 0]
    except Exception as exc:
        log["get_error"] = repr(exc)[:200]
    finally:
        _context.request_id = None
    return []


def transfer(receiver, meta):
    from vllm import exp2_observation as trace
    log = dict(begin_ns=now(), wall_start=time.time_ns())
    rid = meta["request_id"]
    arm = os.environ["R5_ARM"]
    dst, = meta["local_block_ids"]
    src, = meta["remote_block_ids"]
    n = len(dst)
    if not n:
        return receiver._transfer_kv_cache_all_groups(meta)
    assert len(src) == len(set(dst)) == n
    rows = {}
    if arm != "A":
        try:
            rows = lookup(rid,dst,log)
        except Exception as exc:
            import traceback
            log["query_error"] = traceback.format_exc()[-700:]
    log["decision_ns"] = now()
    local, remote = select(n, rows, arm, float(os.getenv("R5_RATIO","0")))
    log.update(arm=arm, pages=n, selected=local, submit_ns=now())

    def read(indices, label):
        if indices:
            subset = dict(meta, local_block_ids=([dst[i] for i in indices],),
                          remote_block_ids=([src[i] for i in indices],))
            log[label+"_ns"] = now()
            receiver._transfer_kv_cache_all_groups(subset)
            log[label+"_end_ns"] = now()

    future = pool.submit(get,rid,local,rows,log) if local else None
    try:
        read(remote,"remote")
    finally:
        done = future.result() if future else []
    missing = sorted(set(local)-set(done))
    read(missing,"retry")
    assert len(done)+len(remote)+len(missing) == n
    log.update(done=done, retry=missing, ready_ns=now())
    trace.emit("dual_load",rid,**log)


_seen = set()
def check_logits(runner, logits):
    if logits is None or os.environ.get("EXP2_TRACE_ROLE") != "decode":
        return
    for i,rid in enumerate(runner.input_batch.req_ids):
        if rid and "-check-" in rid and rid not in _seen:
            import numpy as np
            from pathlib import Path
            root = Path(os.environ["EXP2_TRACE_DIR"]).parents[1]
            path = root / (os.environ["EXP2_TRACE_INSTANCE"]+".npy")
            np.save(path,logits[i].detach().float().cpu().numpy())
            _seen.add(rid)
