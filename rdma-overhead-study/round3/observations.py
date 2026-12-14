"""Additional Store and scheduler measurements; preserve native execution."""
import functools
import hashlib
import threading
import time

from vllm import exp2_observation as trace

context=threading.local()


def store_get(backend, request_id, keys, addrs, sizes):
    before=getattr(context,'request_id',None)
    context.request_id=request_id
    try:return backend.get(keys,addrs,sizes)
    finally:context.request_id=before


def install_backend(cls):
    original=cls.__init__
    @functools.wraps(original)
    def init(self,*args,**kwargs):
        original(self,*args,**kwargs)
        trace.emit('store_registered','store-pool',
                   contributes_memory=self._contribute_memory,
                   configured_bytes=int(self.config.global_segment_size) if self._contribute_memory else 0,
                   local_segment=self.local_seg, master=self.config.master_server_address)
    cls.__init__=init
    for kind in ('get','put'):
        original_method=getattr(cls,kind)
        def wrap(method,kind):
            @functools.wraps(method)
            def call(self,keys,addrs,sizes):
                ident=getattr(context,'request_id',None) or 'store-pool'
                call_id=f'{threading.get_ident()}:{time.monotonic_ns()}'
                fields={'kind':kind,'call_id':call_id,
                        'key_sha256':[hashlib.sha256(str(k).encode()).hexdigest() for k in keys],
                        'transfer_bytes':sum(int(n) for row in sizes for n in row)}
                trace.emit('store_api_start',ident,**fields)
                start=time.monotonic_ns()
                try:
                    result=method(self,keys,addrs,sizes)
                except BaseException:
                    trace.emit('store_api_complete',ident,status='exception',
                               duration_ms=(time.monotonic_ns()-start)/1e6,**fields)
                    raise
                trace.emit('store_api_complete',ident,status='returned',
                           duration_ms=(time.monotonic_ns()-start)/1e6,
                           result_codes=[int(x) for x in result] if result is not None else None,**fields)
                return result
            return call
        setattr(cls,kind,wrap(original_method,kind))


def install_lookup(cls):
    original=cls.get_num_new_matched_tokens
    @functools.wraps(original)
    def lookup(self,request,num_computed_tokens):
        start=time.monotonic_ns()
        result=original(self,request,num_computed_tokens)
        trace.emit('store_lookup',request.request_id,input_tokens=len(request.prompt_token_ids),
                   hbm_hit_tokens=int(num_computed_tokens),store_restore_tokens=int(result[0] or 0),
                   duration_ms=(time.monotonic_ns()-start)/1e6)
        return result
    cls.get_num_new_matched_tokens=lookup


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
