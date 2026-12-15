"""Install scoped observations into the frozen experiment package tree."""
import importlib.abc
import importlib.machinery
import os
import sys

BASE='vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.'
TARGETS={BASE+'kv_transfer',BASE+'backend.mooncake_backend',BASE+'pool_scheduler',BASE+'pool_worker',
         'vllm.v1.core.sched.scheduler'}


def once(source,old,new):
    if source.count(old)!=1:raise RuntimeError('unrecognized frozen source anchor: '+old[:80])
    return source.replace(old,new,1)


def patch(name,source):
    if name.endswith('backend.mooncake_backend'):
        source=once(source, "            res = self.store.batch_put_from_multi_buffers(keys, addrs, sizes, config)", "            res = self.store.batch_put_from_multi_buffers(keys, addrs, sizes, config)\n            from observations import put_result\n            put_result(res)")
        return source+'\nfrom observations import install_backend\ninstall_backend(MooncakeBackend)\n'
    if name.endswith('pool_scheduler'):
        # Saving decode increments needs tracker advancement on steps without
        # a fresh block allocation. Keep native full-block and hash checks.
        source=once(source, "if not new_block_ids and not self.tp_mismatch and not self.layerwise_offload:",
                    "if not new_block_ids and not self.tp_mismatch and not self.layerwise_offload and not self.save_decode_cache:")
        return source+'\nfrom observations import install_lookup\ninstall_lookup(KVPoolScheduler)\n'
    if name.endswith('kv_transfer'):
        return once(source,'            self.m_store.put(keys, addrs, sizes)', '            from observations import store_put\n            store_put(self.m_store, req_meta, keys, addrs, sizes, starts, ends)')
    if name.endswith('pool_worker'):
        source=once(source,"            send_thread.request_queue.join()", "            from observations import drain\n            drain(send_thread, connector_metadata.requests)")
        return once(source,'            ret = self.m_store.get(key_list_c, addr_list_c, size_list_c)',
                    '            from observations import store_get\n'
                    '            ret = store_get(self.m_store, request.req_id, key_list_c, addr_list_c, size_list_c)')
    source=once(source,'                if input_budget <= draft_slots:\n                    break',
                '                if input_budget <= draft_slots:\n'
                '                    _round3_blocked(self, None, "input_budget", input_budget=input_budget)\n'
                '                    break')
    source=once(source,'                if num_running >= self.max_num_running_reqs:\n                    break',
                '                if num_running >= self.max_num_running_reqs:\n'
                '                    _round3_blocked(self, None, "running_limit", limit=self.max_num_running_reqs)\n'
                '                    break')
    source=once(source,'                if new_blocks is None:\n                    # The request cannot be scheduled.',
                '                if new_blocks is None:\n'
                '                    _round3_blocked(self, request, "kv_allocation_failed", '
                'reserved_blocks=reserved_blocks, new_tokens=num_new_tokens, external_tokens=num_external_computed_tokens)\n'
                '                    # The request cannot be scheduled.')
    return source+'\nfrom observations import scheduler_blocked as _round3_blocked\n'


class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self,fullname):
        return compile(patch(fullname,self.get_source(fullname)),self.path,'exec')


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname not in TARGETS:return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        if spec is None or '/packages/' not in (spec.origin or ''):
            raise ImportError('frozen experiment source required')
        spec.loader=Loader(fullname,spec.origin)
        return spec


if os.getenv('RDMA_ROUND4_OBSERVATIONS')=='1':
    sys.meta_path.insert(0,Finder())
