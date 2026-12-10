"""Attach timestamped observations to the installed offload implementation."""

import argparse
import ast
import difflib
from pathlib import Path


OFFLOAD = "vllm/distributed/kv_transfer/kv_connector/v1"
NATIVE = "vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native"
IMPORT = "from vllm import exp2_observation as _exp2\n"


def replace(source, target, update, count=1):
    if source.count(target) != count:
        raise ValueError(f"Unexpected anchor count for {target!r}: {source.count(target)}")
    return source.replace(target, update)


def observe(source):
    lines = source.splitlines(keepends=True)
    imports = [node.end_lineno for node in ast.parse(source).body
               if isinstance(node, (ast.Import, ast.ImportFrom)) and
               isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    lines.insert(imports[0] if imports else 0, IMPORT)
    return "".join(lines)


def observer(source):
    source = replace(source, '"experiment_id": "EXP2-B",', '"experiment_id": "EXP2-C",')
    source += '''

_clock_event = None
_device_clock_failed = False


def ensure_device_clock(npu):
    global _clock_event, _device_clock_failed
    if _clock_event is None and not _device_clock_failed:
        try:
            _clock_event = npu.Event(enable_timing=True)
            _clock_event.record()
        except (RuntimeError, AttributeError):
            _clock_event = None
            _device_clock_failed = True


def device_bounds(start, end):
    global _device_clock_failed
    if _device_clock_failed or _clock_event is None or not _clock_event.query():
        return {}
    try:
        return {"device_start_ms": _clock_event.elapsed_time(start),
                "device_end_ms": _clock_event.elapsed_time(end),
                "device_clock": f"{host}:{os.getpid()}"}
    except (RuntimeError, ValueError):
        _device_clock_failed = True
        return {}
'''
    source = replace(source, "        duration = start.elapsed_time(end)\n",
                     "        duration = start.elapsed_time(end)\n"
                     "        bounds = device_bounds(start, end)\n")
    source = replace(source, "device_duration_ms=duration, **fields)", "device_duration_ms=duration, **bounds, **fields)")
    return replace(source, "    start = npu.Event(enable_timing=True)\n",
                   "    ensure_device_clock(npu)\n    start = npu.Event(enable_timing=True)\n")


def scheduler(source):
    source = replace(observe(source), "        return self.connector_scheduler.build_connector_meta(scheduler_output)\n",
                     '''        meta = self.connector_scheduler.build_connector_meta(scheduler_output)
        if _exp2.enabled:
            now_ns = _exp2.time.monotonic_ns()
            if now_ns - getattr(self, "_exp2_dram_sample_ns", 0) >= 1_000_000_000:
                self._exp2_dram_sample_ns = now_ns
                manager = self.connector_scheduler.manager
                _exp2.emit("dram_pool_sample", "pool", capacity_blocks=manager._num_blocks,
                           occupied_blocks=manager._num_blocks - manager._get_num_free_blocks(),
                           pending_write_blocks=manager._num_write_pending_blocks,
                           evictable_blocks=manager._num_evictable_cache_blocks)
            for direction, jobs in (("H2D", meta.load_jobs), ("D2H", meta.store_jobs)):
                for ident, job in jobs.items():
                    _exp2.emit("dram_job_planned", job.req_id, job_id=ident, direction=direction)
        return meta
''')
    return replace(source, "        self.connector_scheduler.reset_cache()\n",
                   "        self.connector_scheduler.reset_cache()\n"
                   "        _exp2.emit('dram_cache_reset', 'pool')\n")


def manager(source):
    source = observe(source)
    line = "            evicted = self._policy.evict(num_blocks_to_evict, protected)\n"
    return replace(source, line, line + '''            if _exp2.enabled and evicted:
                _exp2.emit("dram_blocks_evicted", "pool", blocks=len(evicted))
''')


def multi(source):
    source = observe(source)
    line = "                c.update_state_after_alloc(request, blocks, num_external_tokens)\n"
    return replace(source, line, line + '''                _exp2.emit("kv_load_selected", request.request_id,
                           connector=type(c).__name__, selected_tokens=num_external_tokens)
''')


def connector_alias(source):
    anchor = '        "AscendOffloadingConnector",\n    )\n'
    return replace(source, anchor, anchor + '''
    # MultiConnector serializes metrics using the concrete class name.
    KVConnectorFactory.register_connector(
        "AscendOffloadingConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector",
        "AscendOffloadingConnector",
    )
''')


def native_dma(source):
    source = observe(source)
    slot = "        stream = self._stream_pool.pop() if self._stream_pool else torch.npu.Stream()\n"
    source = replace(source, slot, '''        if _exp2.enabled:
            _exp2.ensure_device_clock(torch.npu)
            _exp2.emit("dram_dma_submitted", "offload", job_id=job_id,
                       direction="D2H" if self.npu_to_cpu else "H2D", transfer_bytes=num_transfer_bytes,
                       rank_id=torch.npu.current_device(), logical_device_id=torch.npu.current_device(),
                       descriptor_count=num_copy_ops)
''' + slot)
    slot = "            transfer_time = transfer.start_event.elapsed_time(transfer.end_event) * 1e-3\n"
    source = replace(source, slot, slot + '''            if _exp2.enabled:
                _exp2.emit("dram_dma_complete", "offload", job_id=transfer.job_id,
                           direction="D2H" if self.npu_to_cpu else "H2D",
                           transfer_bytes=transfer.num_bytes, duration_ms=transfer_time * 1000,
                           rank_id=torch.npu.current_device(), logical_device_id=torch.npu.current_device(),
                           **_exp2.device_bounds(transfer.start_event, transfer.end_event))
''')
    slot = "                event.synchronize()\n"
    source = replace(source, slot, '''                start_ns = time.monotonic_ns()
                event.synchronize()
                if _exp2.enabled:
                    _exp2.emit("dram_dma_fence", "offload", job_id=job_id,
                               direction="D2H" if self.npu_to_cpu else "H2D",
                               rank_id=torch.npu.current_device(), wait_ns=time.monotonic_ns() - start_ns,
                               fence_start_ns=start_ns)
''')
    slot = "            self._store_handler = SingleDirectionNPUOffloadingHandler(\n"
    return replace(source, slot, '''            _exp2.emit("dram_capacity", "offload", blocks=num_cpu_blocks,
                       capacity_bytes=sum(t.numel() * t.element_size() for t in cpu_tensors),
                       rank_id=torch.npu.current_device(), logical_device_id=torch.npu.current_device(),
                       pinned=pin_memory)
''' + slot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    parser.add_argument("patch", type=Path)
    args = parser.parse_args()
    transforms = {
        "vllm/exp2_observation.py": observer,
        "vllm_ascend/distributed/kv_transfer/__init__.py": connector_alias,
        f"{OFFLOAD}/offloading_connector.py": scheduler,
        f"{OFFLOAD}/multi_connector.py": multi,
        "vllm/v1/kv_offload/cpu/manager.py": manager,
        f"{NATIVE}/cpu_npu.py": native_dma,
    }
    patches = []
    prepared = {}
    for name, transform in transforms.items():
        path = args.packages / name
        source = path.read_text(encoding="utf-8")
        edited = transform(source)
        ast.parse(edited, filename=name)
        prepared[path] = edited
        patches.extend(difflib.unified_diff(source.splitlines(keepends=True),
                                           edited.splitlines(keepends=True), "a/" + name, "b/" + name))
    for path, edited in prepared.items():
        temporary = path.with_suffix(".exp2c-new")
        temporary.write_text(edited, encoding="utf-8")
        temporary.replace(path)
    args.patch.write_text("".join(patches), encoding="utf-8")


if __name__ == "__main__":
    main()
