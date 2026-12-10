"""Compare native contiguous, native KV-page, and connector H2D paths."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401
import vllm_ascend  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401 -- register native operators
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, GPULoadStoreSpec, CanonicalKVCacheRef
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import SingleDirectionNPUOffloadingHandler

OUT = Path(os.environ['H2D_RUN_DIR'])
PAGE = 128 * 4 * 128 * 2 * 2  # tokens * TP2 KV heads * head dim * BF16 * K/V
LAYERS, BLOCKS, TOTAL = 48, 342, 4 * 2**30
assert PAGE == 262144
torch.npu.set_device(0)
host = torch.empty((LAYERS, BLOCKS, PAGE), dtype=torch.int8, pin_memory=True)
assert host.is_pinned()
host.fill_(23)
device = torch.empty((LAYERS, BLOCKS, PAGE), dtype=torch.int8, device='npu:0')
layers_cpu = [host[i] for i in range(LAYERS)]
layers_npu = [device[i] for i in range(LAYERS)]

# 4 GiB = 16,384 per-layer pages: 342 pages on 16 layers and 341 on
# the other 32. This is the first 341 full logical blocks plus 16 pages.
# The final partial logical block is needed for the exact requested volume.
rng = random.Random(20261210)
src_ids = list(range(BLOCKS)); rng.shuffle(src_ids)
dst_ids = list(range(BLOCKS)); rng.shuffle(dst_ids)
group_sizes = [342, 341]
refs = [[CanonicalKVCacheRef(i, PAGE) for i in range(16)],
        [CanonicalKVCacheRef(i, PAGE) for i in range(16, 48)]]
src_group = src_ids + src_ids[:341]
dst_group = dst_ids + dst_ids[:341]
src_spec = BlockIDsLoadStoreSpec(src_group)
dst_spec = GPULoadStoreSpec(dst_group, group_sizes, [0, 0])
handler = SingleDirectionNPUOffloadingHandler(layers_npu, layers_cpu, 1, refs, False)

src_ptrs, dst_ptrs = [], []
for group, indexes in ((range(16), 342), (range(16, 48), 341)):
    for i in group:
        src_ptrs.extend(layers_cpu[i].data_ptr() + n * PAGE for n in src_ids[:indexes])
        dst_ptrs.extend(layers_npu[i].data_ptr() + n * PAGE for n in dst_ids[:indexes])
assert len(src_ptrs) == 16384 and len(src_ptrs) * PAGE == TOTAL

def descriptors(src, dst, sizes):
    values = []
    for v in (src, dst, sizes):
        t = torch.empty(len(v), dtype=torch.int64, pin_memory=True)
        t.numpy()[:] = v
        values.append(t)
    return values

single = descriptors([host.data_ptr()], [device.data_ptr()], [TOTAL])
pages = descriptors(src_ptrs, dst_ptrs, [PAGE] * len(src_ptrs))
stream = torch.npu.Stream()

def native(desc):
    start = torch.npu.Event(enable_timing=True); end = torch.npu.Event(enable_timing=True)
    t0 = time.perf_counter_ns()
    with torch.npu.stream(stream):
        start.record(stream)
        torch.ops._C_ascend.swap_blocks_batch(*desc, 0)
        end.record(stream)
    submitted = time.perf_counter_ns()
    end.synchronize()
    finished = time.perf_counter_ns()
    return (start.elapsed_time(end), (submitted-t0)/1e6, (finished-t0)/1e6)

def connector(job):
    t0 = time.perf_counter_ns()
    assert handler.transfer_async(job, src_spec, dst_spec)
    submitted = time.perf_counter_ns()
    handler.wait({job})
    finished = time.perf_counter_ns()
    result = handler.get_finished()
    assert len(result) == 1 and result[0].success and result[0].transfer_size == TOTAL
    return (result[0].transfer_time*1000, (submitted-t0)/1e6, (finished-t0)/1e6)

rows = []
for group in ('A', 'B', 'C'):
    for trial in range(6):
        dma_ms, submit_ms, e2e_ms = (native(single if group == 'A' else pages)
                                     if group != 'C' else connector(trial))
        row = dict(group=group, trial=trial, warmup=trial == 0, bytes=TOTAL,
                   dma_ms=dma_ms, host_submit_ms=submit_ms, completion_ms=e2e_ms,
                   dma_gbps=TOTAL*8/(dma_ms*1e6), e2e_gbps=TOTAL*8/(e2e_ms*1e6))
        rows.append(row)
        with (OUT / 'measurements.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)

# Correctness checks use one-byte samples after all measured copies complete.
for layer, count in ((0, 342), (16, 341), (47, 341)):
    for index in (0, count-1):
        assert int(device[layer, dst_ids[index], 0].cpu()) == 23
handler.shutdown()
(OUT / 'complete.json').write_text(json.dumps({'rows': len(rows), 'sample_check': 'passed',
    'page_bytes': PAGE, 'layers': LAYERS, 'block_tokens': 128, 'source_order': src_ids,
    'destination_order': dst_ids, 'partial_final_block_layers': 16}, indent=2) + '\n')
