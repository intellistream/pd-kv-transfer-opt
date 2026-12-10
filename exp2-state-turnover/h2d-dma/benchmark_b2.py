"""B2: 4 GiB sequential addresses, 16,384 256-KiB H2D descriptors."""
import json
import os
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

out = Path(os.environ['H2D_RUN_DIR'])
total, page = 4 * 2**30, 256 * 2**10
count = total // page
torch.npu.set_device(0)
host = torch.empty(total, dtype=torch.int8, pin_memory=True)
assert host.is_pinned()
host.fill_(23)
device = torch.empty(total, dtype=torch.int8, device='npu:0')
descriptors = []
for base in (host.data_ptr(), device.data_ptr()):
    arr = torch.empty(count, dtype=torch.int64, pin_memory=True)
    arr.numpy()[:] = base + __import__('numpy').arange(count, dtype='int64') * page
    descriptors.append(arr)
sizes = torch.empty(count, dtype=torch.int64, pin_memory=True)
sizes.fill_(page)
descriptors.append(sizes)
stream = torch.npu.Stream()
for trial in range(6):
    start, end = (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
    t0 = time.perf_counter_ns()
    with torch.npu.stream(stream):
        start.record(stream)
        api_enter = time.perf_counter_ns()
        torch.ops._C_ascend.swap_blocks_batch(*descriptors, 0)
        api_return = time.perf_counter_ns()
        end.record(stream)
    submitted = time.perf_counter_ns()
    end.synchronize()
    finished = time.perf_counter_ns()
    dma_ms = start.elapsed_time(end)
    row = dict(group='B2', trial=trial, warmup=trial == 0, bytes=total,
               descriptors=count, page_bytes=page, high_level_api_calls=1,
               api_host_ms=(api_return-api_enter)/1e6,
               dma_ms=dma_ms, host_submit_ms=(submitted-t0)/1e6,
               completion_ms=(finished-t0)/1e6,
               dma_gbps=total*8/(dma_ms*1e6),
               e2e_gbps=total*8/((finished-t0)/1e6*1e6))
    with (out/'measurements.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)
for offset in (0, page, total//2, total-1):
    assert int(device[offset].cpu()) == 23
(out/'complete.json').write_text(json.dumps({'rows': 6, 'sample_check': 'passed'})+'\n')
