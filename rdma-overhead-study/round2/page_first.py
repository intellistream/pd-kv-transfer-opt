"""Direct 2-D H2D from the pinned page-first offload pool."""
import os
from pathlib import Path
import time

import torch

# Qwen3-8B, TP1: 36 layers with separate K and V components.
COMPONENTS = 72
PAGE_BYTES = 256 * 1024


def make_pool(kv_caches, blocks_per_chunk, num_cpu_blocks, mmap_region):
    if mmap_region is not None or blocks_per_chunk != 1:
        raise RuntimeError("page-first experiment requires the single-tier TP1 layout")
    tensors = kv_caches.tensors
    if len(tensors) != COMPONENTS:
        raise RuntimeError("unexpected number of KV components")
    order = sorted(range(COMPONENTS), key=lambda i: tensors[i].tensor.data_ptr())
    for i in order:
        entry = tensors[i]
        if entry.page_size_bytes != PAGE_BYTES or entry.tensor.dtype != torch.int8:
            raise RuntimeError("unexpected KV component format")
    pool = torch.zeros((num_cpu_blocks, COMPONENTS, PAGE_BYTES),
                       dtype=torch.int8, device="cpu", pin_memory=True)
    views = [None] * COMPONENTS
    for slot, index in enumerate(order):
        views[index] = pool[:, slot, :]
    if not pool.is_pinned():
        raise RuntimeError("the offload pool must be pinned")
    return pool, views


def start_load(handler, job, src_spec, dst_spec, transfer_cls, observer):
    begin = time.monotonic_ns()
    if not hasattr(handler, "_dual_destination"):
        from h2d import device_view
        torch.ops.load_library(str(Path(os.environ["EXP2C3_NATIVE"])))
        destination, sources, blocks = device_view(handler)
        first = sources[0]
        if any(t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
               or t.data_ptr() != first.data_ptr() + i * PAGE_BYTES
               or t.stride() != (COMPONENTS * PAGE_BYTES, 1)
               for i, t in enumerate(sources)):
            raise RuntimeError("offload pool is not page-first in HBM component order")
        storage = first.untyped_storage()
        source = torch.empty(0, dtype=torch.int8).set_(
            storage, first.storage_offset(),
            (first.shape[0], COMPONENTS, 1, 1, PAGE_BYTES),
            (COMPONENTS * PAGE_BYTES, PAGE_BYTES, PAGE_BYTES, PAGE_BYTES, 1),
        )
        handler._dual_destination, handler._dual_source = destination, source
        handler._dual_blocks = blocks
        handler._dual_empty = torch.empty(0)
        observer.emit("page_first_initialized", "offload", components=COMPONENTS,
                      component_bytes=PAGE_BYTES, cpu_blocks=first.shape[0],
                      logical_blocks=blocks)
    if handler.src_blocks_per_chunk != 1 or tuple(dst_spec.group_sizes) != (len(dst_spec.block_ids),):
        raise RuntimeError("unsupported offload block layout")
    src = torch.from_numpy(src_spec.block_ids.astype("int64"))
    dst = torch.from_numpy(dst_spec.block_ids.astype("int64"))
    count = src.numel()
    if (not count or dst.numel() != count or int(src.min()) < 0
            or int(src.max()) >= handler._dual_source.shape[0]
            or int(dst.min()) < 0 or int(dst.max()) >= handler._dual_blocks):
        raise RuntimeError("invalid source/destination KV block IDs")
    total = count * COMPONENTS * PAGE_BYTES
    observer.ensure_device_clock(torch.npu)
    observer.emit("dram_dma_submitted", "offload", job_id=job, direction="H2D",
                  transfer_bytes=total, rank_id=torch.npu.current_device(),
                  logical_device_id=torch.npu.current_device(), descriptor_count=count,
                  h2d_backend="page-first-dim-exchange", h2d_begin_ns=begin,
                  h2d_pack_ms=0.0, h2d_scratch_wait_ms=0.0)
    stream = handler._stream_pool.pop() if handler._stream_pool else torch.npu.Stream()
    start = handler._event_pool.pop() if handler._event_pool else torch.npu.Event(enable_timing=True)
    end = handler._event_pool.pop() if handler._event_pool else torch.npu.Event(enable_timing=True)
    empty = handler._dual_empty
    with torch.npu.stream(stream):
        start.record(stream)
        before = time.monotonic_ns()
        torch.ops.h2d_hicache.transfer_kv_dim_exchange(
            handler._dual_destination, handler._dual_source, empty, empty, dst, src, 1, 1, 2)
        after = time.monotonic_ns()
        end.record(stream)
    observer.emit("h2d_dim_exchange_issued", "offload", job_id=job, direction="H2D",
                  rank_id=torch.npu.current_device(), h2d_api_ms=(after - before) / 1e6)
    handler._transfer_events[job] = end
    handler._transfers.append(transfer_cls(job, stream, start, end, total, empty, empty, empty))
    return True
