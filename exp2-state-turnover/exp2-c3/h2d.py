"""Two-dimensional H2D for the frozen Qwen TP2 offload configuration."""
import os
from pathlib import Path
import time

import torch


COMPONENT_BYTES = 128 * 1024
COMPONENTS = 96


def device_view(handler):
    refs, = handler.kv_cache_groups_data_refs
    tensors = handler.dst_tensors
    if len(refs) != COMPONENTS or len(tensors) != COMPONENTS:
        raise RuntimeError("Expected 96 canonical K/V components")
    # Sort only the component order. Source and destination block order stay paired.
    order = sorted(refs, key=lambda ref: tensors[ref.tensor_idx].data_ptr())
    first = tensors[order[0].tensor_idx]
    blocks = first.shape[0]
    pitch = tensors[order[1].tensor_idx].data_ptr() - first.data_ptr()
    storage = first.untyped_storage()
    if (pitch < blocks * COMPONENT_BYTES or pitch % COMPONENT_BYTES
            or first.storage_offset() + COMPONENTS * pitch > storage.nbytes()):
        raise RuntimeError(f"Unsupported HBM pitch={pitch}, blocks={blocks}, storage={storage.nbytes()}")
    for index, ref in enumerate(order):
        tensor = tensors[ref.tensor_idx]
        source = handler.src_tensors[ref.tensor_idx]
        if (tensor.shape != first.shape or tensor.stride() != (COMPONENT_BYTES, 1)
                or tensor.untyped_storage().data_ptr() != storage.data_ptr()
                or tensor.data_ptr() != first.data_ptr() + index * pitch
                or ref.page_size_bytes != COMPONENT_BYTES
                or source.shape[1] != COMPONENT_BYTES or not source.is_pinned()):
            raise RuntimeError(
                "EXP2-C.3 could not verify original K/V views: "
                f"index={index}, page={ref.page_size_bytes}, shape={tuple(tensor.shape)}, "
                f"stride={tensor.stride()}, offset={tensor.data_ptr() - first.data_ptr()}, "
                f"expected_offset={index * pitch}, same_storage="
                f"{tensor.untyped_storage().data_ptr() == storage.data_ptr()}, "
                f"source_shape={tuple(source.shape)}, pinned={source.is_pinned()}"
            )
    view = torch.empty(0, dtype=torch.int8, device=first.device).set_(
        storage, first.storage_offset(), (COMPONENTS * pitch,), (1,)
    ).view(COMPONENTS, pitch // COMPONENT_BYTES, 1, 1, COMPONENT_BYTES)
    return view, [handler.src_tensors[ref.tensor_idx] for ref in order], blocks


def start_load(handler, job, src_spec, dst_spec, transfer_cls, observer):
    begin_ns = time.monotonic_ns()
    if not hasattr(handler, "_exp2c3_destination"):
        torch.ops.load_library(str(Path(os.environ["EXP2C3_NATIVE"])))
        handler._exp2c3_destination, handler._exp2c3_sources, handler._exp2c3_blocks = device_view(handler)
        handler._exp2c3_stage = None
        handler._exp2c3_empty = torch.empty(0)
        observer.emit("h2d_dim_exchange_initialized", "offload", components=COMPONENTS,
                      component_bytes=COMPONENT_BYTES, logical_blocks=handler._exp2c3_blocks,
                      slots=handler._exp2c3_destination.size(1))
    if handler.src_blocks_per_chunk != 1 or tuple(dst_spec.group_sizes) != (len(dst_spec.block_ids),):
        raise RuntimeError("EXP2-C.3 requires a single cache group and equal host/device page sizes")
    src = torch.from_numpy(src_spec.block_ids.astype("int64"))
    dst = torch.from_numpy(dst_spec.block_ids.astype("int64"))
    count = src.numel()
    if count == 0 or dst.numel() != count or not 0 <= int(dst.min()) <= int(dst.max()) < handler._exp2c3_blocks:
        raise RuntimeError("Invalid EXP2-C.3 load destination")

    # The ordered worker already serializes same-direction DMA. Wait for its
    # last reader before overwriting the one pinned scratch buffer.
    if handler._transfers:
        handler._transfers[-1].end_event.synchronize()
    reusable_ns = time.monotonic_ns()
    stage = handler._exp2c3_stage
    if stage is None or stage.size(0) < count:
        capacity = 1 << (count - 1).bit_length()
        stage = torch.empty((capacity, COMPONENTS, 1, 1, COMPONENT_BYTES),
                            dtype=torch.int8, pin_memory=True)
        handler._exp2c3_stage = stage
    pack_begin = time.monotonic_ns()
    torch.ops.exp2c3_native.pack_host_pages(handler._exp2c3_sources, src, stage)
    pack_done = time.monotonic_ns()
    total = count * COMPONENTS * COMPONENT_BYTES
    observer.ensure_device_clock(torch.npu)
    observer.emit("dram_dma_submitted", "offload", job_id=job, direction="H2D",
                  transfer_bytes=total, rank_id=torch.npu.current_device(),
                  logical_device_id=torch.npu.current_device(), descriptor_count=count,
                  h2d_backend="sgl-dim-exchange", h2d_begin_ns=begin_ns,
                  h2d_scratch_wait_ms=(reusable_ns - begin_ns) / 1e6,
                  h2d_pack_ms=(pack_done - pack_begin) / 1e6)
    stream = handler._stream_pool.pop() if handler._stream_pool else torch.npu.Stream()
    start = handler._event_pool.pop() if handler._event_pool else torch.npu.Event(enable_timing=True)
    end = handler._event_pool.pop() if handler._event_pool else torch.npu.Event(enable_timing=True)
    empty = handler._exp2c3_empty
    with torch.npu.stream(stream):
        start.record(stream)
        call_start = time.monotonic_ns()
        torch.ops.h2d_hicache.transfer_kv_dim_exchange(
            handler._exp2c3_destination, stage, empty, empty, dst, torch.arange(count), 1, 1, 2
        )
        call_end = time.monotonic_ns()
        end.record(stream)
    observer.emit("h2d_dim_exchange_issued", "offload", job_id=job, direction="H2D",
                  rank_id=torch.npu.current_device(), h2d_api_ms=(call_end - call_start) / 1e6)
    handler._transfer_events[job] = end
    handler._transfers.append(transfer_cls(job, stream, start, end, total, empty, empty, empty))
    return True
