"""4 GiB H2D via the upstream SGLang Ascend dim-exchange function."""
import argparse
import json
from pathlib import Path
import random
import resource
import time

import torch
import torch_npu


LAYERS = 48
SLOTS = 342
PAGE_TOKENS = 128
PAGE_BYTES = 256 * 1024
PAYLOAD_SHAPE = (PAGE_TOKENS, 8, 128)
TOTAL = 4 * 2**30


def token_indices(page_ids):
    pages = torch.tensor(page_ids, dtype=torch.int64)
    offsets = torch.arange(PAGE_TOKENS, dtype=torch.int64)
    return (pages[:, None] * PAGE_TOKENS + offsets).reshape(-1)


def repack(source, packed, omitted):
    """Copy only the selected bytes from layer-first to pinned page-first storage."""
    page_first = source.transpose(0, 1)
    if omitted is None:
        packed.copy_(page_first)
    else:
        packed[:omitted].copy_(page_first[:omitted])
        packed[omitted + 1:].copy_(page_first[omitted + 1:])


def verify(device, src_ids, dst_ids):
    # Unique payload patterns detect swapped logical pages and overwritten tails.
    # Read-back runs after all timing and compares every 16-bit word.
    for layer in range(LAYERS):
        pages = SLOTS if layer < 16 else SLOTS - 1
        expected = torch.full((SLOTS,), -1, dtype=torch.int16)
        expected[dst_ids[:pages]] = torch.tensor(
            [layer * SLOTS + index for index in src_ids[:pages]], dtype=torch.int16
        )
        values = device[layer].view(torch.int16).cpu().reshape(SLOTS, -1)
        if not bool((values == expected[:, None]).all()):
            raise RuntimeError(f"Layer {layer} failed page mapping or guard validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pack-threads", type=int, default=8)
    args = parser.parse_args()
    output = args.output
    torch.set_num_threads(args.pack_threads)
    torch.npu.set_device(0)
    torch.ops.load_library(str(output / "sgl_dim_exchange.so"))

    shape = (LAYERS, SLOTS, *PAYLOAD_SHAPE)
    source = torch.empty(shape, dtype=torch.bfloat16, pin_memory=True)
    device = torch.empty(shape, dtype=torch.bfloat16, device="npu:0")
    source.view(torch.int16).copy_(
        torch.arange(LAYERS * SLOTS, dtype=torch.int16).reshape(LAYERS, SLOTS, 1, 1, 1)
    )
    device.view(torch.int16).fill_(-1)
    torch.npu.synchronize()

    rng = random.Random(20261210)
    src_ids, dst_ids = list(range(SLOTS)), list(range(SLOTS))
    rng.shuffle(src_ids)
    rng.shuffle(dst_ids)
    groups = []
    for start, stop, page_count in ((0, 16, 342), (16, 48, 341)):
        packed = torch.empty((SLOTS, stop - start, *PAYLOAD_SHAPE),
                             dtype=torch.bfloat16, pin_memory=True)
        assert packed.is_pinned()
        groups.append((
            source[start:stop], packed, device[start:stop],
            token_indices(src_ids[:page_count]), token_indices(dst_ids[:page_count]),
            None if page_count == SLOTS else src_ids[-1],
        ))
    assert source.is_pinned()
    assert (16 * 342 + 32 * 341) * PAGE_BYTES == TOTAL
    assert source[0, 0].nbytes == PAGE_BYTES
    empty = torch.empty(0)
    stream = torch.npu.Stream()
    operator = torch.ops.h2d_hicache.transfer_kv_dim_exchange
    manifest = {
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "pack_threads": torch.get_num_threads(), "packed_host_pool": "page-first",
        "original_pool": "layer-first", "device_pool": "layer-first",
        "payload": "one opaque 256 KiB K/V page per layer",
        "src_page_order": src_ids, "dst_page_order": dst_ids,
        "logical_bytes": TOTAL, "page_bytes": PAGE_BYTES,
    }
    (output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output / "measurements.jsonl").open("x") as log:
        for trial in range(6):
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            usage_before = resource.getrusage(resource.RUSAGE_SELF)
            started = time.perf_counter_ns()
            for original, packed, _, _, _, omitted in groups:
                repack(original, packed, omitted)
            packed_at = time.perf_counter_ns()
            usage_after = resource.getrusage(resource.RUSAGE_SELF)
            with torch.npu.stream(stream):
                begin.record(stream)
                api_start = time.perf_counter_ns()
                for _, packed, target, host_ids, device_ids, _ in groups:
                    operator(target, packed, empty, empty, device_ids, host_ids, PAGE_TOKENS, 1, 2)
                api_end = time.perf_counter_ns()
                end.record(stream)
            submitted = time.perf_counter_ns()
            end.synchronize()
            done = time.perf_counter_ns()
            row = {
                "trial": trial, "warmup": trial == 0, "bytes": TOTAL,
                "host_layout_ms": (packed_at - started) / 1e6,
                "host_layout_minor_faults": usage_after.ru_minflt - usage_before.ru_minflt,
                "copy_api_host_ms": (api_end - api_start) / 1e6,
                "host_submit_ms": (submitted - packed_at) / 1e6,
                "device_event_ms": begin.elapsed_time(end),
                "copy_completion_ms": (done - packed_at) / 1e6,
                "completion_ms": (done - started) / 1e6,
                "copy_gbps": TOTAL * 8 / (done - packed_at),
                "e2e_gbps": TOTAL * 8 / (done - started),
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    verify(device, src_ids, dst_ids)
    (output / "complete.json").write_text('{"rows": 6, "full_mapping_check": "passed"}\n')


if __name__ == "__main__":
    main()
