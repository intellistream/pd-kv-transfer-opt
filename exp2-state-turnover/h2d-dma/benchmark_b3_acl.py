"""Repeat the original 4 GiB scattered-page B3 with scoped ACL timing."""
import argparse
import json
import os
from pathlib import Path
import random
import resource
import time

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5, help="Measured rounds after one warm-up")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    output = Path(os.environ["H2D_RUN_DIR"])

    torch.npu.set_device(0)
    layers, blocks, page_bytes = 48, 342, 256 * 1024
    total = 4 * 2**30
    host = torch.empty((layers, blocks, page_bytes), dtype=torch.int8, pin_memory=True)
    assert host.is_pinned()
    host.fill_(23)
    device = torch.empty((layers, blocks, page_bytes), dtype=torch.int8, device="npu:0")
    rng = random.Random(20261210)
    src_ids, dst_ids = list(range(blocks)), list(range(blocks))
    rng.shuffle(src_ids)
    rng.shuffle(dst_ids)

    src, dst = [], []
    for layer in range(layers):
        count = 342 if layer < 16 else 341
        src.extend(host[layer].data_ptr() + index * page_bytes for index in src_ids[:count])
        dst.extend(device[layer].data_ptr() + index * page_bytes for index in dst_ids[:count])
    assert len(src) * page_bytes == total
    descriptors = []
    for values in (src, dst, [page_bytes] * len(src)):
        tensor = torch.empty(len(values), dtype=torch.int64, pin_memory=True)
        tensor.numpy()[:] = values
        descriptors.append(tensor)
    stream = torch.npu.Stream()
    for trial in range(args.trials + 1):
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        t0 = time.perf_counter_ns()
        with torch.npu.stream(stream):
            begin.record(stream)
            usage_before = resource.getrusage(resource.RUSAGE_THREAD)
            cpu_begin = time.thread_time_ns()
            api_begin = time.perf_counter_ns()
            torch.ops._C_ascend.swap_blocks_batch(*descriptors, 0)
            api_end = time.perf_counter_ns()
            cpu_end = time.thread_time_ns()
            usage_after = resource.getrusage(resource.RUSAGE_THREAD)
            end.record(stream)
        submitted = time.perf_counter_ns()
        end.synchronize()
        done = time.perf_counter_ns()

        row = {
            "trial": trial, "warmup": trial == 0, "bytes": total,
            "descriptors": len(src), "page_bytes": page_bytes, "operator_calls": 1,
            "api_host_ms": (api_end - api_begin) / 1e6,
            "api_thread_cpu_ms": (cpu_end - cpu_begin) / 1e6,
            "api_enter_monotonic_ns": api_begin,
            "api_return_monotonic_ns": api_end,
            "host_submit_ms": (submitted - t0) / 1e6,
            "device_event_ms": begin.elapsed_time(end),
            "completion_ms": (done - t0) / 1e6,
            "e2e_gbps": total * 8 / (done - t0),
            "op_voluntary_context_switches": usage_after.ru_nvcsw - usage_before.ru_nvcsw,
            "op_involuntary_context_switches": usage_after.ru_nivcsw - usage_before.ru_nivcsw,
        }
        with (output / "measurements.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    for layer, count in ((0, 342), (16, 341), (47, 341)):
        for index in (0, count - 1):
            assert int(device[layer, dst_ids[index], 0].cpu()) == 23
    (output / "complete.json").write_text(
        json.dumps({"rows": args.trials + 1, "sample_check": "passed"}) + "\n"
    )


if __name__ == "__main__":
    main()
