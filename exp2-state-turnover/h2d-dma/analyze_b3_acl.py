"""Join B3 CANN API intervals to device tasks by profiler connection ID."""
import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
from statistics import median


def time_ns(value):
    return int(Decimal(str(value)) * 1000)


def interval(event):
    start = time_ns(event["ts"])
    return start, start + time_ns(event["dur"])


def union_ns(intervals):
    total = 0
    end = -1
    for start, finish in sorted(intervals):
        total += max(0, finish - max(start, end))
        end = max(end, finish)
    return total


def analyze(trace_path, profiled_path, timing_path):
    trace = json.loads(trace_path.read_text())
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    by_name = defaultdict(list)
    for event in events:
        if event.get("ph") == "X":
            by_name[event["name"]].append(event)
    acl_batches = sorted(by_name["AscendCL@aclrtMemcpyBatchAsync"], key=lambda row: interval(row)[0])
    runtime_batches = by_name["Runtime@MemcpyBatchAsync"]
    profiled = [json.loads(line) for line in profiled_path.read_text().splitlines()]
    if len(acl_batches) != len(profiled):
        raise ValueError("Expected one public ACL batch call per recorded Python trial")
    runs = []
    for row, acl in zip(profiled, acl_batches, strict=True):
        start, finish = interval(acl)
        connection = acl["args"]["connection_id"]
        runtime = [
            event for event in runtime_batches
            if event["tid"] == acl["tid"] and start <= interval(event)[0] <= interval(event)[1] <= finish
        ]
        if len(runtime) != 1:
            raise ValueError(f"Expected one nested Runtime batch under connection {connection}")
        rt_start, rt_end = interval(runtime[0])
        scalar_calls = [
            event for event in by_name["AscendCL@aclrtMemcpyAsync"]
            if event["tid"] == acl["tid"] and start <= interval(event)[0] <= finish
        ]
        dma_tasks = [
            event for event in by_name["MEMCPY_ASYNC"]
            if event["args"]["connection_id"] == connection
            and event["args"]["Task Type"] == "PCIE_DMA_SQE"
        ]
        if len(dma_tasks) != row["descriptors"]:
            raise ValueError(f"Task count differs from descriptors for connection {connection}")
        spans = sorted(map(interval, dma_tasks))
        first, last = spans[0][0], max(end for _, end in spans)
        busy = union_ns(spans)
        busy_during_call = union_ns(
            (max(a, start), min(b, finish)) for a, b in spans if a < finish and b > start
        )
        runs.append({
            "trial": row["trial"], "warmup": row["warmup"], "acl_connection_id": connection,
            "acl_batch_count": 1, "observed_scalar_acl_calls": len(scalar_calls),
            "acl_batch_ms": (finish - start) / 1e6, "runtime_batch_ms": (rt_end - rt_start) / 1e6,
            "acl_minus_runtime_us": (finish - start - (rt_end - rt_start)) / 1e3,
            "pcie_dma_sqe_count": len(dma_tasks),
            "device_task_sizes_reported": sum(event["args"]["size(B)"] for event in dma_tasks),
            "device_task_span_ms": (last - first) / 1e6,
            "device_task_union_ms": busy / 1e6,
            "device_task_union_during_acl_ms": busy_during_call / 1e6,
            "device_task_p50_us": median(b - a for a, b in spans) / 1e3,
            "device_task_span_idle_ms": (last - first - busy) / 1e6,
            "first_task_after_acl_enter_ms": (first - start) / 1e6,
            "last_task_after_acl_return_ms": (last - finish) / 1e6,
        })
    timing = [json.loads(line) for line in timing_path.read_text().splitlines()]
    formal = [row for row in timing if not row["warmup"]]
    fields = ("api_host_ms", "api_thread_cpu_ms", "host_submit_ms", "device_event_ms",
              "completion_ms", "e2e_gbps", "op_voluntary_context_switches")
    return {
        "unprofiled_formal_n": len(formal),
        "unprofiled_p50": {key: median(row[key] for row in formal) for key in fields},
        "unprofiled_submit_thread_cpu_share_p50": median(
            row["api_thread_cpu_ms"] / row["api_host_ms"] for row in formal
        ),
        "profiled": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("profiled_measurements", type=Path)
    parser.add_argument("unprofiled_measurements", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.profiled_measurements, args.unprofiled_measurements),
                     indent=2))


if __name__ == "__main__":
    main()
