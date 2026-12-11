"""One Ascend rank: publish source HBM or execute synchronized D-side copies."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import traceback

from layout import BLOCK_BYTES, COMPONENTS, GIB, MAX_BLOCKS, PAGE_BYTES, allocate_local, blocks, page_order, rdma_ranges

WORDS = PAGE_BYTES // 4
TOTAL = 36 * GIB


def send(sock, obj):
    sock.sendall((json.dumps(obj, separators=(",", ":")) + "\n").encode())


def receive(stream):
    line = stream.readline()
    if not line:
        raise EOFError("controller closed")
    return json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("source", "destination"))
    parser.add_argument("root", type=Path)
    parser.add_argument("rank", type=int)
    parser.add_argument("physical", type=int)
    parser.add_argument("host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    import torch
    import torch_npu  # noqa: F401
    from mooncake.engine import TransferEngine

    torch.set_num_threads(2)
    torch.npu.set_device(0)
    physical = ctypes.c_int32(-1)
    acl = ctypes.CDLL("libascendcl.so")
    get_id = acl.aclrtGetPhyDevIdByUserDevId
    get_id.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    get_id.restype = ctypes.c_int32
    if get_id(0, ctypes.byref(physical)) or physical.value != args.physical:
        raise RuntimeError(f"unexpected device mapping: {physical.value} != {args.physical}")
    device = torch.empty((COMPONENTS, MAX_BLOCKS, WORDS), dtype=torch.int32, device="npu:0")
    engine = TransferEngine()
    if engine.initialize(args.host, "P2PHANDSHAKE", "ascend", "") != 0:
        raise RuntimeError("Mooncake Ascend Direct initialization failed")
    if engine.register_memory(device.data_ptr(), TOTAL) != 0:
        raise RuntimeError("Mooncake HBM registration failed")
    offset = args.rank * 500_000
    if args.role == "source":
        page = torch.arange(MAX_BLOCKS, dtype=torch.int32, device="npu:0").reshape(-1, 1)
        for component in range(COMPONENTS):
            device[component].copy_(page + component * 4096 + offset + 1)
        torch.npu.synchronize()
        desc = {"rank": args.rank, "physical": args.physical,
                "address": device.data_ptr(), "bytes": TOTAL,
                "endpoint": f"{args.host}:{engine.get_rpc_port()}"}
        temporary = root / f"source-{args.rank}.json.tmp"
        temporary.write_text(json.dumps(desc) + "\n")
        temporary.replace(root / f"source-{args.rank}.json")
        print("source ready", args.rank, flush=True)
        while not (root / "stop-sources").exists():
            time.sleep(1)
        if engine.unregister_memory(device.data_ptr()) != 0:
            raise RuntimeError("source unregister failed")
        return

    peer = json.loads((root / "peers.json").read_text())[str(args.rank)]
    if peer["rank"] != args.rank or peer["bytes"] != TOTAL:
        raise RuntimeError("source descriptor mismatch")
    torch.ops.load_library("/var/tmp/exp2-c3-20261210-r1/code/exp2c3_native.so")
    operator = torch.ops.h2d_hicache.transfer_kv_dim_exchange
    host = torch.empty((TOTAL // 4,), dtype=torch.int32, pin_memory=True)
    if not host.is_pinned():
        raise RuntimeError("H2D host buffer is not pinned")
    empty = torch.empty(0)
    with socket.create_connection(("127.0.0.1", args.port), timeout=30) as sock:
        sock.settimeout(None)
        wire = sock.makefile("rb")
        send(sock, {"rank": args.rank, "state": "ready", "physical": physical.value})
        loaded_layout = None
        while True:
            command = receive(wire)
            if command["action"] == "stop":
                break
            if command["action"] != "prepare":
                raise RuntimeError("expected prepare")
            layout, size, ratio = command["layout"], command["size_gib"], command["ratio"]
            nbytes = size * GIB
            if loaded_layout != layout:
                if layout == "contiguous":
                    view = host.view(COMPONENTS, MAX_BLOCKS, WORDS)
                    page = torch.arange(MAX_BLOCKS, dtype=torch.int32).reshape(-1, 1)
                    for component in range(COMPONENTS):
                        view[component].copy_(page + component * 4096 + offset + 1)
                else:
                    view = host.view(MAX_BLOCKS, COMPONENTS, WORDS)
                    component = torch.arange(COMPONENTS, dtype=torch.int32).reshape(-1, 1) * 4096
                    for page_id in range(MAX_BLOCKS):
                        view[page_id].copy_(component + page_id + offset + 1)
                loaded_layout = layout
            if layout == "contiguous":
                device.view(-1)[:nbytes // 4].fill_(-1)
            else:
                device[:, :blocks(size), :].fill_(-1)
            torch.npu.synchronize()
            local_bytes = allocate_local(layout, size, ratio)
            ranges = rdma_ranges(layout, size, local_bytes, peer["address"], device.data_ptr())
            dsts, srcs, lengths = ([x[i] for x in ranges] for i in range(3))
            if layout == "kv-pages":
                count = local_bytes // BLOCK_BYTES
                order = page_order(blocks(size))
                dst_ids = torch.tensor(order[:count], dtype=torch.int64)
                src_ids = torch.arange(count, dtype=torch.int64)
                device_view = device.view(COMPONENTS, MAX_BLOCKS, 1, 1, WORDS)
                host_view = host.view(MAX_BLOCKS, COMPONENTS, 1, 1, WORDS)
            else:
                one = torch.tensor([0], dtype=torch.int64)
            send(sock, {"rank": args.rank, "state": "prepared", "local_bytes": local_bytes,
                        "rdma_descriptors": len(ranges)})
            if receive(wire)["action"] != "go":
                raise RuntimeError("expected go")
            gate = threading.Barrier(1 + int(bool(ranges)) + int(bool(local_bytes)))
            results = {"rdma": {"start_ns": None, "end_ns": None, "result": None,
                                "bytes": 0, "descriptors": 0},
                       "h2d": {"start_ns": None, "submitted_ns": None, "end_ns": None,
                               "device_ms": None, "bytes": 0}}
            errors = []
            start = time.monotonic_ns()

            def rdma():
                try:
                    gate.wait(timeout=60)
                    begin = time.monotonic_ns()
                    result = 0 if not ranges else engine.batch_transfer_sync_read(peer["endpoint"], dsts, srcs, lengths)
                    end = time.monotonic_ns()
                    results["rdma"] = {"start_ns": begin, "end_ns": end, "result": result,
                                       "bytes": nbytes - local_bytes, "descriptors": len(ranges)}
                    if result < 0:
                        raise RuntimeError(f"RDMA returned {result}")
                except BaseException:
                    errors.append(traceback.format_exc())

            def h2d():
                try:
                    torch.npu.set_device(0)
                    stream = torch.npu.Stream()
                    first = torch.npu.Event(enable_timing=True)
                    last = torch.npu.Event(enable_timing=True)
                    gate.wait(timeout=60)
                    begin = time.monotonic_ns()
                    with torch.npu.stream(stream):
                        first.record(stream)
                        if layout == "contiguous":
                            for pos in range(0, local_bytes, GIB):
                                # CANN limits a 2-D row to 5,000,000 bytes.
                                # 256 contiguous 4 MiB rows retain a single
                                # large 1 GiB submission with equal pitches.
                                dev = device.view(-1)[pos // 4:(pos + GIB) // 4].view(256, 1, 1, 1, GIB // (256 * 4))
                                source = host[pos // 4:(pos + GIB) // 4].view(1, 256, 1, 1, GIB // (256 * 4))
                                operator(dev, source, empty, empty, one, one, 1, 1, 2)
                        elif local_bytes:
                            operator(device_view, host_view, empty, empty, dst_ids, src_ids, 1, 1, 2)
                        last.record(stream)
                    submitted = time.monotonic_ns()
                    last.synchronize()
                    end = time.monotonic_ns()
                    results["h2d"] = {"start_ns": begin, "submitted_ns": submitted, "end_ns": end,
                                      "device_ms": first.elapsed_time(last), "bytes": local_bytes}
                except BaseException:
                    errors.append(traceback.format_exc())

            threads = ([threading.Thread(target=rdma)] if ranges else []) + (
                [threading.Thread(target=h2d)] if local_bytes else [])
            for thread in threads:
                thread.start()
            gate.wait(timeout=60)
            for thread in threads:
                thread.join()
            end = time.monotonic_ns()
            if errors:
                raise RuntimeError("\n".join(errors))
            send(sock, {"rank": args.rank, "state": "transferred", "start_ns": start, "end_ns": end,
                        "h2d": results["h2d"], "rdma": results["rdma"]})
            if receive(wire)["action"] != "verify":
                raise RuntimeError("expected verify")
            if layout == "contiguous":
                count = nbytes // (MAX_BLOCKS * PAGE_BYTES)
                page_values = torch.arange(MAX_BLOCKS, dtype=torch.int32, device="npu:0").reshape(-1, 1)
                for component in range(count):
                    if not bool(torch.all(device[component] == page_values + component * 4096 + offset + 1).item()):
                        raise RuntimeError(f"contiguous correctness failed component {component}")
            else:
                count = blocks(size)
                inverse = [0] * count
                for logical, physical_page in enumerate(page_order(count)):
                    inverse[physical_page] = logical
                page_values = torch.tensor(inverse, dtype=torch.int32, device="npu:0").reshape(-1, 1)
                for component in range(COMPONENTS):
                    if not bool(torch.all(device[component, :count] == page_values + component * 4096 + offset + 1).item()):
                        raise RuntimeError(f"KV page correctness failed component {component}")
            send(sock, {"rank": args.rank, "state": "verified", "bytes_checked": nbytes})
    if engine.unregister_memory(device.data_ptr()) != 0:
        raise RuntimeError("destination unregister failed")


if __name__ == "__main__":
    main()
