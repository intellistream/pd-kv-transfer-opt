"""Verify patterned HBM reads through the native Mooncake transport."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from native_config import instance_settings


def port_counters(device_id):
    completed = subprocess.run(
        ["hccn_tool", "-i", str(device_id), "-stat", "-g"],
        capture_output=True, text=True, timeout=6, check=False,
    )
    return {
        "timestamp_monotonic_ns": time.monotonic_ns(),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def assert_physical_device(expected):
    library = ctypes.CDLL("libascendcl.so")
    get_physical_id = library.aclrtGetPhyDevIdByUserDevId
    get_physical_id.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    get_physical_id.restype = ctypes.c_int32
    physical_id = ctypes.c_int32(-1)
    status = get_physical_id(0, ctypes.byref(physical_id))
    if status or physical_id.value != expected:
        raise RuntimeError(f"NPU mapping returned {status}, physical {physical_id.value}, expected {expected}")


def device_descriptor(tensor):
    from acl.rt import pointer_get_attributes

    address = tensor.data_ptr()
    attributes, status = pointer_get_attributes(address)
    if status or attributes["location"]["type"] != 1:
        raise RuntimeError(f"Expected device memory attributes, received {status} and {attributes}")
    return {
        "address": address,
        "bytes": tensor.numel() * tensor.element_size(),
        "torch_device": str(tensor.device),
        "acl_pointer_attributes": attributes,
    }


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_dir", type=Path)
    parser.add_argument("instance")
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("action", choices=("publish", "read"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--peer", type=Path)
    options = parser.parse_args()
    _, env, cards, _ = instance_settings(options.config_dir, options.instance)
    card = cards[options.rank]
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(card["smi_logical_id"])
    os.environ.update(env)

    import torch
    import torch_npu  # noqa: F401
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE

    torch.npu.set_device(0)
    physical_id = card["physical_id"]
    assert_physical_device(physical_id)
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    shape_elements = 2**21
    pattern_base = 301 + 19 * options.rank + 113 * int(options.instance[-1])
    buffer = torch.empty((shape_elements,), device="npu", dtype=torch.int32)
    if options.action == "publish":
        torch.arange(shape_elements, dtype=torch.int32, device="npu", out=buffer)
        buffer.add_(pattern_base)
    else:
        buffer.fill_(-1)
    torch.npu.synchronize()
    local = device_descriptor(buffer)
    local.update(card=card, instance=options.instance, rank=options.rank, pattern_base=pattern_base)
    transfer = GlobalTE()
    host = env["VLLM_HOST_IP"]
    engine = transfer.get_transfer_engine(host, device_name=None)
    transfer.register_buffer([local["address"]], [local["bytes"]])
    local["endpoint"] = f"{host}:{engine.get_rpc_port()}"
    local["ascend_buffer_pool_env"] = os.getenv("ASCEND_BUFFER_POOL")
    try:
        before = port_counters(physical_id)
        if options.action == "publish":
            done = threading.Event()
            signal.signal(signal.SIGTERM, lambda *_: done.set())
            write_json(output / "source.json", local)
            done.wait(timeout=900)
            write_json(output / "port_statistics_source.json", {
                "physical_device": physical_id, "before": before, "after": port_counters(physical_id),
            })
            return

        if options.peer is None:
            parser.error("read requires --peer")
        remote = json.loads(options.peer.read_text(encoding="utf-8"))
        expected_peer = "P" + options.instance[-1]
        if remote["instance"] != expected_peer or remote["rank"] != options.rank:
            raise RuntimeError(f"Expected {expected_peer} TP rank {options.rank}")
        if remote["bytes"] != local["bytes"] or remote["acl_pointer_attributes"]["location"]["type"] != 1:
            raise RuntimeError("Remote descriptor must identify a matching HBM buffer")
        start = time.monotonic_ns()
        result = engine.batch_transfer_sync_read(
            remote["endpoint"], [local["address"]], [remote["address"]], [local["bytes"]],
        )
        end = time.monotonic_ns()
        after = port_counters(physical_id)
        expected = torch.arange(shape_elements, device="npu", dtype=torch.int32) + remote["pattern_base"]
        matching = bool(torch.equal(buffer, expected)) if result >= 0 else False
        write_json(output / "read_result.json", {
            "source": remote, "destination": local, "device_port_before": before, "device_port_after": after,
            "api_start_monotonic_ns": start, "api_end_monotonic_ns": end,
            "api_result": result, "all_elements_match": matching,
        })
        if not matching:
            raise RuntimeError(f"Mooncake read returned {result}, pattern mismatch or transfer failed")
    finally:
        if engine.unregister_memory(local["address"]) != 0:
            raise RuntimeError("Mooncake failed to unregister the device buffer")


if __name__ == "__main__":
    main()
