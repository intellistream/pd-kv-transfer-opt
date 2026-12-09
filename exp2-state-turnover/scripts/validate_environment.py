"""Validate the launched environment and run a bounded TP2 collective."""

import argparse
import ctypes
import datetime
import importlib
import importlib.metadata
import json
import os
import sys


def ids_for(runtime, user_id):
    logical = ctypes.c_int32(-1)
    physical = ctypes.c_int32(-1)
    for name, value, output in (
        ("aclrtGetLogicDevIdByUserDevId", user_id, logical),
        ("aclrtGetPhyDevIdByUserDevId", user_id, physical),
    ):
        call = getattr(runtime, name)
        call.argtypes = (ctypes.c_int32, ctypes.POINTER(ctypes.c_int32))
        call.restype = ctypes.c_int32
        status = call(value, ctypes.byref(output))
        if status != 0:
            raise RuntimeError(f"{name} failed with ACL status {status}")
    return logical.value, physical.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-ids", nargs="+", type=int, required=True)
    parser.add_argument("--expected-visible", type=int, required=True)
    parser.add_argument("--collective", action="store_true")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--skip-mooncake", action="store_true")
    args = parser.parse_args()

    packages = {"torch": "torch", "torch_npu": "torch-npu", "transformers": "transformers"}
    if not args.skip_mooncake:
        packages["mooncake.engine"] = "mooncake-transfer-engine-npu"
    if not args.base_only:
        packages.update(vllm="vllm", vllm_ascend="vllm-ascend", tokenizers="tokenizers")
    imports = {name: importlib.import_module(name) for name in packages}
    print(json.dumps({"python": sys.executable, "modules": {
        name: {"file": module.__file__, "version": importlib.metadata.version(packages[name])}
        for name, module in imports.items()
    }}), flush=True)

    torch = imports["torch"]
    actual = torch.npu.device_count()
    if actual != args.expected_visible or actual != len(args.physical_ids):
        raise RuntimeError(f"Expected {args.expected_visible} approved NPU devices, got {actual}")
    runtime = ctypes.CDLL("libascendcl.so")
    user_ids = (int(os.environ["LOCAL_RANK"]),) if args.collective else range(actual)
    for user_id in user_ids:
        logical, physical = ids_for(runtime, user_id)
        if physical != args.physical_ids[user_id]:
            raise RuntimeError(f"User device {user_id} maps to card {physical}, expected {args.physical_ids[user_id]}")
        torch.npu.set_device(user_id)
        cpu = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
        npu = cpu.to(f"npu:{user_id}")
        if not torch.equal(npu.cpu(), cpu):
            raise RuntimeError(f"H2D/D2H copy mismatch on physical card {physical}")
        identity = torch.eye(4, dtype=torch.bfloat16).to(npu.device)
        if not torch.equal((npu @ identity).cpu(), cpu):
            raise RuntimeError(f"BF16 computation mismatch on physical card {physical}")
        print(json.dumps(dict(user_id=user_id, logical_id=logical, physical_id=physical,
                              affinity=sorted(os.sched_getaffinity(0)), copy="passed", bf16="passed")), flush=True)

    if args.collective:
        world = int(os.environ["WORLD_SIZE"])
        if world != 2:
            raise RuntimeError(f"Expected two ranks, got {world}")
        distributed = torch.distributed
        distributed.init_process_group("hccl", timeout=datetime.timedelta(seconds=40))
        try:
            rank = distributed.get_rank()
            value = torch.tensor([rank + 1.0], device=f"npu:{user_ids[0]}")
            distributed.all_reduce(value)
            if value.cpu().item() != 3.0:
                raise RuntimeError("TP2 HCCL all-reduce returned an unexpected value")
            print(json.dumps(dict(rank=rank, collective="hccl", all_reduce="passed")), flush=True)
        finally:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
