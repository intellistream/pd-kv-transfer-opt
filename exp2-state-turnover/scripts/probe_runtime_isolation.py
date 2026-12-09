"""Exercise one NPU per process, optionally with a two-rank HCCL group."""

import datetime
import os

import torch
import torch_npu


def main():
    if os.environ.get("EXP2_IMPORT_MOONCAKE") == "1":
        import mooncake.engine

    user_id = int(os.getenv("LOCAL_RANK", "0"))
    torch.npu.set_device(user_id)
    matrix = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    npu = matrix.to(f"npu:{user_id}")
    assert torch.equal(npu.cpu(), matrix)
    assert torch.equal((npu @ npu).cpu(), torch.tensor([[7, 10], [15, 22]], dtype=torch.bfloat16))
    print(f"device_id={user_id} bf16=PASS h2d_d2h=PASS", flush=True)

    if "LOCAL_RANK" in os.environ:
        distributed = torch.distributed
        distributed.init_process_group("hccl", timeout=datetime.timedelta(seconds=35))
        try:
            value = torch.tensor([user_id + 1.0], device=f"npu:{user_id}")
            distributed.all_reduce(value)
            assert value.cpu().item() == 3
            print(f"rank={user_id} hccl=PASS", flush=True)
        finally:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
