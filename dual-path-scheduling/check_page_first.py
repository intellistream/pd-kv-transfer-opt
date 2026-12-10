"""Minimal byte-exact test of pinned layout and the existing 2-D operator."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from page_first import COMPONENTS, PAGE_BYTES, make_pool


def main():
    torch.npu.set_device(0)
    torch.ops.load_library(str(Path(os.environ["EXP2C3_NATIVE"])))
    # Distinct block/component values reveal permutations, and the fourth
    # destination is left untouched to catch writes outside the selected set.
    device = torch.full((COMPONENTS, 5, 1, 1, PAGE_BYTES), -1,
                        dtype=torch.int8, device="npu")
    components = [SimpleNamespace(tensor=device[i].view(5, PAGE_BYTES),
                                  page_size_bytes=PAGE_BYTES)
                  for i in range(COMPONENTS)]
    pool, views = make_pool(SimpleNamespace(tensors=components), 1, 5, None)
    for block in range(5):
        for component in range(COMPONENTS):
            views[component][block].fill_((block * 11 + component) % 127)
    source = pool.view(5, COMPONENTS, 1, 1, PAGE_BYTES)
    empty = torch.empty(0)
    destination_ids = torch.tensor([3, 0, 4], dtype=torch.int64)
    source_ids = torch.tensor([4, 1, 3], dtype=torch.int64)
    torch.ops.h2d_hicache.transfer_kv_dim_exchange(
        device, source, empty, empty, destination_ids, source_ids, 1, 1, 2)
    torch.npu.synchronize()
    actual = device.cpu()
    for destination_id, source_id in zip(destination_ids.tolist(), source_ids.tolist()):
        for component in range(COMPONENTS):
            expected = (source_id * 11 + component) % 127
            if not bool(torch.all(actual[component, destination_id] == expected)):
                raise RuntimeError(f"wrong KV bytes at destination={destination_id}, component={component}")
    if not bool(torch.all(actual[:, 1] == -1)) or not bool(torch.all(actual[:, 2] == -1)):
        raise RuntimeError("unselected HBM blocks changed")
    for component, view in enumerate(views):
        if view.stride() != (COMPONENTS * PAGE_BYTES, 1):
            raise RuntimeError(f"D2H destination stride mismatch at {component}")
    print("page-first byte-exact H2D and D2H address checks passed", flush=True)


if __name__ == "__main__":
    main()
