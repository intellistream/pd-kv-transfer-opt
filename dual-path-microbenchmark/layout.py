"""Deterministic block mapping and ratio calculation for the microbenchmark."""
import random

GIB = 1 << 30
PAGE_BYTES = 128 * 1024
COMPONENTS = 96
MAX_BLOCKS = 3072
BLOCK_BYTES = PAGE_BYTES * COMPONENTS


def blocks(size_gib):
    total = size_gib * GIB
    if total % BLOCK_BYTES:
        raise ValueError("size must be an integral number of KV blocks")
    return total // BLOCK_BYTES


def page_order(count):
    pages = list(range(count))
    random.Random(20261210 + count).shuffle(pages)
    return pages


def allocate_local(layout, size_gib, ratio):
    if not 0 <= ratio <= 1:
        raise ValueError("ratio outside [0, 1]")
    if layout == "contiguous":
        return round(size_gib * ratio) * GIB
    if layout == "kv-pages":
        return round(blocks(size_gib) * ratio) * BLOCK_BYTES
    raise ValueError(layout)


def rdma_ranges(layout, size_gib, local_bytes, src, dst):
    total = size_gib * GIB
    if layout == "contiguous":
        if local_bytes % GIB or not 0 <= local_bytes <= total:
            raise ValueError("invalid contiguous partition")
        return ([] if local_bytes == total else
                [(dst + local_bytes, src + local_bytes, total - local_bytes)])
    count = blocks(size_gib)
    if local_bytes % BLOCK_BYTES or not 0 <= local_bytes <= total:
        raise ValueError("invalid KV partition")
    first_remote = local_bytes // BLOCK_BYTES
    order = page_order(count)
    return [(dst + (component * MAX_BLOCKS + order[page]) * PAGE_BYTES,
             src + (component * MAX_BLOCKS + page) * PAGE_BYTES, PAGE_BYTES)
            for component in range(COMPONENTS) for page in range(first_remote, count)]


def candidate_ratios(h2d_gbps, rdma_gbps):
    if h2d_gbps <= 0 or rdma_gbps <= 0:
        raise ValueError("calibration bandwidth must be positive")
    center = h2d_gbps / (h2d_gbps + rdma_gbps)
    return [max(0.0, min(1.0, center + delta)) for delta in (-0.1, 0.0, 0.1)]
