"""Install experiment-only page-first pool and H2D overlay."""
import importlib.abc
import importlib.machinery
import os
import sys

TARGET = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("unsupported frozen CPU/NPU source anchor: " + old[:100])
    return source.replace(old, new, 1)


def patch(source):
    source = replace_once(source,
        '            create_worker_view = _get_worker_view_factory(mmap_region) if mmap_region is not None else None\n',
        '            from page_first import make_pool\n'
        '            self._page_first_pool, page_first_views = make_pool(\n'
        '                kv_caches, blocks_per_chunk, num_cpu_blocks, mmap_region)\n'
        '            create_worker_view = iter(page_first_views)\n')
    source = replace_once(source,
        '                    cpu_tensor = create_worker_view(cpu_page_size_bytes)\n',
        '                    cpu_tensor = next(create_worker_view)\n')
    source = replace_once(source,
        '        num_copy_ops = sum(\n',
        '        if not self.npu_to_cpu:\n'
        '            from page_first import start_load\n'
        '            return start_load(self, job_id, src_spec, dst_spec, Transfer, _exp2)\n\n'
        '        num_copy_ops = sum(\n')
    return source


class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        return compile(patch(self.get_source(fullname)), self.path, "exec")


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or "/exp2-c-20261209-r1/packages/" not in (spec.origin or ""):
            raise ImportError("expected the EXP2-C frozen native offload implementation")
        spec.loader = Loader(fullname, spec.origin)
        return spec


if os.environ.get("DUAL_PATH_EXPERIMENT"):
    sys.meta_path.insert(0, Finder())
