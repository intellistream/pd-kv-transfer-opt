"""Apply the C.3 experiment overlay inside the four service process trees."""
import importlib.abc
import importlib.machinery
import os
import sys


OFFLOAD = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected EXP2-C.2 source anchor: {old!r}")
    return source.replace(old, new)


def adjust_offload(source):
    return replace_once(source,
        '        num_copy_ops = sum(\n',
        '        if not self.npu_to_cpu:\n'
        '            from h2d import start_load\n'
        '            return start_load(self, job_id, src_spec, dst_spec, Transfer, _exp2)\n\n'
        '        num_copy_ops = sum(\n',
    )


class OverlayLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        source = self.get_source(fullname)
        adjusted = adjust_offload(source)
        return compile(adjusted, self.path, "exec")


class OverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != OFFLOAD:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.origin is None or "/exp2-c-20261209-r1/packages/" not in spec.origin:
            raise ImportError(f"The frozen EXP2-C package must supply {fullname}")
        spec.loader = OverlayLoader(fullname, spec.origin)
        return spec


if os.environ.get("EXP2C3_NATIVE"):
    sys.meta_path.insert(0, OverlayFinder())
