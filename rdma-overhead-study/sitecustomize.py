"""Apply the remote-only lookup adapter to experiment D processes only."""

import importlib.abc
import importlib.machinery
import os
import sys


TARGET = "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector"


class Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        from remote_only import instrument_lookup
        from vllm import exp2_observation

        cls = module.OffloadingConnector
        cls.get_num_new_matched_tokens = instrument_lookup(
            cls.get_num_new_matched_tokens, exp2_observation.emit
        )


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or "/exp2-c-20261209-r1/packages/" not in (spec.origin or ""):
            raise ImportError("expected the frozen EXP2-C offload connector")
        spec.loader = Loader(fullname, spec.origin)
        return spec


if os.environ.get("RDMA_STUDY_REMOTE_ONLY") == "1":
    sys.meta_path.insert(0, Finder())
