"""CPU checks for the EXP2-C.2 MultiConnector source patch."""

import argparse
import importlib.util
import sys
import tempfile
import types
from pathlib import Path

from instrument_multi_connector import patch


class DummyBase:
    def __init__(self, *args, **kwargs):
        pass

    def bind_connector_metadata(self, metadata):
        self._bound = metadata

    def clear_connector_metadata(self):
        self._bound = None


class DummySupportsHMA:
    pass


class DummyMetadata:
    pass


class DummyWorkerMetadata(DummyMetadata):
    def aggregate(self, other):
        return self


class DummyStats:
    def __init__(self, data=None):
        self.data = data or {}


class DummyPromMetrics:
    def __init__(self, *args, **kwargs):
        pass


class DummyConnectorFactory:
    @staticmethod
    def get_connector_class(config):
        raise AssertionError("connector construction is not expected in this test")

    @staticmethod
    def supports_hma_config(config):
        return True


class FakeObservation:
    enabled = True
    time = __import__("time")
    events = []

    @classmethod
    def emit(cls, kind, req_id, **fields):
        cls.events.append((kind, req_id, fields))


def install_stubs():
    def module(name, **attrs):
        result = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(result, key, value)
        sys.modules[name] = result
        return result

    torch = module("torch", Tensor=object)
    vllm = module("vllm", exp2_observation=FakeObservation)
    module("vllm.config", VllmConfig=DummyBase)
    module("vllm.config.kv_transfer", KVTransferConfig=DummyBase)
    module("vllm.distributed")
    module("vllm.distributed.kv_transfer")
    module("vllm.distributed.kv_transfer.kv_connector")
    module("vllm.distributed.kv_transfer.kv_connector.base", KVConnectorBaseType=DummyBase)
    module("vllm.distributed.kv_transfer.kv_connector.factory", KVConnectorFactory=DummyConnectorFactory)
    module("vllm.distributed.kv_transfer.kv_connector.v1")
    module(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        CopyBlocksOp=object,
        KVConnectorBase_V1=DummyBase,
        KVConnectorHandshakeMetadata=DummyMetadata,
        KVConnectorMetadata=DummyMetadata,
        KVConnectorRole=object,
        KVConnectorWorkerMetadata=DummyWorkerMetadata,
        SupportsHMA=DummySupportsHMA,
    )
    module(
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics",
        KVConnectorPromMetrics=DummyPromMetrics,
        KVConnectorStats=DummyStats,
        PromMetric=object,
        PromMetricT=object,
    )
    module("vllm.logger", init_logger=lambda name: types.SimpleNamespace())
    module("vllm.v1")
    module("vllm.v1.attention")
    module("vllm.v1.attention.backend", AttentionMetadata=object)
    module("vllm.v1.core")
    module("vllm.v1.core.sched")
    module("vllm.v1.core.sched.output", SchedulerOutput=object)
    module("vllm.v1.outputs", KVConnectorOutput=object)
    vllm.exp2_observation = FakeObservation
    return torch


class FakeConnector:
    def __init__(self, token_count, recving=(), name="fake"):
        self.token_count = token_count
        self.recving = list(recving)
        self.name = name
        self.queries = []
        self.updates = []

    def bind_connector_metadata(self, metadata):
        self.metadata = metadata

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.queries.append(num_computed_tokens)
        return self.token_count, True

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.updates.append(num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        return DummyMetadata()

    def get_finished(self, finished_req_ids):
        if self.recving:
            return None, set(self.recving.pop(0))
        return None, None


def fresh_multi(multi_cls, connectors):
    result = object.__new__(multi_cls)
    result._connectors = connectors
    result._requests_to_connector = {}
    result._pending_load_connectors = {}
    result._expected_load_connectors = {}
    result._completed_load_connectors = set()
    result._extra_async_saves = {}
    return result


def load_patched_module(source):
    torch = install_stubs()
    edited = patch(source.read_text(encoding="utf-8"))
    temp = Path(tempfile.mkstemp(prefix="multi_connector_c2_", suffix=".py")[1])
    temp.write_text(edited, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("multi_connector_c2", temp)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, temp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    module, temporary = load_patched_module(args.source)
    try:
        request = types.SimpleNamespace(request_id="req-split", kv_transfer_params={})
        local = FakeConnector(512, name="local")
        remote = FakeConnector(768, name="remote")
        scheduler = fresh_multi(module.MultiConnector, [local, remote])

        assert scheduler.get_num_new_matched_tokens(request, 128) == (1280, True)
        assert local.queries == [128]
        assert remote.queries == [640]
        scheduler.update_state_after_alloc(request, object(), 1280)
        assert local.updates == [512]
        assert remote.updates == [768]
        metadata = scheduler.build_connector_meta(None)
        assert metadata.load_connectors == {"req-split": (0, 1)}

        # A zero-token allocation clears the speculative split plan.
        zero_request = types.SimpleNamespace(request_id="req-zero", kv_transfer_params={})
        zero_local = FakeConnector(128, name="zero-local")
        zero_remote = FakeConnector(256, name="zero-remote")
        zero_scheduler = fresh_multi(module.MultiConnector, [zero_local, zero_remote])
        assert zero_scheduler.get_num_new_matched_tokens(zero_request, 0) == (384, True)
        zero_scheduler.update_state_after_alloc(zero_request, object(), 0)
        assert zero_local.updates == [0]
        assert zero_remote.updates == [0]
        assert zero_scheduler._requests_to_connector == {}
        assert zero_scheduler._pending_load_connectors == {}

        remote_first = [{"req-split"}, set()]
        local_second = [set(), {"req-split"}]
        worker_local = FakeConnector(0, recving=local_second)
        worker_remote = FakeConnector(0, recving=remote_first)
        worker = fresh_multi(module.MultiConnector, [worker_local, worker_remote])
        worker.bind_connector_metadata(metadata)
        assert worker.get_finished(set()) == (None, None)
        assert worker.get_finished(set()) == (None, {"req-split"})

        release_ack = FakeConnector(0, recving=[{"req-release"}], name="release")
        local_only = FakeConnector(0, recving=[set(), {"req-release"}], name="local")
        worker = fresh_multi(module.MultiConnector, [local_only, release_ack])
        release_metadata = module.MultiKVConnectorMetadata(
            metadata=(DummyMetadata(), DummyMetadata()),
            load_connectors={"req-release": (0,)},
        )
        worker.bind_connector_metadata(release_metadata)
        assert worker.get_finished(set()) == (None, None)
        assert worker.get_finished(set()) == (None, {"req-release"})

        print("PASS split plan, disjoint updates, child AND-completion, release-ack isolation")
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except PermissionError:
            pass


if __name__ == "__main__":
    main()
