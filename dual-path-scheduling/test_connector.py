"""CPU checks for block ranges, coverage, and source policy integration."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


class Base:
    def __init__(self, *args, **kwargs):
        self._connectors = [OffloadingConnector(), MooncakeConnectorV1()]
        self._requests_to_connector = {}
        self._pending_load_connectors = {}

    def get_num_new_matched_tokens(self, request, computed):
        return (77, True)

    def update_state_after_alloc(self, request, blocks, count):
        for index, connector in enumerate(self._connectors):
            counts = dict(self._requests_to_connector.get(request.request_id, ()))
            connector.update_state_after_alloc(request, blocks, counts.get(index, 0) if count else 0)


sys.modules.setdefault("vllm", types.SimpleNamespace(
    exp2_observation=types.SimpleNamespace(emit=lambda *args, **kwargs: None)))
sys.modules.setdefault("exp2c2_multi_connector", types.SimpleNamespace(MultiConnector=Base))
module = importlib.import_module("dual_connector")


class OffloadingConnector:
    def get_num_new_matched_tokens(self, request, computed):
        return 768, True

    def update_state_after_alloc(self, request, blocks, count):
        self.count = count


class MooncakeConnectorV1:
    def get_num_new_matched_tokens(self, request, computed):
        return max(1280 - computed, 0), True

    def update_state_after_alloc(self, request, blocks, count):
        self.count = count
        self.ids = blocks.get_unhashed_block_ids_all_groups() if count else []


def fake_request():
    return types.SimpleNamespace(request_id="r", kv_transfer_params={
        "do_remote_prefill": True, "remote_block_size": 128,
        "remote_block_ids": [list(range(1, 11))], "remote_engine_id": "p",
        "remote_host": "host", "remote_port": 123, "remote_request_id": "pr"})


def fake_blocks():
    group = [types.SimpleNamespace(block_id=i + 101, is_null=False, block_hash=None)
             for i in range(10)]
    group[0].block_hash = "hbm-hit"
    return types.SimpleNamespace(blocks=[group], get_block_ids=lambda: [list(range(101, 111))])


class ConnectorTest(unittest.TestCase):
    def test_local_first_assigns_disjoint_suffix(self):
        with patch.dict(os.environ, {"EXP2_TRACE_ROLE": "decode", "DUAL_PATH_POLICY": "local-first"}):
            connector = module.MultiConnector()
        local, remote = OffloadingConnector(), MooncakeConnectorV1()
        connector._connectors = [local, remote]
        request = fake_request()
        self.assertEqual(connector.get_num_new_matched_tokens(request, 128), (1152, True))
        connector.update_state_after_alloc(request, fake_blocks(), 1152)
        self.assertEqual(local.count, 768)
        self.assertEqual(remote.count, 384)
        self.assertEqual(remote.ids, [[108, 109, 110]])

    def test_rejects_short_remote_list(self):
        with patch.dict(os.environ, {"EXP2_TRACE_ROLE": "decode", "DUAL_PATH_POLICY": "remote-only"}):
            connector = module.MultiConnector()
        connector._connectors = [OffloadingConnector(), MooncakeConnectorV1()]
        request = fake_request()
        request.kv_transfer_params["remote_block_ids"][0].pop()
        with self.assertRaises(ValueError):
            connector.get_num_new_matched_tokens(request, 128)

    def test_bandwidth_aware_uses_both_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bandwidth.json"
            path.write_text(json.dumps({"sources": ["remote-only", "local-first"],
                                        "h2d_bytes_per_s": 1e9, "rdma_bytes_per_s": 1e9}))
            with patch.dict(os.environ, {"EXP2_TRACE_ROLE": "decode", "DUAL_PATH_POLICY": "bandwidth-aware",
                                         "DUAL_PATH_BANDWIDTH_JSON": str(path)}):
                connector = module.MultiConnector()
            local, remote = OffloadingConnector(), MooncakeConnectorV1()
            connector._connectors = [local, remote]
            request = fake_request()
            self.assertEqual(connector.get_num_new_matched_tokens(request, 128), (1152, True))
            connector.update_state_after_alloc(request, fake_blocks(), 1152)
            self.assertGreater(local.count, 0)
            self.assertGreater(remote.count, 0)
            self.assertEqual(local.count + remote.count, 1152)
            self.assertEqual(remote.ids[0][0], 102 + local.count // 128)


if __name__ == "__main__":
    unittest.main()
