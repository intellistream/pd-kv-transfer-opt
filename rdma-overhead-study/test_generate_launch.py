import json
import unittest

from generate_launch import build


class LaunchTest(unittest.TestCase):
    def test_tp1_remote_only_and_model_specific_cache_sizing(self):
        moon = {"kv_connector": "MooncakeConnectorV1", "kv_port": 22000,
                "kv_connector_extra_config": {"prefill": {"tp_size": 2},
                                               "decode": {"tp_size": 2}}}
        local = {"kv_connector": "OffloadingConnector", "kv_connector_extra_config": {}}
        transfer = {"kv_connector_module_path": "old", "kv_connector_extra_config": {
            "connectors": [local, moon]}}
        template = {"argument_vector": ["python", "vllm", "serve", "/models/Qwen2.5-14B-Instruct",
                    "--tensor-parallel-size", "2", "--port", "8200", "--kv-transfer-config",
                    json.dumps(transfer), "--num-gpu-blocks-override", "3415"]}
        result = build(template, "D", 3)
        args = result["argv"]
        spec = json.loads(args[args.index("--kv-transfer-config") + 1])
        self.assertEqual(args[args.index("--tensor-parallel-size") + 1], "1")
        self.assertNotIn("--num-gpu-blocks-override", args)
        self.assertEqual(spec["engine_id"], "D3")
        self.assertEqual(spec["kv_port"], 22003)
        remote, offload = spec["kv_connector_extra_config"]["connectors"]
        self.assertEqual(remote["kv_connector"], "MooncakeConnectorV1")
        self.assertEqual(remote["kv_connector_extra_config"]["decode"]["tp_size"], 1)
        self.assertEqual(offload["kv_connector_extra_config"]["cpu_bytes_to_use"], 8 << 30)
        self.assertTrue(result["remote_only_d"])


if __name__ == "__main__":
    unittest.main()
