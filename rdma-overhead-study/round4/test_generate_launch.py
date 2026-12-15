import json

from generate_launch import build, validate


def fixture(role):
    port = 8100 if role == "P" else 8200
    kv_port = 20000 if role == "P" else 22000
    child_role = "kv_producer" if role == "P" else "kv_consumer"
    moon = {"kv_connector": "MooncakeConnectorV1", "kv_role": child_role,
            "kv_rank": 0 if role == "P" else 1, "kv_port": kv_port,
            "kv_ip": "192.0.2.1" if role == "P" else "192.0.2.2",
            "kv_connector_extra_config": {"prefill": {"tp_size": 1, "dp_size": 1, "pp_size": 1},
                                           "decode": {"tp_size": 1, "dp_size": 1, "pp_size": 1}}}
    transfer = ({"kv_connector": "MultiConnector", "kv_role": child_role,
                 "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"connectors": [
                     {"kv_connector": "AscendStoreConnector", "kv_role": child_role,
                      "kv_connector_extra_config": {"backend": "mooncake", "lookup_rpc_port": str(port), "load_async": False}},
                     moon]}}
                if role == "P" else moon)
    return {"argv": ["python", "vllm", "serve", "/old", "--host", "192.0.2.1" if role == "P" else "192.0.2.2",
                      "--port", str(port), "--kv-transfer-config", json.dumps(transfer)]}


def test_eight_rank_two_sided_layout():
    plans = build({"P0": fixture("P"), "D0": fixture("D")})
    validate(plans)
    assert len(plans) == 16
    for role in "PD":
        for rank in range(8):
            argv = plans[f"{role}{rank}"]["argv"]
            cfg = json.loads(argv[argv.index("--kv-transfer-config") + 1])
            assert cfg["engine_id"] == f"{role}{rank}"
            assert cfg["kv_port"] == (20000 if role == "P" else 22000) + rank
            assert cfg["kv_connector"] == "MultiConnector"
            children = cfg["kv_connector_extra_config"]["connectors"]
            store = next(child for child in children if child["kv_connector"] == "AscendStoreConnector")
            assert store["kv_connector_extra_config"]["lookup_rpc_port"] == str((8100 if role == "P" else 8200) + rank)
            if role == "D":
                assert store["kv_connector_extra_config"]["save_decode_cache"]
                assert store["kv_connector_extra_config"]["consumer_is_to_put"] is True
                assert store["kv_connector_extra_config"]["consumer_is_to_load"] is False
    assert sum(plan["dram_bytes_per_rank"] for name, plan in plans.items() if name.startswith("P")) == 512 * 1024**3
    assert sum(plan["dram_bytes_per_rank"] for name, plan in plans.items() if name.startswith("D")) == 512 * 1024**3
