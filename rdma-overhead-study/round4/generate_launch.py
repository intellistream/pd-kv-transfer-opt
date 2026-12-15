"""Expand the frozen TP1 R3 launch plan to the 8P8D shared-pool layout."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


MODEL = "/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B"
RUNTIME = "/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic"
PACKAGES = "/var/tmp/exp2-c-20261209-r1/packages"
SEGMENT_BYTES = 64 * 1024**3


def _arg(argv: list[str], name: str) -> int:
    return argv.index(name) + 1


def build(previous: dict) -> dict:
    """Make exactly 16 independent one-card workers from the R3 plan."""
    result: dict = {}
    for role in ("P", "D"):
        host_key = previous[f"{role}0"]["argv"][_arg(previous[f"{role}0"]["argv"], "--host")]
        base = previous[f"{role}0"]["argv"]
        p_base = previous["P0"]["argv"]
        p_transfer = json.loads(p_base[_arg(p_base, "--kv-transfer-config")])
        frozen_mooncake = next(c for c in p_transfer["kv_connector_extra_config"]["connectors"]
                               if c["kv_connector"] == "MooncakeConnectorV1")
        for rank in range(8):
            argv = copy.deepcopy(base)
            argv[argv.index("serve") + 1] = MODEL
            argv[_arg(argv, "--host")] = host_key
            argv[_arg(argv, "--port")] = str((8100 if role == "P" else 8200) + rank)
            transfer_at = _arg(argv, "--kv-transfer-config")
            transfer = json.loads(argv[transfer_at])
            transfer.update(engine_id=f"{role}{rank}", kv_port=(20000 if role=="P" else 22000)+rank, kv_ip=host_key)
            transfer["kv_connector"] = "MultiConnector"
            transfer["kv_role"] = "kv_producer" if role == "P" else "kv_consumer"
            transfer["kv_load_failure_policy"] = "fail"
            extra = transfer.setdefault("kv_connector_extra_config", {})
            if role=="D": extra.clear()
            connector_field = "connectors"
            connectors = extra.get(connector_field)
            if connectors is None:
                # Recreate the P2D child from the frozen standalone R3 D config.
                connectors = [copy.deepcopy(frozen_mooncake)]
            mooncake = next((c for c in connectors if c["kv_connector"] == "MooncakeConnectorV1"), None)
            if mooncake is None:
                raise ValueError(f"{role}{rank}: missing frozen Mooncake P/D connector")
            mooncake["kv_role"] = "kv_producer" if role == "P" else "kv_consumer"
            mooncake["kv_rank"] = 0 if role == "P" else 1
            mooncake["kv_port"] = 20000 + rank if role == "P" else 22000 + rank
            mooncake["kv_ip"] = host_key
            mooncake.setdefault("kv_connector_extra_config", {})
            mooncake["kv_connector_extra_config"].update(
                prefill={"tp_size": 1, "dp_size": 1, "pp_size": 1},
                decode={"tp_size": 1, "dp_size": 1, "pp_size": 1},
            )
            pool_extra = {"backend": "mooncake", "lookup_rpc_port": str((8100 if role == "P" else 8200) + rank),
                          "load_async": False}
            if role == "D":
                pool_extra.update(consumer_is_to_put=True, consumer_is_to_load=False, save_decode_cache=True)
            pool = {"kv_connector": "AscendStoreConnector",
                    "kv_role": "kv_producer" if role == "P" else "kv_consumer",
                    "kv_connector_extra_config": pool_extra}
            transfer["kv_connector_extra_config"]["connectors"] = (
                [pool, mooncake] if role == "P" else [mooncake, pool]
            )
            argv[transfer_at] = json.dumps(transfer, separators=(",", ":"))
            result[f"{role}{rank}"] = {
                "role": role, "rank": rank, "argv": argv,
                "visible_device": str(rank), "dram_bytes_per_rank": SEGMENT_BYTES,
                "cache_mechanism": "two_sided_shared_store",
            }
    return result


def validate(plans: dict) -> None:
    if set(plans) != {f"{r}{i}" for r in "PD" for i in range(8)}:
        raise ValueError("launch plan must contain exactly P0..P7 and D0..D7")
    seen = set()
    for role in "PD":
        for rank in range(8):
            name = f"{role}{rank}"
            argv = plans[name]["argv"]
            port = int(argv[_arg(argv, "--port")])
            expected = (8100 if role == "P" else 8200) + rank
            if port != expected or port in seen:
                raise ValueError(f"{name}: invalid or duplicate API port {port}")
            seen.add(port)
            cfg = json.loads(argv[_arg(argv, "--kv-transfer-config")])
            children = cfg["kv_connector_extra_config"]["connectors"]
            store = next(c for c in children if c["kv_connector"] == "AscendStoreConnector")
            if role == "D" and store["kv_connector_extra_config"] != {
                "backend": "mooncake", "lookup_rpc_port": str(expected), "load_async": False,
                "consumer_is_to_put": True, "consumer_is_to_load": False, "save_decode_cache": True,
            }:
                raise ValueError(f"{name}: unexpected consumer Store behavior")
    expected_rpc = set(range(8000, 8008)) | set(range(8100, 8108)) | set(range(8200, 8208))
    if len(expected_rpc) != 24:
        raise AssertionError("port inventory error")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plans = build(json.loads(args.previous.read_text()))
    validate(plans)
    args.output.write_text(json.dumps(plans, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"workers": len(plans), "P_segment_bytes": 8 * SEGMENT_BYTES,
                      "D_segment_bytes": 8 * SEGMENT_BYTES, "global_bytes": 16 * SEGMENT_BYTES,
                      "api_ports": sorted(int(plans[n]["argv"][_arg(plans[n]["argv"], "--port")]) for n in plans)}, indent=2))


if __name__ == "__main__":
    main()
