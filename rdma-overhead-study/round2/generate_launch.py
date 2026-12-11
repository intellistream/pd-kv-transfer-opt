"""Adapt archived EXP2-C launch arguments for the requested 8P8D TP1 run."""

import argparse
import copy
import json
from pathlib import Path


MODEL = "/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B"
GIB = 1 << 30


def replace_option(argv, option, value):
    if argv.count(option) != 1:
        raise ValueError(f"expected exactly one {option}")
    argv[argv.index(option) + 1] = str(value)


def remove_option(argv, option):
    if option in argv:
        index = argv.index(option)
        del argv[index:index + 2]


def build(template, role, index):
    if role not in {"P", "D"} or not 0 <= index < 8:
        raise ValueError("expected P or D and a rank from 0 to 7")
    argv = list(template["argument_vector"])
    if argv[2:4] != ["serve", "/models/Qwen2.5-14B-Instruct"]:
        raise ValueError("unexpected archived service launch")
    argv[3] = MODEL
    replace_option(argv, "--tensor-parallel-size", 1)
    replace_option(argv, "--port", (8100 if role == "P" else 8200) + index)
    # The old override was sized for a different model and TP degree.
    remove_option(argv, "--num-gpu-blocks-override")
    transfer_at = argv.index("--kv-transfer-config") + 1
    transfer = copy.deepcopy(json.loads(argv[transfer_at]))
    transfer.pop("kv_connector_module_path", None)
    transfer["engine_id"] = f"{role}{index}"
    transfer["kv_port"] = (20000 if role == "P" else 22000) + index
    children = transfer["kv_connector_extra_config"]["connectors"]
    offloads = [c for c in children if c["kv_connector"] == "OffloadingConnector"]
    moons = [c for c in children if c["kv_connector"] == "MooncakeConnectorV1"]
    if len(offloads) != 1 or len(moons) != 1 or len(children) != 2:
        raise ValueError("unexpected archived connector topology")
    offload, moon = offloads[0], moons[0]
    offload["kv_connector_extra_config"]["cpu_bytes_to_use"] = 64 * GIB
    moon["kv_port"] = transfer["kv_port"]
    for stage in ("prefill", "decode"):
        moon["kv_connector_extra_config"][stage]["tp_size"] = 1
    if role == "P":
        transfer["kv_connector_extra_config"]["connectors"] = [offload, moon]
    else:
        # A single Mooncake connector prevents D-side H2D and D2H entirely.
        transfer.update(copy.deepcopy(moon))
        transfer["engine_id"] = f"D{index}"
        transfer["kv_port"] = 22000 + index
    argv[transfer_at] = json.dumps(transfer, separators=(",", ":"))
    return {"role": role, "rank": index, "argv": argv,
            "visible_device": str(index), "dram_bytes_per_rank": (64 if role == "P" else 0) * GIB,
            "remote_only_d": role == "D"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("p_template", type=Path)
    parser.add_argument("d_template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    templates = {"P": json.loads(args.p_template.read_text()),
                 "D": json.loads(args.d_template.read_text())}
    result = {f"{role}{rank}": build(templates[role], role, rank)
              for role in ("P", "D") for rank in range(8)}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
