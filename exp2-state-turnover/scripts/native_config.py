"""Build the native serve command and resolve it with the installed engine."""

import argparse
from dataclasses import fields, is_dataclass
import json
from enum import Enum
import os
from pathlib import Path
import shlex
import socket
import sys

import yaml


def load_config(folder, name):
    return yaml.safe_load((folder / name).read_text(encoding="utf-8"))


def instance_settings(folder, instance):
    cluster = load_config(folder, "cluster_config.yaml")
    engine = load_config(folder, "engine_config.yaml")
    transfer = load_config(folder, "transfer_config.yaml")
    topology = load_config(folder, cluster["topology"])
    placement = cluster["instances"][instance]
    role = placement["node"]
    node = topology["nodes"][role]
    cli = dict(engine["common_cli"], **engine["role_cli"][role])
    host = node["host_ip"]
    nic = cluster["control_interface"]
    parallel = {
        "tp_size": cli["tensor-parallel-size"],
        "dp_size": cli["data-parallel-size"],
        "pp_size": cli["pipeline-parallel-size"],
    }
    kv = dict(transfer["common"], **transfer["role"][role])
    kv.update(
        kv_port=placement["kv_port"], kv_ip=host, engine_id=instance,
        kv_connector_extra_config={"prefill": parallel, "decode": parallel},
    )
    cli.update(host=host, port=placement["http_port"], **{"kv-transfer-config": kv})
    args = [engine["model_path"]]
    for name, value in cli.items():
        if value is True:
            args.append(f"--{name}")
        else:
            args.extend([f"--{name}", json.dumps(value) if isinstance(value, dict) else str(value)])
    env = dict(
        engine["environment"],
        ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, placement["logical_devices"])),
        HCCL_IF_IP=host,
        HCCL_SOCKET_IFNAME=nic,
        GLOO_SOCKET_IFNAME=nic,
        TP_SOCKET_IFNAME=nic,
        VLLM_HOST_IP=host,
    )
    by_logical_id = {card["smi_logical_id"]: card for card in node["cards"]}
    cards = [by_logical_id[index] for index in placement["logical_devices"]]
    ports = [placement["http_port"], *range(placement["kv_port"], placement["kv_port"] + parallel["tp_size"])]
    ports.extend(
        pair["proxy_port"] for pair in cluster["pairs"].values() if pair["proxy_node"] == role
    )
    return args, env, cards, ports


def serialize(value):
    if isinstance(value, Enum):
        return value.name
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: serialize(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): serialize(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serialize(entry) for entry in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def resolve(args, env, cards, ports):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.plugins import load_general_plugins
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    host = env["VLLM_HOST_IP"]
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, port))
    parser = make_arg_parser(FlexibleArgumentParser())
    defaults = parser.parse_args([])
    cli = parser.parse_args(args)
    cli.model = cli.model_tag
    validate_parsed_serve_args(cli)
    load_general_plugins()
    config = AsyncEngineArgs.from_cli_args(cli).create_engine_config(UsageContext.OPENAI_API_SERVER)
    platform = config.device_config.device_type
    if platform != "npu":
        raise RuntimeError(f"Expected the NPU runtime but resolved {platform}")
    from vllm_ascend.distributed.kv_transfer.utils.utils import get_transfer_timeout_value

    sections = [
        "model_config", "cache_config", "parallel_config", "scheduler_config", "compilation_config",
        "attention_config", "load_config", "offload_config", "observability_config", "kv_transfer_config",
        "additional_config", "speculative_config", "lora_config",
    ]
    result = {
        "command": shlex.join(["vllm", "serve", *args]),
        "defaults": serialize(vars(defaults)),
        "requested_cli": serialize(vars(cli)),
        "resolved": {name: serialize(getattr(config, name)) for name in sections},
        "environment": env,
        "cards": cards,
        "available_static_tcp_ports": sorted(ports),
        "connector": KVConnectorFactory.get_connector_class(config.kv_transfer_config).__module__,
        "ascend_transfer_timeout_ms": get_transfer_timeout_value(),
    }
    model, cache, scheduler, parallel = (
        config.model_config, config.cache_config, config.scheduler_config, config.parallel_config
    )
    fixed = {
        "dtype": (str(model.dtype), "torch.bfloat16"),
        "max_model_len": (model.max_model_len, cli.max_model_len),
        "block_size": (cache.block_size, cli.block_size),
        "cache_dtype": (cache.cache_dtype, cli.kv_cache_dtype),
        "prefix_caching": (cache.enable_prefix_caching, True),
        "chunked_prefill": (scheduler.enable_chunked_prefill, True),
        "gpu_memory_utilization": (cache.gpu_memory_utilization, cli.gpu_memory_utilization),
        "max_num_seqs": (scheduler.max_num_seqs, cli.max_num_seqs),
        "max_num_batched_tokens": (scheduler.max_num_batched_tokens, cli.max_num_batched_tokens),
        "scheduling_policy": (scheduler.policy, cli.scheduling_policy),
        "tp": (parallel.tensor_parallel_size, cli.tensor_parallel_size),
        "dp": (parallel.data_parallel_size, cli.data_parallel_size),
        "pp": (parallel.pipeline_parallel_size, cli.pipeline_parallel_size),
    }
    result["conflicts"] = {
        key: {"requested": requested, "resolved": resolved}
        for key, (resolved, requested) in fixed.items() if resolved != requested
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_dir", type=Path)
    parser.add_argument("instance", choices=("P0", "P1", "D0", "D1"))
    parser.add_argument("action", choices=("resolve", "serve"))
    parser.add_argument("evidence", type=Path)
    options = parser.parse_args()
    args, env, cards, ports = instance_settings(options.config_dir, options.instance)
    os.environ.update(env)
    options.evidence.mkdir(parents=True, exist_ok=True)
    if options.action == "resolve":
        result = resolve(args, env, cards, ports)
        (options.evidence / "resolved_config.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps({key: result[key] for key in (
            "command", "cards", "available_static_tcp_ports", "connector", "conflicts"
        )}, indent=2), flush=True)
        sys.exit(bool(result["conflicts"]))
    command = [str(Path(sys.executable).with_name("vllm")), "serve", *args]
    (options.evidence / "launch_commands.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    runtime_keys = (
        "ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "ASCEND_PROCESS_LOG_PATH", "CC", "CXX",
        "LD_LIBRARY_PATH", "PATH", "PYTHONPATH", "TRITON_CACHE_DIR", "VIRTUAL_ENV",
        "HCCL_BUFFSIZE", "HCCL_ALGO", "HCCL_INTRA_ROCE_ENABLE", "PYTORCH_NPU_ALLOC_CONF",
        "TASK_QUEUE_ENABLE", "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT",
        "ASCEND_TRANSFER_TIMEOUT", "ASCEND_BUFFER_POOL",
    )
    launch_env = {key: os.environ.get(key) for key in runtime_keys} | env
    launch_env["python_executable"] = sys.executable
    (options.evidence / "environment_variables.json").write_text(
        json.dumps(launch_env, indent=2) + "\n", encoding="utf-8"
    )
    (options.evidence / "device_mapping.json").write_text(
        json.dumps(cards, indent=2) + "\n", encoding="utf-8"
    )
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
