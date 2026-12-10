"""Launch EXP2-C.2 engines from the completed EXP2-C launch receipts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys


BASE = Path("/var/tmp/exp2-state-turnover-20261208/runtime")
SOURCE = Path("/var/tmp/exp2-c-20261209-r1")
ENV_SOURCE = Path("/var/tmp/exp2-b-20261209-r1")
CACHE_SEED = Path("/var/tmp/exp2-c2-20261210-r4")
PYTHON = BASE / "venv-abi-diagnostic/bin/python"
STAGE = Path(__file__).resolve().parent
NODES = {
    "host-192-168-0-84": ("192.168.0.84", {"P0": 8100, "P1": 8101}),
    "host-192-168-0-6": ("192.168.0.6", {"D0": 8200, "D1": 8201}),
}
PRIVATE_DIRS = ("P0", "P1", "D0", "D1", "pair0", "pair1")


def process_group(pid):
    result = subprocess.run(["ps", "-o", "pid=,stat=", "-g", str(pid)],
                            check=False, capture_output=True, text=True)
    return [int(row.split()[0]) for row in result.stdout.splitlines()
            if not row.split()[1].startswith("Z")]


def assert_port_free(host, port):
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex((host, port)) == 0:
            raise RuntimeError(f"Port {host}:{port} is already in use")


def normalize_env(root, source_env, role, name, physical):
    env = {key: value for key, value in source_env.items()
           if isinstance(value, str) and key != "python_executable"}
    paths = [str(root / "code"), str(SOURCE / "packages")]
    for item in env.get("PYTHONPATH", "").split(os.pathsep):
        if not item:
            continue
        if item.endswith("/packages"):
            continue
        if "exp2-b-20261209-r1" in item or "exp2-c-20261209-r1" in item:
            continue
        paths.append(item)
    cache_root = CACHE_SEED / name / "vllm-cache"
    if not cache_root.is_dir():
        cache_root = root / name / "vllm-cache"
    env.update(
        PYTHONPATH=os.pathsep.join(paths),
        VLLM_SERVER_DEV_MODE="1",
        VLLM_CACHE_ROOT=str(cache_root),
        EXP2_TRACE_INSTANCE=name,
        EXP2_TRACE_DEVICE_FORWARD="1",
        EXP2_TRACE_ROLE=role,
        EXP2_TRACE_DIR=str(root / name / "trace"),
        EXP2_TRACE_PHYSICAL_DEVICES=json.dumps(
            {str(index): card for index, card in enumerate(physical)}
        ),
        ASCEND_PROCESS_LOG_PATH=str(root / name / "ascend"),
    )
    return env


def rewrite_connector_config(container):
    if container.get("kv_connector") != "MultiConnector":
        raise RuntimeError("EXP2-C launch is not MultiConnector")
    children = container.get("kv_connector_extra_config", {}).get("connectors")
    if not children:
        raise RuntimeError("EXP2-C child connector list is missing")
    by_name = {child["kv_connector"]: child for child in children}
    if set(by_name) != {"OffloadingConnector", "MooncakeConnectorV1"}:
        raise RuntimeError(f"Unexpected EXP2-C children: {sorted(by_name)}")
    cpu = by_name["OffloadingConnector"]
    cpu_config = cpu.get("kv_connector_extra_config", {})
    if cpu_config.get("spec_name") != "NPUOffloadingSpec":
        raise RuntimeError("EXP2-C did not use NPUOffloadingSpec")
    if cpu_config.get("cpu_bytes_to_use") != 256 * 2**30:
        raise RuntimeError("EXP2-C DRAM capacity was not 256 GiB per TP2 instance")
    if cpu_config.get("offload_prompt_only") is not False:
        raise RuntimeError("EXP2-C did not offload Decode-generated blocks")
    mooncake = by_name["MooncakeConnectorV1"]
    # Prefix order is now Offloading then Mooncake for both roles. The patched
    # MultiConnector splits the token range and waits for both selected loaders.
    container["kv_connector_extra_config"]["connectors"] = [cpu, mooncake]
    # Load the external patched class while retaining every other module from
    # the frozen EXP2-C package path used by the existing compilation cache.
    container["kv_connector_module_path"] = "exp2c2_multi_connector"
    return container


def resolve(name, argv, env, blocks, root):
    out = root / name
    script = """
import json, sys
sys.path.insert(0, "/var/tmp/exp2-state-turnover-20261208/runtime/exp2-a1-config/scripts")
from native_config import resolve
result = resolve(sys.argv[1:], {"VLLM_HOST_IP": __import__("os").environ["VLLM_HOST_IP"]}, [], [])
resolved = result["resolved"]
model, cache, graph = resolved["model_config"], resolved["cache_config"], resolved["compilation_config"]
assert not result["conflicts"], result["conflicts"]
assert model["max_model_len"] == 131072 and cache["enable_prefix_caching"]
print("EXP2C2_RESOLVED", json.dumps({
    "model": {"max_model_len": model["max_model_len"], "rope": model["hf_config"]["rope_parameters"]},
    "cache": cache, "graph": graph, "connector": result["connector"],
}))
"""
    with (out / "resolve.log").open("wb") as stream:
        result = subprocess.run(
            [str(PYTHON), "-c", script, *argv[argv.index("serve") + 1:]],
            env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=120,
        )
    if result.returncode or "EXP2C2_RESOLVED" not in (out / "resolve.log").read_text(errors="replace"):
        raise RuntimeError(f"{name}: configuration did not resolve; inspect {out}/resolve.log")


def engine_plans(root, engines, host, physical_map):
    plans = {}
    for name, port in engines.items():
        assert_port_free(host, port)
        source = SOURCE / name
        payload = json.loads((source / "launch_config.json").read_text())
        argv = payload["argument_vector"]
        index = argv.index("--kv-transfer-config") + 1
        config = json.loads(argv[index])
        if config.get("engine_id") != name:
            raise RuntimeError(f"{name}: source launch identity mismatch")
        rewrite_connector_config(config)
        argv[index] = json.dumps(config, separators=(",", ":"))
        blocks = int(payload["hbm_blocks"])
        if blocks not in (3388, 3415):
            raise RuntimeError(f"{name}: unexpected HBM block count {blocks}")
        env_source = json.loads((ENV_SOURCE / name / "environment_variables.json").read_text())
        mapping = json.loads((ENV_SOURCE / name / "device_mapping.json").read_text())
        physical = [card["physical_id"] for card in mapping]
        if physical != physical_map[name]:
            raise RuntimeError(f"{name}: device mapping changed: {physical} != {physical_map[name]}")
        env = normalize_env(root, env_source, "prefill" if name.startswith("P") else "decode", name, physical)
        env["EXP2_TRACE_CONFIG_HASH"] = hashlib.sha256(argv[index].encode()).hexdigest()
        out = root / name
        out.mkdir()
        (out / "trace").mkdir()
        (out / "ascend").mkdir()
        (out / "vllm-cache").mkdir()
        resolve(name, argv, env, blocks, root)
        (out / "launch_config.json").write_text(json.dumps({
            "argument_vector": argv,
            "connector_config": config,
            "hbm_blocks": blocks,
            "device_mapping": mapping,
            "source_run": SOURCE.name,
            "source_launch_sha256": hashlib.sha256((source / "launch_config.json").read_bytes()).hexdigest(),
        }, indent=2) + "\n")
        plans[name] = (argv, env)
    return plans


def proxy_plans(root, host, engines):
    plans = {}
    env_source = json.loads((ENV_SOURCE / "P0/environment_variables.json").read_text())
    for index in range(2):
        name = f"pair{index}"
        port = 8000 + index
        assert_port_free(host, port)
        source_script = SOURCE / name / "exp2_native_proxy.py"
        out = root / name
        out.mkdir()
        (out / "trace").mkdir()
        script = out / source_script.name
        shutil.copyfile(source_script, script)
        argv = [
            str(PYTHON), str(script), "--host", host, "--port", str(port),
            "--prefiller-hosts", "192.168.0.84", "--prefiller-ports", str(8100 + index),
            "--decoder-hosts", "192.168.0.6", "--decoder-ports", str(8200 + index),
        ]
        env = normalize_env(root, env_source, "prefill", name, [3, 4, 5, 6])
        env["EXP2_TRACE_DIR"] = str(out / "trace")
        plans[name] = (argv, env)
    return plans


def check_cards(engines):
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    for name in engines:
        mapping = json.loads((ENV_SOURCE / name / "device_mapping.json").read_text())
        for card in mapping:
            physical = card["physical_id"]
            if f"No running processes found in NPU {physical} " not in smi:
                raise RuntimeError(f"{name}: physical NPU {physical} is occupied")
    return smi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.exists():
        raise RuntimeError(f"refusing to overwrite existing run root {root}")
    os.umask(0o077)
    host, engines = NODES[socket.gethostname()]
    first_engine = next(iter(engines))
    bootstrap = json.loads((ENV_SOURCE / first_engine / "environment_variables.json").read_text())
    os.environ.update({key: value for key, value in bootstrap.items()
                       if isinstance(value, str) and key != "python_executable"})
    physical_map = {}
    for name in engines:
        mapping = json.loads((ENV_SOURCE / name / "device_mapping.json").read_text())
        physical_map[name] = [card["physical_id"] for card in mapping]
    smi = check_cards(engines)
    root.mkdir()
    (root / "npu-smi-before.txt").write_text(smi)
    (root / "code").mkdir()
    for source in STAGE.iterdir():
        if source.is_file() and source.suffix in {".py", ".sh"}:
            shutil.copyfile(source, root / "code" / source.name)
    patch_tool = root / "code/instrument_multi_connector.py"
    multi = root / "code/exp2c2_multi_connector.py"
    shutil.copyfile(
        SOURCE / "packages/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py",
        multi,
    )
    subprocess.run([str(PYTHON), str(patch_tool), str(multi),
                    "--patch", str(root / "code/multi_connector-exp2-c2.patch")], check=True)
    plans = engine_plans(root, engines, host, physical_map)
    if host == "192.168.0.84":
        plans |= proxy_plans(root, host, engines)
    for name, (argv, env) in plans.items():
        out = root / name
        with (out / "serve.log").open("xb") as stream:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        (out / "service.pid").write_text(str(process.pid) + "\n")
        print(name, process.pid, flush=True)


if __name__ == "__main__":
    main()
