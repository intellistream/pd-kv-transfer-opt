"""Deploy the Ascend native CPU tier on the four fixed EXP2-B instances."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener


BASE = Path("/var/tmp/exp2-state-turnover-20261208/runtime")
BEFORE = Path("/var/tmp/exp2-b-20261209-r1")
PYTHON = BASE / "venv-abi-diagnostic/bin/python"
NODES = {
    "host-192-168-0-84": ("192.168.0.84", {"P0": 8100, "P1": 8101}),
    "host-192-168-0-6": ("192.168.0.6", {"D0": 8200, "D1": 8201}),
}


def proc(pid, name):
    return [part.decode() for part in Path(f"/proc/{pid}/{name}").read_bytes().split(b"\0") if part]


def process_group(pid):
    result = subprocess.run(["ps", "-o", "pid=,stat=", "-g", str(pid)],
                            check=False, capture_output=True, text=True)
    return [int(row.split()[0]) for row in result.stdout.splitlines()
            if not row.split()[1].startswith("Z")]


def validate_idle(url):
    with build_opener(ProxyHandler({})).open(url + "/metrics", timeout=5) as response:
        metrics = response.read().decode()
    counts = re.findall(r"^vllm:num_requests_(?:running|waiting)\{[^\n]*\}\s+([\d.]+)$", metrics, re.M)
    if len(counts) != 2 or any(float(value) for value in counts):
        raise RuntimeError(f"Active traffic or no idle receipt for {url}")
    return metrics


def start_snapshot(root, name, port, host):
    old = BEFORE / name
    pid = int((old / "service.pid").read_text())
    argv = proc(pid, "cmdline")
    cli = str(PYTHON.with_name("vllm"))
    if os.getsid(pid) != pid or os.getpgid(pid) != pid or cli not in argv:
        raise RuntimeError(f"{name}: unknown service PID {pid}")
    if argv[argv.index("--port")+1] != str(port) or argv[argv.index("--host")+1] != host:
        raise RuntimeError(f"{name}: wrong HTTP address")
    index = argv.index("--kv-transfer-config") + 1
    baseline = json.loads(argv[index])
    if baseline["kv_connector"] != "MooncakeConnectorV1" or baseline["engine_id"] != name:
        raise RuntimeError(f"{name}: unexpected baseline transfer configuration")
    evidence = root / name
    evidence.mkdir(exist_ok=True)
    (evidence / "previous-idle.metrics").write_text(validate_idle(f"http://{host}:{port}"))
    members = process_group(pid)
    (evidence / "previous-cmdline.json").write_text(json.dumps({
        "pid": pid, "argv": argv, "session_members": members,
    }, indent=2))
    tokens = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", (old / "serve.log").read_text(errors="replace"))
    if len(set(tokens)) != 1:
        raise RuntimeError(f"{name}: prior KV cache capacity was ambiguous")
    capacity_tokens = int(tokens[0].replace(",", ""))
    samples = sorted((old / "trace").glob("events-*.jsonl"))
    blocks = None
    for path in samples:
        with path.open() as source:
            first = next((line for line in source if '"event_type":"' in line and '_pool_sample"' in line), None)
        if first is not None:
            blocks = json.loads(first)["capacity_blocks"] + 1
            break
    if blocks is None or blocks * 128 != capacity_tokens:
        raise RuntimeError(f"{name}: prior allocator and startup capacity did not agree: {blocks}, {capacity_tokens}")
    return pid, argv, index, baseline, blocks, members


def connector_config(baseline, gib):
    cpu = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_buffer_device": "npu",
        "kv_connector_extra_config": {
            "spec_name": "NPUOffloadingSpec",
            "spec_module_path": "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
            "cpu_bytes_to_use": 2 * gib * 2**30,
            "offload_prompt_only": False,
        },
    }
    mooncake = {key: value for key, value in baseline.items() if key != "engine_id"}
    # Mooncake emits a completion for its release-only path. Keep it first on
    # Decode so a release acknowledgement cannot unblock a pending CPU load.
    children = [mooncake, cpu] if baseline["kv_role"] == "kv_consumer" else [cpu, mooncake]
    return {k: v for k, v in baseline.items() if k != "kv_connector_extra_config"} | {
        "kv_connector": "MultiConnector",
        "kv_connector_extra_config": {"connectors": children},
    }


def resolve(root, name, argv, env, blocks):
    kwargs = json.loads(argv[argv.index("--kv-transfer-config") + 1])
    script = """
import json, sys
sys.path.insert(0, "/var/tmp/exp2-state-turnover-20261208/runtime/exp2-a1-config/scripts")
from native_config import resolve
result = resolve(sys.argv[1:], {"VLLM_HOST_IP": __import__("os").environ["VLLM_HOST_IP"]}, [], [])
resolved = result["resolved"]
model, cache, graph = resolved["model_config"], resolved["cache_config"], resolved["compilation_config"]
assert not result["conflicts"], result["conflicts"]
assert model["max_model_len"] == 131072 and cache["enable_prefix_caching"]
print("EXP2C_RESOLVED", json.dumps({
    "model": {"max_model_len": model["max_model_len"], "rope": model["hf_config"]["rope_parameters"]},
    "cache": cache, "graph": graph, "connector": result["connector"],
}))
"""
    out = root / name
    payload = {"argument_vector": argv, "connector_config": kwargs, "hbm_blocks": blocks}
    (out / "launch_config.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (out / "resolve.log").open("wb") as stream:
        result = subprocess.run(
            [str(PYTHON), "-c", script, *argv[argv.index("serve")+1:]], env=env,
            stdout=stream, stderr=subprocess.STDOUT, timeout=120,
        )
    if result.returncode or "EXP2C_RESOLVED" not in (out / "resolve.log").read_text(errors="replace"):
        raise RuntimeError(f"{name}: configuration did not resolve. Inspect {out}/resolve.log")


def stop_previous(plans, label="EXP2-B"):
    for plan in plans.values():
        pid, members = plan[:2]
        if process_group(pid) != members:
            raise RuntimeError(f"{label} process group changed: {pid}")
    for pid, *_ in plans.values():
        os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + 40
    while any(process_group(plan[0]) for plan in plans.values()) and time.monotonic() < deadline:
        time.sleep(1)
    for pid, known, *rest in plans.values():
        remains = process_group(pid)
        if not set(remains) <= set(known):
            raise RuntimeError(f"Process group {pid} gained unknown processes: {remains}")
        if remains:
            os.killpg(pid, signal.SIGKILL)
            print(f"Terminated verified idle {label} process group {pid}: {remains}", flush=True)
    deadline = time.monotonic() + 30
    while any(process_group(plan[0]) for plan in plans.values()):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{label} processes retained their cards")
        time.sleep(1)


def recover(root, name, port, host, gib):
    """Reuse the frozen launch receipt after the statistics registry fix."""
    out = root / name
    pid = int((out / "service.pid").read_text())
    members = process_group(pid)
    payload = json.loads((out / "launch_config.json").read_text())
    argv = payload["argument_vector"]
    index = argv.index("--kv-transfer-config") + 1
    original = json.loads(argv[index])
    if argv[argv.index("--port") + 1] != str(port) or original["engine_id"] != name:
        raise RuntimeError(f"{name}: unexpected saved EXP2-C launch identity")
    baseline, = [child for child in original["kv_connector_extra_config"]["connectors"]
                 if child["kv_connector"] == "MooncakeConnectorV1"]
    config = connector_config(baseline | {"engine_id": name}, gib)
    env = os.environ.copy()
    if members:
        live = proc(pid, "cmdline")
        if os.getsid(pid) != pid or live != argv:
            raise RuntimeError(f"{name}: live process does not match the saved EXP2-C argv")
        validate_idle(f"http://{host}:{port}")
        env.update(item.split("=", 1) for item in proc(pid, "environ"))
    else:
        saved_env = json.loads((BEFORE / name / "environment_variables.json").read_text())
        env.update({k: v for k, v in saved_env.items() if isinstance(v, str) and k != "python_executable"})
        env.update(VLLM_SERVER_DEV_MODE="1", VLLM_CACHE_ROOT=str(BEFORE / name / "vllm-cache"),
                   EXP2_TRACE_INSTANCE=name, EXP2_TRACE_DEVICE_FORWARD="1",
                   EXP2_TRACE_ROLE="prefill" if name.startswith("P") else "decode")
        cards = json.loads((BEFORE / name / "device_mapping.json").read_text())
        env["EXP2_TRACE_PHYSICAL_DEVICES"] = json.dumps({
            rank: card["physical_id"] for rank, card in enumerate(cards)
        })
    failed = root / "failed-initial" / name
    if failed.exists():
        raise RuntimeError(f"{name}: compatibility recovery already attempted")
    argv[index] = json.dumps(config, separators=(",", ":"))
    env.update(PYTHONPATH=str(root / "packages") + ":" + env.get("PYTHONPATH", ""),
               EXP2_TRACE_DIR=str(out / "trace"), ASCEND_PROCESS_LOG_PATH=str(out / "ascend"),
               EXP2_TRACE_CONFIG_HASH=hashlib.sha256(argv[index].encode()).hexdigest())
    return pid, members, argv, env, config


def launch_recovery(root, engines, host, gib):
    plans = {name: recover(root, name, port, host, gib) for name, port in engines.items()}
    live = {name: p for name, p in plans.items() if p[1]}
    if live:
        stop_previous(live, "initial EXP2-C")
    cards = {card["physical_id"] for name in engines for card in
             json.loads((BEFORE / name / "device_mapping.json").read_text())}
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    if any(f"No running processes found in NPU {card} " not in smi for card in cards):
        raise RuntimeError("An assigned card remained occupied before recovery")
    for name, (_, _, argv, env, config) in plans.items():
        target = root / name
        failed = root / "failed-initial" / name
        failed.parent.mkdir(exist_ok=True)
        target.rename(failed)
        target.mkdir()
        (target / "trace").mkdir()
        (target / "ascend").mkdir()
        launch = json.loads((failed / "launch_config.json").read_text())
        (target / "launch_config.json").write_text(json.dumps(launch | {
            "argument_vector": argv, "connector_config": config,
            "recovery": "register concrete metrics name and include decode-generated blocks",
        }, indent=2))
        with (target / "serve.log").open("xb") as stream:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        (target / "service.pid").write_text(str(process.pid) + "\n")
        print(name, process.pid, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dram_gib_per_rank", type=int, choices=(128, 96))
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    os.umask(0o077)
    host, engines = NODES[socket.gethostname()]
    if args.recover:
        launch_recovery(root, engines, host, args.dram_gib_per_rank)
        return
    snapshots = {name: start_snapshot(root, name, port, host) for name, port in engines.items()}
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    (root / "npu-smi-before.txt").write_text(smi)
    plans = {}
    release_cards = set()
    for name, (pid, argv, index, baseline, blocks, members) in snapshots.items():
        cards = json.loads((BEFORE / name / "device_mapping.json").read_text())
        release_cards.update(card["physical_id"] for card in cards)
        settings = connector_config(baseline, args.dram_gib_per_rank)
        argv[index] = json.dumps(settings, separators=(",", ":"))
        argv.extend(["--num-gpu-blocks-override", str(blocks)])
        out = root / name
        out_trace = out / "trace"
        out_trace.mkdir(exist_ok=True)
        (out / "ascend").mkdir(exist_ok=True)
        env = dict(item.split("=", 1) for item in proc(pid, "environ"))
        pythonpath = env.get("PYTHONPATH", "").replace(str(BEFORE / "packages"), str(root / "packages"))
        env.update(PYTHONPATH=pythonpath, EXP2_TRACE_DIR=str(out_trace),
                   ASCEND_PROCESS_LOG_PATH=str(out / "ascend"),
                   EXP2_TRACE_CONFIG_HASH=hashlib.sha256(argv[index].encode()).hexdigest())
        resolve(root, name, argv, env, blocks)
        plans[name] = (pid, members, argv, env)
    if "P0" in engines:
        for index in range(2):
            name = f"pair{index}"
            previous = BEFORE / name
            pid = int((previous / "service.pid").read_text())
            argv = proc(pid, "cmdline")
            script = previous / "exp2_native_proxy.py"
            if os.getsid(pid) != pid or os.getpgid(pid) != pid or str(script) not in argv:
                raise RuntimeError(f"Unexpected prior {name} proxy process {pid}")
            if argv[argv.index("--port") + 1] != str(8000 + index):
                raise RuntimeError(f"Unexpected prior {name} proxy port")
            out = root / name
            (out / "trace").mkdir(parents=True, exist_ok=True)
            (out / script.name).write_bytes(script.read_bytes())
            argv[argv.index(str(script))] = str(out / script.name)
            env = dict(item.split("=", 1) for item in proc(pid, "environ"))
            env.update(PYTHONPATH=env.get("PYTHONPATH", "").replace(
                str(BEFORE / "packages"), str(root / "packages")),
                EXP2_TRACE_DIR=str(out / "trace"))
            plans[name] = (pid, process_group(pid), argv, env)
    stop_previous(plans)
    for attempt in range(15):
        smi = subprocess.check_output(["npu-smi", "info"], text=True)
        if all(f"No running processes found in NPU {c} " in smi for c in release_cards):
            break
        time.sleep(1)
    else:
        raise RuntimeError("An assigned physical card remained occupied")
    (root / "npu-smi-after-release.txt").write_text(smi)
    for name, (_, _, argv, env) in plans.items():
        out = root / name
        with (out / "serve.log").open("ab") as stream:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        (out / "service.pid").write_text(str(process.pid) + "\n")
        print(name, process.pid, flush=True)


if __name__ == "__main__":
    main()
