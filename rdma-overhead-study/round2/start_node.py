"""Start the experiment's eight isolated TP1 services on one authorized node."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from study_hosts import load_hosts

MODEL = Path("/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B")
PACKAGES = "/var/tmp/exp2-c-20261209-r1/packages"


def assert_ports_free(address, ports):
    for port in ports:
        with socket.socket() as test:
            test.bind((address, port))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("launch", type=Path)
    parser.add_argument("private_environment", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("code", type=Path)
    parser.add_argument("--hosts", type=Path, required=True)
    args = parser.parse_args()
    hostname = socket.gethostname()
    hosts = load_hosts(args.hosts)
    nodes = {hosts["prefill_hostname"]: ("P", hosts["prefill_host"]),
             hosts["decode_hostname"]: ("D", hosts["decode_host"])}
    if hostname not in nodes:
        raise RuntimeError("unknown or unauthorized experiment host")
    role, host = nodes[hostname]
    launch = json.loads(args.launch.read_text())
    if json.loads((MODEL / ".rdma-study-model-ready.json").read_text()) != {
        "repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"
    }:
        raise RuntimeError("model verification receipt is absent or incorrect")
    if not Path(PACKAGES).is_dir():
        raise RuntimeError("the archived EXP2-C package directory is missing")
    smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=30)
    for rank in range(8):
        if f"No running processes found in NPU {rank} " not in smi:
            raise RuntimeError(f"NPU {rank} is occupied or its status is unknown")
        if not re.search(rf"^\s*{rank}\s+0\s+{rank}\s+Ascend 910B2\s*$", mapping, re.M):
            raise RuntimeError(f"NPU {rank} physical/logical mapping did not match")
    ports = [(8100 if role == "P" else 8200) + rank for rank in range(8)]
    ports += [(20000 if role == "P" else 22000) + rank for rank in range(8)]
    assert_ports_free(host, ports)
    env_source = json.loads(args.private_environment.read_text())
    base_env = os.environ.copy()
    base_env.update({k: v for k, v in env_source.items() if isinstance(v, str)})
    for key in tuple(base_env):
        if key.startswith(("DUAL_PATH_", "EXP2C2_", "EXP2C3_")):
            base_env.pop(key, None)
    if base_env.get("VLLM_HOST_IP") != host:
        raise RuntimeError("archived environment belongs to a different node")
    args.root.mkdir(parents=True, exist_ok=False)
    (args.root / "npu-before.txt").write_text(smi)
    (args.root / "npu-mapping.txt").write_text(mapping)
    # Read the eight ports without changing the existing driver settings.
    shaper = {}
    for rank in range(8):
        output = subprocess.check_output(["npc-hccn-shaper", "get", "-i", str(rank)],
                                         text=True, timeout=20).strip()
        match = re.fullmatch(r"bw_limit\[(\d+) Mbps\], bw_max\[(\d+) Mbps\], bw_cur\[(\d+) Mbps\]", output)
        if not match or not (match.group(1) == match.group(2) == match.group(3)):
            raise RuntimeError(f"port {rank} is rate limited or could not be verified: {output}")
        shaper[str(rank)] = output
    (args.root / "shaper-before.json").write_text(json.dumps(shaper, indent=2) + "\n")
    code_hash = hashlib.sha256(args.launch.read_bytes()).hexdigest()
    for rank in range(8):
        name = f"{role}{rank}"
        plan = launch[name]
        if plan["role"] != role or plan["rank"] != rank or plan["visible_device"] != str(rank):
            raise RuntimeError(f"invalid launch identity for {name}")
        directory = args.root / name
        directory.mkdir()
        for subdir in ("trace", "ascend", "vllm-cache", "tmp", "triton-cache"):
            (directory / subdir).mkdir()
        env = base_env.copy()
        inherited = [p for p in env.get("PYTHONPATH", "").split(":")
                     if p and "/dev/shm/" not in p
                     and "exp2-b-20261209-r1/packages" not in p]
        env.update(
            PYTHONPATH=":".join([str(args.code.resolve()), PACKAGES, *inherited]),
            PYTHONDONTWRITEBYTECODE="1", ASCEND_RT_VISIBLE_DEVICES=str(rank),
            VLLM_SERVER_DEV_MODE="1", VLLM_CACHE_ROOT=str(directory / "vllm-cache"),
            TMPDIR=str(directory / "tmp"), TRITON_CACHE_DIR=str(directory / "triton-cache"),
            ASCEND_PROCESS_LOG_PATH=str(directory / "ascend"),
            EXP2_TRACE_DIR=str(directory / "trace"), EXP2_TRACE_INSTANCE=name,
            EXP2_TRACE_ROLE="prefill" if role == "P" else "decode",
            EXP2_TRACE_CONFIG_HASH=code_hash, EXP2_TRACE_DEVICE_FORWARD="1",
            EXP2_TRACE_PHYSICAL_DEVICES=json.dumps({"0": rank}),
            RDMA_STUDY_REMOTE_ONLY="1" if role == "D" else "0",
        )
        if role == "P":
            native = Path("/var/tmp/exp2-c3-20261210-r1/code/exp2c3_native.so")
            if not native.is_file():
                raise RuntimeError("the existing 2-D H2D operator is unavailable")
            env.update(DUAL_PATH_EXPERIMENT="1", EXP2C3_NATIVE=str(native))
        argv = plan["argv"]
        (directory / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
        with (directory / "serve.log").open("xb") as stream:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        (directory / "service.pid").write_text(str(process.pid) + "\n")
        print(name, "started", flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main()
