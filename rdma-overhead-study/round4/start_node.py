"""Start eight TP1 engines on one role node and the shared Store Master on P."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess


RUNTIME = "/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic"
PACKAGES = str(Path(__file__).resolve().parent.parent / "packages")
SEGMENT_BYTES = 64 * 1024**3


def spawn(argv, env, directory, name):
    with (directory / f"{name}.log").open("xb") as stream:
        process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
    (directory / f"{name}.pid").write_text(f"{process.pid}\n")
    return process


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("P", "D"))
    parser.add_argument("launch", type=Path)
    parser.add_argument("environment", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("code", type=Path)
    parser.add_argument("--hosts", type=Path, required=True)
    args = parser.parse_args()
    hosts = json.loads(args.hosts.read_text())
    key = "prefill" if args.role == "P" else "decode"
    if socket.gethostname() != hosts[f"{key}_hostname"]:
        raise RuntimeError("role/host mismatch")
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True)
    cards = [(int(physical), int(logical)) for physical, logical in
             re.findall(r"^\s*(\d+)\s+0\s+(\d+)\s+Ascend 910B2\s*$", mapping, re.M)]
    if len(cards) != 8 or sorted(logical for _, logical in cards) != list(range(8)):
        raise RuntimeError("expected eight visible 910B2 cards with logical IDs 0..7")
    for physical, _logical in cards:
        if f"No running processes found in NPU {physical} " not in smi:
            raise RuntimeError(f"physical NPU {physical} is occupied")

    args.root.mkdir(parents=True, exist_ok=False)
    (args.root / "npu-before.txt").write_text(smi)
    (args.root / "npu-mapping.txt").write_text(mapping)
    ports = {}
    for physical, _logical in cards:
        status = subprocess.check_output(["npc-hccn-shaper", "get", "-i", str(physical)], text=True).strip()
        match = re.fullmatch(r"bw_limit\[(\d+) Mbps\], bw_max\[(\d+) Mbps\], bw_cur\[(\d+) Mbps\]", status)
        if not match or int(match.group(2)) != 200000 or int(match.group(1)) != 200000:
            raise RuntimeError(f"physical port {physical} is limited or unknown: {status}")
        ports[str(physical)] = status
    (args.root / "shaper-before.json").write_text(json.dumps(ports, indent=2) + "\n")

    env = os.environ.copy()
    env.update({k: v for k, v in json.loads(args.environment.read_text()).items() if isinstance(v, str)})
    for k in tuple(env):
        if k.startswith(("DUAL_PATH_", "EXP2C2_", "EXP2C3_", "RDMA_ROUND3_")):
            env.pop(k, None)
        if k in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
            env.pop(k, None)
    inherited = [p for p in env.get("PYTHONPATH", "").split(":") if p and "/dev/shm/" not in p]
    env.update(PYTHONPATH=":".join([str(args.code.resolve()), PACKAGES, *inherited]),
               PYTHONDONTWRITEBYTECODE="1", VLLM_HOST_IP=hosts[f"{key}_host"],
               RDMA_ROUND4_OBSERVATIONS="1", VLLM_SERVER_DEV_MODE="1",
               HCCL_INTRA_ROCE_ENABLE="1", ASCEND_ENABLE_USE_FABRIC_MEM="0")
    env["MOONCAKE_CONFIG_PATH"] = str(args.root / "store.json")
    env["MOONCAKE_MASTER"] = f"{hosts['prefill_host']}:41861"
    env["MOONCAKE_GLOBAL_SEGMENT_SIZE"] = str(SEGMENT_BYTES)
    store_config = {"metadata_server": "P2PHANDSHAKE", "protocol": "ascend", "device_name": "",
                    "master_server_address": env["MOONCAKE_MASTER"],
                    "global_segment_size": SEGMENT_BYTES, "local_buffer_size": 32 * 1024**2,
                    "preferred_segment": True, "prefer_alloc_in_same_node": True}
    (args.root / "store.json").write_text(json.dumps(store_config, indent=2) + "\n")

    cgroup = Path("/sys/fs/cgroup/memory")
    limit = cgroup / "memory.limit_in_bytes"
    usage = cgroup / "memory.usage_in_bytes"
    if limit.exists() and usage.exists() and int(limit.read_text()) - int(usage.read_text()) < 576 * 2**30:
        raise RuntimeError("less than 576 GiB cgroup headroom for Store and runtime")

    if args.role == "P":
        master = f"{RUNTIME}/bin/mooncake_master"
        spawn([master, f"--rpc_address={hosts['prefill_host']}", "--rpc_port=41861",
               "--metrics_port=41862", "--enable_metric_reporting=true",
               "--default_kv_lease_ttl=11000", "--logtostderr=true"], env, args.root, "master")

    plans = json.loads(args.launch.read_text())
    plans = {k:v for k,v in plans.items() if k.startswith(args.role)}
    if set(plans) != {f"{args.role}{i}" for i in range(8)}:
        raise ValueError("launch plan must contain all eight role engines")
    launch_hash = hashlib.sha256(args.launch.read_bytes()).hexdigest()
    for physical, logical in sorted(cards, key=lambda item: item[1]):
        name = f"{args.role}{logical}"
        directory = args.root / name
        directory.mkdir()
        for child in ("trace", "ascend", "vllm-cache", "tmp", "triton-cache"):
            (directory / child).mkdir()
        worker_env = env.copy()
        worker_env.update(ASCEND_RT_VISIBLE_DEVICES=str(logical),
                          EXP2_TRACE_DIR=str(directory / "trace"),
                          EXP2_TRACE_INSTANCE=name,
                          EXP2_TRACE_ROLE="prefill" if args.role == "P" else "decode",
                          EXP2_TRACE_CONFIG_HASH=launch_hash, EXP2_TRACE_DEVICE_FORWARD="1",
                          EXP2_TRACE_PHYSICAL_DEVICES=json.dumps({"0": physical}),
                          VLLM_CACHE_ROOT=str(directory / "vllm-cache"),
                          TMPDIR=str(directory / "tmp"), TRITON_CACHE_DIR=str(directory / "triton-cache"),
                          ASCEND_PROCESS_LOG_PATH=str(directory / "ascend"))
        (directory / "launch.json").write_text(json.dumps(plans[name], indent=2) + "\n")
        spawn(plans[name]["argv"], worker_env, directory, "serve")
        (directory / "service.pid").write_text((directory / "serve.pid").read_text())
        print(name, "started", flush=True)


if __name__ == "__main__":
    main()
