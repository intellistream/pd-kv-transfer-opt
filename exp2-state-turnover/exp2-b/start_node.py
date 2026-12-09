"""Start the resolved EXP2-B configuration using the live A.1 service identity."""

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
PREVIOUS = BASE / "exp2-a1-config/evidence/calibration-on-r2"
PYTHON = BASE / "venv-abi-diagnostic/bin/python"
HOSTS = {
    "host-192-168-0-84": ("192.168.0.84", {"P0": 8100, "P1": 8101}, {"pair0": 8000, "pair1": 8001}),
    "host-192-168-0-6": ("192.168.0.6", {"D0": 8200, "D1": 8201}, {}),
}


def proc_items(pid, item):
    return [value.decode() for value in (Path("/proc") / str(pid) / item).read_bytes().split(b"\0") if value]


def previous(name, port, proxy):
    root = PREVIOUS / name
    pid = int((root / "service.pid").read_text())
    if os.getpgid(pid) != pid or os.getsid(pid) != pid:
        raise RuntimeError(f"{name} was not its own experiment process group")
    entry = str(root / "exp2_native_proxy.py") if proxy else str(PYTHON.with_name("vllm"))
    cmdline = proc_items(pid, "cmdline")
    if entry not in cmdline or cmdline[cmdline.index("--port") + 1] != str(port):
        raise RuntimeError(f"Process {pid} did not match {name}")
    if not proxy:
        transfer = json.loads(cmdline[cmdline.index("--kv-transfer-config") + 1])
        if transfer["engine_id"] != name:
            raise RuntimeError(f"Connector identity mismatch for {name}")
    return pid, cmdline


def checked_processes(host, engines, proxies):
    http = build_opener(ProxyHandler({}))
    items = {}
    for name, port in {**engines, **proxies}.items():
        items[name] = previous(name, port, name in proxies)
        if name in engines:
            with http.open(f"http://{host}:{port}/metrics", timeout=4) as result:
                metrics = result.read().decode()
            for metric in ("num_requests_running", "num_requests_waiting"):
                rows = [line for line in metrics.splitlines() if line.startswith(f"vllm:{metric}{{")]
                if not rows or any(float(line.rsplit(None, 1)[-1]) != 0 for line in rows):
                    raise RuntimeError(f"{name} has live traffic or missing metrics for {metric}")
    return items


def create_receipt(root, scripts, names):
    root.mkdir(exist_ok=True)
    for name, (pid, args) in names.items():
        (root / f"{name}.json").write_text(json.dumps({"pid": pid, "argv": args}, indent=2) + "\n")
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    (root / "npu-smi.txt").write_text(smi)
    for name in names:
        if not name.startswith("pair"):
            result = json.loads((scripts / f"{name}-resolved-before-start.json").read_bytes())
            model = result["resolved"]["model_config"]
            actual = model["hf_config"]["rope_parameters"]
            if (model["max_model_len"] != 131072 or actual["rope_type"] != "yarn"
                    or actual["factor"] != 4 or actual["original_max_position_embeddings"] != 32768):
                raise RuntimeError(f"Unverified YaRN configuration for {name}")


def group_alive(group):
    statuses = subprocess.run(
        ["ps", "-o", "stat=", "-g", str(group)], text=True, capture_output=True, check=False
    ).stdout.splitlines()
    return any(status.strip() and not status.strip().startswith("Z") for status in statuses)


def verify_residual_group(root, name, port, pid, argv):
    if (Path("/proc") / str(pid) / "cmdline").exists() and proc_items(pid, "cmdline"):
        if previous(name, port, proxy=False) != (pid, argv):
            raise RuntimeError(f"Previous group identity changed for {name}")
        return
    cards = json.loads((PREVIOUS / name / "device_mapping.json").read_bytes())
    physical = {card["physical_id"] for card in cards}
    mask = ",".join(str(card["smi_logical_id"]) for card in cards)
    original = (root / "a1-before-stop/npu-smi.txt").read_text()
    known_workers = {
        int(member) for card, member in re.findall(
            r"^\|\s*(\d+)\s+\d+\s+\|\s*(\d+)\s+\|\s*VLLMWorker_TP\s+\|", original, re.M)
        if int(card) in physical
    }
    rows = subprocess.check_output(["ps", "-s", str(pid), "-o", "pid=,stat="], text=True).splitlines()
    for row in rows:
        member, status = row.split()
        if status.startswith("Z"):
            continue
        member = int(member)
        if os.getpgid(member) != pid:
            raise RuntimeError(f"Orphan {member} did not match the previous {name} group")
        env = set(proc_items(member, "environ"))
        trace = f"EXP2_TRACE_DIR={PREVIOUS / name / 'trace'}"
        observer = f"EXP2_TRACE_INSTANCE={name}" in env and trace in env
        executable = (Path("/proc") / str(member) / "exe").resolve()
        worker = member in known_workers and executable == PYTHON.resolve() and (
            f"ASCEND_RT_VISIBLE_DEVICES={mask}" in env
        )
        if not observer and not worker:
            raise RuntimeError(f"Orphan {member} did not carry the previous {name} experiment identity")


def start(root, host, engines, proxies, names, *, resume=False):
    sys.path.insert(0, str(BASE / "exp2-a1-config/scripts"))
    from native_config import instance_settings

    config = root / "configs"
    digest = hashlib.sha256()
    for file in sorted(config.glob("*.yaml")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    configured = {name: instance_settings(config, name) for name in engines}
    if any((root / name / "service.pid").exists() for name in names):
        raise RuntimeError("B launch already recorded for this workspace")
    environments = {}
    for name, (pid, _) in names.items():
        if (Path("/proc") / str(pid) / "environ").exists() and proc_items(pid, "environ"):
            environments[name] = dict(entry.split("=", 1) for entry in proc_items(pid, "environ"))
        else:
            saved = json.loads((PREVIOUS / name / "environment_variables.json").read_bytes())
            environments[name] = os.environ.copy() | {
                key: value for key, value in saved.items() if isinstance(value, str) and key != "python_executable"
            }
    for name in proxies:
        os.killpg(names[name][0], signal.SIGTERM)
    for name in engines:
        pid = names[name][0]
        if group_alive(pid):
            os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + (10 if resume else 45)
    while any(group_alive(pid) for pid, _ in names.values()):
        if time.monotonic() >= deadline:
            if not resume:
                raise RuntimeError("Previous experiment process group did not stop")
            break
        time.sleep(1)
    if resume:
        for name, (pid, argv) in names.items():
            if group_alive(pid):
                verify_residual_group(root, name, engines[name], pid, argv)
                os.killpg(pid, signal.SIGKILL)
                with (root / "shutdown-escalation.txt").open("a", encoding="utf-8") as log:
                    log.write(f"{name} process group {pid} still live after repeated SIGTERM. Sent SIGKILL.\n")
        deadline = time.monotonic() + 30
        while any(group_alive(pid) for pid, _ in names.values()):
            if time.monotonic() >= deadline:
                raise RuntimeError("A validated prior process group did not exit")
            time.sleep(1)
    idle = subprocess.check_output(["npu-smi", "info"], text=True)
    (root / "npu-smi-after-a1.txt").write_text(idle)
    for _, _, cards, _ in configured.values():
        for card in cards:
            if f"No running processes found in NPU {card['physical_id']} " not in idle:
                raise RuntimeError(f"Physical card {card['physical_id']} is occupied after A.1 stopped")
    for name in (*engines, *proxies):
        out = root / name
        out.mkdir(exist_ok=False)
        for directory in ("trace", "ascend", "vllm-cache"):
            (out / directory).mkdir()
        env = environments[name]
        env.update(
            PYTHONPATH=str(root / "packages") + ":" + env.get("PYTHONPATH", ""),
            PYTHONDONTWRITEBYTECODE="1",
            EXP2_TRACE_DIR=str(out / "trace"),
            EXP2_TRACE_CONFIG_HASH=digest.hexdigest(),
        )
        if name in engines:
            _, expected_env, cards, _ = configured[name]
            env.update(expected_env)
            env.update(VLLM_SERVER_DEV_MODE="1", VLLM_CACHE_ROOT=str(out / "vllm-cache"),
                       ASCEND_PROCESS_LOG_PATH=str(out / "ascend"),
                       EXP2_TRACE_INSTANCE=name, EXP2_TRACE_DEVICE_FORWARD="1",
                       EXP2_TRACE_ROLE="prefill" if name.startswith("P") else "decode",
                       EXP2_TRACE_PHYSICAL_DEVICES=json.dumps({
                           rank: card["physical_id"] for rank, card in enumerate(cards)
                       }))
            argv = [str(PYTHON), str(BASE / "exp2-a1-config/scripts/native_config.py"),
                    str(config), name, "serve", str(out)]
        else:
            old = names[name][1]
            source_path = PREVIOUS / name / "exp2_native_proxy.py"
            new = out / source_path.name
            new.write_bytes(source_path.read_bytes())
            argv = [str(new) if arg == str(source_path) else arg for arg in old]
        with (out / "serve.log").open("wb") as stream:
            process = subprocess.Popen(
                argv, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        (out / "service.pid").write_text(f"{process.pid}\n")
        print(f"{host} {name} PID={process.pid}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("verify", "start", "resume"))
    args = parser.parse_args()
    host, engines, proxies = HOSTS[socket.gethostname()]
    if args.action == "resume":
        if proxies:
            raise RuntimeError("Resume only supports the interrupted Decode launch")
        names = {}
        for name, port in engines.items():
            receipt = json.loads((args.root / "a1-before-stop" / f"{name}.json").read_bytes())
            pid, argv = receipt["pid"], receipt["argv"]
            if group_alive(pid):
                verify_residual_group(args.root, name, port, pid, argv)
            names[name] = (pid, argv)
        start(args.root, host, engines, proxies, names, resume=True)
        return
    names = checked_processes(host, engines, proxies)
    create_receipt(args.root / "a1-before-stop", args.root, names)
    if args.action == "start":
        start(args.root, host, engines, proxies, names)


if __name__ == "__main__":
    main()
