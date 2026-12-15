"""Run one teacher-forcing-enabled R3 pull proxy for each fixed pair."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess

from study_hosts import load_hosts

RUNTIME = "/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic/bin/python"
PACKAGES = str(Path(__file__).resolve().parent.parent / "packages")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("code", type=Path)
    parser.add_argument("private_environment", type=Path)
    parser.add_argument("--hosts", type=Path, required=True)
    args = parser.parse_args()
    hosts = load_hosts(args.hosts)
    if socket.gethostname() != hosts["prefill_hostname"]:
        raise RuntimeError("proxy host differs from the P node")
    env = os.environ.copy()
    env.update({k: v for k, v in json.loads(args.private_environment.read_text()).items() if isinstance(v, str)})
    inherited = [p for p in env.get("PYTHONPATH", "").split(":") if p and "/dev/shm/" not in p]
    env.update(PYTHONPATH=":".join([str(args.code.resolve()), PACKAGES, *inherited]),
               PYTHONDONTWRITEBYTECODE="1", EXP2_TRACE_DIR=str(args.root / "proxy-trace"),
               EXP2_TRACE_ROLE="proxy", EXP2_TRACE_INSTANCE="proxy")
    (args.root / "proxy-trace").mkdir(parents=True)
    for rank in range(8):
        name = f"pair{rank}"
        port = 8000 + rank
        with socket.socket() as sock:
            sock.bind((hosts["prefill_host"], port))
        directory = args.root / name
        directory.mkdir()
        (directory / "trace").mkdir()
        worker_env = env.copy()
        worker_env.update(TMPDIR=str(directory), EXP2_TRACE_DIR=str(directory / "trace"),
                          EXP2_TRACE_INSTANCE=name)
        argv = [RUNTIME, str(args.code / "exp2_native_proxy.py"), "--host", hosts["prefill_host"],
                "--port", str(port), "--prefiller-hosts", hosts["prefill_host"],
                "--prefiller-ports", str(8100 + rank), "--decoder-hosts", hosts["decode_host"],
                "--decoder-ports", str(8200 + rank), "--max-retries", "0", "--workers", "1"]
        (directory / "launch.json").write_text(json.dumps({"argv": argv}, indent=2) + "\n")
        with (directory / "serve.log").open("xb") as stream:
            process = subprocess.Popen(argv, env=worker_env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        (directory / "service.pid").write_text(f"{process.pid}\n")
        print(name, "started", flush=True)


if __name__ == "__main__":
    main()
