"""Start one archived native proxy for each fixed P/D pair."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess

from study_hosts import load_hosts

PYTHON = "/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic/bin/python"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("code", type=Path)
    parser.add_argument("private_environment", type=Path)
    parser.add_argument("--hosts", type=Path, required=True)
    args = parser.parse_args()
    hosts = load_hosts(args.hosts)
    if socket.gethostname() != hosts["prefill_hostname"]:
        raise RuntimeError("proxies must run on the designated P host")
    env_source = json.loads(args.private_environment.read_text())
    base_env = os.environ.copy()
    base_env.update({k: v for k, v in env_source.items() if isinstance(v, str)})
    for key in tuple(base_env):
        if key.startswith(("DUAL_PATH_", "EXP2C2_", "EXP2C3_")):
            base_env.pop(key, None)
    for rank in range(4):
        with socket.socket() as sock:
            sock.bind((hosts["prefill_host"], 8000 + rank))
    for rank in range(4):
        name = f"pair{rank}"
        directory = args.root / name
        directory.mkdir()
        (directory / "trace").mkdir()
        env = base_env.copy()
        inherited = [p for p in env.get("PYTHONPATH", "").split(":") if p and "/dev/shm/" not in p]
        env.update(PYTHONPATH=":".join([str(args.code.resolve()),
                   "/var/tmp/exp2-c-20261209-r1/packages", *inherited]),
                   TMPDIR=str(directory),
                   RDMA_STUDY_REMOTE_ONLY="0", RDMA_ROUND3_OBSERVATIONS="0", EXP2_TRACE_DIR=str(directory / "trace"),
                   EXP2_TRACE_INSTANCE=name, EXP2_TRACE_ROLE="proxy")
        argv = [PYTHON, str(args.code / "exp2_native_proxy.py"),
                "--host", hosts["prefill_host"], "--port", str(8000 + rank),
                "--prefiller-hosts", hosts["prefill_host"], "--prefiller-ports", str(8100 + rank),
                "--decoder-hosts", hosts["decode_host"], "--decoder-ports", str(8200 + rank),
                "--max-retries", "0", "--workers", "1"]
        (directory / "launch.json").write_text(json.dumps({"argv": argv}, indent=2) + "\n")
        with (directory / "serve.log").open("xb") as stream:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        (directory / "service.pid").write_text(str(process.pid) + "\n")
        print(name, "started", flush=True)


if __name__ == "__main__":
    main()
