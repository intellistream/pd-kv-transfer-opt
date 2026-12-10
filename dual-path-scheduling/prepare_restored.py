"""Prepare the recovered C deployment using archived launch configurations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

import deploy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--config-root", type=Path, required=True)
    parser.add_argument("--env-root", type=Path, required=True)
    parser.add_argument("--device-map", required=True, help="JSON engine-to-physical-device mapping")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    host, engines = deploy.NODES[socket.gethostname()]
    devices = {key: list(value) for key, value in json.loads(args.device_map).items()}
    if set(devices) != set(engines) or any(len(ids) != 2 for ids in devices.values()):
        raise RuntimeError("expected exactly two two-card engines for this node")
    assigned = sorted(int(match.group(1)) for path in Path("/dev").glob("davinci*")
                      if (match := re.fullmatch(r"davinci(\d+)", path.name)))
    requested = [int(card) for ids in devices.values() for card in ids]
    if len(set(requested)) != 4 or any(card not in assigned for card in requested):
        raise RuntimeError("requested physical cards differ from the current container assignment")
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    for card in requested:
        if f"No running processes found in NPU {card} " not in smi:
            raise RuntimeError(f"physical NPU {card} is occupied")
    for port in engines.values():
        deploy.assert_port_free(host, port)
    (root / "npu-smi-before.txt").write_text(smi)
    code = root / "code"
    baseline_code = Path("/var/tmp/exp2-c3-20261210-r1/code")
    for name in ("exp2c2_multi_connector.py", "exp2c3_native.so"):
        destination = code / name
        if destination.exists():
            raise FileExistsError(destination)
        shutil.copyfile(baseline_code / name, destination)
    plans = {}
    for name in engines:
        source = args.config_root / name / "launch_config.json"
        config = json.loads(source.read_text())
        argv = list(config["argument_vector"])
        idx = argv.index("--kv-transfer-config") + 1
        connector = json.loads(argv[idx])
        if connector.get("kv_connector_module_path") != "exp2c2_multi_connector":
            raise RuntimeError("archived launch is not the expected split loader")
        connector["kv_connector_module_path"] = "dual_connector"
        argv[idx] = json.dumps(connector, separators=(",", ":"))
        env_source = json.loads((args.env_root / name / "environment_variables.json").read_text())
        physical = devices[name]
        role = "prefill" if name.startswith("P") else "decode"
        env = deploy.normalize_env(root, env_source, role, name, physical)
        # Device visibility uses container ordinals; retain the physical IDs
        # separately for the HCCN and monitoring receipt.
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(assigned.index(card)) for card in physical)
        env.update(EXP2_TRACE_RUN_ID=root.name, EXP2C3_NATIVE=str(code / "exp2c3_native.so"),
                   DUAL_PATH_EXPERIMENT="1", DUAL_PATH_POLICY_FILE=str(root / "policy.json"),
                   EXP2_TRACE_CONFIG_HASH=hashlib.sha256(argv[idx].encode()).hexdigest(),
                   TMPDIR=str(root / "tmp"), TRITON_CACHE_DIR=str(root / name / "triton-cache"))
        if role == "prefill":
            seed = args.config_root / name / "vllm-cache"
            if seed.is_dir() and any(seed.iterdir()):
                env["VLLM_CACHE_ROOT"] = str(seed)
        else:
            # A fresh cache preserves compilation options without trusting a
            # stale artifact from the evicted container.
            env["VLLM_CACHE_ROOT"] = str(root / name / "vllm-cache")
        out = root / name
        out.mkdir(exist_ok=True)
        for dirname in ("trace", "ascend", "vllm-cache", "triton-cache"):
            (out / dirname).mkdir(exist_ok=True)
        config.update(argument_vector=argv, connector_config=connector,
                      device_mapping=[{"physical_id": card, "smi_logical_id": assigned.index(card)}
                                      for card in physical],
                      c3_launch_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      h2d_backend="page-first-dim-exchange",
                      dram_layout="pinned page-first, unchanged capacity",
                      trace_storage="tmpfs mirrored continuously to CPU")
        (out / "launch_config.json").write_text(json.dumps(config, indent=2) + "\n")
        (out / "environment_variables.json").write_text(json.dumps(env, indent=2) + "\n")
        plans[name] = {"argv": argv, "env": env}
    (root / "tmp").mkdir(exist_ok=True)
    if "P0" in engines:
        for name, (argv, env) in deploy.proxy_plans(root, host, engines).items():
            plans[name] = {"argv": argv, "env": env}
    plan = root / "run-plan.json"
    plan.write_text(json.dumps(plans, indent=2) + "\n")
    os.chmod(plan, 0o600)
    (root / "physical-devices.json").write_text(json.dumps(requested) + "\n")
    print(f"prepared {', '.join(engines)} with currently assigned devices", flush=True)


if __name__ == "__main__":
    main()
