"""Deploy one node using frozen C.3 launch receipts and experiment overlay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import deploy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--c3-node", type=Path, required=True)
    parser.add_argument("--fresh-compile-cache", action="store_true")
    args = parser.parse_args()
    root, baseline = args.root.resolve(), args.c3_node.resolve(strict=True)
    host, engines = deploy.NODES[deploy.socket.gethostname()]
    if root.exists():
        raise RuntimeError(f"refusing to overwrite {root}")
    os.umask(0o077)
    smi = deploy.check_cards(engines)
    for port in engines.values():
        deploy.assert_port_free(host, port)
    root.mkdir()
    code = root / "code"
    code.mkdir()
    (root / "npu-smi-before.txt").write_text(smi)
    stage = Path(__file__).resolve().parent
    for item in stage.iterdir():
        if item.is_file() and item.suffix == ".py":
            shutil.copyfile(item, code / item.name)
    for name in ("exp2c2_multi_connector.py", "exp2c3_native.so"):
        shutil.copyfile(baseline / "code" / name, code / name)
    policy_file = root / "policy.json"
    policy_file.write_text(json.dumps({"generation": 1, "policy": "remote-only"}) + "\n")
    plans = {}
    for name in engines:
        source = baseline / name / "launch_config.json"
        config = json.loads(source.read_text())
        argv = list(config["argument_vector"])
        idx = argv.index("--kv-transfer-config") + 1
        connector = json.loads(argv[idx])
        if connector.get("kv_connector_module_path") != "exp2c2_multi_connector":
            raise RuntimeError("C.3 connector is not the expected C.2 split loader")
        connector["kv_connector_module_path"] = "dual_connector"
        argv[idx] = json.dumps(connector, separators=(",", ":"))
        physical = [entry["physical_id"] for entry in config["device_mapping"]]
        role = "prefill" if name.startswith("P") else "decode"
        bootstrap = json.loads((deploy.ENV_SOURCE / name / "environment_variables.json").read_text())
        env = deploy.normalize_env(root, bootstrap, role, name, physical)
        env.update(EXP2_TRACE_RUN_ID=root.name, EXP2C3_NATIVE=str(code / "exp2c3_native.so"),
                   DUAL_PATH_EXPERIMENT="1", DUAL_PATH_POLICY_FILE=str(policy_file),
                   EXP2_TRACE_CONFIG_HASH=hashlib.sha256(argv[idx].encode()).hexdigest())
        c3_cache = baseline / name / "vllm-cache"
        if args.fresh_compile_cache:
            env["VLLM_CACHE_ROOT"] = str(root / name / "vllm-cache")
        elif c3_cache.is_dir() and any(c3_cache.iterdir()):
            env["VLLM_CACHE_ROOT"] = str(c3_cache)
        out = root / name
        out.mkdir()
        for dirname in ("trace", "ascend", "vllm-cache"):
            (out / dirname).mkdir()
        config.update(argument_vector=argv, connector_config=connector,
                      c3_launch_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      h2d_backend="page-first-dim-exchange",
                      dram_layout="pinned page-first, original block capacity",
                      policy_control_file=str(policy_file))
        (out / "launch_config.json").write_text(json.dumps(config, indent=2) + "\n")
        plans[name] = argv, env
    if "P0" in engines:
        plans.update(deploy.proxy_plans(root, host, engines))
    for name, (argv, env) in plans.items():
        with (root / name / "serve.log").open("xb") as log:
            pid = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True).pid
        (root / name / "service.pid").write_text(f"{pid}\n")
        print(name, pid, flush=True)
    subprocess.run(["python3", str(code / "start_sampler.py"), str(root)], check=True)


if __name__ == "__main__":
    main()
