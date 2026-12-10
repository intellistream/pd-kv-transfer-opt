"""Compile the pinned HiCache operator and launch the frozen C.2 service argv."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import deploy


def compile_operator(stage, env):
    base = deploy.BASE
    site = base / "venv-abi-diagnostic/lib/python3.12/site-packages"
    sysroot = base / "build-tools/sysroot"
    cann = base / "cann/vendor/usr/local/Ascend/cann-9.1.0/aarch64-linux"
    abi = subprocess.check_output(
        [str(deploy.PYTHON), "-c", "import torch; print(int(torch.compiled_with_cxx11_abi()))"],
        env=env, text=True,
    ).strip()
    command = [
        str(sysroot / "usr/bin/g++"), f"--sysroot={sysroot}", f"-B{sysroot}/usr/bin/",
        "-std=c++20", "-O2", "-shared", "-fPIC", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-I{site}/torch/include", f"-I{site}/torch_npu/include", f"-I{cann}/include",
        str(stage / "native.cpp"), f"-L{site}/torch/lib", f"-L{site}/torch_npu/lib",
        f"-L{cann}/lib64", "-ltorch_npu", "-ltorch_cpu", "-lc10", "-lascendcl",
        "-o", str(stage / "exp2c3_native.so"),
    ]
    (stage / "build-command.json").write_text(json.dumps(command, indent=2) + "\n")
    env = dict(env)
    env["LD_LIBRARY_PATH"] = f"{sysroot}/usr/lib/aarch64-linux-gnu:" + env.get("LD_LIBRARY_PATH", "")
    with (stage / "build.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--c2-node", type=Path, default=Path("/var/tmp/exp2-c2-20261210-r6"))
    parser.add_argument("--fresh-compile-cache", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    baseline = args.c2_node.resolve(strict=True)
    stage = Path(__file__).resolve().parent
    os.umask(0o077)
    address, engines = deploy.NODES[deploy.socket.gethostname()]
    smi = deploy.check_cards(engines)
    for name, port in engines.items():
        deploy.assert_port_free(address, port)
    bootstrap = json.loads((deploy.ENV_SOURCE / next(iter(engines)) /
                            "environment_variables.json").read_text())
    os.environ.update({key: value for key, value in bootstrap.items()
                       if isinstance(value, str) and key != "python_executable"})
    subprocess.run(["sha256sum", "-c", "upstream.sha256"], cwd=stage, check=True)
    compile_operator(stage, os.environ.copy())
    root.mkdir()
    code = root / "code"
    code.mkdir()
    (root / "npu-smi-before.txt").write_text(smi)
    for file in stage.iterdir():
        if file.is_file() and not file.name.endswith(".log"):
            shutil.copyfile(file, code / file.name)
    shutil.copyfile(baseline / "code/exp2c2_multi_connector.py", code / "exp2c2_multi_connector.py")
    for path in (stage / "build.log",):
        shutil.copyfile(path, code / path.name)
    plans = {}
    for name in engines:
        source = baseline / name / "launch_config.json"
        config = json.loads(source.read_text())
        physical = [card["physical_id"] for card in config["device_mapping"]]
        role = "prefill" if name.startswith("P") else "decode"
        env_source = json.loads((deploy.ENV_SOURCE / name / "environment_variables.json").read_text())
        env = deploy.normalize_env(root, env_source, role, name, physical)
        if args.fresh_compile_cache:
            env["VLLM_CACHE_ROOT"] = str(root / name / "vllm-cache")
        env["EXP2_TRACE_RUN_ID"] = root.name
        env["EXP2C3_NATIVE"] = str(code / "exp2c3_native.so")
        argv = config["argument_vector"]
        config_json = argv[argv.index("--kv-transfer-config") + 1]
        env["EXP2_TRACE_CONFIG_HASH"] = hashlib.sha256(config_json.encode()).hexdigest()
        out = root / name
        out.mkdir()
        for dirname in ("trace", "ascend", "vllm-cache"):
            (out / dirname).mkdir()
        config["c2_launch_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        config["h2d_backend"] = "sgl-dim-exchange"
        config["h2d_scratch"] = "one reusable pinned page-first buffer per rank"
        config["hbm_backing"] = "existing vLLM standardized backing, verified packed pitch"
        (out / "launch_config.json").write_text(json.dumps(config, indent=2) + "\n")
        plans[name] = argv, env
    if "P0" in engines:
        plans.update(deploy.proxy_plans(root, address, engines))
    for name, (argv, env) in plans.items():
        with (root / name / "serve.log").open("xb") as log:
            pid = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True).pid
        (root / name / "service.pid").write_text(f"{pid}\n")
        print(name, pid, flush=True)
    subprocess.run(["python3", str(code / "start_sampler.py"), str(root)], check=True)


if __name__ == "__main__":
    main()
