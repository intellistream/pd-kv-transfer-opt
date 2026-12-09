"""Verify the HUST release's native wheels and record their dependency metadata."""

import concurrent.futures
import email
import hashlib
import json
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


RELEASE = "https://github.com/vLLM-HUST/vllm-hust-website/releases/download/engine-wheels-r11-v1/"
TRITON = "https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261019175332/"
TORCH = "https://download-r2.pytorch.org/whl/cpu/"
PYPI = "https://files.pythonhosted.org/packages/"
ASSETS = (
    (RELEASE + "vllm-0.28.1.post1.dev143%2Bgf18cf803c.empty-cp312-cp312-linux_aarch64.whl", "bf824c913a513b66541a85b00055374012bf8c9da2ee8145ec2fc43b641c835f"),
    (RELEASE + "vllm_ascend-0.25.1rc2.dev125%2Bhust.20260903.4.g74f0c0a27-cp312-cp312-linux_aarch64.whl", "d1cbcc7a604681b8c56120d66f09ccbf1ebd2020192b34b54d98deb0f27e5bf4"),
    (TORCH + "torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl", "6f307c2c32d764ffc6ff6893b801fad6d4752f3e67966cb8abf1843427c02604"),
    (PYPI + "cf/74/cfc6bc7d3b251b8e0942ad27e966ac8131e286da73c987a0ff63db451bbe/torch_npu-2.13.0rc1-cp312-cp312-manylinux_2_28_aarch64.whl", "6f7da48ba3db796b06ded6087e1a9a1827af4cada0fb298be76451e5947f10a8"),
    (TORCH + "torchvision-0.28.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl", "2f768c4f6d5adf6d5535061fd69ec44827608bac0e96e12114942a6fdfce1107"),
    (TORCH + "torchaudio-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl", "b9dd2c6ac144001dc6dac38b564c1de73ac26ef0c195d5037c4a94990b0e2b5a"),
    (TRITON + "triton_ascend-3.6.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl", None),
    (PYPI + "6f/67/8d85ca2323233ae3c0365a659c4e52ee1f587b440e4bc577e7d8e4416d0f/transformers-5.14.1-py3-none-any.whl", "9db974c4079ede2d1a3ea7ca5a240df33f2cc26fc2b36ba64c5f2a4f43b6e725"),
    (PYPI + "e1/7c/5dfcc62d60feb97f276d17c269d830e6bff1ee92cec67c7b35786199632f/mooncake_transfer_engine_npu-0.3.11.post1-cp312-cp312-manylinux_2_35_aarch64.whl", "95c8a162bb0a9e75e1f810acfa388da131a4f3fbed3a433a974c752e2e5f71a1"),
)
RELEVANT = (
    "vllm/config/kv_transfer.py", "vllm_ascend/distributed/kv_transfer/__init__.py",
    "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py",
    "vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py",
)


def inspect_asset(directory: Path, source: tuple) -> dict:
    url, expected = source
    filename = urllib.parse.unquote(url.rsplit("/", 1)[-1])
    path = directory / filename
    if not path.exists():
        partial = path.with_suffix(".download")
        with urllib.request.urlopen(url, timeout=70) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, 4 * 2**20)
        partial.replace(path)
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        while data := file.read(4 * 2**20):
            checksum.update(data)
    digest = checksum.hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Published checksum mismatch for {filename}")
    with zipfile.ZipFile(path) as wheel:
        metadata_name = next(x for x in wheel.namelist() if x.endswith(".dist-info/METADATA"))
        metadata = email.message_from_bytes(wheel.read(metadata_name))
        sources = {name: hashlib.sha256(wheel.read(name)).hexdigest() for name in RELEVANT if name in wheel.namelist()}
        return dict(filename=filename, url=url, sha256=digest, published_sha256=expected, bytes=path.stat().st_size,
                    name=metadata["Name"], version=metadata["Version"], requires=metadata.get_all("Requires-Dist", []),
                    source_sha256=sources)


def main() -> None:
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory).free < 17 * 2**30:
        raise RuntimeError("Staging would exceed the experiment's disk budget")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        requests = [(source, pool.submit(inspect_asset, directory, source)) for source in ASSETS]
        for (url, _), request in requests:
            try:
                results.append(request.result())
            except (OSError, ValueError, zipfile.BadZipFile) as error:
                results.append(dict(url=url, error=str(error)))
    (directory / "native-wheels.json").write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        print(json.dumps(result))
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
