"""Record the loaded framework, native extension, connector, and model support."""

import importlib
import importlib.metadata
import inspect
import json

import cv2
import mooncake.engine
import numpy as np
import torch
import torch_npu
import transformers
import vllm
import vllm_ascend
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.platforms import current_platform
from vllm.plugins import load_general_plugins
from vllm_ascend.utils import enable_custom_op


def main():
    if not enable_custom_op():
        raise RuntimeError("The Ascend platform failed to enable the built custom operators")
    native = importlib.import_module("vllm_ascend.vllm_ascend_C")
    load_general_plugins()
    cfg = KVTransferConfig(kv_connector="MooncakeConnectorV1", kv_role="kv_producer", kv_buffer_device="npu")
    cls = KVConnectorFactory.get_connector_class(cfg)
    expected = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector"
    if cls.__module__ != expected:
        raise RuntimeError(f"Unexpected MooncakeConnectorV1 implementation {cls.__module__}")

    model = transformers.AutoConfig.from_pretrained("/models/Qwen2.5-14B-Instruct", local_files_only=True)
    if model.architectures != ["Qwen2ForCausalLM"]:
        raise RuntimeError(f"Unexpected architecture {model.architectures}")
    qwen = importlib.import_module("vllm.model_executor.models.qwen2")
    getattr(qwen, model.architectures[0])
    if current_platform.device_type != "npu":
        raise RuntimeError(f"Unexpected vLLM platform {current_platform.device_type}")

    image = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    success, encoded = cv2.imencode(".png", grayscale)
    if not success or not np.array_equal(grayscale, cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)):
        raise RuntimeError("OpenCV color conversion and PNG round-trip failed")

    modules = {
        "vllm": vllm,
        "vllm-ascend": vllm_ascend,
        "torch": torch,
        "torch-npu": torch_npu,
        "transformers": transformers,
        "numpy": np,
        "opencv-python-headless": cv2,
        "mooncake-transfer-engine-npu": mooncake.engine,
    }
    print(json.dumps({
        "modules": {name: {"path": module.__file__, "version": importlib.metadata.version(name)}
                    for name, module in modules.items()},
        "platform": current_platform.device_type,
        "native_extension": native.__file__,
        "connector": inspect.getfile(cls),
        "model_architecture": model.architectures[0],
        "model_implementation": qwen.__file__,
        "opencv_color_conversion_and_png_roundtrip": True,
    }, indent=2))


if __name__ == "__main__":
    main()
