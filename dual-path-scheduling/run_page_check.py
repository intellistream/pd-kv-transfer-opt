"""Run the byte-exact check with the C.3 node environment."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import deploy

host = socket.gethostname()
_, engines = deploy.NODES[host]
name = next(iter(engines))
stage = Path(__file__).resolve().parent
baseline = Path(sys.argv[1]).resolve(strict=True)
saved = json.loads((deploy.ENV_SOURCE / name / "environment_variables.json").read_text())
env = os.environ.copy()
env.update({key: value for key, value in saved.items()
            if isinstance(value, str) and key != "python_executable"})
env["PYTHONPATH"] = str(stage) + ":" + str(deploy.SOURCE / "packages") + ":" + env.get("PYTHONPATH", "")
env["EXP2C3_NATIVE"] = str(baseline / "code/exp2c3_native.so")
env.pop("DUAL_PATH_EXPERIMENT", None)
subprocess.run([str(deploy.PYTHON), str(stage / "check_page_first.py")], env=env, check=True)
