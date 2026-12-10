"""Sample a node clock using a private descriptor already on the CPU host."""
import json
from pathlib import Path
import subprocess
import sys

root, label, phase = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
descriptor = json.loads((root / f"clock-{label}-descriptor-private.json").read_text())
with (root / f"clock-{label}-{phase}.jsonl").open("w") as output:
    subprocess.run([sys.executable, str(root / "code/measure_clock.py"),
                    descriptor["address"], descriptor["challenge"], "--port",
                    str(descriptor["port"])], stdout=output, check=True)
print(f"{label} clock sampled", flush=True)
