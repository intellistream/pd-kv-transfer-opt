"""Analyze the recovered C arm together with archived A/B client evidence."""
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve(strict=True)
historical = Path(sys.argv[2]).resolve(strict=True)
code = root / "code"
steps = [
    ("analysis", ["analyze.py", str(root), "--available-d-arms", "C"]),
    ("historical-p-ports", ["historical_p_ports.py", str(root), str(historical)]),
    ("validation", ["validate_results.py", str(root)]),
    ("plot", ["plot.py", str(root)]),
]
for label, args in steps:
    with (root / f"{label}-step.log").open("w") as log:
        subprocess.run([sys.executable, str(code / args[0]), *args[1:]],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(label + " complete", flush=True)
