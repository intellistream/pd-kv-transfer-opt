"""Run the CPU side of clock calibration and save its JSONL receipt."""

import argparse
from pathlib import Path
import subprocess
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("measure_clock", type=Path)
parser.add_argument("address")
parser.add_argument("challenge")
parser.add_argument("port", type=int)
parser.add_argument("output", type=Path)
args = parser.parse_args()
result = subprocess.run([
    sys.executable, str(args.measure_clock), args.address, args.challenge,
    "--port", str(args.port), "--samples", "24",
], check=True, capture_output=True, text=True)
args.output.write_text(result.stdout)
print(args.output)
