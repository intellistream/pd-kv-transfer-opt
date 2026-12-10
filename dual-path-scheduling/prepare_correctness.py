"""Add an output-token digest to the frozen two-round service check."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
source = args.source.read_text(encoding="utf-8")
old = '"output_tokens": len(ids), "finish_reason": finish_reason}'
new = ('"output_tokens": len(ids), "finish_reason": finish_reason, '
       '"output_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}')
if source.count(old) != 1:
    raise RuntimeError("unexpected frozen correctness script")
args.destination.write_text(source.replace(old, new), encoding="utf-8")
