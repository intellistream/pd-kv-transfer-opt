"""Record resolved per-rank launches and registered Store capacity evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("P", "D"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    engines = []
    for rank in range(8):
        directory = args.root / f"{args.role}{rank}"
        pid = int((directory / "service.pid").read_text())
        raw = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
        env = dict(item.decode().split("=", 1) for item in raw if b"=" in item)
        engines.append({"engine_id": directory.name, "pid": pid,
                        "launch": json.loads((directory / "launch.json").read_text()),
                        "communication_environment": {k: env.get(k) for k in
                            ("HCCL_INTRA_ROCE_ENABLE", "ASCEND_ENABLE_USE_FABRIC_MEM",
                             "ASCEND_RT_VISIBLE_DEVICES", "MOONCAKE_GLOBAL_SEGMENT_SIZE", "MOONCAKE_MASTER")}})
    segment_bytes = 64 * 1024**3
    data = {"role": args.role, "wall_ns": time.time_ns(),
            "layout": {"id": "two-sided-512gib-per-host-tp1/v1",
                       "workers": {"P": 8, "D": 8},
                       "segment_bytes": segment_bytes,
                       "capacity_bytes": {"P": 8 * segment_bytes, "D": 8 * segment_bytes},
                       "global_capacity_bytes": 16 * segment_bytes},
            "engines": engines,
            "store_config": json.loads((args.root / "store.json").read_text()),
            "npu_mapping": (args.root / "npu-mapping.txt").read_text(),
            "port_settings_before": json.loads((args.root / "shaper-before.json").read_text())}
    code = Path(__file__).parent
    files = [code / name for name in ("sitecustomize.py", "observations.py", "start_node.py", "generate_launch.py")]
    data["overlay_sha256"] = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    (args.root / "state.json").write_text(json.dumps(data, indent=2) + "\n")
    with (args.root / f"{args.role}0/trace/deployment-snapshot.jsonl").open("x") as stream:
        stream.write(json.dumps({"event_type": "deployment_snapshot", "payload": data}) + "\n")
    print("deployment snapshot archived", args.role)


if __name__ == "__main__":
    main()
