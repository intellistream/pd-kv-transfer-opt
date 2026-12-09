"""Confirm the running vLLM workers own the planned physical devices."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("instances", nargs="+")
    options = parser.parse_args()
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    process_info = {}
    for line in smi.splitlines():
        fields = [field.strip() for field in line.strip().strip("|").split("|")]
        if len(fields) == 5 and fields[0].split() and fields[0].split()[0].isdigit() and fields[-1].isdigit():
            process_info[int(fields[-1])] = int(fields[0].split()[0])
    for name in options.instances:
        output = options.evidence_root / name
        evidence = json.loads((output / "resolved_config.json").read_text())
        log = (output / "serve.log").read_text(errors="replace")
        matches = {(int(rank), int(pid)) for rank, pid in re.findall(r"\(Worker_TP(\d+) pid=(\d+)\)", log)}
        ranks = []
        for rank, pid in sorted(matches):
            expected = evidence["cards"][rank]
            observed = process_info.get(pid)
            if observed != expected["physical_id"]:
                raise RuntimeError(f"{name} rank {rank}: expected NPU {expected['physical_id']}, observed {observed}")
            memory_policy = Path(f"/proc/{pid}/numa_maps").read_text().splitlines()[0].split()[1]
            ranges = re.findall(rf"\b{pid} transfer_executor_base\.cpp:[^\n]*length:(\d+), mem type:device", log)
            ranks.append(dict(expected, rank=rank, worker_pid=pid, actual_physical_id=observed,
                              cpu_affinity=sorted(os.sched_getaffinity(pid)),
                              memory_policy=memory_policy, registered_device_bytes=sum(map(int, ranges))))
        if len(ranks) != len(evidence["cards"]) or any(not r["registered_device_bytes"] for r in ranks):
            raise RuntimeError(f"{name} lacks readback of all expected workers or their device registrations")
        engine_lines = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
        result = {
            "requested_and_resolved_source": "resolved_config.json",
            "engine_log_config": engine_lines[-1] if engine_lines else None,
            "device_map": ranks,
            "observed_worker_binding_skips": [line for line in log.splitlines() if "Bind cpus failed" in line],
        }
        (output / "effective_config.yaml").write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")
        (output / "worker_affinity.json").write_text(json.dumps(ranks, indent=2) + "\n", encoding="utf-8")
        (output / "device_mapping.json").write_text(json.dumps(ranks, indent=2) + "\n", encoding="utf-8")
        (output / "config_diff.json").write_text(json.dumps(evidence["conflicts"], indent=2) + "\n", encoding="utf-8")
        print(name, [(r["rank"], r["actual_physical_id"], r["registered_device_bytes"]) for r in ranks], flush=True)


if __name__ == "__main__":
    main()
