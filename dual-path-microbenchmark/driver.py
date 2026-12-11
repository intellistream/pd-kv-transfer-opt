"""Run the prescribed matrix with four D ranks and record full trial receipts."""
import json
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

from layout import GIB, candidate_ratios


def send(conn, obj):
    conn.sendall((json.dumps(obj, separators=(",", ":")) + "\n").encode())


root = Path(sys.argv[1]).resolve(strict=True)
peers = {str(rank): json.loads((root / f"source-{rank}.json").read_text()) for rank in range(4)}
(root / "peers.json").write_text(json.dumps(peers) + "\n")
trial_file = root / "trials.jsonl"
records, verified = {}, set()
if trial_file.exists():
    for line in trial_file.open():
        record = json.loads(line)
        key = (record["layout"], record["size_gib_per_rank"], record["mode"],
               record["requested_ratio"], record["trial"])
        if record.get("event") == "verified":
            verified.add(key)
        elif record.get("verification") == "pending":
            records[key] = record
log = trial_file.open("a", buffering=1)
with socket.socket() as server:
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    server.settimeout(900)
    launch = subprocess.run([sys.executable, str(root / "code/launch.py"), str(root),
                             "destination", str(server.getsockname()[1])], check=True)
    conns, wires = {}, {}
    for _ in range(4):
        conn, _ = server.accept()
        conn.settimeout(900)
        wire = conn.makefile("rb")
        ready = json.loads(wire.readline())
        rank = ready["rank"]
        if rank in conns or ready["state"] != "ready":
            raise RuntimeError("invalid rank handshake")
        conns[rank], wires[rank] = conn, wire
    if set(conns) != set(range(4)):
        raise RuntimeError("four ranks did not register")
    print("four D ranks ready", flush=True)

    def broadcast(obj):
        for rank in range(4):
            send(conns[rank], obj)

    def collect(state):
        result = []
        for rank in range(4):
            line = wires[rank].readline()
            if not line:
                raise RuntimeError(f"rank {rank} exited during {state}")
            row = json.loads(line)
            if row.get("rank") != rank or row.get("state") != state:
                raise RuntimeError(f"unexpected rank {rank} response: {row}")
            result.append(row)
        return result

    def group(layout, size, mode, ratio):
        samples = []
        for trial in range(6):
            key = (layout, size, mode, ratio, trial)
            if key in verified and key in records:
                if trial:
                    samples.append(records[key])
                continue
            broadcast({"action": "prepare", "layout": layout, "size_gib": size, "ratio": ratio})
            prepared = collect("prepared")
            broadcast({"action": "go"})
            transfers = collect("transferred")
            begin = min(row["start_ns"] for row in transfers)
            end = max(row["end_ns"] for row in transfers)
            if any(row["local_bytes"] != prepared[0]["local_bytes"] for row in prepared):
                raise RuntimeError("rank partitions differ")
            record = {"layout": layout, "size_gib_per_rank": size, "mode": mode,
                      "requested_ratio": ratio, "actual_ratio": prepared[0]["local_bytes"] / (size * GIB),
                      "trial": trial, "warmup": trial == 0, "cluster_bytes": 4 * size * GIB,
                      "cluster_start_ns": begin, "cluster_end_ns": end,
                      "completion_ms": (end - begin) / 1e6,
                      "cluster_gbps": 4 * size * GIB * 8 / (end - begin),
                      "ranks": transfers}
            log.write(json.dumps({**record, "verification": "pending"}) + "\n")
            broadcast({"action": "verify"})
            checks = collect("verified")
            if any(row["bytes_checked"] != size * GIB for row in checks):
                raise RuntimeError("full payload validation incomplete")
            log.write(json.dumps({"event": "verified", "layout": layout, "size_gib_per_rank": size,
                                  "mode": mode, "requested_ratio": ratio, "trial": trial,
                                  "rank_count": len(checks)}) + "\n")
            print(json.dumps({"layout": layout, "size_gib": size, "mode": mode,
                              "ratio": ratio, "trial": trial, "completion_ms": record["completion_ms"]}), flush=True)
            if trial:
                samples.append(record)
        return samples

    choices = {}
    for layout in ("contiguous", "kv-pages"):
        a24 = group(layout, 24, "A", 0.0)
        b24 = group(layout, 24, "B", 1.0)
        ar = statistics.mean(x["cluster_gbps"] for x in a24)
        br = statistics.mean(x["cluster_gbps"] for x in b24)
        candidates = candidate_ratios(br, ar)
        measurements = [(statistics.mean(x["completion_ms"] for x in group(layout, 24, "C", ratio)), ratio)
                        for ratio in candidates]
        best_ms, chosen = min(measurements)
        choices[layout] = {"rdma_gbps": ar, "h2d_gbps": br, "candidates": candidates,
                           "means_ms": [m[0] for m in measurements], "chosen_ratio": chosen,
                           "chosen_mean_ms": best_ms}
        (root / "ratios.json").write_text(json.dumps(choices, indent=2) + "\n")
        for size in (12, 36):
            group(layout, size, "A", 0.0)
            group(layout, size, "B", 1.0)
            group(layout, size, "C", chosen)
    broadcast({"action": "stop"})
    for conn in conns.values():
        conn.close()
    (root / "complete.json").write_text(json.dumps({"groups": 22, "trials": 132, "verified": True}) + "\n")
    print("matrix complete", flush=True)
