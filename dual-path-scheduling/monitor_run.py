"""Report replay and archive health without exposing request payloads."""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

root = Path(sys.argv[1])
counts = Counter()
planned = None
sent = {}
finished = set()
events = root / "C/B3/client.jsonl"
if events.exists():
    with events.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("event")
            if kind == "planned":
                planned = event
            elif kind == "sent":
                sent[event["request_id"]] = event.get("phase")
                counts["sent_" + str(event.get("phase"))] += 1
            elif kind == "finished":
                finished.add(event["request_id"])
                counts["finished_" + str(event.get("status"))] += 1
                if sent.get(event["request_id"]) == "measured":
                    counts["measured_" + str(event.get("status"))] += 1
            elif kind in {"formal_started", "submission_stopped"}:
                counts[kind] += 1
now = time.monotonic_ns()
if counts["submission_stopped"]:
    stage = "drain"
elif counts["formal_started"]:
    stage = "formal"
else:
    stage = "warmup"
mirror = {}
for label in ("112", "180"):
    path = root / f"mirror-{label}.status"
    if path.exists():
        status = json.loads(path.read_text())
        mirror[label] = {"age_s": round((time.time_ns() - status["last_success_wall_ns"]) / 1e9, 1),
                         "backlog_bytes": status["backlog_bytes"]}
pidfile = root / "run-C.pid"
pid = int(pidfile.read_text()) if pidfile.exists() else None
result = {"stage": stage, "counts": counts, "in_flight": len(set(sent) - finished),
          "process_alive": bool(pid and Path(f"/proc/{pid}").exists()),
          "formal_remaining_s": (round(max(0, (planned["formal_end_monotonic_ns"] - now) / 1e9), 1)
                                 if planned else None),
          "mirrors": mirror, "archive_free_gib": round(shutil.disk_usage(root).free / 2**30, 1)}
print(json.dumps(result))
