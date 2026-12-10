"""Print completed-arm throughput and counts while later arms are running."""
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

path = Path(sys.argv[1])
events = [json.loads(line) for line in path.open(encoding="utf-8")]
planned = next(e["formal_start_monotonic_ns"] for e in events if e["event"] == "planned")
sent = {e["request_id"]: e for e in events if e["event"] == "sent" and e["phase"] == "measured"}
finished = {e["request_id"]: e for e in events if e["event"] == "finished" and e["request_id"] in sent}
complete = [e for e in finished.values() if e["status"] == "complete"]
if not complete:
    raise RuntimeError("no completed formal requests")
last = max(e["monotonic_ns"] for e in complete)
elapsed = (last - planned) / 1e9
tokens = sum(len(e["ids"]) for e in events if e["event"] == "tokens"
             and e["request_id"] in sent and planned <= e["received_ns"] <= last)
ttft = [(e["first_token_ns"] - e["request_start_ns"]) / 1e6 for e in complete if e.get("first_token_ns")]
result = {"submitted": len(sent), "status": dict(Counter(e["status"] for e in finished.values())),
          "not_finished_logged": len(sent) - len(finished), "output_tokens": tokens, "elapsed_s": elapsed,
          "throughput_tokens_s": tokens / elapsed, "ttft_p50_ms": statistics.median(ttft) if ttft else None}
print(json.dumps(result, ensure_ascii=False))
