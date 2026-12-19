"""Read one private B3 client.jsonl locally. Emit aggregates only. Never launch replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def summarize(events):
    marks, sent, finished, chunks = {}, {}, {}, {}
    for e in events:
        kind = e["event"]
        key = e.get("request_id")
        if kind in ("planned", "formal_started", "submission_stopped", "drain_finished"):
            require(kind not in marks, "duplicate run marker")
            marks[kind] = e
        elif kind == "sent" and e["phase"] == "measured":
            require(key and key not in sent, "missing or duplicate request ID")
            sent[key] = e["monotonic_ns"]
            chunks[key] = []
        elif key in sent and kind == "tokens":
            require(key not in finished, "tokens after terminal event")
            chunks[key].append((e["received_ns"], len(e["ids"])))
        elif key in sent and kind == "finished":
            require(key not in finished, "duplicate terminal event")
            finished[key] = e

    require(sent and "planned" in marks, "missing requests or plan")
    plan = marks["planned"]
    start, end = plan["formal_start_monotonic_ns"], plan["formal_end_monotonic_ns"]
    require(start < end and plan["drain_seconds"] >= 0, "bad planned window")
    counts = Counter(finished[k]["status"] if k in finished else "unfinished" for k in sent)
    result = dict(submitted=len(sent), statuses=dict(counts), timing=None)
    reasons = [name for name in ("formal_started", "submission_stopped", "drain_finished")
               if name not in marks]
    if counts["complete"] != len(sent):
        reasons.append("incomplete cohort")
    if reasons:
        result["ineligible"] = reasons
        return result

    stop = marks["submission_stopped"]["monotonic_ns"]
    drain = marks["drain_finished"]["monotonic_ns"]
    require(start <= marks["formal_started"]["monotonic_ns"] <= stop <= drain, "marker order")
    done = {k: r["monotonic_ns"] for k, r in finished.items()}
    last = max(done.values())
    require(last <= drain and last <= end + plan["drain_seconds"] * 10**9, "drain overrun")
    for k, issued in sent.items():
        require(start <= issued < min(end, stop) and issued <= done[k], "send outside window")
        require(all(issued <= t <= done[k] for t, _ in chunks[k]), "chunk timestamp")
        require(sum(n for _, n in chunks[k]) == finished[k]["output_count"], "token mismatch")
    duration = (last-start) / 1e9
    require(duration > 0, "empty interval")
    total = sum(r["output_count"] for r in finished.values())

    def after(boundary):
        late = [k for k in sent if done[k] >= boundary]
        return dict(seconds_to_last=max(0, last-boundary)/1e9, completed=len(late),
                    whole_request_tokens=sum(finished[k]["output_count"] for k in late),
                    received_tokens=sum(n for blocks in chunks.values() for t, n in blocks
                                        if t >= boundary))

    result["timing"] = dict(elapsed_s=duration, output_tokens=total, tokens_s=total/duration,
                            requests_s=len(sent)/duration, observed_stop=after(stop),
                            planned_stop=after(end), stop_slip_s=(stop-end)/1e9)
    return result


def inspect(path, archive, arm):
    expected = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    digest = expected.get("client_trace_sha256", expected.get("client_log_sha256"))[arm]
    h = hashlib.sha256()
    with path.open("rb") as stream:
        def records():
            for line in stream:
                h.update(line)
                yield json.loads(line)
        report = summarize(records())
    require(h.hexdigest() == digest, "client log digest mismatch")
    stats = json.loads((archive / "analysis/summary.json").read_text(encoding="utf-8"))[arm]
    require(report["submitted"] == stats["submitted"] and
            all(report["statuses"].get(k, 0) == stats[k] for k in ("complete", "failed", "unfinished")),
            "status counts disagree")
    if stats.get("formal_window_complete", True):
        timing = report["timing"]
        require(timing and timing["elapsed_s"] == stats["elapsed_s"] and
                timing["output_tokens"] == stats["output_tokens"], "client totals disagree")
    else:
        require(report["timing"] is None, "interrupted run unexpectedly eligible")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=["results", "results-interrupted"])
    parser.add_argument("arm", choices=list("ABC"))
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.log, Path(__file__).resolve().parent.parent / args.archive,
                             args.arm), indent=2))
