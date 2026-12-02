"""Verify the published files, both job ledgers, per-arm work, egress rates and paired gains."""
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

def read(path):
    return json.loads(path.read_bytes())

def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)

def require(test, message):
    if not test:
        raise ValueError(message)

def close(actual, expected, label, *, rel=1e-9, absolute=1e-9):
    require(math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute),
            f"{label}: {actual} disagrees with {expected}")

def verify_files():
    manifest = read(HERE / "manifest.json")
    for base, entries in ((HERE, manifest["files"]), (REPO, manifest["repository_files"])):
        for name, entry in entries.items():
            path = base / name
            require(path.stat().st_size == entry["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
                    f"File fingerprint differs for {name}")

def verify_jobs(jobs, name):
    plan = read(HERE / "workloads/plans" / (name + ".json"))
    clients = defaultdict(list)
    for job in jobs.values():
        clients[job["client"]].append(job)
    require(len(clients) == len(plan["sessions"]) == 96 and len(jobs) == plan["requests"] == 8848, "Job count")
    require(Counter(job["answer_key"] for job in jobs.values()) == {"YES": 2234, "NO": 6614}, "Answer keys")
    frequency = Counter(job["source_event"] for job in jobs.values())
    require(len(frequency) == 1106 and set(frequency.values()) == {8}, "Source event coverage")
    tokens = 0
    for session in plan["sessions"]:
        seq = clients[session["session_id"]]
        require(len(seq) == session["calls"], "Client queue size")
        hashes = hashlib.sha256()
        for i, job in enumerate(seq):
            require(job["turn"] == i and job["tool_gap_s"] == 0 and job["root_s"] == session["root_s"], "Job timing")
            require(job["predecessor"] == (seq[i-1]["id"] if i else None), "Dependency order")
            item = job["inputs"][name]
            hashes.update(bytes.fromhex(item["sha256"]))
            tokens += item["tokens"]
        require(hashes.hexdigest() == session["ordered_prompt_sha256"], "Ordered prompt fingerprints")
    require(tokens == plan["total_prompt_tokens"], "Total input tokens")

def at(samples, when, col):
    lo = min(len(samples)-2, bisect_right([p[0] for p in samples], when)-1)
    require(lo >= 0 and samples[lo][0] <= when <= samples[lo+1][0], "Port samples do not bracket interval")
    a, b = samples[lo:lo+2]
    return a[col] + (b[col]-a[col])*(when-a[0])/(b[0]-a[0])

def rate(samples, begin, end, col):
    return 8 * (at(samples, end, col)-at(samples, begin, col)) / (end-begin) / 1e9

def verify_ports(arm, scope, counters, expected, horizon):
    role_total = 0.0
    for role in ("P","D"):
        receipt = arm["ports"][role]
        for port in (3,4,5,6):
            key = str(port)
            for stage, target in (("start",arm["per_port_Mbps"]), ("end",arm["per_port_Mbps"]),
                                  ("original",200000), ("restored",200000)):
                value = receipt[stage][key]
                require(value["configured_Mbps"] == value["current_Mbps"] == target, "Port cap or restoration")
            samples = counters[(*scope, role, port)]
            require(samples[0][1:] == [0,0], "Port delta baseline")
            require(all(0 < b[0]-a[0] <= 10 and b[1] >= a[1] and b[2] >= a[2] for a,b in zip(samples, samples[1:])),
                    "Invalid counter interval")
            for col, direction in ((1,"TX"), (2,"RX")):
                measured = rate(samples,0,horizon,col)
                official = expected["port_means_and_peaks"][role][direction][key]["mean_Gbps"]
                close(measured, official, f"{scope} {role}/{port} {direction}", rel=1e-7)
                if role == "P" and direction == "TX":
                    role_total += measured
    close(role_total, expected["net_summary_by_host"]["P"]["TX"]["mean_Gbps"], "P TX", rel=1e-7)

def verify_arm(name, arm, expected, jobs, counters):
    seen = {}
    for row in records(HERE / arm["requests_file"]):
        rid = row["id"]
        require(rid in jobs and rid not in seen, "Unexpected or repeated request ID")
        job = jobs[rid]
        require(row["prompt_tokens"] == job["inputs"][name]["tokens"] and row["offered_s"] == job["root_s"], "Request input")
        require(row["status"] == "ok" and row["http_status"] == 200 and row["done_signal"], "Incomplete stream")
        require(row["finish_reason"] == "stop" and row["completion_tokens"] == 2, "Different output work")
        require(row["answer_label"] in ("YES","NO") and row["label_correct"] == (row["answer_label"] == job["answer_key"]), "Grading")
        require(row["ready_s"] <= row["dispatch_s"] <= row["first_s"] <= row["end_s"], "Client chronology")
        require(row["D_alloc_s"] <= row["KV_ready_s"] <= row["end_s"] and row["D_external_tokens"] > 0, "D KV chronology")
        require(sum(row["rank_bytes_sorted"]) == row["handoff_bytes"] and len(row["rank_bytes_sorted"]) == 2, "Two-rank payload")
        seen[rid] = row
    require(seen.keys() == jobs.keys(), "Incomplete drained cohort")
    for rid, job in jobs.items():
        previous = job["predecessor"]
        if previous:
            require(seen[rid]["ready_s"] >= seen[previous]["end_s"] - 1e-8, "Predecessor completion")
    begin = min(r["offered_s"] for r in seen.values())
    end = max(r["end_s"] for r in seen.values())
    require(begin == 0, "Unexpected first offer")
    require(arm["initial_store_keys"] == 0 and arm["segment_bytes_per_rank"] == [8*1024**3]*8, "Initial Store")
    n = len(seen)
    output = sum(r["completion_tokens"] for r in seen.values())
    require(sum(r["prompt_tokens"] for r in seen.values()) == expected["input_tokens"] and output == expected["successful_output_tokens"], "Token accounting")
    require(sum(r["label_correct"] for r in seen.values()) == expected["answer_grading"]["correct_answers"], "Correct answers")
    require(sum(r["handoff_bytes"] for r in seen.values()) == expected["matched_P_to_D_descriptor_bytes"], "Matched bytes")
    require(sum(r["D_external_tokens"] for r in seen.values()) == expected["D_supply"]["D_external_tokens"], "Matched external tokens")
    close(end, expected["offer_to_drain_s"], "Drained time")
    close(output/end, expected["output_tokens_per_s"], "Drained throughput")
    waiting = sorted(r["KV_ready_s"]-r["D_alloc_s"] for r in seen.values())
    close(statistics.median(waiting), expected["D_supply"]["D_alloc_to_KV_ready_s"]["p50"], "D median wait")
    close(waiting[math.ceil(0.95*n)-1], expected["D_supply"]["D_alloc_to_KV_ready_s"]["p95"], "D p95 wait")
    close(sum(waiting)/(2*end), expected["D_ready_depth"]["mean_in_flight_per_D"], "Mean pending per D")
    close(n/end, expected["D_ready_depth"]["matched_ready_events_per_s"], "KV ready rate")
    verify_ports(arm, (name,arm["arm"]), counters, expected, end)
    if arm["arm"] == "qualification-25":
        qualification = read(HERE / "qualification" / (name+".json"))
        require(qualification["passed"] and qualification["windows"] and expected["P_local_APC_tokens"] > 0, "Gate evidence")
        for window in qualification["windows"]:
            port = int(window["P_port"])
            t = window["start_s"]
            samples = counters[(name, arm["arm"], "P", port)]
            for offset, reference in zip((0,30),window["half_window_TX_Gbps"],strict=True):
                observed = rate(samples,t+offset,t+offset+30,1)
                close(observed,reference,"P gate interval",rel=1e-7)
                require(observed >= 15.625, "Qualification pressure")
            require(any(r["D_alloc_s"] < t+60 and r["KV_ready_s"] > t for r in seen.values()), "Missing concurrent D handoff")
    return output, end

def main():
    verify_files()
    jobs = {r["id"]: r for r in records(HERE/"workloads/jobs.jsonl.gz")}
    counters = {(r["workload"],r["arm"],r["role"],r["port"]): r["samples"] for r in records(HERE/"port-counters.jsonl.gz")}
    receipts = read(HERE/"receipts.json")
    verified = read(HERE/"two-index-io-verification.json")["summary"]
    require(len(counters) == 80, "Ten runs with eight ports each")
    total = paired = 0
    for cohort in read(HERE/"search-summary.json")["cohorts"]:
        name = cohort["candidate"]
        if name not in receipts:
            require(not cohort["passed_gate"] and not cohort["arms"], "Unexpected screened cohort")
            continue
        verify_jobs(jobs, name)
        arms = receipts[name]["arms"]
        require([a["per_port_Mbps"] for a in arms] == [25000,12500,25000,25000,12500], "Crossover order")
        work = []
        for arm, expected in zip(arms, [cohort["eligibility_run"],*cohort["arms"]], strict=True):
            work.append(verify_arm(name,arm,expected,jobs,counters))
            total += len(jobs)
        paired += 4*len(jobs)
        for role in ("P","D"):
            final = receipts[name]["final_readback"][role]
            require(len(final["idle_devices"]) == 4 and final["suite_process_count"] == 0, "Final idle check")
            require(set(final["ports"]) == {"3","4","5","6"} and all(
                value["configured_Mbps"] == value["current_Mbps"] == 200000 for value in final["ports"].values()), "Final firmware")
        gains = [(work[hi][0]/work[hi][1])/(work[lo][0]/work[lo][1]) for lo,hi in ((1,2),(4,3))]
        for observed, expected in zip(gains,cohort["paired"],strict=True):
            close(observed,expected["high_over_low_tps"],"Pair ratio")
        low = (work[1][0]+work[4][0])/(work[1][1]+work[4][1])
        high = (work[2][0]+work[3][0])/(work[2][1]+work[3][1])
        close(high/low,cohort["pooled_high_over_low"],"Pooled high/low")
        print(f"{name}: low {low:.2f}, high {high:.2f} output tokens/s; pooled uplift {(high/low-1)*100:.2f}%")
    require(total == verified["checked_requests_including_qualification"] == 88480 and
            paired == verified["checked_requests_in_paired_comparisons"] == 70784, "Publication totals")
    print(f"{total} complete requests, {paired} in the paired comparisons; all per-port checks passed.")

if __name__ == "__main__":
    main()
