"""Check the frozen C09 index and recompute the published measured cohorts."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
GDN_BYTES = 64_389_120
ATTENTION_PAGE_BYTES = 41_943_040


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def verify_workload():
    folder = HERE / "workload"
    plan, proof = (load(folder / name) for name in ("plan.json", "fingerprints.json"))
    require(sha256((folder / "plan.json").read_bytes()).hexdigest() == proof["measured_plan_sha256"],
            "Frozen workload plan differs")
    require(plan["workload_sha256"] == proof["measured_input_sha256"], "Frozen input hash differs")
    with gzip.open(folder / "recipe.json.gz", "rt", encoding="utf8") as stream:
        recipe = json.load(stream)
    require(recipe["prefix_ids"] is None, "Published recipe must rebuild the shared prefix from source")
    jobs, lanes = {}, Counter()
    for j in rows(folder / "requests.jsonl.gz"):
        sid, turn = j["session_id"], j["turn"]
        key = j["source_event"]
        require(j["id"] == f"{sid}-{turn:03d}" and turn == lanes[sid], "Requests are out of closed-loop order")
        require(j["predecessor"] == (f"{sid}-{turn-1:03d}" if turn else None)
                and j["tool_gap_s"] == 0, "A release dependency differs")
        require([j["keyword"], j["expected_label"]] in recipe["selected_checks"][key][1]
                and j["source_tool_message_sha256"] == recipe["complete_tool_message_sha256"][key]
                and j["prompt_sha256"] == recipe["prompt_sha256_by_source"][key][j["keyword"]],
                "A source message, answer key or full-input fingerprint differs")
        require(j["hot_attention_pages"] == (j["prompt_tokens"] - 1 - 2048 + 2047) // 2048, "Page forecast differs")
        lanes[sid] += 1
        jobs[j["id"]] = j
    require(len(jobs) == plan["requests"] == 8064 and len(lanes) == 96 and set(lanes.values()) == {84},
            "Workload size or closed-loop shape differs")
    require(len({j["prompt_sha256"] for j in jobs.values()}) == len(jobs)
            and sum(j["prompt_tokens"] for j in jobs.values()) == plan["total_prompt_tokens"], "Input accounting differs")
    require(Counter(str(j["hot_attention_pages"]) for j in jobs.values()) == recipe["projected_hot_page_counts"],
            "Frozen page mix differs")
    return jobs, proof


def verify_experiments(jobs, proof):
    parsed = {}
    for name in ("native", "whole-suffix-choice", "position-credit"):
        path = HERE / "experiments"
        evidence = load(path / f"{name}.json")
        require(evidence["input_sha256"] == proof["measured_input_sha256"], "Experiment input changed")
        for role, receipt in evidence["restoration"].items():
            require(receipt["physical_ports"] == receipt["NPU_ids_reporting_no_process"] == [3, 4, 5, 6]
                    and set(receipt["firmware_readback"]) == {"3", "4", "5", "6"}
                    and all(r["current_Mbps"] == r["configured_Mbps"] == 200000 for r in receipt["firmware_readback"].values()),
                    f"Invalid original rate on {name}/{role}")
        groups = {arm: [] for arm in evidence["arms"]}
        seen = set()
        for request in rows(path / f"{name}-requests.jsonl.gz"):
            rid = request["id"]
            require(rid not in seen and rid in jobs and request["arms"].keys() == groups.keys(), "Cohort ID or arm differs")
            seen.add(rid)
            for arm, row in request["arms"].items():
                require(row["expected_prompt_tokens"] == jobs[rid]["prompt_tokens"] and row["finish_reason"] == "stop"
                        and row["completion_tokens"] == 2
                        and row["label_correct"] == (row["answer_label"] == jobs[rid]["expected_label"]),
                        f"Work, EOS, or answer differs for {arm}/{rid}")
                pages = row["pages"]
                if row["route"] == "remote":
                    require(pages > 0 and row["descriptor_bytes"] == GDN_BYTES + pages * ATTENTION_PAGE_BYTES,
                            f"Native whole-page descriptor bytes differ for {arm}/{rid}")
                else:
                    require(pages == row["descriptor_bytes"] == 0, f"Local request has a P-to-D transfer for {arm}/{rid}")
                groups[arm].append(row)
        require(seen == jobs.keys(), f"Incomplete cohort for {name}")
        for arm, receipts in groups.items():
            a = evidence["arms"][arm]
            s, wire = a["service"], a["native_whole_page_audit"]
            t = max(r["end_s"] for r in receipts) - s["first_planned_s"]
            out = sum(r["completion_tokens"] for r in receipts)
            pages = Counter(str(r["pages"]) for r in receipts if r["pages"])
            require(s["success"] == len(jobs) and s["correct"] == sum(r["label_correct"] for r in receipts)
                    and out == s["output"] and isclose(t, s["drained_s"], abs_tol=1e-6)
                    and isclose(out / t, s["output_tokens_s"], abs_tol=1e-6), f"Service summary differs for {arm}")
            require(pages == wire["native_handoffs_by_whole_page_count"]
                    and sum(pages.values()) == wire["native_handoffs"]
                    and 2 * sum(pages.values()) == wire["completed_rank_submissions"]
                    and sum(r["descriptor_bytes"] for r in receipts) == wire["matched_descriptor_bytes"],
                    f"Rank receipts differ for {arm}")
            parsed[arm] = {"requests": len(receipts), "output_tokens_s": round(out / t, 6), "pages": dict(pages)}
    return parsed


def main():
    manifest = load(HERE / "manifest.json")
    for file, record in manifest["files"].items():
        data = (HERE / file).read_bytes()
        require(len(data) == record["bytes"] and sha256(data).hexdigest() == record["sha256"], f"{file} differs")
    jobs, proof = verify_workload()
    result = verify_experiments(jobs, proof)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
