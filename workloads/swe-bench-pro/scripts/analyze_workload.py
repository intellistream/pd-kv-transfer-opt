"""Summarize EXP1 request histories, replay coverage, timing and cache capacity."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import statistics

from reconstruct_requests import BLOCK, LIMIT, TP, Renderer, lcp


BINS = (4096, 8192, 16384, 32768, 65536, 131072)
LABELS = ("0–4K", "4–8K", "8–16K", "16–32K", "32–64K", "64–128K", ">128K")
CONCURRENCY = (4, 8, 16, 32, 64)
REQ_FIELDS = (
    "input_token_count", "reference_output_token_count", "reference_text_token_count",
    "reference_tool_call_content_token_count", "reference_reasoning_token_count", "source_reported_output_token_count",
    "context_total_tokens", "previous_input_lcp_tokens", "previous_context_lcp_tokens", "changed_suffix_tokens",
    "potential_prefix_reuse_ratio", "potential_context_reuse_ratio", "block_aligned_reusable_tokens",
    "block_aligned_reuse_ratio", "input_output_token_ratio", "tool_result_tokens", "estimated_logical_kv_bytes",
    "estimated_per_rank_kv_bytes", "estimated_reusable_kv_bytes", "estimated_changed_kv_bytes",
    "request_start_gap_seconds", "source_reported_provider_span_seconds", "agent_tool_phase_proxy_seconds",
    "response_to_next_start_seconds", "tool_wait_time",
)
SES_FIELDS = (
    "recorded_model_calls", "source_reported_model_calls", "total_input_tokens", "total_output_tokens", "initial_input_tokens",
    "maximum_input_tokens", "final_input_tokens", "final_minus_initial_input_tokens", "tool_calls", "tool_results",
    "source_abridged_tool_results", "observed_context_decreases", "observed_provider_truncation_or_compaction_count",
    "peak_logical_kv_bytes", "peak_resident_token_slots", "duration_seconds", "eligible_prefix_calls", "first_overlimit_round",
)


def read_lines(path):
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def output(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantile(sorted_values, probability):
    index = (len(sorted_values) - 1) * probability
    lo = int(index)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (index - lo) * (sorted_values[hi] - sorted_values[lo])


def describe(metric, raw):
    values = sorted(value for value in raw if value is not None)
    if not values:
        return dict(metric=metric, n=0, mean=None, p50=None, p90=None, p95=None, minimum=None, maximum=None)
    return dict(metric=metric, n=len(values), mean=statistics.mean(values), p50=statistics.median(values),
                p90=quantile(values, .90), p95=quantile(values, .95), minimum=values[0], maximum=values[-1])


def summarize(records, fields):
    return [describe(field, (row.get(field) for row in records)) for field in fields]


def label(value):
    return LABELS[next((i for i, edge in enumerate(BINS) if value <= edge), len(BINS))]


def working_sets(sessions, bytes_per_token, capacity):
    rng = random.Random(42)
    populations = {
        "observed_all_lengths": sorted(r["peak_resident_token_slots"] for r in sessions if r["peak_resident_token_slots"] is not None),
        "replayable_32k_prefix": sorted(r["eligible_peak_resident_token_slots"] for r in sessions if r["eligible_peak_resident_token_slots"] is not None),
        "complete_32k_sessions": sorted(r["peak_resident_token_slots"] for r in sessions if r["full_session_eligible"]),
    }
    for cohort, peaks in populations.items():
        for count in CONCURRENCY:
            if count > len(peaks):
                continue
            # Different tasks drawn without replacement. Each holds its own
            # peak, with physical blocks rounded up and zero sharing assumed.
            totals = sorted(sum(rng.sample(peaks, count)) for _ in range(5000))
            cuts = [quantile(totals, p) for p in (.10, .50, .90)]
            scale = bytes_per_token / TP / 2**30
            yield dict(cohort=cohort, sessions=count, population=len(peaks), draws=len(totals),
                       p10_gib_per_rank=cuts[0]*scale, p50_gib_per_rank=cuts[1]*scale, p90_gib_per_rank=cuts[2]*scale,
                       maximum_possible_gib_per_rank=sum(peaks[-count:])*scale,
                       exceed_prefill_capacity_fraction=sum(t > capacity["P0"]["token_slots"] for t in totals)/len(totals),
                       exceed_decode_capacity_fraction=sum(t > capacity["D0"]["token_slots"] for t in totals)/len(totals),
                       prefill_gib_per_rank=capacity["P0"]["registered_bytes_per_rank"]/2**30,
                       decode_gib_per_rank=capacity["D0"]["registered_bytes_per_rank"]/2**30)


def initial_sharing(root, sessions):
    renderer = Renderer(root / "raw" / "tokenizer")
    manifest = json.loads((root / "sample_manifest.json").read_bytes())
    firsts = []
    session_by_pos = {row["selection_position"]: row["session_id"] for row in sessions}
    for entry in manifest["selected"]:
        if entry["selection_position"] not in session_by_pos:
            continue
        row = json.loads((root / "raw" / "trajectories" / entry["raw_file"]).read_bytes())
        from reconstruct_requests import response, normal_message, tool_definitions
        messages = []
        for record in json.loads(row["messages"]):
            call = response(record)
            if call is not None:
                tools = tool_definitions(call.get("tools") or [])
                ids = renderer.ids(renderer.render(messages, tools))
                firsts.append((ids, session_by_pos[entry["selection_position"]]))
                break
            messages.append(normal_message(record, set()))
    return [dict(left_session_id=a[1], right_session_id=b[1], shared_input_tokens=lcp(a[0], b[0]),
                 shared_whole_blocks=lcp(a[0], b[0])//BLOCK)
            for i, a in enumerate(firsts) for b in firsts[i+1:]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    results = root / "statistics"
    results.mkdir(parents=True, exist_ok=True)
    sessions = read_lines(root / "processed/sessions.jsonl")
    requests = read_lines(root / "processed/request_metrics.jsonl")
    capacity = json.loads((root / "capacity_reference.json").read_bytes())["instances"]
    identity = json.loads((root / "processed/tokenizer_identity.json").read_bytes())
    assert len(sessions) == 100 and len({r["task_id"] for r in sessions}) == 100
    assert sum(r["recorded_model_calls"] for r in sessions) == len(requests)
    eligible = [row for row in requests if row["context_limit_eligible"]]
    prefixes = [row for row in requests if row["replay_prefix_eligible"]]
    complete = [row for row in sessions if row["full_session_eligible"]]
    summary = dict(sessions=len(sessions), requests=len(requests), source_reported_requests=sum(r["source_reported_model_calls"] for r in sessions),
                   sessions_with_unequal_source_call_count=sum(r["recorded_model_calls"] != r["source_reported_model_calls"] for r in sessions),
                   independently_eligible_requests=len(eligible), overlimit_requests=sum(r["context_total_tokens"] > LIMIT for r in requests),
                   missing_reference_output_requests=sum(r["reference_output_token_count"] == 0 for r in requests),
                   replay_prefix_requests=len(prefixes), complete_sessions=len(complete),
                   complete_session_requests=sum(r["recorded_model_calls"] for r in complete),
                   sessions_with_nonempty_replay_prefix=sum(r["eligible_prefix_calls"] > 0 for r in sessions),
                   clock_fields={k:sum(r[k] is not None for r in requests) for k in (
                       "original_request_timestamp", "source_response_completed_timestamp", "recorded_response_return_timestamp",
                       "last_tool_observation_timestamp", "source_reported_provider_span_seconds", "request_start_gap_seconds",
                       "response_to_next_start_seconds", "agent_tool_phase_proxy_seconds", "tool_wait_time")},
                   observed_phases=dict(Counter(r["condition"] for r in sessions)), models=dict(Counter(r["source_model"] for r in sessions)),
                   agents=dict(Counter(r["source_agent"] for r in sessions)), statuses=dict(Counter(r["row_status"] for r in sessions)),
                   resolved=dict(Counter(str(r["resolved"]) for r in sessions)),
                   session_quality_flags=dict(Counter(flag for r in sessions for flag in r["data_quality_flags"])),
                   request_quality_flags=dict(Counter(flag for r in requests for flag in r["data_quality_flags"])),
                   observed_context_decreases=sum(r["observed_context_decreases"] for r in sessions),
                   tool_definitions_changed=sum(r["tool_definitions_changed"] is True for r in requests),
                   source_abridged_tool_results=sum(r["source_abridged_tool_results"] for r in sessions))
    hist = {kind:Counter(label(r[key]) for r in requests) for kind,key in
            (("input", "input_token_count"),("input_plus_output", "context_total_tokens"))}
    output(results / "request-length-bins.csv", (dict(bin=value, input_requests=hist["input"][value],
           input_plus_output_requests=hist["input_plus_output"][value]) for value in LABELS))
    output(results / "request-summary.csv", summarize(requests, REQ_FIELDS))
    output(results / "session-summary.csv", summarize(sessions, SES_FIELDS))
    output(results / "sessions.csv", (dict((k,v) for k,v in r.items() if k not in ("quality_counts", "data_quality_flags")) for r in sessions))
    output(results / "per-stratum.csv", (dict(condition=c,model=m,n=len(rows),resolved=sum(r["resolved"] is True for r in rows),
           model_calls=sum(r["recorded_model_calls"] for r in rows),full_sessions=sum(r["full_session_eligible"] for r in rows),
           nonempty_prefix_sessions=sum(r["eligible_prefix_calls"]>0 for r in rows))
           for c,m in sorted({(r["condition"],r["source_model"]) for r in sessions})
           for rows in [[r for r in sessions if (r["condition"],r["source_model"])==(c,m)]]))
    groups = {kind:list(rows) for kind,rows in (("all",sessions),("complete_32k",complete),
              ("incomplete_32k",(r for r in sessions if not r["full_session_eligible"])),
              ("has_context_overflow",(r for r in sessions if r["first_overlimit_round"] is not None)))}
    output(results / "eligibility-cohorts.csv", (dict(cohort=cohort, **row) for cohort,pop in groups.items() for row in summarize(pop, SES_FIELDS)))
    by_session = defaultdict(list)
    for row in requests:
        by_session[row["session_id"]].append(row)
    output(results / "context-coverage.csv", (
        dict(limit_tokens=limit, requests_fitting=sum(r["context_total_tokens"] <= limit and r["reference_output_token_count"] > 0
                                                       for r in requests), requests=len(requests),
             complete_sessions=sum(s["recorded_model_calls"] == s["source_reported_model_calls"]
                                   and all(r["context_total_tokens"] <= limit and r["reference_output_token_count"] > 0
                                           for r in by_session[s["session_id"]]) for s in sessions),
             sessions=len(sessions), deployed=limit == LIMIT)
        for limit in (LIMIT, 65536, 131072)
    ))
    prior_by_id = {r["request_id"]:r for r in requests}
    wait_phases = [(r, prior_by_id[r["parent_request_id"]]) for r in requests
                   if r["parent_request_id"] and r["agent_tool_phase_proxy_seconds"] is not None]
    output(results / "kv-retention-by-pause.csv", (
        dict(minimum_proxy_seconds=threshold, cohort=cohort, **describe("prior_state_gib_per_rank", [
             old["estimated_resident_token_slots"] * identity["bytes_per_token"] / TP / 2**30
             for current, old in wait_phases if current["agent_tool_phase_proxy_seconds"] >= threshold
             and (cohort == "all_observed" or current["replay_prefix_eligible"])]))
        for cohort in ("all_observed", "32k_prefix") for threshold in (1,5,10,30,60)
    ))
    output(results / "prefix-by-length.csv", (dict(input_bin=group, **row) for group in LABELS
           for row in summarize([r for r in requests if label(r["input_token_count"])==group],
                                ("potential_prefix_reuse_ratio","potential_context_reuse_ratio","block_aligned_reuse_ratio"))))
    ws = list(working_sets(sessions, identity["bytes_per_token"], capacity))
    output(results / "kv-working-set.csv", ws)
    sharing = initial_sharing(root, sessions)
    output(results / "inter-session-initial-prefix.csv", sharing)
    summary["cross_session_initial_lcp"] = describe("shared_input_tokens", (r["shared_input_tokens"] for r in sharing))
    summary["request_weighted_shared_input_fraction"] = (sum(r["previous_input_lcp_tokens"] for r in requests if r["parent_request_id"])
                                                         / sum(r["input_token_count"] for r in requests if r["parent_request_id"]))
    summary["combined_context_length_bins"] = dict(hist["input_plus_output"])
    summary["first_overlimit_rounds"] = dict(sorted(Counter(r["first_overlimit_round"] for r in sessions if r["first_overlimit_round"] is not None).items()))
    summary["native_capacity"] = capacity
    path = results / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
