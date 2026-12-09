"""Replay preparation only. All published code and tool calls remain inert data."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
import zstandard as zstd


LIMIT = 32768
BLOCK = 128
TP = 2
TOKENIZER_REVISION = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
HASHES = {"tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
          "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
          "config.json": "0f2085dbbe2ee251bd6a6a0797d84a6ce34436044d629aa3cba793b43d311a9e"}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_line(file, value):
    file.write(compact(value) + "\n")


def lcp(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def seconds(value):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return None


def gap(end, start, resolution=0):
    if end is None or start is None or end < start - resolution:
        return None
    return max(0, end - start)


def text_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(x["text"] if isinstance(x, dict) and isinstance(x.get("text"), str) else compact(x) for x in value)
    return "" if value is None else compact(value)


def assistant_items(items, flags):
    result = []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            raw = item.get("arguments", "")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = raw
                flags.add("invalid_tool_arguments_preserved_as_string")
            call = {"id": item.get("call_id"), "type": "function",
                    "function": {"name": item["name"], "arguments": args}, "source_arguments": raw}
            if not result or not result[-1].get("tool_calls"):
                if not result or "tool_calls" in result[-1] or result[-1].get("source_type") == "reasoning":
                    result.append({"role": "assistant", "content": ""})
                result[-1]["tool_calls"] = []
            result[-1]["tool_calls"].append(call)
        elif kind == "message":
            result.append({"role": "assistant", "content": text_content(item.get("content"))})
        elif kind == "reasoning":
            content, summary = text_content(item.get("content")), text_content(item.get("summary"))
            if content or summary:
                value = "\n".join(s for s in (content, summary) if s)
                result.append({"role": "assistant", "content": "<reasoning>\n" + value + "\n</reasoning>",
                               "source_type": "reasoning"})
            else:
                flags.add("reasoning_content_unavailable")
        else:
            flags.add("nonstandard_response_item_serialized_as_json")
            result.append({"role": "assistant", "content": compact(item), "source_type": kind})
    return result


def normal_message(message, flags):
    if message.get("type") == "function_call_output":
        return {"role": "tool", "content": text_content(message.get("output")), "tool_call_id": message.get("call_id")}
    role = message.get("role")
    if role in {"system", "user", "assistant", "tool"}:
        return {"role": role, "content": text_content(message.get("content"))}
    flags.add("nonstandard_agent_message_serialized_as_user_json")
    return {"role": "user", "content": compact(message), "source_role": role}


def tool_definitions(tools):
    return [{"type": "function", "function": {k: v for k, v in item.items() if k != "type"}}
             if item.get("type") == "function" and "function" not in item else item for item in tools]


class Renderer:
    def __init__(self, directory):
        for name, expected in HASHES.items():
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected, name
        cfg = json.loads((directory / "tokenizer_config.json").read_bytes())
        model = json.loads((directory / "config.json").read_bytes())
        self.bytes_per_token = 2 * model["num_hidden_layers"] * model["num_key_value_heads"] * (
            model["hidden_size"] // model["num_attention_heads"]) * 2
        self.template_source = cfg["chat_template"]
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
        self.template = env.from_string(self.template_source)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._cached_fragment = lru_cache(maxsize=512)(self._encode)

    def render(self, messages, tools, generate=True):
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=generate)

    def _encode(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=False).ids

    def ids(self, prompt):
        # The verified tokenizer recognizes these special tokens as independent
        # added tokens, with no left/right whitespace consumption.
        return [token for fragment in re.split(r"(<\|im_(?:start|end)\|>)", prompt) if fragment
                for token in self._cached_fragment(fragment)]


def response(message):
    if message.get("object") == "response" or ("output" in message and "usage" in message):
        return message
    embedded = (message.get("extra") or {}).get("response")
    if isinstance(embedded, dict) and isinstance(embedded.get("output"), list):
        return embedded
    return None


def observed_output(renderer, items, normalized):
    visible = "".join(text_content(item.get("content")) for item in items if item.get("type") == "message")
    reasoning = [dict(content=item.get("content"), summary=item.get("summary")) for item in items
                 if item.get("type") == "reasoning" and (item.get("content") or item.get("summary"))]
    calls = [item for item in items if item.get("type") == "function_call"]
    # Count the exact Qwen assistant suffix after its generation header, through
    # the last recorded output item. Remove only the final template delimiter.
    dummy = [{"role": "system", "content": ""}]
    header = renderer.render(dummy, [])
    rendered = renderer.render(dummy + normalized, [], False)
    suffix = rendered[len(header):] if normalized and rendered.startswith(header) else ""
    suffix = suffix.removesuffix("<|im_end|>\n")
    count = len(renderer.ids(suffix)) if suffix else 0
    return ({"text": visible, "tool_calls": calls, "reasoning": reasoning or None, "items": items}, count,
            len(renderer.ids(visible)), sum(len(renderer.ids(item["name"] + text_content(item["arguments"]))) for item in calls),
            sum(len(renderer.ids(text_content(item["content"]) + text_content(item["summary"]))) for item in reasoning))


def analyze_session(root, entry, renderer, source, trace, replay, metrics):
    row_path = root / "raw" / "trajectories" / entry["raw_file"]
    raw_bytes = row_path.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == entry["raw_sha256"]
    row = json.loads(raw_bytes)
    records = json.loads(row["messages"])
    assert len(records) == row["n_messages"]
    reported = [i for i, item in enumerate(records) if response(item) is not None]
    trajectory = "swe-" + hashlib.sha256(compact([source["revision"], row["condition"], row["model"], row["run"],
                                                 row["instance_id"], row["trial_name"]]).encode()).hexdigest()[:24]
    cfg = json.loads(row["agent_config"])
    flags = {"provider_prompt_serialization_unavailable", "provider_redactions_in_release"}
    native_positions = [i for i in reported if response(records[i]) is records[i]]
    if len(reported) != row["api_calls"]:
        flags.add("reported_call_count_differs_from_available_responses")
    explicit_format_errors = [i for i, item in enumerate(records) if response(item) is None
                              and any(k in (item.get("extra") or {}) for k in ("response", "format_error"))]
    if explicit_format_errors:
        flags.add("agent_error_response_not_recovered")
    original_messages, normalized_messages = [], []
    requests = []
    pending_results = []
    previous_ids, previous_context = [], []
    prefix_length = None
    pending_replay = None
    rounding_gap_count = 0
    current_calls = set()
    source_model = row["model_name"]
    for position, message in enumerate(records):
        current = response(message)
        if current is None:
            if message.get("role") == "exit":
                continue
            original_messages.append({k: v for k, v in message.items() if k != "extra"})
            normalized_messages.append(normal_message(message, flags))
            if message.get("type") == "function_call_output":
                if message.get("call_id") not in current_calls:
                    flags.add("unmatched_tool_result_id")
                pending_results.append(message)
            continue
        index = len(requests)
        request_id = f"{trajectory}-r{index + 1:03d}"
        original_tools = current.get("tools")
        call_flags = set(flags)
        if not original_tools:
            call_flags.add("tool_definitions_unavailable_in_record")
        tools = tool_definitions(original_tools or [])
        items = current.get("output") or []
        normalized_output = assistant_items(items, call_flags)
        actual, output_tokens, text_tokens, tool_call_tokens, reasoning_tokens = observed_output(renderer, items, normalized_output)
        prompt = renderer.render(normalized_messages, tools)
        ids = renderer.ids(prompt)
        previous = requests[-1] if requests else None
        shared = lcp(previous_ids, ids) if previous else None
        shared_context = lcp(previous_context, ids) if previous else None
        aligned = min(shared_context, len(ids) - 1) // BLOCK * BLOCK if shared_context is not None else None
        eligible = output_tokens > 0 and len(ids) + output_tokens <= LIMIT
        if output_tokens == 0:
            call_flags.add("observable_output_missing_for_length_budget")
        if len(ids) + output_tokens > LIMIT:
            call_flags.add("input_plus_reference_output_exceeds_context_limit")
        if prefix_length is None and (not eligible or any(pos < position for pos in explicit_format_errors)):
            prefix_length = index
        created = seconds(current.get("created_at"))
        completed = seconds(current.get("completed_at"))
        returned = seconds((message.get("extra") or {}).get("timestamp"))
        usage = current.get("usage") or {}
        tool_end = [seconds((item.get("extra") or {}).get("timestamp")) for item in pending_results]
        last_tool = max(tool_end) if tool_end and all(value is not None for value in tool_end) else None
        pause = gap(created, previous["recorded_response_return_timestamp"], 1.0) if previous else None
        since_previous = gap(created, previous["original_request_timestamp"]) if previous else None
        tool_phase = gap(last_tool, previous["recorded_response_return_timestamp"]) if previous else None
        if previous and created is not None and previous["recorded_response_return_timestamp"] is not None and created < previous["recorded_response_return_timestamp"]:
            rounding_gap_count += 1
        if current.get("truncation") not in {None, "disabled"}:
            call_flags.add("provider_truncation_configured_occurrence_unknown")
        if any((item.get("extra") or {}).get("omitted_chars", 0) for item in pending_results):
            call_flags.add("source_tool_observation_abridged")
        chain = dict(dataset_name=source["dataset"], dataset_revision=source["revision"], trajectory_id=trajectory,
                     session_id=trajectory, task_id=row["instance_id"], request_id=request_id,
                     parent_request_id=previous["request_id"] if previous else None, round_id=index + 1,
                     next_request_dependency=f"{trajectory}-r{index + 2:03d}" if index + 1 < len(reported) else None,
                     source_model=source_model, source_agent=cfg.get("agent_type"), condition=row["condition"],
                     source_run=row["run"], row_status=row["status"], original_response_position=position,
                     input_token_count=len(ids), reference_output_token_count=output_tokens,
                     reference_text_token_count=text_tokens, reference_tool_call_content_token_count=tool_call_tokens,
                     reference_reasoning_token_count=reasoning_tokens, source_reported_output_token_count=usage.get("output_tokens"),
                     source_reported_input_token_count=usage.get("input_tokens"),
                     source_reported_cached_input_token_count=(usage.get("input_tokens_details") or {}).get("cached_tokens"),
                     source_reported_reasoning_token_count=(usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                     previous_input_lcp_tokens=shared, previous_context_lcp_tokens=shared_context,
                     tool_definitions_changed=tools != previous["tools_for_comparison"] if previous else None,
                     potential_prefix_reuse_ratio=shared / len(ids) if shared is not None else None,
                     potential_context_reuse_ratio=shared_context / len(ids) if shared_context is not None else None,
                     changed_suffix_tokens=len(ids) - shared if shared is not None else None,
                     block_aligned_reusable_tokens=aligned,
                     block_aligned_reuse_ratio=aligned / len(ids) if aligned is not None else None,
                     input_output_token_ratio=len(ids) / output_tokens if output_tokens else None,
                     estimated_logical_kv_bytes=len(ids) * renderer.bytes_per_token,
                     estimated_per_rank_kv_bytes=len(ids) * renderer.bytes_per_token // TP,
                     estimated_reusable_kv_bytes=aligned * renderer.bytes_per_token if aligned is not None else None,
                     estimated_changed_kv_bytes=(len(ids) - aligned) * renderer.bytes_per_token if aligned is not None else None,
                     estimated_resident_token_slots=((len(ids) + output_tokens + BLOCK - 1) // BLOCK) * BLOCK,
                     original_request_timestamp=created, source_response_completed_timestamp=completed,
                     recorded_response_return_timestamp=returned, source_reported_provider_span_seconds=gap(completed, created),
                     request_start_gap_seconds=since_previous, response_to_next_start_seconds=pause,
                     last_tool_observation_timestamp=last_tool, agent_tool_phase_proxy_seconds=tool_phase,
                     tool_wait_time=None, input_tool_result_count=len(pending_results),
                     tool_result_tokens=sum(len(renderer.ids(text_content(item["output"]))) for item in pending_results),
                     source_abridged_tool_results=sum(bool((item.get("extra") or {}).get("omitted_chars")) for item in pending_results),
                     tool_calls=len(actual["tool_calls"]), context_limit_eligible=eligible,
                     context_total_tokens=len(ids) + output_tokens, replay_prefix_eligible=prefix_length is None,
                     data_quality_flags=sorted(call_flags))
        record = chain | dict(original_messages=list(original_messages), reconstructed_messages=list(normalized_messages),
                              original_tool_definitions=original_tools, reconstructed_tool_definitions=tools,
                              rendered_prompt=prompt, input_token_ids=ids, original_output=actual)
        write_line(trace, record)
        if pending_replay is not None:
            successor = request_id if chain["replay_prefix_eligible"] else None
            write_line(replay, pending_replay | {"next_request_dependency": successor})
        pending_replay = record if chain["replay_prefix_eligible"] else None
        write_line(metrics, chain)
        requests.append(chain | {"tools_for_comparison": tools})
        pending_results.clear()
        # Serialize the prior recorded output in the same template, including the
        # delimiters actually used when later turns are rendered.
        previous_ids = ids
        normalized_messages = normalized_messages + normalized_output
        previous_context = renderer.ids(renderer.render(normalized_messages, tools, False))
        original_messages = original_messages + [{k: v for k, v in item.items() if k != "extra"} for item in items]
        current_calls.update(item.get("call_id") for item in actual["tool_calls"])
    if pending_replay is not None:
        write_line(replay, pending_replay | {"next_request_dependency": None})
    counts = Counter(flag for r in requests for flag in r["data_quality_flags"])
    lengths = [r["input_token_count"] for r in requests]
    prefix_length = len(requests) if prefix_length is None else prefix_length
    complete = bool(requests) and len(requests) == row["api_calls"] and prefix_length == len(requests) and not explicit_format_errors
    return dict(session_id=trajectory, trajectory_id=trajectory, task_id=row["instance_id"], condition=row["condition"],
                source_model=source_model, source_agent=cfg.get("agent_type"), model_client=cfg.get("model_type"),
                agent_version=row["agent_version"], trajectory_format=row["trajectory_format"], run=row["run"],
                selection_position=entry["selection_position"], row_status=row["status"], resolved=row["resolved"],
                recorded_model_calls=len(requests), source_reported_model_calls=row["api_calls"],
                original_response_envelopes=len(native_positions),
                source_input_tokens=row["input_tokens"], source_output_tokens=row["output_tokens"],
                source_cached_input_tokens=row["cached_input_tokens"],
                total_input_tokens=sum(lengths), total_output_tokens=sum(r["reference_output_token_count"] for r in requests),
                initial_input_tokens=lengths[0] if requests else None, maximum_input_tokens=max(lengths, default=None),
                final_input_tokens=lengths[-1] if requests else None,
                final_minus_initial_input_tokens=lengths[-1]-lengths[0] if requests else None,
                peak_logical_kv_bytes=max((r["estimated_logical_kv_bytes"] for r in requests), default=None),
                peak_resident_token_slots=max((r["estimated_resident_token_slots"] for r in requests), default=None),
                eligible_peak_resident_token_slots=max((r["estimated_resident_token_slots"] for r in requests[:prefix_length]), default=None),
                full_session_eligible=complete, eligible_prefix_calls=prefix_length,
                individually_eligible_requests=sum(r["context_limit_eligible"] for r in requests),
                first_overlimit_round=next((r["round_id"] for r in requests if r["context_total_tokens"] > LIMIT), None),
                tool_calls=sum(r["tool_calls"] for r in requests), tool_results=sum(m.get("type") == "function_call_output" for m in records),
                source_abridged_tool_results=sum(bool((m.get("extra") or {}).get("omitted_chars")) for m in records),
                observed_context_decreases=sum(b < a for a, b in zip(lengths, lengths[1:])),
                observed_provider_truncation_or_compaction_count=None,
                started_at=row["started_at"], finished_at=row["finished_at"],
                duration_seconds=gap(seconds(row["finished_at"]), seconds(row["started_at"])),
                reply_to_next_start_rounding_overlap_count=rounding_gap_count,
                quality_counts=dict(counts), data_quality_flags=sorted(flags))


def process_group(root, selected, directory):
    renderer = Renderer(root / "raw" / "tokenizer")
    source = json.loads((root / "source_manifest.json").read_bytes())
    directory.mkdir(parents=True, exist_ok=True)
    params = zstd.ZstdCompressionParameters.from_level(3, window_log=24)
    with ExitStack() as stack:
        opened = {}
        for key in ("requests", "replay_eligible"):
            target = stack.enter_context((directory / f"{key}.jsonl.zst").open("wb"))
            stream = zstd.ZstdCompressor(compression_params=params).stream_writer(target, closefd=False)
            opened[key] = stack.enter_context(io.TextIOWrapper(stream, encoding="utf-8", newline="\n"))
        for key in ("sessions", "request_metrics"):
            opened[key] = stack.enter_context((directory / f"{key}.jsonl").open("w", encoding="utf-8", newline="\n"))
        for entry in selected:
            session = analyze_session(root, entry, renderer, source, opened["requests"], opened["replay_eligible"], opened["request_metrics"])
            write_line(opened["sessions"], session)
            print(entry["selection_position"], session["recorded_model_calls"], session["source_reported_model_calls"],
                  session["eligible_prefix_calls"], session["maximum_input_tokens"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root
    processed = root / ("processed" if args.count == 100 else "raw/pilot-processed")
    processed.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(root / "raw" / "tokenizer")
    selected = json.loads((root / "sample_manifest.json").read_bytes())["selected"][:args.count]
    assert len(selected) == args.count
    batch_size = 4
    with TemporaryDirectory(prefix=".reconstruct-", dir=processed) as directory:
        groups = [selected[i:i+batch_size] for i in range(0, len(selected), batch_size)]
        parts = [Path(directory) / str(i) for i in range(len(groups))]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_group, root, items, part) for items,part in zip(groups,parts,strict=True)]
            for future in futures:
                future.result()
        for path in sorted(parts[0].iterdir()):
            final = processed / path.name
            temporary = final.with_suffix(final.suffix + ".partial")
            with temporary.open("wb") as destination:
                for part in parts:
                    with (part / path.name).open("rb") as source:
                        shutil.copyfileobj(source, destination)
            temporary.replace(final)
    (processed / "tokenizer_identity.json").write_text(json.dumps(dict(
        model="Qwen/Qwen2.5-14B-Instruct", revision=TOKENIZER_REVISION, archive_file_sha256=HASHES,
        template_sha256=hashlib.sha256(renderer.template_source.encode()).hexdigest(),
        bytes_per_token=renderer.bytes_per_token, tp=TP, block=BLOCK, context_limit=LIMIT,
        tokenizer="tokenizers.Tokenizer, add_special_tokens=False", template="Qwen native Jinja, add_generation_prompt=True"),
        indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
