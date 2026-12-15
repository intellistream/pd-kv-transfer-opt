"""Freeze aligned target output token IDs for the fourth-round SWE replay."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
import zstandard


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_bytes(ids):
    from array import array

    result = array("I", ids)
    if sys.byteorder == "big":
        result.byteswap()
    return result.tobytes()


class Qwen3Renderer:
    def __init__(self, directory):
        self.template_source = json.loads((directory / "tokenizer_config.json").read_bytes())["chat_template"]
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        environment.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
        self.template = environment.from_string(self.template_source)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def render(self, messages, tools, generate=True):
        return self.template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=generate,
            enable_thinking=False,
        )

    def ids(self, prompt):
        return [token for fragment in re.split(r"(<\|im_(?:start|end)\|>)", prompt) if fragment
                for token in self.tokenizer.encode(fragment, add_special_tokens=False).ids]


def assistant_items(items):
    result = []
    def text_content(value):
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "".join(
                item["text"] if isinstance(item, dict) and isinstance(item.get("text"), str)
                else json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                for item in value
            )
        return "" if value is None else json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            raw = item.get("arguments", "")
            try:
                arguments = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                arguments = raw
            call = {"id": item.get("call_id"), "type": "function",
                    "function": {"name": item["name"], "arguments": arguments},
                    "source_arguments": raw}
            if not result or not result[-1].get("tool_calls"):
                if not result or "tool_calls" in result[-1] or result[-1].get("source_type") == "reasoning":
                    result.append({"role": "assistant", "content": ""})
                result[-1]["tool_calls"] = []
            result[-1]["tool_calls"].append(call)
        elif kind == "message":
            result.append({"role": "assistant", "content": text_content(item.get("content"))})
        elif kind == "reasoning":
            content, summary = text_content(item.get("content")), text_content(item.get("summary"))
            def flatten(value):
                if isinstance(value, str):
                    return value
                if isinstance(value, list):
                    return "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in value)
                return "" if value is None else str(value)
            value = "\n".join(text for text in (flatten(content), flatten(summary)) if text)
            if value:
                result.append({"role": "assistant", "content": "<reasoning>\n" + value + "\n</reasoning>",
                               "source_type": "reasoning"})
    return result


def response(message):
    if message.get("object") == "response" or ("output" in message and "usage" in message):
        return message
    embedded = (message.get("extra") or {}).get("response")
    if isinstance(embedded, dict) and isinstance(embedded.get("output"), list):
        return embedded
    return None


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("round3_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.round3_manifest.read_text(encoding="utf-8"))
    wanted = {
        request["request_id"]: request
        for session in manifest["sessions"].values()
        for request in session["rounds"]
    }
    if len(wanted) != sum(len(session["rounds"]) for session in manifest["sessions"].values()):
        raise ValueError("replay manifest contains duplicate source request IDs")

    model_marker = json.loads((args.tokenizer / ".rdma-study-model-ready.json").read_text())
    if model_marker != {"repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"}:
        raise ValueError("the Qwen3 tokenizer marker differs from the pinned model revision")
    renderer = Qwen3Renderer(args.tokenizer)
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / "teacher_forcing_ids.jsonl.zst"
    pending = set(wanted)
    counts = {"requests": 0, "valid_output_ids": 0, "count_mismatch": 0}
    sessions = {}
    source_manifest = json.loads((args.source / "source_manifest.json").read_bytes())
    sample_manifest_path = args.source / "sample_manifest.json"
    sample_manifest = json.loads(sample_manifest_path.read_bytes())
    wanted_sessions = set(manifest["sessions"])
    session_entries = {}
    trajectory_hashes = {}
    for entry in sample_manifest["selected"]:
        trajectory_id = "swe-" + hashlib.sha256(compact([
            source_manifest["revision"], entry["condition"], entry["model"], entry["run"],
            entry["instance_id"], entry["trial_name"],
        ]).encode()).hexdigest()[:24]
        if trajectory_id not in wanted_sessions:
            continue
        raw_path = args.source / "raw" / "trajectories" / entry["raw_file"]
        raw_bytes = raw_path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != entry["raw_sha256"]:
            raise ValueError(f"source trajectory hash differs for {entry['raw_file']}")
        raw = json.loads(raw_bytes)
        session_entries[trajectory_id] = (entry, raw)
        trajectory_hashes[trajectory_id] = entry["raw_sha256"]
        wanted_sessions.remove(trajectory_id)
        if not wanted_sessions:
            break
    if wanted_sessions:
        raise ValueError(f"missing raw trajectories for {len(wanted_sessions)} selected sessions")

    with archive.open("xb") as raw, zstandard.ZstdCompressor(level=3).stream_writer(
        raw, closefd=False
    ) as compressed, io.TextIOWrapper(compressed, encoding="utf-8") as sink:
        for session_id, (entry, trajectory) in session_entries.items():
            records = json.loads(trajectory["messages"])
            call_index = 0
            for message in records:
                current = response(message)
                if current is None:
                    continue
                request_id = f"{session_id}-r{call_index + 1:03d}"
                call_index += 1
                if request_id not in pending:
                    continue
                planned = wanted[request_id]
                normalized_output = assistant_items(current.get("output") or [])
                dummy = [{"role": "user", "content": ""}]
                generation_header = renderer.render(dummy, [], False) + "<|im_start|>assistant\n"
                rendered_output = renderer.render(dummy + normalized_output, [], False)
                if not rendered_output.startswith(generation_header):
                    raise ValueError(f"Qwen3 assistant output header differs for {request_id}")
                completion_text = rendered_output[len(generation_header):]
                completion_text = completion_text.removeprefix("<think>\n\n</think>\n\n")
                if not completion_text.endswith("<|im_end|>\n"):
                    raise ValueError(f"assistant completion delimiter missing for {request_id}")
                completion_text = completion_text[:-len("<|im_end|>\n")]
                target_ids = renderer.ids(completion_text)
                expected_count = planned["reference_output_token_count"]
                if len(target_ids) != expected_count:
                    counts["count_mismatch"] += 1
                    raise ValueError(
                        f"target output length mismatch for {request_id}: "
                        f"{len(target_ids)} != {expected_count}"
                    )
                planned["teacher_forcing_token_count"] = len(target_ids)
                planned["teacher_forcing_ids_sha256"] = hashlib.sha256(token_bytes(target_ids)).hexdigest()
                kv_token_end = planned["input_token_count"] + max(0, len(target_ids) - 1)
                planned["estimated_new_full_kv_blocks"] = max(
                    0,
                    kv_token_end // manifest["block_tokens"] -
                    planned["input_token_count"] // manifest["block_tokens"],
                )
                planned["store_put_expected"] = (
                    "full_block_write" if planned["estimated_new_full_kv_blocks"] else "no_full_block"
                )
                sink.write(json.dumps([request_id, target_ids], separators=(",", ":")) + "\n")
                sessions.setdefault(session_id, []).append(request_id)
                pending.remove(request_id)
                counts["requests"] += 1
                counts["valid_output_ids"] += 1
            if call_index != trajectory["api_calls"]:
                raise ValueError(f"source call count differs for session {session_id}")

    if pending:
        raise ValueError(f"{len(pending)} selected requests lack reconstructed source records")
    for sid, ids in sessions.items():
        rows = [wanted[ident] for ident in ids]
        if [row["round_id"] for row in rows] != list(range(rows[0]["round_id"], rows[0]["round_id"] + len(rows))):
            raise ValueError(f"selected rounds are not contiguous for session {sid}")

    metadata = {
        "model": "Qwen/Qwen3-8B",
        "model_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "tokenizer_file_sha256": {
            name: sha256(args.tokenizer / name)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json")
        },
        "dataset_revision": "a5ec6ad8428715a689ee62cf7cef82334773c958",
        "chat_template": "Qwen3 native template, enable_thinking=False",
        "tokenizer_boundary": "Qwen3 assistant suffix tokenized with the pinned tokenizer and checked against the frozen reconstructed output length",
        "completion_delimiter_excluded": "<|im_end|>\\n",
        "source_sample_manifest_sha256": hashlib.sha256(sample_manifest_path.read_bytes()).hexdigest(),
        "source_trajectory_sha256": trajectory_hashes,
        "round4_manifest_sha256": sha256(args.round3_manifest),
        "target_ids_sha256": sha256(archive),
        "request_count": counts["requests"],
        "session_count": len(sessions),
        "validation": counts,
        "sessions": {sid: ids for sid, ids in sessions.items()},
    }
    (args.output / "teacher_forcing_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "replay_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metadata.items() if k != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
