"""Compare each frozen predecessor prompt and generated target with its successor."""

import argparse
from array import array
import hashlib
import io
import json
from pathlib import Path
import sys

import zstandard
from tokenizers import Tokenizer


def read_rows(path):
    with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(
        source, read_across_frames=True
    ) as stream, io.TextIOWrapper(stream, encoding="utf-8") as text:
        yield from map(json.loads, text)


def token_bytes(ids):
    values = array("I", ids)
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


class DiskSequences:
    def __init__(self, path):
        self.file = path.open("x+b")
        self.index = {}

    def add(self, ident, ids):
        if ident in self.index:
            raise ValueError(f"duplicate token sequence {ident}")
        payload = token_bytes(ids)
        self.index[ident] = (self.file.tell(), len(ids))
        self.file.write(payload)

    def __getitem__(self, ident):
        offset, count = self.index[ident]
        self.file.seek(offset)
        data = self.file.read(count * 4)
        if len(data) != count * 4:
            raise ValueError(f"truncated token sequence {ident}")
        values = array("I")
        values.frombytes(data)
        if sys.byteorder == "big":
            values.byteswap()
        return values.tolist()


def lcp(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--variant", choices=("enabled", "disabled"), default="enabled")
    args = parser.parse_args()
    manifest_path = args.run / "replay_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = json.loads((args.run / "teacher_forcing_manifest.json").read_text(encoding="utf-8"))
    prompts = DiskSequences(args.run / f"alignment-token-ids-{args.variant}.uint32le.bin")
    targets = DiskSequences(args.run / f"alignment-target-ids-{args.variant}.uint32le.bin")
    decoder = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    wanted = {row["request_id"]: row for session in manifest["sessions"].values()
              for row in session["rounds"]}

    for request_id, ids in read_rows(args.run / "prompt_ids.jsonl.zst"):
        row = wanted[request_id]
        if len(ids) != row["input_token_count"]:
            raise ValueError(f"prompt count mismatch for {request_id}")
        if hashlib.sha256(token_bytes(ids)).hexdigest() != row["token_ids_uint32le_sha256"]:
            raise ValueError(f"prompt hash mismatch for {request_id}")
        prompts.add(request_id, ids)
    for request_id, ids in read_rows(args.run / "teacher_forcing_ids.jsonl.zst"):
        row = wanted[request_id]
        if len(ids) != row["reference_output_token_count"]:
            raise ValueError(f"target count mismatch for {request_id}")
        if hashlib.sha256(token_bytes(ids)).hexdigest() != row["teacher_forcing_ids_sha256"]:
            raise ValueError(f"target hash mismatch for {request_id}")
        targets.add(request_id, ids)
    if set(prompts.index) != set(wanted) or set(targets.index) != set(wanted):
        raise ValueError("frozen input or target sequence inventory differs from manifest")

    block = manifest["block_tokens"]
    out = args.run / f"teacher_forcing_alignment_{args.variant}.jsonl"
    summary = {
        "block_tokens": block,
        "source_request_count": len(wanted),
        "transition_count": 0,
        "transitions_with_reusable_output_tokens": 0,
        "transitions_with_reusable_full_blocks": 0,
        "transitions_full_target_prefix_reused": 0,
        "total_candidate_output_tokens_with_kv": 0,
        "total_reusable_output_tokens": 0,
        "total_candidate_new_full_blocks": 0,
        "total_reusable_new_full_blocks": 0,
        "divergence_before_generated_output": 0,
        "divergence_inside_generated_output": 0,
        "no_divergence_before_successor_end": 0,
        "output_divergences_matching_r3_reference_lcp": 0,
        "output_divergences_not_matching_r3_reference_lcp": 0,
        "reason_counts": {},
    }

    with out.open("x", encoding="utf-8", newline="\n") as sink:
        for session_id, session in manifest["sessions"].items():
            rows = session["rounds"]
            for previous, successor in zip(rows, rows[1:]):
                previous_id, successor_id = previous["request_id"], successor["request_id"]
                previous_prompt = prompts[previous_id]
                output = targets[previous_id]
                successor_prompt = prompts[successor_id]
                output_with_kv = output[:-1]
                expected = previous_prompt + output_with_kv
                shared = lcp(expected, successor_prompt)
                reusable_output = max(0, min(len(output_with_kv), shared - len(previous_prompt)))
                prompt_shared = min(shared, len(previous_prompt))
                candidate_blocks = max(
                    0, (len(previous_prompt) + len(output_with_kv)) // block - len(previous_prompt) // block
                )
                reusable_blocks = max(0, shared // block - len(previous_prompt) // block)
                if reusable_blocks > candidate_blocks:
                    raise ValueError(f"reusable KV block count exceeds completed output blocks for {previous_id}")

                if shared < len(previous_prompt):
                    category = "divergence_before_generated_output"
                    reason = "prompt_prefix_changed_before_assistant_target"
                    summary["divergence_before_generated_output"] += 1
                elif reusable_output < len(output_with_kv):
                    category = "divergence_inside_generated_output"
                    reference_lcp = successor.get("r3_reference_previous_context_lcp_tokens")
                    if reference_lcp == shared:
                        reason = "matches_frozen_source_history_lcp"
                        summary["output_divergences_matching_r3_reference_lcp"] += 1
                    else:
                        reason = "differs_from_frozen_source_history_lcp"
                        summary["output_divergences_not_matching_r3_reference_lcp"] += 1
                    summary["divergence_inside_generated_output"] += 1
                else:
                    category = "no_divergence_before_successor_end"
                    reason = "successor_contains_entire_predecessor_context"
                    summary["no_divergence_before_successor_end"] += 1

                if successor.get("tool_definitions_changed"):
                    reason += ";tool_definitions_changed"
                flags = successor.get("data_quality_flags", [])
                if "reasoning_content_unavailable" in flags:
                    reason += ";reasoning_content_unavailable"
                if "source_tool_observation_abridged" in flags:
                    reason += ";source_tool_observation_abridged"
                summary["reason_counts"][reason] = summary["reason_counts"].get(reason, 0) + 1
                summary["transition_count"] += 1
                summary["total_candidate_output_tokens_with_kv"] += len(output_with_kv)
                summary["total_reusable_output_tokens"] += reusable_output
                summary["total_candidate_new_full_blocks"] += candidate_blocks
                summary["total_reusable_new_full_blocks"] += reusable_blocks
                if reusable_output:
                    summary["transitions_with_reusable_output_tokens"] += 1
                if reusable_blocks:
                    summary["transitions_with_reusable_full_blocks"] += 1
                if reusable_output == len(output_with_kv):
                    summary["transitions_full_target_prefix_reused"] += 1

                detail = {
                    "session_id": session_id,
                    "previous_request_id": previous_id,
                    "successor_request_id": successor_id,
                    "previous_round_id": previous["round_id"],
                    "successor_round_id": successor["round_id"],
                    "previous_prompt_tokens": len(previous_prompt),
                    "target_output_tokens": len(output),
                    "target_output_tokens_with_kv": len(output_with_kv),
                    "successor_prompt_tokens": len(successor_prompt),
                    "exact_shared_prefix_tokens": shared,
                    "reusable_output_tokens": reusable_output,
                    "reusable_output_fraction": reusable_output / len(output_with_kv) if output_with_kv else None,
                    "completed_output_blocks": candidate_blocks,
                    "reusable_output_blocks": reusable_blocks,
                    "r3_reference_previous_context_lcp_tokens": successor.get("r3_reference_previous_context_lcp_tokens"),
                    "r3_reference_previous_input_lcp_tokens": successor.get("r3_reference_previous_input_lcp_tokens"),
                    "lcp_delta_from_frozen_source_reference": (
                        shared - successor["r3_reference_previous_context_lcp_tokens"]
                        if successor.get("r3_reference_previous_context_lcp_tokens") is not None else None
                    ),
                    "lcp_matches_frozen_source_reference": (
                        shared == successor.get("r3_reference_previous_context_lcp_tokens")
                        if successor.get("r3_reference_previous_context_lcp_tokens") is not None else None
                    ),
                    "category": category,
                    "reason": reason,
                    "tool_definitions_changed": successor.get("tool_definitions_changed"),
                    "data_quality_flags": successor.get("data_quality_flags", []),
                }
                if shared < len(expected) and shared < len(successor_prompt):
                    start = max(0, shared - 12)
                    end = shared + 12
                    predecessor_window = expected[start:end]
                    successor_window = successor_prompt[start:end]
                    detail["divergence_token_index"] = shared
                    detail["predecessor_context_token_window"] = predecessor_window
                    detail["successor_prompt_token_window"] = successor_window
                    detail["predecessor_context_decoded_window"] = decoder.decode(
                        predecessor_window, skip_special_tokens=False
                    )
                    detail["successor_prompt_decoded_window"] = decoder.decode(
                        successor_window, skip_special_tokens=False
                    )
                sink.write(json.dumps(detail, separators=(",", ":")) + "\n")

    summary["output_reuse_fraction"] = (
        summary["total_reusable_output_tokens"] / summary["total_candidate_output_tokens_with_kv"]
        if summary["total_candidate_output_tokens_with_kv"] else None
    )
    summary["full_block_reuse_fraction"] = (
        summary["total_reusable_new_full_blocks"] / summary["total_candidate_new_full_blocks"]
        if summary["total_candidate_new_full_blocks"] else None
    )
    summary["input_archive_sha256"] = hashlib.sha256(
        (args.run / "prompt_ids.jsonl.zst").read_bytes()
    ).hexdigest()
    summary["target_archive_sha256"] = metadata["target_ids_sha256"]
    summary["replay_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (args.run / f"teacher_forcing_alignment_summary_{args.variant}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    prompts.file.close()
    targets.file.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
