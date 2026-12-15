"""Render the frozen request bodies with Qwen3's enabled thinking generation prefix."""

import argparse
from array import array
import hashlib
import io
import json
from pathlib import Path
import re
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
import zstandard
from tokenizers import Tokenizer


def token_bytes(ids):
    result = array("I", ids)
    if sys.byteorder == "big":
        result.byteswap()
    return result.tobytes()


def ids_for(tokenizer, text):
    return [token for fragment in re.split(r"(<\|im_(?:start|end)\|>)", text) if fragment
            for token in tokenizer.encode(fragment, add_special_tokens=False).ids]


def read_rows(path):
    with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(
        source, read_across_frames=True
    ) as stream, io.TextIOWrapper(stream, encoding="utf-8") as text:
        yield from map(json.loads, text)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--block-tokens", type=int, default=128)
    parser.add_argument("--kv-bytes-per-token", type=int, default=147456)
    args = parser.parse_args()

    config = json.loads((args.tokenizer / "tokenizer_config.json").read_bytes())
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
    template = environment.from_string(config["chat_template"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    example = [{"role": "user", "content": ""}]

    def render(enable_thinking):
        return template.render(messages=example, tools=[], add_generation_prompt=True,
                               enable_thinking=enable_thinking)

    disabled = render(False)
    enabled = render(True)
    common = 0
    for left, right in zip(disabled, enabled):
        if left != right:
            break
        common += 1
    if not disabled.startswith(enabled) or common != len(enabled):
        raise ValueError("Qwen3 thinking option changes text before the final generation suffix")
    disabled_suffix = disabled[len(enabled):]
    enabled_suffix = enabled[len(enabled):]
    old_suffix_ids = ids_for(tokenizer, disabled_suffix)
    new_suffix_ids = ids_for(tokenizer, enabled_suffix)
    if not old_suffix_ids or new_suffix_ids:
        raise ValueError("unexpected Qwen3 generation-prefix token difference")
    if disabled[len(enabled):] != "<think>\n\n</think>\n\n":
        raise ValueError("unexpected disabled-thinking suffix in the pinned chat template")
    if enabled_suffix:
        raise ValueError("enabled-thinking generation prefix should end at the assistant header")

    manifest_path = args.run / "replay_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(args.run / "prompt_ids.jsonl.zst") != manifest["prompt_archive_sha256"]:
        raise ValueError("third-round prompt archive hash differs from the manifest")
    rows = {row["request_id"]: row for session in manifest["sessions"].values()
            for row in session["rounds"]}
    archive_path = args.run / "prompt_ids.jsonl.zst"
    original_copy = args.run / "prompt_ids_round3.jsonl.zst"
    original_hash = manifest.get("round3_prompt_archive_sha256", manifest["prompt_archive_sha256"])
    if original_copy.exists():
        if sha256(original_copy) != original_hash:
            raise ValueError("preserved third-round prompt archive differs from the frozen source")
    else:
        original_copy.write_bytes(archive_path.read_bytes())
    transformed_path = args.run / "prompt_ids_teacher_forced.jsonl.zst"
    count = 0
    changed_tokens = 0
    with transformed_path.open("xb") as raw, zstandard.ZstdCompressor(level=3).stream_writer(
        raw, closefd=False
    ) as compressed, io.TextIOWrapper(compressed, encoding="utf-8") as sink:
        for request_id, old_ids in read_rows(archive_path):
            if request_id not in rows:
                raise ValueError(f"prompt archive contains unplanned request {request_id}")
            row = rows[request_id]
            if len(old_ids) != row["input_token_count"]:
                raise ValueError(f"original prompt length differs for {request_id}")
            if hashlib.sha256(token_bytes(old_ids)).hexdigest() != row["token_ids_uint32le_sha256"]:
                raise ValueError(f"original prompt hash differs for {request_id}")
            if old_ids[-len(old_suffix_ids):] != old_suffix_ids:
                raise ValueError(f"generation suffix differs from official disabled template for {request_id}")
            new_ids = old_ids[:-len(old_suffix_ids)] + new_suffix_ids
            if new_ids != old_ids[:len(new_ids)]:
                raise ValueError(f"historical prompt tokens changed for {request_id}")

            row["r3_input_token_count"] = row["input_token_count"]
            row["r3_token_ids_uint32le_sha256"] = row["token_ids_uint32le_sha256"]
            for field in ("previous_input_lcp_tokens", "previous_context_lcp_tokens",
                          "potential_prefix_reuse_ratio", "potential_context_reuse_ratio",
                          "changed_suffix_tokens", "block_aligned_reusable_tokens",
                          "block_aligned_reuse_ratio", "estimated_reusable_kv_bytes",
                          "estimated_changed_kv_bytes"):
                if field in row:
                    row["r3_reference_" + field] = row.pop(field)
            row["input_token_count"] = len(new_ids)
            row["token_ids_uint32le_sha256"] = hashlib.sha256(token_bytes(new_ids)).hexdigest()
            row["context_total_tokens"] = len(new_ids) + row["reference_output_token_count"]
            row["estimated_logical_kv_bytes"] = len(new_ids) * args.kv_bytes_per_token
            row["estimated_per_rank_kv_bytes"] = row["estimated_logical_kv_bytes"]
            row["estimated_resident_token_slots"] = (
                (row["context_total_tokens"] + args.block_tokens - 1) // args.block_tokens
            ) * args.block_tokens
            row["resident_blocks"] = (
                row["context_total_tokens"] + args.block_tokens - 1
            ) // args.block_tokens
            kv_token_end = len(new_ids) + max(0, row["teacher_forcing_token_count"] - 1)
            row["estimated_new_full_kv_blocks"] = max(
                0, kv_token_end // args.block_tokens - len(new_ids) // args.block_tokens
            )
            row["store_put_expected"] = (
                "full_block_write" if row["estimated_new_full_kv_blocks"] else "no_full_block"
            )
            sink.write(json.dumps([request_id, new_ids], separators=(",", ":")) + "\n")
            count += 1
            changed_tokens += len(old_ids) - len(new_ids)

    if count != len(rows):
        raise ValueError("transformed prompt inventory differs from the replay manifest")
    transformed_path.replace(archive_path)
    manifest["round3_prompt_archive_sha256"] = manifest["prompt_archive_sha256"]
    manifest["prompt_archive_sha256"] = sha256(archive_path)
    manifest["prompt_template"] = {
        "model": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "chat_template_option": {"add_generation_prompt": True, "enable_thinking": True},
        "disabled_generation_suffix": disabled_suffix,
        "enabled_generation_suffix": enabled_suffix,
        "disabled_suffix_token_ids": old_suffix_ids,
        "enabled_suffix_token_ids": new_suffix_ids,
        "historical_messages_preserved": True,
        "changed_prompt_count": count,
        "removed_generation_prefix_tokens": changed_tokens,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    teacher_manifest_path = args.run / "teacher_forcing_manifest.json"
    teacher_manifest = json.loads(teacher_manifest_path.read_text(encoding="utf-8"))
    teacher_manifest["r3_prompt_archive_sha256"] = manifest["round3_prompt_archive_sha256"]
    teacher_manifest["prompt_archive_sha256"] = manifest["prompt_archive_sha256"]
    teacher_manifest["round4_manifest_sha256"] = sha256(manifest_path)
    teacher_manifest_path.write_text(json.dumps(teacher_manifest, indent=2) + "\n", encoding="utf-8")
    result = {"prompt_count": count, "removed_tokens": changed_tokens,
              "disabled_suffix": disabled_suffix, "enabled_suffix": enabled_suffix,
              "old_suffix_ids": old_suffix_ids, "new_suffix_ids": new_suffix_ids,
              "r3_prompt_archive_sha256": manifest["round3_prompt_archive_sha256"],
              "r4_prompt_archive_sha256": manifest["prompt_archive_sha256"]}
    (args.run / "prompt_template_validation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
