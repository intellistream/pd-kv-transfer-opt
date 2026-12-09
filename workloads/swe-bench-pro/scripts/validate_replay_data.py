"""Verify archive hashes, native tokenization and replay dependency chains."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import zstandard as zstd

from analyze_workload import read_lines
from reconstruct_requests import BLOCK, LIMIT, Renderer, compact, lcp


def compressed_lines(path):
    with path.open("rb") as source:
        with zstd.ZstdDecompressor().stream_reader(source, read_across_frames=True) as stream:
            with io.TextIOWrapper(stream, encoding="utf-8") as text:
                for line in text:
                    yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.root
    directory = root / ("raw/pilot-processed" if args.pilot else "processed")
    count = 8 if args.pilot else 100
    renderer = Renderer(root / "raw/tokenizer")
    selected = json.loads((root / "sample_manifest.json").read_bytes())["selected"][:count]
    sessions = {r["session_id"]:r for r in read_lines(directory / "sessions.jsonl")}
    assert len(sessions) == len(selected) == len({r["instance_id"] for r in selected}) == count
    for entry in selected:
        raw = root / "raw" / "trajectories" / entry["raw_file"]
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == entry["raw_sha256"]
    summaries = {r["request_id"]:r for r in read_lines(directory / "request_metrics.jsonl")}
    reloads, eligible, replayed = 0, 0, 0
    found = set()
    counts = Counter()
    snapshots = {}
    previous = {}
    prior_tokens = {}
    for r in compressed_lines(directory / "requests.jsonl.zst"):
        ident, session = r["request_id"], r["session_id"]
        assert ident not in found and session in sessions
        assert all(r[k] == v for k,v in summaries[ident].items()), ident
        found.add(ident)
        counts[session] += 1
        assert r["round_id"] == counts[session] and r["parent_request_id"] == previous.get(session), ident
        previous[session] = ident
        following = f"{session}-r{counts[session]+1:03d}" if counts[session] < sessions[session]["recorded_model_calls"] else None
        assert following == r["next_request_dependency"], ident
        ids = r["input_token_ids"]
        assert len(ids) == r["input_token_count"] and r["input_token_count"]+r["reference_output_token_count"] == r["context_total_tokens"]
        assert r["context_limit_eligible"] == (r["context_total_tokens"] <= LIMIT and r["reference_output_token_count"] > 0)
        assert r["replay_prefix_eligible"] == (r["round_id"] <= sessions[session]["eligible_prefix_calls"])
        if session in prior_tokens:
            assert r["previous_input_lcp_tokens"] == lcp(prior_tokens[session], ids)
            assert r["block_aligned_reusable_tokens"] % BLOCK == 0
            assert r["block_aligned_reusable_tokens"] <= min(r["previous_context_lcp_tokens"],len(ids))
        prior_tokens[session] = ids
        if r["round_id"] in {1, sessions[session]["eligible_prefix_calls"], sessions[session]["recorded_model_calls"]}:
            prompt = renderer.render(r["reconstructed_messages"], r["reconstructed_tool_definitions"])
            assert r["rendered_prompt"] == prompt and ids == renderer._encode(prompt), ident
            reloads += 1
        eligible += r["context_limit_eligible"]
        if r["replay_prefix_eligible"]:
            next_id = following if counts[session] < sessions[session]["eligible_prefix_calls"] else None
            snapshots[ident] = hashlib.sha256(compact(r | {"next_request_dependency":next_id}).encode()).hexdigest()
    assert found == summaries.keys()
    for r in compressed_lines(directory / "replay_eligible.jsonl.zst"):
        assert snapshots.pop(r["request_id"]) == hashlib.sha256(compact(r).encode()).hexdigest()
        assert r["context_limit_eligible"] and r["replay_prefix_eligible"]
        replayed += 1
    assert not snapshots
    assert replayed == sum(row["eligible_prefix_calls"] for row in sessions.values())
    result = dict(sessions=len(sessions), requests=len(found), directly_retokenized_requests=reloads,
                  individually_eligible_requests=eligible, replay_requests=replayed,
                  raw_hashes_checked=len(selected), replay_identity_and_dependencies_validated=True)
    (directory / "validation.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
