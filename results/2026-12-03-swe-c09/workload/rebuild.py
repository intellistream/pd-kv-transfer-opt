"""Rebuild the complete C09 replay from the pinned public SWE parent."""

import argparse
from array import array
import gzip
from hashlib import sha256
from itertools import takewhile
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "2026-12-02-swe-rdma-workload-search/workloads"
sys.path.insert(0, str(PREVIOUS))
from rebuild_inputs import REPLY, load, pieces, token_digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-workload", type=Path, required=True, help="Rebuilt original 32-session prompts.jsonl.gz")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Directory containing the pinned tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the C09 replay")
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists():
        raise FileExistsError(target)

    from tokenizers import Tokenizer

    fingerprints = load(HERE / "fingerprints.json")
    plan_bytes = (HERE / "plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    tokenizer = args.tokenizer / "tokenizer.json"
    require(sha256(plan_bytes).hexdigest() == fingerprints["measured_plan_sha256"], "Published C09 plan differs")
    require(sha256(tokenizer.read_bytes()).hexdigest() == plan["tokenizer_files"]["tokenizer.json"], "Qwen tokenizer differs")
    with gzip.open(HERE / "recipe.json.gz", "rt", encoding="utf8") as stream:
        recipe = json.load(stream)
    with gzip.open(HERE / "requests.jsonl.gz", "rt", encoding="utf8") as stream:
        jobs = list(map(json.loads, stream))
    parent_plan = PREVIOUS / "plans/swe-pro-rdma-32.json"
    require(sha256(parent_plan.read_bytes()).hexdigest() == recipe["parent_plan_sha256"], "Published source plan differs")
    construction = load(PREVIOUS / "construction.json")
    construction.update(worked_examples=recipe["worked_examples"], shared_prefix_tokens=2048)
    head, fragments, endings = pieces(Tokenizer.from_file(str(tokenizer)), construction, jobs, args.parent_workload)
    require(token_digest(head) == fingerprints["shared_prefix_sha256"], "Aligned C09 prefix differs")
    recipe["prefix_ids"] = head.tolist()
    recipe_bytes = json_bytes(recipe)
    require(sha256(recipe_bytes).hexdigest() == fingerprints["measured_recipe_sha256"], "Rebuilt C09 recipe differs")
    require(len(jobs) == plan["requests"], "Input index size differs")

    target.parent.mkdir(parents=True, exist_ok=True)
    plain = sha256()
    with TemporaryDirectory(dir=target.parent, prefix="swe-c09-") as temp:
        pending = Path(temp) / "inputs"
        pending.mkdir()
        payload = pending / "prompts.jsonl.gz"
        previous = array("I")
        with payload.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=4) as out:
            for j in jobs:
                if j["turn"] == 0:
                    previous = array("I")
                ids = head + fragments[REPLY][j["source_event"]] + endings[j["keyword"]]
                require(len(ids) == j["prompt_tokens"] and token_digest(ids) == j["prompt_sha256"],
                        f"Reconstructed request differs: {j['id']}")
                lcp = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(previous, ids)))
                row = {"session_id": j["session_id"], "turn": j["turn"], "tool_gap_s": j["tool_gap_s"],
                       "prefix_tokens": lcp, "prompt_tokens": len(ids), "prompt_sha256": j["prompt_sha256"],
                       "suffix": ids[lcp:].tolist(), "expected_label": j["expected_label"],
                       "source_action_response": j["source_event"], "property": j["keyword"]}
                line = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf8")
                plain.update(line)
                out.write(line)
                previous = ids
        require(plain.hexdigest() == fingerprints["uncompressed_input_sha256"], "Rebuilt C09 token stream differs")
        digest = sha256(payload.read_bytes()).hexdigest()
        exact = digest == fingerprints["measured_input_sha256"]
        if not exact:
            # Different zlib builds can represent the identical checked JSONL with different bytes.
            plan["workload_sha256"] = digest
        (pending / "plan.json").write_bytes(plan_bytes if exact else json_bytes(plan))
        (pending / "recipe.json").write_bytes(recipe_bytes)
        pending.rename(target)
    print(json.dumps({"requests": len(jobs), "input_sha256": digest, "matches_measured_gzip": exact,
                      "uncompressed_input_sha256": plain.hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
