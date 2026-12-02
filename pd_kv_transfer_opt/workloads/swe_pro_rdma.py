"""Freeze full public SWE-bench Pro request histories for token-only serving replay."""

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
import hashlib
from itertools import takewhile
import json
import math
from pathlib import Path
import re
import sys
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

from pd_kv_transfer_opt.common import new_directory, read_json, sha256, write_json


SELECTION = Path("configs/swe-pro-rdma-32.json")
OUTPUT = Path("data/swe-pro-rdma-32")
SCHEDULE = "swe-pro-rdma-replay/v1"
WORKLOAD_NAME = "prompts.jsonl.gz"
PLAN_NAME = "plan.json"
QUALIFY = "swe-pro-rdma-qualify"
PAIRED = "swe-pro-rdma-paired"
RATE_COMPARISON = "swe-pro-rdma-rate-comparison"
GROUPS = (QUALIFY, PAIRED, RATE_COMPARISON)
PER_PORT_MBPS = (12500, 25000)
PORTS_PER_HOST = 4
HOST_CAPS_GBPS = (50, 100)
CHAT_BARRIERS = re.compile(r"(<\|im_start\|>|<\|im_end\|>)")


def token_digest(ids):
    packed = array("I", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return hashlib.sha256(packed).hexdigest()


def fetch(url, expected):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response:
                data = response.read()
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Published source hash changed for {url}")
    return data


def tool_schemas(selection):
    """Use the public SWE-agent v1.1.0 bundles as static template inputs."""
    import yaml

    base = "https://raw.githubusercontent.com/SWE-agent/SWE-agent"
    tools = {"bash": {"docstring": "runs the given command directly in bash",
                     "arguments": [{"name": "command", "type": "string",
                                    "description": "The bash command to execute.", "required": True}]}}
    for bundle, digest in selection["tool_bundles"].items():
        url = f"{base}/{selection['tools_revision']}/tools/{bundle}/config.yaml"
        tools.update(yaml.safe_load(fetch(url, digest))["tools"])
    schemas = []
    for name, tool in tools.items():
        properties, required = {}, []
        for argument in tool.get("arguments", []):
            properties[argument["name"]] = {key: argument[key] for key in ("type", "description", "items", "enum")
                                             if key in argument}
            if argument["required"]:
                required.append(argument["name"])
        schemas.append({"type": "function", "function": {"name": name, "description": tool["docstring"],
                       "parameters": {"type": "object", "properties": properties, "required": required}}})
    return schemas


def chat_renderer(folder, selection):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    for name, digest in selection["tokenizer_files"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Mismatched Qwen checkpoint metadata: {name}")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    environment = Environment(trim_blocks=True, lstrip_blocks=True)
    environment.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": False}

    def invalid_template(message):
        raise ValueError(message)

    environment.globals["raise_exception"] = invalid_template
    template = environment.from_string((folder / "chat_template.jinja").read_text(encoding="utf-8"))
    added = {item.content: item for item in tokenizer.get_added_tokens_decoder().values()}
    separable = all(name in added and added[name].special and not added[name].normalized
                    and not added[name].lstrip and not added[name].rstrip and not added[name].single_word
                    for name in ("<|im_start|>", "<|im_end|>"))
    return tokenizer, template, separable


def visible_messages(query):
    for source in query:
        message = {key: source[key] for key in ("role", "content", "reasoning_content") if key in source}
        if message.get("content") is None:
            message["content"] = ""
        if source.get("tool_calls"):
            calls = []
            for call in source["tool_calls"]:
                function = call.get("function", call)
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                calls.append({"function": {"name": function["name"], "arguments": arguments}})
            message["tool_calls"] = calls
        yield message


def session_inputs(spec, selection, tools, renderer):
    raw = fetch(selection["source_base"] + quote(spec["source_key"]), spec["sha256"])
    source = json.loads(raw)
    del raw
    trace, info = source["trajectory"], source["info"]
    if (info["exit_status"] != "submitted" or len(trace) != spec["calls"]
            or len(trace) != info["model_stats"]["api_calls"]):
        raise ValueError(f"Source did not complete all calls for {spec['task']}")
    config = source["replay_config"]
    tool_config = (json.loads(config) if isinstance(config, str) else config)["agent"]["tools"]
    bundles = [entry["path"].rsplit("/", 1)[-1] for entry in tool_config["bundles"]]
    if (bundles != list(selection["tool_bundles"]) or tool_config.get("enable_bash_tool") is not True
            or tool_config["parse_function"]["type"] != "function_calling"):
        raise ValueError(f"Unexpected source tool configuration for {spec['task']}")
    version = info["swe_agent_version"]
    if version != "1.1.0":
        raise ValueError(f"Unexpected SWE-agent source version {version} for {spec['task']}")
    tokenizer, template, separable = renderer

    @lru_cache(maxsize=256)
    def segment(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    previous, rows, hashes, gap = [], [], hashlib.sha256(), 0.0
    checks = (0, len(trace) // 2, len(trace) - 1)
    for turn, step in enumerate(trace):
        rendered = template.render(messages=list(visible_messages(step["query"])), tools=tools,
                                   add_generation_prompt=True, enable_thinking=True)
        if separable:
            tokens = [token for part in CHAT_BARRIERS.split(rendered) if part for token in segment(part)]
            if turn in checks and tokens != tokenizer.encode(rendered, add_special_tokens=False).ids:
                raise ValueError(f"Token boundary check failed in {spec['task']} turn {turn}")
        else:
            tokens = tokenizer.encode(rendered, add_special_tokens=False).ids
        if not tokens or len(tokens) + selection["max_output_tokens"] > selection["context_tokens"]:
            raise ValueError(f"Unmodified prompt and output budget exceed context in {spec['task']} turn {turn}")
        prefix = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(previous, tokens)))
        digest = token_digest(tokens)
        hashes.update(bytes.fromhex(digest))
        rows.append({"turn": turn, "tool_gap_s": gap, "prefix_tokens": prefix,
                     "prompt_tokens": len(tokens), "prompt_sha256": digest, "suffix": tokens[prefix:]})
        previous = tokens
        if turn + 1 < len(trace):
            gap = step["execution_time"]
            if type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0:
                raise ValueError(f"Missing or invalid archived tool execution time in {spec['task']} turn {turn}")
    segment.cache_clear()
    return rows, {"source_swe_agent_version": version, "source_swe_agent_hash": info["swe_agent_hash"],
                  "ordered_prompt_sha256": hashes.hexdigest()}


def prepare(selection_path, tokenizer_path, target):
    selection = read_json(selection_path)
    settings = selection["root_plan"]
    window = settings["cohort_sessions"] * 60 / settings["nominal_sessions_per_minute"]
    sources = selection["sessions"]
    if (selection["schema"] != "swe-pro-rdma-selection/v1" or len(sources) != settings["cohort_sessions"]
            or len({row["task"] for row in sources}) != len(sources)
            or sum(row["calls"] for row in sources) != selection["calls"]):
        raise ValueError("The frozen selection has inconsistent session or call counts")
    renderer = chat_renderer(tokenizer_path, selection)
    tools = tool_schemas(selection)
    target = new_directory(target)
    payload = target / WORKLOAD_NAME
    sessions = []
    total_tokens = total_prefix = max_prompt = 0
    tool_seconds = 0.0
    with payload.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                                                 compresslevel=4) as compressed:
        # Keep at most four source traces in memory. Preserve the frozen order in the artifact.
        with ThreadPoolExecutor(max_workers=4) as workers:
            for start in range(0, len(sources), 4):
                batch = sources[start:start + 4]
                results = workers.map(lambda spec: session_inputs(spec, selection, tools, renderer), batch)
                for spec, (rows, identity) in zip(batch, results, strict=True):
                    sid = f"swe-{len(sessions):02d}"
                    sessions.append({**spec, **identity, "session_id": sid, "root_s": window * spec["root_fraction"]})
                    for row in rows:
                        record = json.dumps({"session_id": sid, **row}, separators=(",", ":"), allow_nan=False)
                        compressed.write(record.encode() + b"\n")
                        total_tokens += row["prompt_tokens"]
                        total_prefix += row["prefix_tokens"]
                        max_prompt = max(max_prompt, row["prompt_tokens"])
                        tool_seconds += row["tool_gap_s"]
                    print(f"{sid}: {len(rows)} complete calls", flush=True)
    plan = {"schema": SCHEDULE, "selection_sha256": sha256(selection_path), "sessions": sessions,
            "root_plan": {**settings, "window_s": window}, "requests": selection["calls"],
            "context_tokens": selection["context_tokens"], "max_output_tokens": selection["max_output_tokens"],
            "served_model": selection["served_model"], "tokenizer_files": selection["tokenizer_files"],
            "static_tool_schema_sha256": hashlib.sha256(json.dumps(tools, ensure_ascii=False).encode()).hexdigest(),
            "tools_revision": selection["tools_revision"], "workload_sha256": sha256(payload),
            "total_prompt_tokens": total_tokens, "adjacent_prefix_tokens": total_prefix,
            "max_prompt_tokens": max_prompt, "archived_tool_seconds": tool_seconds}
    write_json(target / PLAN_NAME, plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plan = prepare(args.selection, args.tokenizer, args.output)
    print(json.dumps({key: plan[key] for key in ("requests", "workload_sha256", "max_prompt_tokens")}))


if __name__ == "__main__":
    main()
