"""Run the fixed EXP2-A.1 request matrix from the CPU workspace."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
import urllib.request

def config(root, name):
    source = (root / f"{name}.yaml").read_text(encoding="utf-8")
    try:
        import yaml
    except ModuleNotFoundError:
        return json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    return yaml.safe_load(source)


def request_tokens(seed, length, sample, category):
    generator = random.Random(f"exp2-a1/{seed}/{length}/{sample}/{category}")
    # Qwen2.5 vocabulary IDs in this interval are ordinary text tokens.
    return [generator.randrange(1000, 10000) for _ in range(length)]


def stream_completion(opener, endpoint, model, workload, input_ids, request_id):
    payload = dict(workload["request"], model=model, prompt=input_ids, return_token_ids=True)
    request = urllib.request.Request(
        endpoint, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Request-Id": request_id},
    )
    timeout = workload["request_timeout_seconds"]
    start_ns = time.monotonic_ns()
    output = {
        "request_id": request_id,
        "input_tokens": len(input_ids),
        "input_sha256": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest(),
        "request_sent_ns": start_ns,
        "request_sent_wall_ns": time.time_ns(),
        "token_chunks": [],
    }
    try:
        with opener.open(request, timeout=timeout) as response:
            output["response_id"] = response.headers.get("X-Request-Id")
            for raw in response:
                now = time.monotonic_ns()
                if (now - start_ns) > timeout * 1e9:
                    raise TimeoutError(f"Request exceeded {timeout} seconds")
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    output["response_finished_ns"] = now
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    output["usage"] = event["usage"]
                for choice in event.get("choices", ()):
                    ids = choice.get("token_ids") or []
                    if ids:
                        output["token_chunks"].append({"monotonic_ns": now, "ids": ids})
    except (OSError, RuntimeError, ValueError) as exc:
        output["error"] = str(exc)
    chunks = output["token_chunks"]
    count = sum(len(chunk["ids"]) for chunk in chunks)
    output["output_tokens"] = count
    output["timestamp_granularity"] = "token" if all(len(c["ids"]) == 1 for c in chunks) else "chunk"
    if chunks:
        output["ttft_ms"] = (chunks[0]["monotonic_ns"] - start_ns) / 1e6
        output["e2e_ms"] = (chunks[-1]["monotonic_ns"] - start_ns) / 1e6
        if count > 1:
            output["tpot_ms"] = (chunks[-1]["monotonic_ns"] - chunks[0]["monotonic_ns"]) / (count - 1) / 1e6
            if len(chunks[0]["ids"]) == 1:
                output["ttst_ms"] = (chunks[1]["monotonic_ns"] - start_ns) / 1e6
    usage = output.get("usage", {})
    details = usage.get("prompt_tokens_details") or {}
    output["prefill_cache_hit_tokens"] = details.get("prefill_cached_tokens")
    output["decode_reported_cache_tokens"] = details.get("cached_tokens")
    output["valid"] = (
        "error" not in output and "response_finished_ns" in output and output.get("response_id") == request_id
        and usage.get("prompt_tokens") == len(input_ids)
        and count == workload["request"]["max_tokens"] == usage.get("completion_tokens")
        and details.get("prefill_cached_tokens") == 0
    )
    return output


def matrix(workload, pairs, mode):
    if mode == "smoke":
        for pair, length in itertools.product(pairs, workload["input_lengths"]):
            yield pair, length, 41, 0, "smoke", "smoke"
    elif mode == "pilot":
        for sample in range(30):
            yield "pair0", 4096, 45, sample, "pilot", "warmup" if sample < 10 else "measured"
    elif mode == "profile":
        for length in (4096, 16384):
            yield "pair0", length, 47, 0, "separate-profile", "profile"
    elif mode == "drain":
        for pair in pairs:
            yield pair, workload["input_lengths"][0], 46, 0, "observer-drain", "drain"
    else:
        for seed in workload["repeat_seeds"]:
            points = list(itertools.product(pairs, workload["input_lengths"]))
            random.Random(seed).shuffle(points)
            for pair, length in points:
                for kind, count in (
                    ("warmup", workload["warmup_per_point"]), ("measured", workload["requests_per_point"])
                ):
                    for sample in range(count):
                        yield pair, length, seed, sample, f"formal-{kind}", kind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("mode", choices=("smoke", "pilot", "formal", "profile", "drain"))
    args = parser.parse_args()
    root = args.config_root
    workload = config(root, "workload_config")
    engine = config(root, "engine_config")
    cluster = config(root, "cluster_config")
    topology = config(root, Path(cluster["topology"]).stem)
    endpoints = {
        pair: f"http://{topology['nodes'][cfg['proxy_node']]['host_ip']}:{cfg['proxy_port']}{workload['api']}"
        for pair, cfg in cluster["pairs"].items()
    }
    configuration_hash = hashlib.sha256()
    for path in sorted(root.glob("*.yaml")):
        configuration_hash.update(path.name.encode())
        configuration_hash.update(path.read_bytes())
    config_hash = configuration_hash.hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with args.output.open("x", encoding="utf-8", buffering=1) as records:
        for ordinal, (pair, length, seed, sample, category, kind) in enumerate(matrix(workload, endpoints, args.mode)):
            request_id = f"{args.run_id}-{pair}-{length}-{seed}-{kind}-{sample}"
            inputs = request_tokens(seed, length, sample, category)
            result = stream_completion(opener, endpoints[pair], engine["model_path"], workload, inputs, request_id)
            result.update(pair=pair, run_id=args.run_id, config_hash=config_hash, mode=args.mode,
                          seed=seed, kind=kind, sample=sample, ordinal=ordinal)
            records.write(json.dumps(result, separators=(",", ":")) + "\n")
            if ordinal % 10 == 0 or not result["valid"]:
                print(request_id, result.get("e2e_ms"), result["valid"], result.get("error"), flush=True)
            if not result["valid"]:
                raise SystemExit(f"Validation failed for {request_id}")


if __name__ == "__main__":
    main()
