"""Fill only the verified coverage gaps in an interrupted EXP2-A.1 matrix."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import urllib.request

from run_exp2_a1 import config, request_tokens, stream_completion


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def plan(workload, pairs, observed, joined, target):
    by_id = {row["request_id"]: row for row in joined}
    assert set(by_id) == {row["request_id"] for row in observed}, "Coverage join is incomplete"
    matched = Counter()
    used = defaultdict(set)
    for row in observed:
        pair, length, kind = row["pair"], row["input_tokens"], row["kind"]
        used[pair, length, kind].add((row["seed"], row["sample"]))
        if by_id[row["request_id"]]["valid"]:
            matched[pair, length, kind] += 1
    for pair in pairs:
        for length in workload["input_lengths"]:
            needed = max(0, target - matched[pair, length, "measured"])
            if not needed:
                continue
            warmup = max(0, 3 - matched[pair, length, "warmup"])
            for kind, count in (("warmup", warmup), ("measured", needed)):
                candidates = (
                    (seed, sample) for seed in workload["repeat_seeds"]
                    for sample in range(max(target, workload["requests_per_point"]))
                    if (seed, sample) not in used[pair, length, kind]
                )
                for _ in range(count):
                    seed, sample = next(candidates)
                    yield pair, length, seed, kind, sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_root", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("joined", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("--target", type=int, default=20)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = args.config_root
    workload = config(root, "workload_config")
    engine = config(root, "engine_config")
    cluster = config(root, "cluster_config")
    topology = config(root, Path(cluster["topology"]).stem)
    endpoints = {pair: f"http://{topology['nodes'][cfg['proxy_node']]['host_ip']}:{cfg['proxy_port']}{workload['api']}"
                 for pair, cfg in cluster["pairs"].items()}
    observed = jsonl(args.original)
    planned = list(plan(workload, endpoints, observed, jsonl(args.joined), args.target))
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.yaml")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    config_hash = digest.hexdigest()
    assert all(row["config_hash"] == config_hash for row in observed), "Frozen config differs from original run"
    counts = Counter((p, l, k) for p, l, _, k, _ in planned)
    print(json.dumps([dict(pair=p, input_tokens=l, kind=k, count=n) for (p, l, k), n in counts.items()]), flush=True)
    if args.plan_only:
        return
    with (args.run_dir / "supplement-plan.json").open("x", encoding="utf-8") as receipt:
        json.dump(planned, receipt)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (args.run_dir / "supplement-client.jsonl").open("x", encoding="utf-8", buffering=1) as file:
        for ordinal, (pair, length, seed, kind, sample) in enumerate(planned):
            request_id = f"{args.run_id}-{pair}-{length}-{seed}-{kind}-{sample}"
            tokens = request_tokens(seed, length, sample, f"formal-{kind}")
            result = stream_completion(opener, endpoints[pair], engine["model_path"], workload, tokens, request_id)
            result.update(pair=pair, run_id=args.run_id, config_hash=config_hash, mode="exploratory",
                          seed=seed, kind=kind, sample=sample, ordinal=ordinal)
            file.write(json.dumps(result, separators=(",", ":")) + "\n")
            if ordinal % 5 == 0 or not result["valid"]:
                print(request_id, result.get("e2e_ms"), result["valid"], result.get("error"), flush=True)
            if not result["valid"]:
                raise SystemExit(f"Validation failed for {request_id}")


if __name__ == "__main__":
    main()
