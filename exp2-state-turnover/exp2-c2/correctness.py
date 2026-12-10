"""One two-round correctness check for EXP2-C.2 local restore plus remote suffix."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx
import yaml


MODEL = "/models/Qwen2.5-14B-Instruct"
ENGINE_URLS = {
    "P0": "http://192.168.0.84:8100", "P1": "http://192.168.0.84:8101",
    "D0": "http://192.168.0.6:8200", "D1": "http://192.168.0.6:8201",
}


async def reset(client):
    for name, url in ENGINE_URLS.items():
        response = await client.post(url + "/reset_prefix_cache", params={"reset_external": "true"})
        response.raise_for_status()
        if response.json() != {"success": True}:
            raise RuntimeError(f"{name} reset failed: {response.text}")


async def reset_hbm_only(client):
    for name, url in ENGINE_URLS.items():
        response = await client.post(url + "/reset_prefix_cache")
        response.raise_for_status()
        if response.json() != {"success": True}:
            raise RuntimeError(f"{name} HBM reset failed: {response.text}")


async def request(client, workload, pair_url, ident, prompt, budget):
    payload = dict(workload["request"], prompt=prompt, model=MODEL,
                   max_tokens=budget, min_tokens=budget, return_token_ids=True)
    started = time.monotonic()
    ids = []
    finish_reason = None
    async with client.stream("POST", pair_url + workload["api"], json=payload,
                       headers={"X-Request-Id": ident}) as response:
        response.raise_for_status()
        if response.headers.get("X-Request-Id") != ident:
            raise RuntimeError("proxy did not preserve request identity")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            for choice in event.get("choices", ()):
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                ids.extend(choice.get("token_ids") or [])
    return {"request_id": ident, "elapsed_ms": (time.monotonic() - started) * 1000,
            "output_tokens": len(ids), "finish_reason": finish_reason}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--store-wait-seconds", type=float, default=12)
    args = parser.parse_args()
    source = args.source_run.resolve(strict=True)
    args.output.mkdir(exist_ok=False)
    sys.path.insert(0, str(source / "code"))
    from prepare_replay import read_rows, token_bytes

    manifest = json.loads((source / "replay_manifest.json").read_bytes())
    workload = yaml.safe_load((source / "code/a1_workload.yaml").read_text())
    wanted = {row["request_id"]: row for session in manifest["sessions"].values()
              for row in session["rounds"]}
    prompts = {}
    for ident, ids in read_rows(source / "prompt_ids.jsonl.zst"):
        if hashlib.sha256(token_bytes(ids)).hexdigest() != wanted[ident]["token_ids_uint32le_sha256"]:
            raise RuntimeError("frozen prompt checksum differed")
        prompts[ident] = ids

    candidates = []
    for sid, session in manifest["sessions"].items():
        if session["pair"] != "pair0" or len(session["rounds"]) < 2:
            continue
        first, second = session["rounds"][:2]
        lcp = int(second["previous_input_lcp_tokens"])
        if lcp < 1024:
            continue
        candidates.append((first["reference_output_token_count"] + second["reference_output_token_count"],
                           -lcp, len(prompts[first["request_id"]]), sid, first, second))
    if not candidates:
        raise RuntimeError("no suitable two-round pair0 session")
    _, neg_lcp, _, sid, first, second = min(candidates)
    first_prompt = prompts[first["request_id"]]
    second_prompt = prompts[second["request_id"]]
    budget = 4
    base = "exp2-c2-correctness-pair0"
    first_id = f"{base}-{len(first_prompt)}-42-smoke-1"
    second_id = f"{base}-{len(second_prompt)}-42-smoke-2"

    timeout = httpx.Timeout(30, read=600)
    async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
        await reset(client)
        one = await request(client, workload, "http://192.168.0.84:8000", first_id, first_prompt, budget)
        await asyncio.sleep(args.store_wait_seconds)
        await reset_hbm_only(client)
        two = await request(client, workload, "http://192.168.0.84:8000", second_id, second_prompt, budget)
    result = {
        "session_id": sid,
        "accounted_lcp_tokens": -neg_lcp,
        "actual_first_prompt_tokens": len(first_prompt),
        "actual_second_prompt_tokens": len(second_prompt),
        "store_wait_seconds": args.store_wait_seconds,
        "before_second_round": "HBM prefix cache reset; DRAM retained",
        "first": one, "second": two,
    }
    (args.output / "correctness.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
