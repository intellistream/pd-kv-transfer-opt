"""Check each fixed pair with one short, explicitly non-measurement request."""

import argparse
import asyncio
import json
from pathlib import Path

import httpx
from study_hosts import load_hosts


MODEL = "/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B"


async def one(client, rank, prefill_host):
    request_id = f"rdmacheck-{rank}"
    body = {"model": MODEL, "prompt": [1000 + rank] * 1024, "max_tokens": 2,
            "min_tokens": 2, "ignore_eos": True, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True}
    tokens, done, status = 0, False, None
    async with client.stream("POST", f"http://{prefill_host}:{8000+rank}/v1/completions",
                             json=body, headers={"X-Request-Id": request_id}) as response:
        status = response.status_code
        response.raise_for_status()
        if response.headers.get("X-Request-Id") != request_id:
            raise RuntimeError("the proxy did not preserve the request identity")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError("the pair returned an error")
            tokens += sum(len(choice.get("token_ids") or []) for choice in event.get("choices", []))
    return {"pair": rank, "request_id": request_id, "status": status,
            "output_tokens": tokens, "stream_finished": done}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--hosts", type=Path, required=True)
    args = parser.parse_args()
    hosts = load_hosts(args.hosts)
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, read=300)) as client:
        rows = await asyncio.gather(*(one(client, i, hosts["prefill_host"]) for i in range(8)), return_exceptions=True)
    result = [{"error": f"{type(row).__name__}: {row}"} if isinstance(row, BaseException) else row
              for row in rows]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if any("error" in row or row["output_tokens"] != 2 or not row["stream_finished"] for row in result):
        raise RuntimeError("at least one pair failed the minimum correctness check")
    print("eight pair responses completed; verify RDMA trace separately")


if __name__ == "__main__":
    asyncio.run(main())
