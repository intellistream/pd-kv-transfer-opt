"""Issue one small service request so buffered worker evidence is flushed."""
import asyncio
import argparse
import httpx


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    payload = {"model": args.model, "prompt": list(range(128)),
               "max_tokens": 1, "min_tokens": 1, "temperature": 0.0, "stream": False}
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, read=120)) as client:
        response = await client.post(args.url.rstrip("/") + "/v1/completions", json=payload,
                                     headers={"X-Request-Id": "dualpath-check-pair0-128-42-smoke-3"})
        response.raise_for_status()
        result = response.json()
        if result.get("error") or result.get("usage", {}).get("completion_tokens") != 1:
            raise RuntimeError("trace-flush service request failed")
    print("trace-flush request completed")


asyncio.run(main())
