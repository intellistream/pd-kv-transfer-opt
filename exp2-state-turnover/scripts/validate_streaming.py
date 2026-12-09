"""Compare native greedy streaming through the TP2 engine and its P/D pair."""

import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def call(opener, endpoint, route, payload, request_id):
    request = urllib.request.Request(
        endpoint.rstrip("/") + route,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-Request-Id": request_id},
    )
    try:
        return opener.open(request, timeout=600)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{request_id} HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc


def stream(opener, endpoint, model, prompt_ids, request_id):
    payload = {
        "model": model, "prompt": prompt_ids, "add_special_tokens": False,
        "stream": True, "stream_options": {"include_usage": True},
        "max_tokens": 8, "min_tokens": 8, "ignore_eos": True,
        "top_p": 1.0, "temperature": 0.0, "return_token_ids": True,
    }
    sent_ns = time.monotonic_ns()
    with call(opener, endpoint, "/v1/completions", payload, request_id) as response:
        header_ns = time.monotonic_ns()
        header_id = response.headers.get("X-Request-Id")
        events = []
        for raw in response:
            ts = time.monotonic_ns()
            if raw.startswith(b"data:"):
                data = raw[5:].strip()
                if data == b"[DONE]":
                    events.append({"timestamp_monotonic_ns": ts, "done": True})
                    break
                events.append({"timestamp_monotonic_ns": ts, "data": json.loads(data)})
    ids = []
    usage = None
    for event in events:
        data = event.get("data", {})
        for choice in data.get("choices", []):
            ids.extend(choice.get("token_ids") or [])
        if data.get("usage") is not None:
            usage = data["usage"]
    return {
        "request_id": request_id, "response_request_id": header_id, "events": events,
        "begin_monotonic_ns": sent_ns, "headers_monotonic_ns": header_ns,
        "token_ids": ids, "usage": usage,
        "passed": bool(events and events[-1].get("done") and len(ids) == 8
                       and usage and usage.get("prompt_tokens") == len(prompt_ids)
                       and usage.get("completion_tokens") == 8 and header_id == request_id),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pair")
    parser.add_argument("prefill")
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--proxy")
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    text = f"Complete this factual sentence in English. Example {args.pair}. Water freezes at"
    if args.proxy:
        text = f"Example {args.pair}. " + 120 * "Water, ice, and steam are forms of the same substance. " + text
    with call(opener, args.prefill, "/tokenize", {
        "model": args.model, "prompt": text, "add_special_tokens": False,
    }, f"exp2-tokenize-{args.pair}") as response:
        ids = json.load(response)["tokens"]
    if args.proxy and len(ids) < 1024:
        raise RuntimeError("Paired validation requires enough tokens for multiple full KV blocks")
    results = {"pair": args.pair, "prompt_tokens": ids}
    if args.proxy:
        results["disaggregated"] = stream(opener, args.proxy, args.model, ids, f"exp2-split-{args.pair}")
    results["standalone_tp2"] = stream(opener, args.prefill, args.model, ids, f"exp2-direct-{args.pair}")
    if args.proxy:
        results["greedy_tokens_match"] = (
            results["standalone_tp2"]["token_ids"] == results["disaggregated"]["token_ids"]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        name: {key: data[key] for key in ("passed", "token_ids", "usage")}
        for name, data in results.items() if isinstance(data, dict)
    }, indent=2))
    if not all(data["passed"] for data in results.values() if isinstance(data, dict)):
        raise SystemExit(1)
    if "greedy_tokens_match" in results and not results["greedy_tokens_match"]:
        raise SystemExit("Greedy token sequences differ")


if __name__ == "__main__":
    main()
