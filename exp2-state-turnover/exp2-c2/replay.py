"""Replay full EXP1 token histories with asynchronous fixed-pair sessions."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import re
import time

import anyio
import httpx
import yaml

from prepare_replay import read_rows, sha256, token_bytes


MODEL = "/models/Qwen2.5-14B-Instruct"
ENGINE_URLS = {
    "P0": "http://192.168.0.84:8100", "P1": "http://192.168.0.84:8101",
    "D0": "http://192.168.0.6:8200", "D1": "http://192.168.0.6:8201",
}
PAIR_URLS = {"pair0": "http://192.168.0.84:8000", "pair1": "http://192.168.0.84:8001"}
METRICS = re.compile(
    r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total|"
    r"prefix_cache_hits_total|prefix_cache_queries_total)(?:\{[^\n]*\})? ([^\s]+)$", re.MULTILINE
)


class Replay:
    def __init__(self, root, arm, workload, client, manifest, prompts, *,
                 run_id="exp2-b-20261209-r1", reset_external=False):
        self.arm = arm
        self.client = client
        self.manifest = manifest
        self.prompts = prompts
        self.params = workload["request"]
        self.timeout = workload["request_timeout_seconds"]
        self.endpoint = workload["api"]
        self.run_id = run_id
        self.reset_external = reset_external
        self.sequence = 0
        self.active = set()
        self.sent = {}
        self.log = (root / "client.jsonl").open("x", buffering=1, encoding="utf-8")

    def event(self, event, **data):
        self.log.write(json.dumps({
            "event": event, "run": self.arm, "wall_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(), **data,
        }, separators=(",", ":")) + "\n")

    async def reset(self):
        async def reset_one(name, url):
            for attempt in range(1, 16):
                params = {"reset_external": "true"} if self.reset_external else None
                response = await self.client.post(url + "/reset_prefix_cache", params=params)
                response.raise_for_status()
                result = response.json()
                self.event("cache_reset", engine=name, result=result, attempt=attempt,
                           reset_external=self.reset_external)
                if result == {"success": True}:
                    return
                await asyncio.sleep(2)
            raise RuntimeError(f"{name} did not release its prefix cache: {result}")

        await asyncio.gather(*(reset_one(name, url) for name, url in ENGINE_URLS.items()))

    async def request(self, sid, index, initial, formal_start, formal_end, prior_ids):
        session = self.manifest["sessions"][sid]
        pair = session["pair"]
        row = session["rounds"][index]
        trace_id = row["request_id"]
        prompt = self.prompts[trace_id]
        budget = row["reference_output_token_count"]
        previous = (self.prompts[session["rounds"][index - 1]["request_id"]]
                    if index and prior_ids is not None else None)
        possible = None
        if previous is not None:
            possible = 0
            for a, b in zip(previous + prior_ids, prompt):
                if a != b:
                    break
                possible += 1
        self.sequence += 1
        # Satisfy the native proxy's request ID format and encode pair and phase.
        now = asyncio.get_running_loop().time()
        if now >= formal_end:
            return None
        phase = "measured" if now >= formal_start else "warmup"
        if self.arm == "smoke":
            phase = "smoke"
        ident = (f"{self.run_id}-{self.arm}-{pair}-{len(prompt)}-42-"
                 f"{phase}-{self.sequence}")
        self.event(
            "sent", request_id=ident, session_id=sid, pair=pair, phase=phase, source_id=trace_id,
            rounds_index=index, round_id=row["round_id"], input_tokens=len(prompt), output_budget=budget,
            sha256=row["token_ids_uint32le_sha256"], initial_session=initial,
            reserve_cold_start=not initial and index == 0, wait_seconds=row["wait_seconds"],
            reference_input_lcp_tokens=row["previous_input_lcp_tokens"] if index else None,
            reference_context_lcp_tokens=row["previous_context_lcp_tokens"] if index else None,
            generated_context_lcp_tokens=possible,
        )
        requested = dict(self.params, prompt=prompt, model=MODEL, max_tokens=budget,
                         min_tokens=budget, return_token_ids=True)
        ids = []
        usage = {}
        finish_reason = None
        first_ns = last_ns = second_ns = None
        start_ns = time.monotonic_ns()
        status, reason = "failed", None
        self.sent[ident] = sid
        try:
            with anyio.fail_after(self.timeout):
                async with self.client.stream(
                    "POST", PAIR_URLS[pair] + self.endpoint, json=requested,
                    headers={"X-Request-Id": ident},
                ) as response:
                    response.raise_for_status()
                    if response.headers.get("X-Request-Id") != ident:
                        raise ValueError("Unexpected proxy request identity")
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            status = "complete"
                            break
                        event = json.loads(data)
                        if event.get("error"):
                            raise RuntimeError("Stream returned an error")
                        if event.get("usage"):
                            usage = event["usage"]
                        for choice in event.get("choices", ()):
                            if choice.get("finish_reason") is not None:
                                finish_reason = choice["finish_reason"]
                            chunk = choice.get("token_ids") or []
                            if not chunk:
                                continue
                            seen_ns = time.monotonic_ns()
                            self.event("tokens", request_id=ident, received_ns=seen_ns, ids=chunk)
                            if not ids:
                                first_ns = seen_ns
                            if len(ids) == 1:
                                second_ns = seen_ns
                            ids.extend(chunk)
                            last_ns = seen_ns
            if status != "complete" or len(ids) != budget or usage.get("completion_tokens") != budget \
                    or usage.get("prompt_tokens") != len(prompt) or finish_reason != "length":
                status, reason = "failed", "stream or token budget did not match the frozen request"
        except asyncio.CancelledError:
            status, reason = "unfinished", "drain deadline"
            raise
        except httpx.HTTPStatusError as error:
            reason = f"HTTP {error.response.status_code}"
        except (httpx.HTTPError, ValueError, RuntimeError, TimeoutError) as error:
            reason = f"{type(error).__name__}: {str(error)[:300]}"
        finally:
            result_phase = ("window" if formal_start <= asyncio.get_running_loop().time() < formal_end
                            else "drain" if asyncio.get_running_loop().time() >= formal_end else "warmup")
            self.event(
                "finished", request_id=ident, status=status, reason=reason, result_phase=result_phase,
                request_start_ns=start_ns, output_count=len(ids), usage=usage, finish_reason=finish_reason,
                first_token_ns=first_ns, second_token_ns=second_ns, last_token_ns=last_ns,
            )
            self.sent.pop(ident)
        return ids if status == "complete" else None

    async def session(self, sid, initial, start, end, *, maximum=None, skip_wait=False):
        rows = self.manifest["sessions"][sid]["rounds"][:maximum]
        self.active.add(sid)
        self.event("session_started", session_id=sid, initial=initial, pair=self.manifest["sessions"][sid]["pair"])
        prior = None
        try:
            for index, row in enumerate(rows):
                if not skip_wait:
                    available = max(0, end - asyncio.get_running_loop().time())
                    await asyncio.sleep(min(row["wait_seconds"], available))
                if asyncio.get_running_loop().time() >= end:
                    break
                prior = await self.request(sid, index, initial, start, end, prior)
                if prior is None:
                    break
        finally:
            self.active.remove(sid)
            self.event("session_ended", session_id=sid)

    async def sample_client(self, end):
        loop = asyncio.get_running_loop()
        tick = loop.time()

        async def read_metrics(name, url):
            try:
                response = await self.client.get(url + "/metrics", timeout=0.4)
                response.raise_for_status()
                result = {key: float(value) for key, value in METRICS.findall(response.text)}
            except (httpx.HTTPError, ValueError) as error:
                result = {"error": str(error)}
            self.event("engine_sample", engine=name, metrics=result)

        while loop.time() < end:
            self.event("client_sample", active_sessions=len(self.active), in_flight=len(self.sent))
            await asyncio.gather(*(read_metrics(name, url) for name, url in ENGINE_URLS.items()))
            tick += 1
            if loop.time() >= tick:
                tick += int(loop.time() - tick) + 1
            await asyncio.sleep(max(0, tick - loop.time()))

    async def run(self):
        await self.reset()
        loop = asyncio.get_running_loop()
        timing = self.manifest["timing"]
        origin = loop.time()
        start = origin + timing["warmup_seconds"]
        end = start + timing["formal_seconds"]
        drain = end + timing["drain_seconds"]
        self.event(
            "planned", warmup_seconds=timing["warmup_seconds"], formal_seconds=timing["formal_seconds"],
            drain_seconds=timing["drain_seconds"],
            formal_start_monotonic_ns=time.monotonic_ns() + round((start - origin) * 1e9),
            formal_end_monotonic_ns=time.monotonic_ns() + round((end - origin) * 1e9),
        )
        reserves = {pair: iter(ids) for pair, ids in self.manifest["reserve_sessions"].items()}

        async def slot(pair, sid, delay):
            await asyncio.sleep(max(0, origin + delay - loop.time()))
            await self.session(sid, True, start, end)
            while loop.time() < end:
                replacement = next(reserves[pair], None)
                if replacement is None:
                    self.event("reserves_exhausted", pair=pair)
                    break
                await self.session(replacement, False, start, end)

        runtime = self.manifest["runs"][self.arm]
        slots = [
            asyncio.create_task(slot(pair, runtime[pair]["initial_sessions"][index],
                                     timing["launch_interval_seconds"] * (2 * index + pair_number)))
            for index in range(len(runtime["pair0"]["initial_sessions"]))
            for pair_number, pair in enumerate(PAIR_URLS)
        ]
        sampler = asyncio.create_task(self.sample_client(drain))
        try:
            await asyncio.sleep(max(0, start - loop.time()))
            self.event("formal_started", active_sessions=len(self.active), in_flight=len(self.sent))
            await asyncio.sleep(max(0, end - loop.time()))
            self.event("submission_stopped", active_sessions=len(self.active), in_flight=len(self.sent))
            _, pending = await asyncio.wait(slots, timeout=max(0, drain - loop.time()))
            for task in pending:
                task.cancel()
            outcomes = await asyncio.gather(*slots, return_exceptions=True)
            errors = [result for result in outcomes if isinstance(result, Exception)]
            if errors:
                raise RuntimeError(f"{len(errors)} session tasks failed") from errors[0]
        finally:
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)
        self.event("drain_finished")

    async def smoke(self):
        await self.reset()
        start = asyncio.get_running_loop().time()
        end = start + self.timeout
        items = self.manifest["sessions"]
        doses = [(16384, "pair0"), (32768, "pair1"), (65536, "pair0"), (65536, "pair1")]
        selected = []
        for stratum, pair in doses:
            pool = [sid for sid, item in items.items() if item["pair"] == pair and item["stratum"][0] == stratum
                    and item["rounds"][1]["previous_input_lcp_tokens"] >= 8 * 128]
            sid = min(pool, key=lambda candidate: sum(
                row["reference_output_token_count"] for row in items[candidate]["rounds"][:2]))
            selected.append(sid)
        await self.session(selected[0], True, start, end, maximum=2, skip_wait=True)
        await self.session(selected[1], True, start, end, maximum=2, skip_wait=True)
        await asyncio.gather(*(self.session(sid, True, start, end, maximum=1, skip_wait=True)
                               for sid in selected[2:]))
        self.event("smoke_finished")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("workload", type=Path, help="Frozen A.1 workload YAML")
    parser.add_argument("arm", choices=("smoke", "B1", "B2", "B3"))
    parser.add_argument("--run-id", default="exp2-b-20261209-r1")
    parser.add_argument("--reset-external", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.root / "replay_manifest.json").read_bytes())
    archive = args.root / "prompt_ids.jsonl.zst"
    if sha256(archive) != manifest["prompt_archive_sha256"]:
        raise ValueError("Frozen prompt archive checksum differed")
    prompts = {}
    wanted = {row["request_id"]: row for session in manifest["sessions"].values()
              for row in session["rounds"]}
    for ident, ids in read_rows(archive):
        if hashlib.sha256(token_bytes(ids)).hexdigest() != wanted[ident]["token_ids_uint32le_sha256"]:
            raise ValueError(f"Frozen prompt checksum differed for {ident}")
        prompts[ident] = ids
    if prompts.keys() != wanted.keys():
        raise ValueError("Frozen prompt archive is incomplete")
    workload = yaml.safe_load(args.workload.read_text(encoding="utf-8"))
    result = args.root / args.arm
    result.mkdir(exist_ok=True)
    limits = httpx.Limits(max_connections=40, max_keepalive_connections=36)
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, read=600), limits=limits) as client:
        replay = Replay(result, args.arm, workload, client, manifest, prompts,
                        run_id=args.run_id, reset_external=args.reset_external)
        try:
            if args.arm == "smoke":
                await replay.smoke()
            else:
                await replay.run()
        finally:
            replay.log.close()


if __name__ == "__main__":
    asyncio.run(main())
