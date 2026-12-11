"""Run one 600-second SWE-TaskFlow replay over eight fixed P/D pairs."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx
from study_hosts import load_hosts


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("shared_code", type=Path, help="Directory containing the archived EXP2-B replay modules")
    parser.add_argument("--hosts", type=Path, required=True)
    args = parser.parse_args()
    hosts = load_hosts(args.hosts)
    sys.path.insert(0, str(args.shared_code))
    import replay as source
    from prepare_replay import read_rows, sha256, token_bytes

    source.MODEL = "/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B"
    source.ENGINE_URLS = ({f"P{i}": f"http://{hosts['prefill_host']}:{8100+i}" for i in range(8)} |
                          {f"D{i}": f"http://{hosts['decode_host']}:{8200+i}" for i in range(8)})
    source.PAIR_URLS = {f"pair{i}": f"http://{hosts['prefill_host']}:{8000+i}" for i in range(8)}

    class EightPairReplay(source.Replay):
        async def run(self):
            await self.reset()
            loop = asyncio.get_running_loop()
            timing = self.manifest["timing"]
            origin = loop.time()
            start = origin + timing["warmup_seconds"]
            end = start + timing["formal_seconds"]
            drain = end + timing["drain_seconds"]
            self.event("planned", warmup_seconds=timing["warmup_seconds"],
                       formal_seconds=timing["formal_seconds"], drain_seconds=timing["drain_seconds"],
                       formal_start_monotonic_ns=time.monotonic_ns() + round((start-origin)*1e9),
                       formal_end_monotonic_ns=time.monotonic_ns() + round((end-origin)*1e9))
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
            slots = [asyncio.create_task(slot(pair, runtime[pair]["initial_sessions"][index],
                     timing["launch_interval_seconds"] * (8 * index + number)))
                     for index in range(len(runtime["pair0"]["initial_sessions"]))
                     for number, pair in enumerate(source.PAIR_URLS)]
            sampler = asyncio.create_task(self.sample_client(drain))
            try:
                await asyncio.sleep(max(0, start-loop.time()))
                self.event("formal_started", active_sessions=len(self.active), in_flight=len(self.sent))
                await asyncio.sleep(max(0, end-loop.time()))
                self.event("submission_stopped", active_sessions=len(self.active), in_flight=len(self.sent))
                _, pending = await asyncio.wait(slots, timeout=max(0, drain-loop.time()))
                for task in pending:
                    task.cancel()
                outcomes = await asyncio.gather(*slots, return_exceptions=True)
                errors = [result for result in outcomes if isinstance(result, Exception)]
                if errors:
                    raise RuntimeError(f"{len(errors)} replay sessions failed") from errors[0]
            finally:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
            self.event("drain_finished")

    manifest = json.loads((args.run / "replay_manifest.json").read_text())
    if manifest["timing"]["formal_seconds"] != 600:
        raise ValueError("the formal observation window must be 600 seconds")
    archive = args.run / "prompt_ids.jsonl.zst"
    if sha256(archive) != manifest["prompt_archive_sha256"]:
        raise ValueError("frozen prompt archive failed its hash check")
    wanted = {row["request_id"]: row for session in manifest["sessions"].values()
              for row in session["rounds"]}
    prompts = {}
    for ident, ids in read_rows(archive):
        if hashlib.sha256(token_bytes(ids)).hexdigest() != wanted[ident]["token_ids_uint32le_sha256"]:
            raise ValueError(f"frozen request failed its hash check: {ident}")
        prompts[ident] = ids
    if prompts.keys() != wanted.keys():
        raise ValueError("frozen prompt archive is incomplete")
    result = args.run / "B3"
    result.mkdir(exist_ok=False)
    workload = {"api": "/v1/completions", "request_timeout_seconds": 600,
                "request": {"stream": True, "stream_options": {"include_usage": True},
                            "temperature": 0, "ignore_eos": True}}
    limits = httpx.Limits(max_connections=80, max_keepalive_connections=64)
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, read=600), limits=limits) as client:
        replay = EightPairReplay(result, "B3", workload, client, manifest, prompts,
                                run_id="rdma-overhead-20261211", reset_external=True)
        try:
            await replay.run()
        finally:
            replay.log.close()


if __name__ == "__main__":
    asyncio.run(main())
