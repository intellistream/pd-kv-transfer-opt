"""Run one 1800-second SWE-TaskFlow replay over eight fixed P/D pairs."""

import argparse
from array import array
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx
from study_hosts import load_hosts


class DiskPrompts:
    """Keep the full token corpus on disk; materialize only active requests."""
    def __init__(self, path):
        self.file = path.open("x+b")
        self.index = {}

    def add(self, ident, ids, encoded):
        if ident in self.index:
            raise ValueError(f"duplicate prompt identity: {ident}")
        self.index[ident] = (self.file.tell(), len(ids))
        self.file.write(encoded)

    def __getitem__(self, ident):
        offset, count = self.index[ident]
        self.file.seek(offset)
        data = self.file.read(count * 4)
        if len(data) != count * 4:
            raise ValueError(f"incomplete prompt on disk: {ident}")
        values = array("I")
        values.frombytes(data)
        if sys.byteorder == "big":
            values.byteswap()
        return values.tolist()

    def keys(self):
        return self.index.keys()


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
            # Freshly started engines begin empty. Do not clear prefix caches.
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
    if manifest["timing"]["formal_seconds"] != 1800:
        raise ValueError("the formal observation window must be 1800 seconds")
    archive = args.run / "prompt_ids.jsonl.zst"
    if sha256(archive) != manifest["prompt_archive_sha256"]:
        raise ValueError("frozen prompt archive failed its hash check")
    wanted = {row["request_id"]: row for session in manifest["sessions"].values()
              for row in session["rounds"]}
    prompts = DiskPrompts(args.run / "prompt_ids.uint32le.bin")
    for ident, ids in read_rows(archive):
        encoded = token_bytes(ids)
        if hashlib.sha256(encoded).hexdigest() != wanted[ident]["token_ids_uint32le_sha256"]:
            raise ValueError(f"frozen request failed its hash check: {ident}")
        prompts.add(ident, ids, encoded)
    if prompts.keys() != wanted.keys():
        raise ValueError("frozen prompt archive is incomplete")
    result = args.run / "B3"
    result.mkdir(exist_ok=False)
    workload = {"api": "/v1/completions", "request_timeout_seconds": 600,
                "request": {"stream": True, "stream_options": {"include_usage": True},
                            "temperature": 0, "ignore_eos": True}}
    # Keep measurement HTTP calls from competing for the 80 streaming slots.
    limits = httpx.Limits(max_connections=112, max_keepalive_connections=80)
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, read=600), limits=limits) as client:
        replay = EightPairReplay(result, "B3", workload, client, manifest, prompts,
                                run_id="rdma-overhead-20261211", reset_external=True)
        try:
            await replay.run()
        finally:
            replay.log.close()
            prompts.file.close()


if __name__ == "__main__":
    asyncio.run(main())
