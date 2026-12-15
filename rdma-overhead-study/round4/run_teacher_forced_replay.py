"""Run one fixed-affinity, teacher-forced replay after the verified warmup barrier."""

import argparse
from array import array
import asyncio
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

import anyio
import httpx
import zstandard

from fair_admission import FairAdmission, Session


class TeacherForcingMismatch(RuntimeError):
    pass


def read_archive(path):
    with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(
        source, read_across_frames=True
    ) as stream, io.TextIOWrapper(stream, encoding="utf-8") as text:
        yield from map(json.loads, text)


def token_bytes(ids):
    result = array("I", ids)
    if sys.byteorder == "big":
        result.byteswap()
    return result.tobytes()


class BinaryCorpus:
    def __init__(self, path):
        self.file = path.open("x+b")
        self.index = {}

    def add(self, kind, ident, ids, payload):
        key = (kind, ident)
        if key in self.index:
            raise ValueError(f"duplicate {kind} token sequence {ident}")
        self.index[key] = (self.file.tell(), len(ids))
        self.file.write(payload)

    def __getitem__(self, key):
        offset, count = self.index[key]
        self.file.seek(offset)
        data = self.file.read(count * 4)
        if len(data) != count * 4:
            raise ValueError(f"truncated token sequence {key[1]}")
        result = array("I")
        result.frombytes(data)
        if sys.byteorder == "big":
            result.byteswap()
        return result.tolist()


def load_replay_module(code):
    sys.path.insert(0, str(code))
    spec = importlib.util.spec_from_file_location("round4_replay", code / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def wait_for_warmup_verification(path, expected_rows, replay):
    expected_ids = set(expected_rows)
    block_ids = {ident for ident, row in expected_rows.items()
                 if row["estimated_new_full_kv_blocks"] > 0}
    no_block_ids = expected_ids - block_ids
    while True:
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("status") == "verified":
                observed = set(result.get("initial_request_ids", []))
                if observed != expected_ids:
                    raise ValueError("warmup verification request inventory differs")
                if set(result.get("d_store_put_terminal", [])) != expected_ids:
                    raise ValueError("warmup Store PUT completion/no-op inventory differs")
                if set(result.get("d_store_put_completed", [])) != block_ids:
                    raise ValueError("eligible warmup Store PUT completion inventory differs")
                if set(result.get("d_store_put_no_full_block", [])) != no_block_ids:
                    raise ValueError("warmup no-full-block inventory differs")
                if set(result.get("d_store_objects_visible", [])) != block_ids:
                    raise ValueError("eligible warmup Store object visibility inventory differs")
                replay.event("warmup_store_verified", requests=len(expected_ids),
                            verification_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                return
            if result.get("status") == "unavailable":
                raise RuntimeError("Store PUT verification reports unavailable")
        replay.event("warmup_store_verification_wait", path=str(path))
        await asyncio.sleep(10)


async def execute(replay, manifest, verification_path):
    loop = asyncio.get_running_loop()
    states = [Session(sid, pair, loop.time())
              for pair, row in manifest["runs"]["B3"].items()
              for sid in row["initial_sessions"]]
    if len(states) != 80 or len({state.identity for state in states}) != 80:
        raise ValueError("the formal replay requires 80 independent initial sessions")
    gate = FairAdmission(states, per_pair=3, global_limit=24)
    held_out = manifest["reserve_sessions"]["pair0"][-1]
    replay.event("correctness_session_excluded", session_id=held_out)
    reserves = {pair: iter(s for s in ids if s != held_out) for pair, ids in manifest["reserve_sessions"].items()}
    for state in states:
        replay.active.add(state.identity)
        replay.event("session_started", session_id=state.identity, pair=state.pair, initial=True)

    pending = {}
    formal_start = formal_end = float("inf")

    async def send(state):
        row = manifest["sessions"][state.identity]["rounds"][state.round_index]
        now = loop.time()
        replay.event("admission", session_id=state.identity, source_id=row["request_id"],
                     pair=state.pair, rounds_index=state.round_index,
                     ready_monotonic_ns=round(state.ready_at * 1e9),
                     admitted_monotonic_ns=round(now * 1e9),
                     admission_wait_ms=max(0, (now-state.ready_at)*1000))
        return await replay.request(state.identity, state.round_index, state.initial,
                                    formal_start, formal_end)

    def retire(state, replace):
        gate.sessions.pop(state.identity, None)
        replay.active.discard(state.identity)
        replay.event("session_ended", session_id=state.identity, pair=state.pair)
        if not replace:
            return
        sid = next(reserves[state.pair], None)
        if sid is None:
            replay.event("reserves_exhausted", pair=state.pair)
            return
        new_state = Session(sid, state.pair, loop.time(), initial=False)
        gate.sessions[sid] = new_state
        replay.active.add(sid)
        replay.event("session_started", session_id=sid, pair=state.pair, initial=False)

    async def tick(warmup=False):
        for state in gate.admit(loop.time()):
            pending[asyncio.create_task(send(state))] = state
        if not pending:
            await asyncio.sleep(.05)
            return
        done, _ = await asyncio.wait(pending, timeout=.05,
                                     return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            state = pending.pop(task)
            ids = task.result()
            gate.running.remove(state.identity)
            if ids is None:
                if warmup:
                    raise RuntimeError("an initial session failed its teacher-forced warmup")
                retire(state, True)
                continue
            state.previous_finished_ns = replay.last_completion_ns[state.identity]
            state.round_index += 1
            rounds = manifest["sessions"][state.identity]["rounds"]
            if state.round_index >= len(rounds):
                if warmup:
                    raise RuntimeError("an initial session has no real successor")
                retire(state, True)
                continue
            state.ready_at = (state.previous_finished_ns / 1e9 +
                              rounds[state.round_index]["wait_seconds"])
            if warmup:
                state.after_warmup_ready_at = state.ready_at
                state.ready_at = float("inf")

    sampler = asyncio.create_task(replay.sample_client(float("inf")))
    try:
        replay.event("warmup_started", initial_sessions=len(states), admission_per_pair=3,
                     global_in_flight_limit=24)
        while any(state.round_index == 0 for state in states):
            await tick(warmup=True)
        if pending:
            raise RuntimeError("warmup barrier has unfinished requests")
        await wait_for_warmup_verification(
            verification_path,
            {manifest["sessions"][state.identity]["rounds"][0]["request_id"]:
             manifest["sessions"][state.identity]["rounds"][0] for state in states},
            replay,
        )

        formal_start = loop.time()
        formal_end = formal_start + 1800
        for state in states:
            state.ready_at = max(formal_start, state.after_warmup_ready_at)
            replay.event("warmup_barrier_released", session_id=state.identity,
                         formal_ready_monotonic_ns=round(state.ready_at * 1e9))
        replay.event("planned", warmup_policy="one_teacher_forced_request_per_initial_session",
                     formal_seconds=1800, drain_seconds=120,
                     formal_start_monotonic_ns=round(formal_start * 1e9),
                     formal_end_monotonic_ns=round(formal_end * 1e9))
        replay.event("formal_started", active_sessions=len(replay.active), in_flight=0)
        while loop.time() < formal_end:
            await tick()
        replay.event("submission_stopped", active_sessions=len(replay.active),
                     in_flight=len(pending))
        if pending:
            _, unfinished = await asyncio.wait(pending, timeout=120)
            for task in unfinished:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        replay.event("drain_finished")
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--round3-code", type=Path, required=True)
    parser.add_argument("--source-replay-code", type=Path, required=True)
    parser.add_argument("--hosts", type=Path, required=True)
    parser.add_argument("--warmup-verification", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.round3_code))
    from study_hosts import load_hosts
    source = load_replay_module(args.source_replay_code)
    hosts = load_hosts(args.hosts)
    source.MODEL = "/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B"
    source.ENGINE_URLS = ({f"P{i}": f"http://{hosts['prefill_host']}:{8100+i}" for i in range(8)} |
                          {f"D{i}": f"http://{hosts['decode_host']}:{8200+i}" for i in range(8)})
    source.PAIR_URLS = {f"pair{i}": f"http://{hosts['prefill_host']}:{8000+i}" for i in range(8)}

    manifest = json.loads((args.run / "replay_manifest.json").read_text(encoding="utf-8"))
    if manifest["timing"]["formal_seconds"] != 1800 or manifest["admission"] != {
        "per_pair": 3, "global": 24, "policy": "oldest_ready"
    }:
        raise ValueError("formal timing or admission policy differs from the frozen plan")
    target_path = args.run / "teacher_forcing_ids.jsonl.zst"
    archive_hash = hashlib.sha256(target_path.read_bytes()).hexdigest()
    tf_meta = json.loads((args.run / "teacher_forcing_manifest.json").read_text(encoding="utf-8"))
    if archive_hash != tf_meta["target_ids_sha256"]:
        raise ValueError("teacher-forcing archive hash differs from its manifest")

    expected_prompts = {row["request_id"]: row["token_ids_uint32le_sha256"]
                        for session in manifest["sessions"].values() for row in session["rounds"]}
    corpus = BinaryCorpus(args.run / "prompt_and_target_ids.uint32le.bin")
    corpus.target_hashes = {row["request_id"]: row["teacher_forcing_ids_sha256"]
                            for session in manifest["sessions"].values() for row in session["rounds"]}
    for ident, ids in read_archive(args.run / "prompt_ids.jsonl.zst"):
        payload = token_bytes(ids)
        if hashlib.sha256(payload).hexdigest() != expected_prompts[ident]:
            raise ValueError(f"prompt token hash differs for {ident}")
        corpus.add("prompt", ident, ids, payload)
    for ident, ids in read_archive(target_path):
        payload = token_bytes(ids)
        if hashlib.sha256(payload).hexdigest() != corpus.target_hashes[ident]:
            raise ValueError(f"teacher-forcing token hash differs for {ident}")
        corpus.add("target", ident, ids, payload)

    class TeacherReplay(source.Replay):
        def __init__(self, *pargs, **kwargs):
            self.last_completion_ns = {}
            super().__init__(*pargs, **kwargs)

        def event(self, event, **fields):
            if event == "finished":
                self.last_completion_ns[self.sent[fields["request_id"]]] = time.monotonic_ns()
            super().event(event, **fields)

        async def request(self, sid, index, initial, formal_start, formal_end):
            session = self.manifest["sessions"][sid]
            pair = session["pair"]
            row = session["rounds"][index]
            source_id = row["request_id"]
            prompt = corpus[("prompt", source_id)]
            targets = corpus[("target", source_id)]
            if index:
                previous_source_id = session["rounds"][index - 1]["request_id"]
                previous_context = (corpus[("prompt", previous_source_id)] +
                                    corpus[("target", previous_source_id)][:-1])
                shared = 0
                for left, right in zip(previous_context, prompt):
                    if left != right:
                        break
                    shared += 1
                self.event("teacher_forcing_prefix_check", request_id=source_id,
                           parent_request_id=previous_source_id,
                           previous_context_tokens=len(previous_context),
                           successor_input_tokens=len(prompt),
                           exact_shared_prefix_tokens=shared,
                           block_aligned_shared_tokens=shared // manifest["block_tokens"] * manifest["block_tokens"],
                           reconstructed_reference_lcp_tokens=row.get("previous_context_lcp_tokens"))
            self.sequence += 1
            now = asyncio.get_running_loop().time()
            if now >= formal_end:
                return None
            phase = "measured" if now >= formal_start else "warmup"
            ident = (f"rdma-overhead-r4-B3-{pair}-{len(prompt)}-{phase}-{self.sequence}")
            target_hash = hashlib.sha256(token_bytes(targets)).hexdigest()
            self.event("sent", request_id=ident, source_id=source_id, session_id=sid,
                       pair=pair, phase=phase, rounds_index=index, round_id=row["round_id"],
                       input_tokens=len(prompt), output_budget=len(targets),
                       target_ids_sha256=target_hash, initial_session=initial,
                       generated_context_lcp_tokens=shared if index else None)
            requested = dict(self.params, prompt=prompt, model=source.MODEL,
                             max_tokens=len(targets), min_tokens=len(targets),
                             return_token_ids=True, user=source_id,
                             teacher_forcing_request_id=source_id,
                             teacher_forcing_token_ids=targets)
            generated = []
            usage = {}
            finish_reason = None
            first_ns = last_ns = None
            start_ns = time.monotonic_ns()
            status, reason = "failed", None
            invalid_output = False
            self.sent[ident] = sid
            try:
                with anyio.fail_after(self.timeout):
                    async with self.client.stream(
                        "POST", source.PAIR_URLS[pair] + self.endpoint, json=requested,
                        headers={"X-Request-Id": ident},
                    ) as response:
                        response.raise_for_status()
                        if response.headers.get("X-Request-Id") != ident:
                            raise ValueError("proxy returned an unexpected request ID")
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                status = "complete"
                                break
                            event = json.loads(data)
                            if event.get("error"):
                                raise RuntimeError("stream returned an error")
                            if event.get("usage"):
                                usage = event["usage"]
                            for choice in event.get("choices", ()):
                                if choice.get("finish_reason") is not None:
                                    finish_reason = choice["finish_reason"]
                                chunk = choice.get("token_ids") or []
                                if chunk:
                                    seen = time.monotonic_ns()
                                    if not generated:
                                        first_ns = seen
                                    generated.extend(chunk)
                                    last_ns = seen
                match_count = sum(left == right for left, right in zip(generated, targets))
                exact = generated == targets
                self.event("teacher_forcing_check", request_id=ident, source_id=source_id,
                           exact=exact, generated_tokens=len(generated), target_tokens=len(targets),
                           matching_tokens=match_count, target_ids_sha256=target_hash)
                if (status != "complete" or not exact or usage.get("completion_tokens") != len(targets)
                        or usage.get("prompt_tokens") != len(prompt) or finish_reason != "length"):
                    status, reason = "failed", "stream output differs from frozen target token IDs"
                    invalid_output = True
            except asyncio.CancelledError:
                status, reason = "unfinished", "drain deadline"
                raise
            except (httpx.HTTPError, ValueError, RuntimeError, TimeoutError) as error:
                reason = f"{type(error).__name__}: {str(error)[:300]}"
            finally:
                result_phase = ("window" if formal_start <= asyncio.get_running_loop().time() < formal_end
                                else "drain" if asyncio.get_running_loop().time() >= formal_end else "warmup")
                self.event("finished", request_id=ident, source_id=source_id, status=status,
                           reason=reason, result_phase=result_phase, request_start_ns=start_ns,
                           output_count=len(generated), usage=usage, finish_reason=finish_reason,
                           first_token_ns=first_ns, last_token_ns=last_ns)
                self.sent.pop(ident)
            if invalid_output:
                raise TeacherForcingMismatch(f"teacher-forced output mismatch for {source_id}")
            return generated if status == "complete" else None

    workload = {"api": "/v1/completions", "request_timeout_seconds": 600,
                "request": {"stream": True, "stream_options": {"include_usage": True},
                            "temperature": 0, "ignore_eos": True}}
    result = args.run / "B3"
    result.mkdir(exist_ok=False)
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, read=600),
                                 limits=httpx.Limits(max_connections=64)) as client:
        replay = TeacherReplay(result, "B3", workload, client, manifest, corpus,
                               run_id="rdma-overhead-r4-20261215", reset_external=False)
        try:
            await execute(replay, manifest, args.warmup_verification)
        finally:
            replay.log.close()
            corpus.file.close()


if __name__ == "__main__":
    asyncio.run(main())
