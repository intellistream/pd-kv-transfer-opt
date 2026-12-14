"""Continue warmed real sessions under oldest-ready, three-per-pair admission."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import httpx
from fair_admission import FairAdmission, Session


async def execute(replay, manifest):
    loop = asyncio.get_running_loop()
    states = [Session(sid, pair, loop.time())
              for pair, row in manifest['runs']['B3'].items()
              for sid in row['initial_sessions']]
    gate = FairAdmission(states)
    reserves = {p: iter(ids) for p, ids in manifest['reserve_sessions'].items()}
    for s in states:
        replay.active.add(s.identity)
        replay.event('session_started', session_id=s.identity, pair=s.pair, initial=True)
    pending = {}
    formal_start = formal_end = float('inf')

    async def send(state):
        now = loop.time()
        row = manifest['sessions'][state.identity]['rounds'][state.round_index]
        replay.event('admission', session_id=state.identity, source_id=row['request_id'],
                     pair=state.pair, rounds_index=state.round_index,
                     previous_finished_ns=state.previous_finished_ns,
                     tool_gap_seconds=row['wait_seconds'],
                     dependency_ready_monotonic_ns=round(getattr(state,'dependency_ready_at',state.ready_at)*1e9),
                     ready_monotonic_ns=round(state.ready_at*1e9),
                     admitted_monotonic_ns=round(now*1e9),
                     admission_wait_ms=max(0, (now-state.ready_at)*1000))
        return await replay.request(state.identity, state.round_index, state.initial,
                                    formal_start, formal_end, state.prior_output_ids)

    def retire(state, replace):
        gate.sessions.pop(state.identity, None)
        replay.active.discard(state.identity)
        replay.event('session_ended', session_id=state.identity, pair=state.pair)
        if not replace:
            return
        sid = next(reserves[state.pair], None)
        if sid is None:
            replay.event('reserves_exhausted', pair=state.pair)
            return
        s = Session(sid, state.pair, loop.time(), initial=False)
        gate.sessions[sid] = s
        replay.active.add(sid)
        replay.event('session_started', session_id=sid, pair=s.pair, initial=False)

    async def tick(warmup=False):
        for s in gate.admit(loop.time()):
            pending[asyncio.create_task(send(s))] = s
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
                    raise RuntimeError('an initial session did not complete its warmup request')
                retire(state, True)
                continue
            state.previous_finished_ns = replay.last_completion_ns[state.identity]
            state.prior_output_ids = ids
            state.round_index += 1
            rows = manifest['sessions'][state.identity]['rounds']
            if state.round_index >= len(rows):
                if warmup:
                    raise RuntimeError('initial session has no real successor')
                retire(state, True)
                continue
            state.ready_at = state.previous_finished_ns/1e9 + rows[state.round_index]['wait_seconds']
            state.dependency_ready_at = state.ready_at
            if warmup:
                # Keep every warmed session out of admission until all 40 finish.
                state.after_warmup_ready_at = state.ready_at
                state.ready_at = float('inf')

    sampler = asyncio.create_task(replay.sample_client(float('inf')))
    try:
        replay.event('warmup_started', initial_sessions=len(states))
        while any(s.round_index == 0 for s in states):
            await tick(warmup=True)
        if pending:
            raise RuntimeError('warmup barrier has unfinished requests')
        formal_start = loop.time()
        formal_end = formal_start + 1800
        for s in states:
            s.ready_at = max(formal_start,s.after_warmup_ready_at)
            replay.event('warmup_barrier_released',session_id=s.identity,
                         dependency_ready_monotonic_ns=round(s.after_warmup_ready_at*1e9),
                         formal_ready_monotonic_ns=round(s.ready_at*1e9))
        replay.event('planned', formal_seconds=1800, drain_seconds=120,
                     warmup_policy='one_complete_request_per_initial_session',
                     formal_start_monotonic_ns=round(formal_start*1e9),
                     formal_end_monotonic_ns=round(formal_end*1e9))
        replay.event('formal_started', active_sessions=len(replay.active), in_flight=0)
        while loop.time() < formal_end:
            await tick()
        replay.event('submission_stopped', active_sessions=len(replay.active),
                     in_flight=len(replay.sent))
        if pending:
            _, unfinished = await asyncio.wait(pending, timeout=120)
            for task in unfinished:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        replay.event('drain_finished')
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--source-replay', type=Path, required=True)
    p.add_argument('--shared-code', type=Path, required=True)
    p.add_argument('--round2-code', type=Path, required=True)
    p.add_argument('--hosts', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.shared_code))
    sys.path.insert(0, str(args.round2_code))
    import replay as source
    from study_hosts import load_hosts
    from prepare_replay import read_rows, sha256, token_bytes
    spec = importlib.util.spec_from_file_location('round2_disk_prompts', args.round2_code/'run_replay.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    hosts = load_hosts(args.hosts)
    source.MODEL = '/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B'
    source.ENGINE_URLS = ({f'P{i}': f"http://{hosts['prefill_host']}:{8100+i}" for i in range(4)} |
                          {f'D{i}': f"http://{hosts['decode_host']}:{8200+i}" for i in range(4)})
    source.PAIR_URLS = {f'pair{i}': f"http://{hosts['prefill_host']}:{8000+i}" for i in range(4)}
    manifest = json.loads((args.run/'replay_manifest.json').read_text())
    archive = args.source_replay/'prompt_ids.jsonl.zst'
    if sha256(archive) != manifest['prompt_archive_sha256']:
        raise ValueError('frozen prompt archive hash differs')
    wanted = {r['request_id']:r for s in manifest['sessions'].values() for r in s['rounds']}
    prompts = mod.DiskPrompts(args.run/'prompt_ids.uint32le.bin')
    for ident, ids in read_rows(archive):
        encoded = token_bytes(ids)
        if hashlib.sha256(encoded).hexdigest() != wanted[ident]['token_ids_uint32le_sha256']:
            raise ValueError('frozen prompt token hash differs')
        prompts.add(ident, ids, encoded)
    if prompts.keys() != wanted.keys():
        raise ValueError('prompt inventory differs')
    result = args.run/'B3'
    result.mkdir(exist_ok=False)
    workload = {'api':'/v1/completions', 'request_timeout_seconds':600,
                'request': {'stream':True, 'stream_options':{'include_usage':True},
                            'temperature':0, 'ignore_eos':True}}
    class AdmissionReplay(source.Replay):
        def __init__(self,*args,**kwargs):
            self.last_completion_ns={}
            super().__init__(*args,**kwargs)
        def event(self,event,**fields):
            if event=='finished':
                self.last_completion_ns[self.sent[fields['request_id']]]=time.monotonic_ns()
            super().event(event,**fields)

    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, read=600),
                                 limits=httpx.Limits(max_connections=32)) as client:
        replay = AdmissionReplay(result, 'B3', workload, client, manifest, prompts,
                               run_id='rdma-overhead-r3-20261214', reset_external=False)
        try:
            await execute(replay, manifest)
        finally:
            replay.log.close()
            prompts.file.close()


if __name__ == '__main__':
    asyncio.run(main())
