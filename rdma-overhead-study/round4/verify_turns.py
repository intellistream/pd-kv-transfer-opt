"""Validate two consecutive real turns from one held-out reserve session."""
from pathlib import Path
import json, sys, time, hashlib
import httpx
from run_teacher_forced_replay import read_archive, token_bytes

root = Path(sys.argv[1])
hosts = json.loads(Path(sys.argv[2]).read_text())
manifest = json.loads((root/"replay_manifest.json").read_text())
sid = manifest["reserve_sessions"]["pair0"][-1]
rows = manifest["sessions"][sid]["rounds"][:2]
wanted = {r["request_id"] for r in rows}
def read(name):
    out = {}
    for key, ids in read_archive(root/name):
        if key in wanted:
            out[key] = ids
        if len(out)==2:
            break
    return out

prompts = read("prompt_ids.jsonl.zst")
targets = read("teacher_forcing_ids.jsonl.zst")
with httpx.Client(trust_env=False,timeout=600) as c:
    for i,row in enumerate(rows):
        key = row["request_id"]
        target = targets[key]
        prompt = prompts[key]
        if i:
            prev = rows[0]["request_id"]
            seq = prompts[prev] + targets[prev][:-1]
            matched = next((j for j,(a,b) in enumerate(zip(seq,prompt)) if a!=b),min(len(seq),len(prompt)))
            assert matched // 128 > len(prompts[prev]) // 128
            print("reusable",matched,flush=True)
            time.sleep(row["wait_seconds"])
        rid = f"rdma-overhead-r4-B3-pair0-{len(prompt)}-check-{i}"
        body=dict(model="/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B",
                  prompt=prompt,max_tokens=len(target),min_tokens=len(target),ignore_eos=True,
                  temperature=0,stream=True,stream_options={"include_usage":True},
                  return_token_ids=True,teacher_forcing_request_id=key,teacher_forcing_token_ids=target)
        generated=[]
        with c.stream("POST",f"http://{hosts['prefill_host']}:8000/v1/completions",
                      headers={"X-Request-Id":rid},json=body) as res:
            if res.status_code!=200:
                print(res.status_code,res.read()[:300]);res.raise_for_status()
            for line in res.iter_lines():
                if not line.startswith("data:"): continue
                if line[5:].strip()=="[DONE]": break
                e=json.loads(line[5:])
                if e.get("error"):raise ValueError(str(e["error"])[:200])
                for choice in e.get("choices",[]):generated.extend(choice.get("token_ids") or [])
        print(key,rid,len(generated),len(target),generated==target,hashlib.sha256(token_bytes(generated)).hexdigest(),flush=True)
        assert generated==target
