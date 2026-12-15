"""Require device-consumption, visible native PUTs and a completed shared-pool registration."""
import json, re, sys
from pathlib import Path
from collections import defaultdict, Counter

root = Path(sys.argv[1])
mode = sys.argv[2]
m = json.loads((root/"replay_manifest.json").read_text())
rows = {r["request_id"]:r for s in m["sessions"].values() for r in s["rounds"]}
def records(path):
    for line in path.open():
        if line.endswith("\n"):
            yield json.loads(line)

if mode=="warmup":
    events=list(records(root/"B3/client.jsonl"))
    selected={e["request_id"]:e["source_id"] for e in events if e["event"]=="sent" and e["phase"]=="warmup"}
    assert len(selected)==80 and len({e["request_id"] for e in events if e["event"]=="finished" and e["status"]=="complete"})==80
else:
    selected={parts[1]:parts[0] for line in (root/"check.log").read_text().splitlines()
              if (parts:=line.split()) and parts[0].startswith("swe-") and parts[4]=="True"}
    assert len(selected)==2,selected
def source(rid):
    return next((v for k,v in selected.items() if k in rid),None)
checks={}; first=set(); registered={}; puts={}; desc={}; gets=[]; bounds={}; drained=set()
for path in (root/"nodes-v2").glob("*/*/serve.log"):
    if path.parent.name.startswith("D"):
        for line in path.open(errors="replace"):
            if "ROUND4_TF_INPUT_CHECK {" in line:
                d=json.loads(line.split("ROUND4_TF_INPUT_CHECK ")[-1])
                checks[d["request_id"]]=d
for path in (root/"nodes-v2").glob("*/*/trace/*.jsonl"):
    for e in records(path):
        k=e["event_type"]; eng=e["engine_id"]
        if k=="store_registered" and e["contributes_memory"]:
            registered[eng]=e["configured_bytes"]
        if k not in ("teacher_forcing_prefill_first_token","store_api_complete","store_replicas","store_put_enqueue","store_put_drain"):continue
        sid=source(e["request_id"])
        if not sid:continue
        cid=(eng,e.get("call_id"))
        if k=="teacher_forcing_prefill_first_token" and e["exact"]:first.add(sid)
        if k=="store_put_drain" and eng.startswith("D"):drained.add(sid)
        if k=="store_put_enqueue" and eng.startswith("D"):
            for key,end in zip(e["key_sha256"],e["ends"]):bounds[sid,key]=end
        if k=="store_replicas":desc[cid]=e["endpoints"]
        if k=="store_api_complete":
            if e["kind"]=="get":
                assert eng.startswith("P")
                gets.append((sid,e,cid))
            elif eng.startswith("D"):puts[cid]=(sid,e)
ids=set(selected.values())
assert len(registered)==16 and set(registered.values())=={64*2**30},registered
print("first",len(first),"checks",len(ids&checks.keys()),"puts",len(puts),"drained",len(drained))
assert first==ids
written=defaultdict(set); visible=defaultdict(set)
for cid,(sid,e) in puts.items():
    for i,key in enumerate(e["key_sha256"]):
        if bounds[sid,key]<=rows[sid]["input_token_count"]: continue
        if e["result_codes"][i]==0:
            written[sid].add(key)
            if cid in desc and desc[cid][i]:visible[sid].add(key)
bad=[]
for sid in sorted(ids):
    c=checks.get(sid,{})
    n=rows[sid]["estimated_new_full_kv_blocks"]
    if c.get("input_tokens_checked")!=rows[sid]["teacher_forcing_token_count"]-1 or c.get("input_token_mismatches")!=0 or len(visible[sid])!=n or (n and sid not in drained):
        bad.append((sid,n,len(written[sid]),len(visible[sid]),c))
reuse=[(sid,len(set(e["key_sha256"]) & set.union(set(),*visible.values())),str(desc.get(cid))[:64]) for sid,e,cid in gets]
print("issues",len(bad),bad[:3],"verified",sum(map(len,visible.values())),"GET",reuse[:3])
assert not bad
eligible={s for s in ids if visible[s]}
if mode=="check":assert any(n for s,n,d in reuse)
out=dict(status="verified",initial_request_ids=sorted(ids),d_store_put_terminal=sorted(ids),
         d_store_put_completed=sorted(eligible),d_store_put_no_full_block=sorted(ids-eligible),
         d_store_objects_visible=sorted(eligible),registered=registered,device_checks=[checks[k] for k in sorted(ids)],
         objects={k:sorted(v) for k,v in visible.items()},reads=reuse)
path=root/(mode+"_store_verification.json")
tmp=path.with_suffix(".tmp")
tmp.write_text(json.dumps(out,indent=2))
tmp.replace(path)
