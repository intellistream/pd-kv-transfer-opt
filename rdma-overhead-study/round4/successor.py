"""Identify unique D-written blocks reused by P and distinguish direct successors."""
import csv,json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
root=Path(sys.argv[1])
r={e['request_id']:e for e in map(json.loads,(root/'B3/client.jsonl').open()) if e['event']=='sent'}
valid={e['request_id'] for e in csv.DictReader((root/'analysis/requests.csv').open()) if e['phase']=='measured' and e['status']=='complete'}
pattern=re.compile(r'rdma-overhead-r4-B3-pair[0-7]-\d+-(?:measured|warmup)-\d+')
dkeys={}; reads=[]; stats=Counter(); tags=defaultdict(Counter)
for f in (root/'nodes-v2').glob('*/*/trace/*.jsonl'):
    for l in f.open():
        if not any(t in l for t in ('"event_type":"store_put_enqueue"','"event_type":"store_api_complete"','"event_type":"scheduler_blocked"')):continue
        e=json.loads(l);m=pattern.search(e['request_id'])
        if not m:continue
        rid=m[0]; role=e['engine_id'][0]
        if e['event_type']=='scheduler_blocked':
            if rid in valid:tags[role][e['reason']]+=1
        elif e['event_type']=='store_put_enqueue' and role=='D':
            for a,b,k in zip(e['starts'],e['ends'],e['key_sha256']):
                if b>r[rid]['input_tokens']:
                    dkeys[k]=(rid,b,b-max(a,r[rid]['input_tokens']))
        elif e.get('kind')=='get' and rid in valid:
            reads.append((rid,e['key_sha256']))
seen=set();direct=set();allused=set();directused=set()
for rid,keys in reads:
    item=r[rid]
    for k in keys:
        if k not in dkeys:continue
        old,b,t=dkeys[k];src=r[old]
        if src['session_id']!=item['session_id'] or src['rounds_index']>=item['rounds_index'] or b>(item['generated_context_lcp_tokens'] or 0):continue
        if k not in seen:
            stats['unique_output_tokens']+=t
            seen.add(k)
            if old in valid:stats['unique_formal_output_tokens']+=t
        allused.add(rid)
        stats['block_reads']+=1;stats['output_token_reads']+=t
        if src['rounds_index']+1==item['rounds_index']:
            direct.add(k);directused.add(rid)
            stats['direct_output_tokens']+=t
stats.update(unique_blocks=len(seen),direct_blocks=len(direct),direct_requests=len(directused),requests=len(allused))
summary=dict(reuse=stats,scheduler_blocks=tags,clock_bounds={})
for node in ('112','180'):
    for phase in ('before','after'):
        best=min(map(json.loads,(root/f'clock-{node}-{phase}.jsonl').open()),key=lambda e:e['roundtrip_ns'])
        summary['clock_bounds'][node+phase]=[best['offset_lower_ns'],best['offset_upper_ns']]
    shutdown=json.loads((root/f'nodes-v2/{node}/shutdown.json').read_text())
    summary[node]=dict(idle=shutdown['idle_devices'],rates=sorted(set(x['readback'] for x in shutdown['port_shaper_readback'].values())))
print(json.dumps(summary))
