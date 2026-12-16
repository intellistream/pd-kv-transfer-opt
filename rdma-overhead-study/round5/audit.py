"""Run on CPU archive. Export only scalar observations and content digests."""
import json,hashlib,csv,statistics,re
from pathlib import Path
from collections import Counter,defaultdict
from extract import pattern

def records(p):
    for l in p.open():
        if l.endswith('\n'):yield json.loads(l)

for k in 'ABC':
    root=Path(k)
    s=json.loads((root/'analysis/summary.json').read_text())
    start=s["formal_start_wall_ns"]
    offset=min(records(root/'clock-180-after.jsonl'),key=lambda e:e['roundtrip_ns'])
    shift=(offset['offset_lower_ns']+offset['offset_upper_ns'])//2
    calls=defaultdict(list)
    times={}
    events={}
    for f in (root/'nodes-v2/180').glob('D*/trace/*.jsonl'):
        for line in f.open():
            if not any(x in line for x in ('"dual_load"','"store_api_complete"','"decode_forward_device_span"','"transfer_api_enter"','"transfer_api_return"')):continue
            e=json.loads(line)
            eng=e['engine_id']
            rid=pattern.search(e.get('request_id') or '')
            t=e['timestamp_monotonic_ns']/1e6
            if e['event_type']=='store_api_complete' and e['kind']=='put':
                calls[eng].append((t-e['duration_ms'],t))
            if not rid:continue
            rid=rid[0]
            if e['event_type']=='dual_load':events[rid]=e
            if e['event_type']=='transfer_api_enter':times[rid]=t
    rows=[]
    sent={};active=Counter();peak=0;window=0;prev=None;busy=0
    for e in records(root/'B3/client.jsonl'):
        if e.get('event')=='formal_started':prev=e['monotonic_ns']
        if e.get('event')=='sent' and e['phase']=='measured':sent[e['request_id']]=e
        if e.get('request_id') not in sent or e['event'] not in ['sent','finished']:continue
        now=e['monotonic_ns']
        if prev:busy+=(now-prev)*sum(active.values())
        prev=now
        active[sent[e['request_id']]['pair']]+=1 if e['event']=='sent' else -1
        peak=max(peak,sum(active.values()))
    for row in csv.DictReader((root/'analysis/dual.csv').open()):
        rid=row['request_id'];e=events[rid]
        q=dict(source_id=row['source_id'],second=(sent[rid]['wall_ns']-start)/1e9,
               decision_start_s=(e['wall_start']-shift-start)/1e9,
               lookup_only_ms=(e.get('reply_ns',0)-e.get('query_ns',0))/1e6,
               self_blocks=int(row['own']),peer_blocks=int(row['peer']))
        for path,a,b in [('h','get_ns','get_end_ns'),('r','remote_ns','remote_end_ns')]:
            if a not in e:continue
            u,v=e[a]/1e6,e[b]/1e6
            q[path+'_put_overlap']=int(any(l<v and r>u for l,r in calls[e['engine_id']]))
        rows.append(q)
    with (root/'analysis/audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(x.keys() for x in rows))))
        w.writeheader();w.writerows(rows)
    receipt=dict(peak=peak,average_inflight_with_drain=busy/1e9/s['elapsed_including_drain_s'],
                 manifest=hashlib.sha256((root/'replay_manifest.json').read_bytes()).hexdigest(),
                 logits=[hashlib.sha256((Path('receipt-180')/k/('D%d.npy'%i)).read_bytes()).hexdigest() for i in range(2)],
                 exact_errors=len(s['detail']['tf_incomplete_evidence']))
    print(k,peak,receipt['average_inflight_with_drain'],receipt['logits'][1][:10])
    (root/'analysis/receipt.json').write_text(json.dumps(receipt,indent=2))
