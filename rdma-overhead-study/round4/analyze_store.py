"""Resolve Store placements by successful native object operations and COMPLETE descriptors."""
import sys, json, csv, re
from collections import Counter, defaultdict
from pathlib import Path
from bisect import bisect_left
from statistics import mean

ROOT=Path(sys.argv[1])
OUT=ROOT/sys.argv[2]
sys.path.insert(0,sys.argv[3])
from analyze_rdma import distribution as dist, write_csv, clock_offset, records, clipped_union

BLOCK=128*147456
G=2**30
M=json.loads((ROOT/'replay_manifest.json').read_text())
S=json.loads((OUT/'summary.json').read_text())
H=json.loads((OUT/'history_positions.json').read_text())
begin=S['formal_start_wall_ns']
end=begin+1800*10**9
offset={s:clock_offset(ROOT,n) for s,n in [('P','112'),('D','180')]}
def cast(v):
    if not v:return None
    try:return float(v)
    except ValueError:return v
def table(name):
    with (OUT/name).open() as f:
        return [{k:cast(v) for k,v in row.items()} for row in csv.DictReader(f)]
rows=table('requests.csv')
by_id={r['request_id']:r for r in rows}
clients=[e for e in records(ROOT/'B3/client.jsonl') if e['event']!='engine_sample']
sent={e['request_id']:e for e in clients if e['event']=='sent'}
checks={e['request_id']:e for e in clients if e['event']=='teacher_forcing_check'}
valid=[r for r in rows if r['phase']=='measured' and r['status']=='complete']
ids={r['request_id'] for r in valid}
pattern=re.compile(r'rdma-overhead-r4-B3-pair[0-7]-\d+-(?:measured|warmup)-\d+')
api=[]; replicas={}; bounds={}; starts={}; spans=defaultdict(list)
sources={}; registered={}; inputs={}; first=set(); waits=defaultdict(list)
get_calls=Counter(); steps=Counter(); first_decode={}; last_decode={}
for log in (ROOT/'nodes-v2/180').glob('D*/serve.log'):
    for l in log.open(errors='replace'):
        if 'ROUND4_TF_INPUT_CHECK {' in l:
            d=json.loads(l.split('ROUND4_TF_INPUT_CHECK ')[-1])
            inputs[d['request_id']]=d
for p in (ROOT/'nodes-v2').glob('*/*/trace/*.jsonl'):
    for l in p.open():
        if not any(k in l for k in ('"event_type":"store_', '"event_type":"transfer_api_', 'teacher_forcing_prefill_first_token','"event_type":"decode_token_generated"')):continue
        e=json.loads(l)
        eng=e['engine_id']; side=eng[0]; k=e['event_type']
        if k=='store_registered' and e['contributes_memory']:
            sources[e['local_segment']]=side
            registered[eng]=e['configured_bytes']
        match=pattern.search(e['request_id'])
        if not match:continue
        rid=match[0]; ts=e['timestamp_wall_ns']-offset.get(side,0)
        cid=(eng,e.get('call_id'))
        if k=='teacher_forcing_prefill_first_token' and e['exact']:first.add(rid)
        if k=='decode_token_generated':
            steps[rid]+=1
            first_decode[rid]=min(first_decode.get(rid,ts),ts)
            last_decode[rid]=max(last_decode.get(rid,ts),ts)
        if k=='store_put_enqueue':
            for key,start,stop in zip(e['key_sha256'],e['starts'],e['ends']):
                bounds[side,rid,key]=(start,stop)
        if k=='store_api_complete':api.append((ts,rid,cid,e))
        if k=='store_replicas':replicas[cid]=(ts,e['endpoints'],e['query_wall_ns']-offset[side])
        if k=='store_put_drain':waits[side,rid].append(e['queue_wait_ms'])
        if k=='transfer_api_enter':starts[e['transfer_id']]=ts
        if k=='transfer_api_return' and isinstance(e['status'],int) and e['status']>=0:
            spans[rid].append((starts[e['transfer_id']],ts))
assert len(registered)==16 and sum(registered.values())==2**40
locations=[]
for e in records(ROOT/'nodes-v2/112/store-metrics.jsonl'):
    t=e['wall_ns']-offset['P']
    if not begin<=t<end:continue
    d=Counter()
    for ep,b in re.findall(r'^segment_allocated_bytes\{segment="([^"]+)"\} (\S+)',e.get('metrics',''),re.M):
        d[sources.get(ep,'U')]+=float(b)
    if d:locations.append(dict(second=(t-begin)/1e9,P_GiB=d['P']/G,D_GiB=d['D']/G,unknown_GiB=d['U']/G))
write_csv(OUT/'segments.csv',locations)
writes={}; reused=set(); reads=defaultdict(Counter); saved=defaultdict(Counter)
get_pos={}; causal=Counter(); overlap=defaultdict(list); calls=[]
def position(host):
    if len(host)!=1:return 'U'
    return sources.get(host[0],'U')
repl=Counter(); origins=Counter(); pathbytes=Counter(); invalid=Counter()
for ts,rid,cid,e in sorted(api,key=lambda x:x[0]):
    side=cid[0][0]; kind=e['kind']; item=sent[rid]; sid=item['session_id']
    keys=e['key_sha256']; codes=e.get('result_codes') or []
    qtime,desc,qstart=replicas.get(cid,(0,[],0))
    start=ts-round(e['duration_ms']*1e6)
    if len(keys)*BLOCK!=e['transfer_bytes']:raise ValueError('unexpected block size')
    loc=Counter()
    for i,key in enumerate(keys):
        eps=desc[i] if i<len(desc) else []
        host=position(eps)
        if rid in ids:repl[len(eps)]+=1
        if i>=len(codes) or codes[i]!=0:
            invalid[side+'_'+kind]+=1
            continue
        loc[host]+=BLOCK
        if kind=='put':
            a,b=bounds[side,rid,key]
            if eps:
                writes[key]=(ts,qtime,side,host,sid,rid,a,b)
            if side=='D' and b>item['input_tokens']:
                saved[rid]['ok']+=1
                if eps:
                    saved[rid]['visible']+=1
                    saved[rid]['output_kv']+=b-max(a,item['input_tokens'])
            if rid in ids:origins[side+'_'+host]+=BLOCK
        else:
            reads[rid][host]+=BLOCK
            prior=writes.get(key)
            if prior and prior[1]<start and prior[2]=='D' and prior[4]==sid and prior[5]!=rid:
                a,b=prior[6:]
                n=sent[prior[5]]['input_tokens']
                if b>n and b<=(item.get('generated_context_lcp_tokens') or 0):
                    reads[rid]['D_written_bytes']+=BLOCK
                    reads[rid]['D_output_tokens']+=b-max(a,n)
                    reused.add((prior[5],key))
            # TP1 native GET iterates contiguous missed positions, no circular shift.
            # Only classify if independently observed PUT position also agrees.
            pos=by_id[rid]['p_hbm_hit_tokens']
            if pos is not None and len(keys)*128==by_id[rid]['p_store_restored_tokens']:
                j=int(pos)//128+i
                if prior and prior[6]==j*128 and prior[7]==(j+1)*128 and prior[1]<start:
                    get_pos[rid,j]=(host,qtime,qstart)
    if kind=='get':get_calls[rid]+=1
    if rid not in ids:continue
    bucket=next(iter(loc)) if len(loc)==1 else 'mixed'
    task=side+'_'+kind
    calls.append(dict(request_id=rid,engine=cid[0],task=task,location=bucket,
        start_s=(start-begin)/1e9,end_s=(ts-begin)/1e9,ms=e['duration_ms'],requested=e['transfer_bytes'],
        p_bytes=loc['P'],d_bytes=loc['D'],unknown_bytes=loc['U'],
        gbps=sum(loc.values())*8/1e6/e['duration_ms'] if e['duration_ms'] else None))
    for h,n in loc.items():pathbytes[task+'_'+h]+=n
    if task=='P_get' and loc['D']:overlap['remote_get'].append((start,ts))
    if task=='D_put':overlap['d_put'].append((start,ts))
    if task=='P_put' and loc['D']:overlap['p_remote_put'].append((start,ts))
write_csv(OUT/'store_calls.csv',calls)
for k in overlap:overlap[k].sort()
def intersects(k,a,b):
    v=overlap[k]
    return clipped_union(v[:bisect_left(v,(b,))],a,b)>0
child=defaultdict(dict)
for r in rows:child[r['session_id']][int(r['rounds_index'])]=r
for r in rows:
    rid=r['request_id']; s=sent[rid]; d=inputs.get(s['source_id'],{})
    r.update(target_tokens=s['output_budget'],forced_exact=int(checks.get(rid,{}).get('exact',False)),
             p_first_exact=int(rid in first),checked_inputs=d.get('input_tokens_checked'),
             mismatches=d.get('input_token_mismatches'),decode_steps=steps[rid],
             p_local_get_bytes=reads[rid]['P'],p_remote_get_bytes=reads[rid]['D'],get_unknown_bytes=reads[rid]['U'],
             d_written_read_bytes=reads[rid]['D_written_bytes'],d_generated_read_tokens=reads[rid]['D_output_tokens'],
             d_put_ok_blocks=saved[rid]['ok'],d_visible_blocks=saved[rid]['visible'],
             d_saved_output_tokens=saved[rid]['output_kv'],d_join_ms=sum(waits['D',rid]),p_join_ms=sum(waits['P',rid]),
             shared_prefix=s.get('generated_context_lcp_tokens'))
    seq=child[s['session_id']]; prev=seq.get(s['rounds_index']-1)
    if prev:
        lcp=s['generated_context_lcp_tokens']
        r['prev_computed_output']=max(0,prev['output_tokens']-1)
        r['prev_reusable_output']=max(0,lcp-prev['input_tokens'])
        r['prev_reusable_full_blocks']=max(0,lcp//128-prev['input_tokens']//128)
        r['prev_unaligned_output']=min(r['prev_reusable_output'],lcp%128)
        r['prev_template_or_content_delta']=r['prev_computed_output']-r['prev_reusable_output']
    times=spans[rid]; counts=Counter()
    if times:
        t=min(a for a,b in times)
        for j in H.get(rid,[]):
            h,q,qs=get_pos.get((rid,j),('U',0,0))
            # Only same-request pre-handoff observations inside the configured 11 s lease.
            counts[h if q+2_000_000<t and t-qs<10_990_000_000 else 'U']+=BLOCK
        for k in ('remote_get','d_put','p_remote_put'):
            r['overlap_'+k]=int(any(intersects(k,a,b) for a,b in times))
        r['rdma_start_s']=(t-begin)/1e9
    for h in 'PDU':r['history_copy_'+h]=counts[h]
    assert sum(counts.values())==(r['rdma_same_session_history_bytes'] or 0)
for c in calls:
    rid=c['request_id']
    if c['task']=='D_put':
        c['during_decode_span']=int(rid in first_decode and begin+c['start_s']*1e9<last_decode[rid] and begin+c['end_s']*1e9>first_decode[rid])
write_csv(OUT/'requests.csv',rows)
def summarize(group):
    fields=sorted({k for r in group for k,v in r.items() if isinstance(v,(float,int))})
    return dict(n=len(group),metrics={k:dist([r.get(k) for r in group]) for k in fields})
groups={'all':valid,'successor':[r for r in valid if r['rounds_index']>0],
        'history':[r for r in valid if r['rdma_same_session_history_bytes']],
        'compute_le_2048':[r for r in valid if r['prefill_scheduled_tokens'] is not None and r['prefill_scheduled_tokens']<=2048],
        'remote_get':[r for r in valid if r['p_remote_get_bytes']],
        'reuse_D':[r for r in valid if r['d_written_read_bytes']]}
for k in ('remote_get','d_put','p_remote_put'):
    for v in (0,1):
        groups[k+'_'+str(v)]=[r for r in valid if r.get('overlap_'+k)==v]
for k in ('P_get','P_put','D_put','D_get'):
    for h in ('P','D','mixed','U','all'):
        groups[k+'_'+h]=[c for c in calls if c['task']==k and (h=='all' or c['location']==h)]
portstats=[]
for key in ('P','D'):
    series=[p for p in table('network_ports.csv') if p['side']==key and begin<=p['wall_ns']<end]
    for port in sorted(set(p['physical_port'] for p in series)):
        for direction in ('tx','rx'):
            vals=[p[direction+'_gbps'] for p in series if p['physical_port']==port]
            portstats.append(dict(side=key,port=int(port),direction=direction,peak=max(vals),mean_util=mean(vals)/200,**dist(vals)))
write_csv(OUT/'port_stats.csv',portstats)
ratio=[r['rdma_exposed_ttft_ratio'] for r in valid if r['rdma_exposed_ttft_ratio'] is not None]
S['detail']={'groups':{k:summarize(v) for k,v in groups.items()},'paths':dict(pathbytes),
    'registered':registered,'replica_histogram':dict(repl),'bad_codes':dict(invalid),
    'active_segments':len(sources),'thresholds':{str(t):sum(x>=t/100 for x in ratio)/len(ratio) for t in (10,20,25,30)},
    'store_occupancy':summarize(locations),'D_get_calls':sum(c['task']=='D_get' for c in calls),
    'D_put_during_decode':sum(c.get('during_decode_span',0) for c in calls),
    'tf_incomplete_evidence':[r['request_id'] for r in valid if not r['forced_exact'] or not r['p_first_exact'] or r['mismatches']!=0 or r['checked_inputs']!=r['target_tokens']-1],
    'per_decoder_tps':{str(i):sum(r['output_tokens'] for r in valid if r['pair']=='pair'+str(i))/S['elapsed_including_drain_s'] for i in range(8)}}
(OUT/'summary.json').write_text(json.dumps(S,ensure_ascii=False,indent=2))
print('done',len(valid),len(calls),len(S['detail']['tf_incomplete_evidence']))
