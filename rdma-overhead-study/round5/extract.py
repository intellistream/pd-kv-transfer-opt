"""One row per complete logical request. Time all D-side boundaries on the D clock."""
import csv,json,re,sys,statistics
from collections import defaultdict
from pathlib import Path

PAGE=18<<20
pattern=re.compile(r'rdma-overhead-r4-B3-pair[0-3]-\d+-(?:measured|warmup)-\d+')
def read(root):
    events=defaultdict(dict)
    for path in (root/'nodes-v2/180').glob('D*/trace/*.jsonl'):
        for line in path.open():
            if '-measured-' not in line or not line.endswith('\n'):continue
            if any(k in line for k in ('decode_forward_', 'decode_token_generated','store_put_drain')):continue
            e=json.loads(line)
            m=pattern.search(e.get('request_id') or '')
            if not m:continue
            k=e['event_type']
            d=events[m[0]]
            if k=='dual_load':
                assert 'plan' not in d, m[0]
                d['plan']=e
            elif k=='store_api_complete' and e.get('kind')=='get':
                d['h_api']=e['duration_ms']
            elif k=='transfer_api_return':
                d['r_bytes']=d.get('r_bytes',0)+e['transfer_bytes']
                d['return']=e['timestamp_monotonic_ns']
            else:d.setdefault(k,e['timestamp_monotonic_ns'])
    return events

def derive(d):
    e=d.get('plan',{})
    h=len(e.get('done',[]))
    n=e.get('pages',0)
    r=n-h
    assert d.get('r_bytes',0)==r*PAGE,(n,h,d.get('r_bytes'))
    def delta(t,u):
        return (t-u)/1e6 if t and u else None
    def bw(p,ms):
        return p*PAGE*8/1e6/ms if p and ms else None
    def span(k,j):return delta(d.get(k),d.get(j))
    def rel(k):return delta(e.get(k),e.get('begin_ns'))
    a,b,c,f=map(rel,('get_ns','get_end_ns','remote_ns','remote_end_ns'))
    hms=b-a if h and b else None
    rms=f-c if r and f else None
    both=bool(hms and rms)
    intersection=max(0,min(b,f)-max(a,c)) if both else None
    first=min((t for t in [a,c] if t is not None),default=None)
    last=max((t for t in [b,f,rel('retry_end_ns')] if t is not None),default=None)
    move=last-first if last is not None else None
    ready=d.get('decode_kv_ready')
    load=delta(ready,e.get('begin_ns'))
    sources=e.get('sources',{})
    own=sum(sources[str(i)]=='self' for i in e.get('done',[]))
    return dict(pages=n,h=h,r=r,physical=len(e.get('physical',[])),eligible=len(sources),
        chosen=len(e.get('selected',[])),fallback=len(e.get('retry',[])),
        query_failed=int('query_error' in e),own=own,peer=h-own,
        full_ms=span('decode_kv_ready','decode_queue_enter'),load_ms=load,move_ms=move,
        lookup_ms=rel('decision_ns'),plan_ms=delta(e.get('submit_ns'),e.get('decision_ns')),
        first_ms=first,sync_ms=load-last if last and load else None,
        queue_ms=delta(e.get('begin_ns'),d.get('decode_queue_enter')),
        schedule_ms=span('decode_scheduled','decode_kv_ready'),
        h_ms=hms,r_ms=rms,h_api=d.get('h_api'),r_api=span('return','transfer_api_enter'),
        h_start=a,h_end=b,r_start=c,r_end=f,intersection=intersection,
        start_gap=abs(a-c) if both else None,end_gap=abs(b-f) if both else None,
        late_h=int(b>f) if both else None,overlap=intersection/(hms+rms-intersection) if both else None,
        h_bw=bw(h,hms),r_bw=bw(r,rms),h_full_bw=bw(h,b),r_full_bw=bw(r,f),
        aggregate=bw(n,load),move_bw=bw(n,move))

def freeze():
    cal={}
    for arm,k in [('A','r'),('B','h')]:
        data=[derive(d) for d in read(Path(arm)).values()]
        assert not any(x['query_failed'] for x in data)
        v=[x for x in data if x[k]>=15 and x[k+'_ms'] and not x['fallback']]
        assert v
        cal[k]=dict(count=len(v),gbps=sum(x[k] for x in v)*PAGE*8/1e6/sum(x[k+'_ms'] for x in v))
    cal['ratio']=cal['h']['gbps']/(cal['h']['gbps']+cal['r']['gbps'])
    with open('frozen.json','x') as f:json.dump(cal,f,indent=2)
    print(cal)

def extract(root):
    out=root/'analysis'
    events=read(root)
    data=[]
    for row in csv.DictReader((out/'requests.csv').open()):
        if row['phase']!='measured' or row['status']!='complete':continue
        d=events[row['request_id']]
        x=derive(d)
        if root.name=='A':
            x['eligible']=x['physical']=int(float(row['history_copy_D']))//PAGE
        x['coverage']=x['eligible']/x['pages'] if x['pages'] else None
        row.update(x)
        data.append(row)
    with (out/'dual.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
    print('complete',len(data),'traced',sum(bool(x['pages']) for x in data),'query errors',sum(x['query_failed'] for x in data))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:extract(Path(sys.argv[1]))
