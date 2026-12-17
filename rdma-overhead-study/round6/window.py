"""Read client clocks for comparable first-600s throughput and 120s drain."""
import csv,json
from pathlib import Path
base=Path('/root/pd-kv-transfer/runs')
with open('window.csv','w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['arm','source_id','sent_s','finish_s','status'])
    for arm in ['R5A','R5B','R6B']:
        root=base/('rdma-overhead-r5-20261216-r1' if arm[1]=='5' else 'rdma-overhead-r6-20261217-r1')/arm[-1]
        sent={}
        for line in (root/'B3/client.jsonl').open():
            e=json.loads(line)
            if e['event']=='planned' and 'formal_start_monotonic_ns' in e: start=e['formal_start_monotonic_ns']
            if e['event']=='sent' and e['phase']=='measured':
                t=(e['monotonic_ns']-start)/1e9
                if t<600: sent[e['request_id']]=(e['source_id'],t)
            if e['event']=='finished' and e['request_id'] in sent:
                w.writerow([arm,*sent.pop(e['request_id']),(e['monotonic_ns']-start)/1e9,e['status']])
        assert not sent
