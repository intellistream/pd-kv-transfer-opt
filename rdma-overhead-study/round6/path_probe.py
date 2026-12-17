"""Only the two held-out check requests. Use actual Store keys and HBM."""
import json,os,subprocess,re,time
from pathlib import Path
def counters():
    out={}
    for i in (3,4,5,6):
        raw=subprocess.check_output(['hccn_tool','-i',str(i),'-stat','-g'],text=True,timeout=5)
        out[i]=[int(re.search('mac_'+k+r'_total_oct_num:\s*(\d+)',raw)[1]) for k in ('tx','rx')]
    return out

def record(**kw):
    with (Path(os.environ['EXP2_TRACE_DIR']).parent/'path.jsonl').open('a') as f:
        print(json.dumps(kw),file=f)

def measured(b,k,a,z,kind):
    before=counters()
    t=time.monotonic()
    r=b.store.batch_get_into_multi_buffers(k,a,z)
    ms=(time.monotonic()-t)*1000
    after=counters()
    record(kind=kind,ms=ms,size=sum(map(sum,z)),codes=list(r),
           delta={i:[y-x for x,y in zip(before[i],after[i])] for i in before},
           roce=os.getenv('HCCL_INTRA_ROCE_ENABLE'),pcie=os.getenv('HCCL_INTRA_PCIE_ENABLE'))
    return list(r)

checked=False
def self_read(b,keys,addrs,sizes):
    global checked
    if checked:return
    try:
        import torch
        for key,z in zip(keys,sizes):
            reps=b.store.batch_get_replica_desc([key])[key]
            if len(reps)!=1 or str(reps[0].get_memory_descriptor().buffer_descriptor.transport_endpoint)!=b.local_seg:continue
            checked=True
            buf=torch.empty(sum(z),device='npu',dtype=torch.uint8)
            pointers=[buf.data_ptr()+sum(z[:i]) for i in range(len(z))]
            measured(b,[key],[pointers],[z],"self")
            return
    except Exception as e:record(error=repr(e))
