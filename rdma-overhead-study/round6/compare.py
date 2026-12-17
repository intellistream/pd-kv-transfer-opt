"""Windowed, paired and matched-volume comparisons. No serving dependencies."""
from pathlib import Path
import pandas as pd
import json,sys
root=Path(__file__).resolve().parent
out=root/'results'
out.mkdir(exist_ok=True)
prev=root.parent/'round5/results'
src=Path(sys.argv[1]) if len(sys.argv)>1 else out
if src!=out:
    for file in ['dual.csv','window.csv','segments.csv','port_stats.csv']:
        (out/file).write_bytes((src/file).read_bytes())
    s=json.loads((src/'summary.json').read_text())
    keep=['formal_submitted','formal_completed','formal_failed','formal_unfinished','output_tokens','elapsed_including_drain_s','output_tokens_per_s_including_drain','store_restore_coverage_of_hbm_miss_tokens']
    (out/'summary.json').write_text(json.dumps({k:s[k] for k in keep},indent=2))
w=pd.read_csv(out/'window.csv')
frames={}; stats=[]; overview=[]
for k,p in [('R5A',prev/'A'),('R5B',prev/'B'),('R6B',out)]:
    d=pd.read_csv(p/'dual.csv').set_index('source_id')
    times=w[w.arm==k].set_index('source_id')
    assert times.index.is_unique and d.index.is_unique
    valid=times[(times.finish_s<=720)&(times.status=='complete')]
    x=d.loc[valid.index].join(valid[['sent_s','finish_s']]).copy()
    assert (x.pages==x.h+x.r).all()
    if k=='R6B':
        assert not x.peer.sum() and not x.query_failed.sum()
        assert len(x)==len(d)
    x['physical_share']=x.physical/x.pages
    x['share']=x.h/x.pages
    x['size_gib']=x.pages*18/1024
    x['r_gib']=x.r*18/1024
    x['h_gib']=x.h*18/1024
    x['submit_ms']=x.first_ms-x.lookup_ms-x.plan_ms
    x['api_h_bw']=x.h*18*2**20*8/1e6/x.h_api
    x['api_r_bw']=x.r*18*2**20*8/1e6/x.r_api
    frames[k]=x
    t=min(720,max(600,times.finish_s.max()))
    if k=='R6B': t=json.loads((out/'summary.json').read_text())['elapsed_including_drain_s']
    overview.append(dict(arm=k,n=len(x),sent=len(times),ok600=(x.finish_s<=600).sum(),
         tokens=x.output_tokens.sum(),seconds=t,tps=x.output_tokens.sum()/t,
         window_tps=x.loc[x.finish_s<=600,'output_tokens'].sum()/600,
         physical=x.physical.sum()/x.pages.sum(),eligible=x.eligible.sum()/x.pages.sum(),
         share=x.h.sum()/x.pages.sum(),h=x.h_gib.sum(),r=x.r_gib.sum(),
         own=x.own.sum()*18/1024,peer=x.peer.sum()*18/1024,
         retries=x.fallback.sum(),local_tasks=x.h.gt(0).sum(),both=x.overlap.count()))
pd.DataFrame(overview).set_index('arm').T.to_csv(out/'overall.csv')
idx=frames['R6B'].index.intersection(frames['R5A'].index).intersection(frames['R5B'].index)
def matched(keys):
    v=pd.concat([frames[k].loc[idx,'r'] for k in keys],axis=1)
    return idx[(v.min(axis=1)>=15)&(v.max(axis=1)<=1.05*v.min(axis=1))]
pairs=[]
for name,ids in [('window',None),('paired',idx),('similar',matched(frames)),('similar_A6',matched(['R5A','R6B'])),('similar_B6',matched(['R5B','R6B']))]:
    sets={k:d if ids is None else d.loc[ids] for k,d in frames.items()}
    for k,d in sets.items():
        for field in 'size_gib r_gib h_gib physical_share share h_bw r_bw aggregate move_bw h_full_bw r_full_bw api_h_bw api_r_bw h_ms r_ms overlap end_gap late_h lookup_ms plan_ms submit_ms first_ms move_ms load_ms full_ms ttft_ms tpot_ms e2e_ms queue_ms sync_ms'.split():
            x=d[field].dropna()
            stats.append([name,k,field,len(x),x.mean(),*x.quantile([.5,.95,.99])])
    if ids is not None:
        a,b,c=sets.values()
        assert a.input_tokens.equals(c.input_tokens) and b.output_tokens.equals(c.output_tokens)
        for field in ['move_ms','load_ms','full_ms','ttft_ms','e2e_ms','tpot_ms']:
            pairs.append([name,len(c),c.session_id.nunique(),field,a[field].sum()/c[field].sum(),b[field].sum()/c[field].sum(),(a[field]-c[field]).mean(),(b[field]-c[field]).mean()])
        pd.DataFrame({'source_id':ids}).to_csv(out/(name+'.csv'),index=False)
pd.DataFrame(stats,columns='group arm metric n mean p50 p95 p99'.split()).to_csv(out/'metrics.csv',index=False)
pd.DataFrame(pairs,columns='group n sessions metric speed_vs_A speed_vs_B saved_vs_A_ms saved_vs_B_ms'.split()).to_csv(out/'speed.csv',index=False)
print(pd.read_csv(out/'overall.csv',index_col=0).round(3))
