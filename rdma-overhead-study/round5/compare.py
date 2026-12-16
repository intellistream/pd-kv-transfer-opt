"""Recompute from the compact per-request archive. No online decisions."""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'results'
out.mkdir(exist_ok=True)
root=Path(sys.argv[1]) if len(sys.argv)>1 else out
cal=json.loads((root/'frozen.json').read_text())
bh,br=[cal[k]['gbps'] for k in 'hr']
D={}; overall={}
for arm in 'ABC':
    p=root/arm
    dst=out/arm
    dst.mkdir(exist_ok=True)
    s=json.loads((p/'summary.json').read_text())
    d=pd.read_csv(p/'dual.csv').set_index('source_id').copy()
    assert d.index.is_unique and len(d)==s['formal_completed'] and d.forced_exact.eq(1).all()
    for col in ('r','h','pages','eligible','own','peer'):
        d[col+'_GiB']=d[col]*18/1024
    d['h_api_bw']=d.h*18*2**20*8/1e6/d.h_api
    d['r_api_bw']=d.r*18*2**20*8/1e6/d.r_api
    d['route']=np.select([d.h.eq(0),d.peer.eq(0),d.own.eq(0)],['remote','self','peer'],'mixed')
    audit=pd.read_csv(dst/'audit.csv').set_index('source_id')
    d=d.join(audit,validate='1:1')
    d['stage']=np.floor(d.second/600).astype(int)
    assert d.stage.between(0,2).all()
    D[arm]=d
    t=s['elapsed_including_drain_s']
    total=d.pages.sum()
    overall[arm]=dict(n=len(d),failed=s['formal_failed'],unfinished=s['formal_unfinished'],
        tokens=d.output_tokens.sum(),seconds=t,tps=d.output_tokens.sum()/t,rps=len(d)/t,
        window_completed=d.result_phase.eq('window').sum(),window_complete_tps=d.loc[d.result_phase.eq('window'),'output_tokens'].sum()/1800,
        coverage=d.eligible.sum()/total,share=d.h.sum()/total,
        get_count=d.h.gt(0).sum(),both=d.overlap.count(),retry=d.fallback.sum(),errors=d.query_failed.sum(),
        p_hbm=d.p_hbm_hit_tokens.sum()/d.input_tokens.sum(),d_hbm=d.d_hbm_hit_tokens.sum()/d.input_tokens.sum(),
        p_store=s['store_restore_coverage_of_hbm_miss_tokens'],p_tokens=d.prefill_scheduled_tokens.mean(),
        network_TiB=d.r_GiB.sum()/1024,h_TiB=d.h_GiB.sum()/1024,own_TiB=d.own_GiB.sum()/1024,
        late=d.late_h.mean(),late50=(d.loc[d.late_h.notna(),'h_end']-d.loc[d.late_h.notna(),'r_end']).gt(50).mean(),
        rlate50=(d.loc[d.late_h.notna(),'r_end']-d.loc[d.late_h.notna(),'h_end']).gt(50).mean())
    if root!=out:
        keep=[k for k,v in s.items() if isinstance(v,(int,float))]
        (dst/'summary.json').write_text(json.dumps({k:s[k] for k in keep},indent=2))
        for name in ['dual','segments','port_stats']:
            pd.read_csv(p/(name+'.csv')).to_csv(dst/(name+'.csv'),index=False)
(out/'frozen.json').write_text(json.dumps(cal,indent=2))
pd.DataFrame(overall).to_csv(out/'overview.csv')
allrows=pd.concat(D,names=['arm']).reset_index()
stats=[]
for g in ['arm','pair','stage','route']:
    for key,x in allrows.groupby(['arm'] if g=='arm' else ['arm',g]):
        z=x.select_dtypes('number').describe(percentiles=[.5,.95,.99]).T
        z['arm']=key[0] if isinstance(key,tuple) else key
        z['group']=g
        z['level']=key[-1] if isinstance(key,tuple) else key
        z['sessions']=x.session_id.nunique()
        z['tokens']=x.output_tokens.sum()
        z['fraction_h']=x.h.sum()/x.pages.sum()
        z['fraction_available']=x.eligible.sum()/x.pages.sum()
        stats.append(z)
pd.concat(stats).to_csv(out/'distributions.csv')
idx=D['A'].index.intersection(D['B'].index).intersection(D['C'].index)
m={k:d.loc[idx] for k,d in D.items()}
for k,d in m.items():
    assert d.input_tokens.equals(m['A'].input_tokens) and d.output_tokens.equals(m['A'].output_tokens)
def spread(col):
    x=pd.concat([d[col] for d in m.values()],axis=1)
    return x.max(axis=1)-x.min(axis=1)
close=(spread('pages')<=m['A'].pages*.05)&(spread('coverage')<=.05)
bins=np.minimum(4,np.floor(m['B'].coverage*5))
pairs=[];rng=np.random.default_rng(47)
for name,mask in [('all',close|True),('similar',close)]+[('bin'+str(i),bins==i) for i in range(5)]+[('stage'+str(i),m['A'].stage==i) for i in range(3)]+[(f'pair{i}',m['A'].pair==f'pair{i}') for i in range(4)]:
    for v,u in ['BA','CA','CB']:
        a,b=m[u][mask],m[v][mask]
        for col in ['move_ms','load_ms','full_ms','ttft_ms','e2e_ms','tpot_ms']:
            x=pd.DataFrame(dict(old=a[col],new=b[col],sid=a.session_id)).dropna()
            if not len(x):continue
            r=x.old/x.new
            delta=x.old-x.new
            speed=x.old.sum()/x.new.sum()
            lo=hi=np.nan
            z=x.groupby('sid')[['old','new']].sum().values
            if name in ('all','similar'):
                sums=z[rng.integers(0,len(z),(3000,len(z)))].sum(axis=1)
                lo,hi=np.quantile(1-sums[:,1]/sums[:,0],[.025,.975])
            pairs.append(dict(group=name,vs=v+u,metric=col,n=len(x),sessions=len(z),speed=speed,
                improvement=1-1/speed,lo=lo,hi=hi,mean_saved=delta.mean(),win=(delta>0).mean(),tie=(delta==0).mean(),
                loss=(delta<0).mean(),mean=r.mean(),p50=r.median(),p95=r.quantile(.95),p99=r.quantile(.99),
                **{k+'_'+c:float(t.loc[mask,c].mean()) for k,t in m.items() for c in ['coverage','h_GiB','r_GiB','h_bw','r_bw','late_h']}))
pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
colors=['#49596D','#D47436','#00877E']
def save(name):
    plt.tight_layout();plt.savefig(out/(name+'.png'),dpi=155);plt.close()
def bars(ax,col,title):
    ax.bar(list(D),[d[col].median() for d in D.values()],color=colors)
    ax.set_title(title)
fig,axes=plt.subplots(1,3,figsize=(9,3))
for ax,c in zip(axes,['move_ms','load_ms','full_ms']):bars(ax,c,c+' P50')
save('ready')
fig,axes=plt.subplots(1,3,figsize=(9,3))
bars(axes[0],'ttft_ms','TTFT P50 (ms)');bars(axes[1],'tpot_ms','TPOT P50 (ms)')
axes[2].bar(list(D),[s['tps'] for s in overall.values()],color=colors);axes[2].set_title('Output token/s')
save('service')
fig,axes=plt.subplots(1,3,figsize=(10,3))
for ax,c in zip(axes,['h_bw','r_bw','aggregate']):
    for color,(k,d) in zip(colors,D.items()):
        v=d[c].dropna().sort_values()
        if len(v):ax.plot(v,np.arange(1,len(v)+1)/len(v),color=color,label=k)
    ax.legend();ax.set_title(c+' CDF (Gbps)')
save('bandwidth')
allrows.groupby('arm')[['queue_ms','first_ms','move_ms','sync_ms']].mean().plot.bar(stacked=True,rot=0,ylabel='Mean (ms)')
save('breakdown')
p=pd.DataFrame(pairs)
p[(p.metric=='load_ms')&p.group.str.startswith('bin')].pivot(index='group',columns='vs',values='speed').plot.bar(rot=0,ylabel='Speedup',xlabel='B coverage, 20 pp bins')
plt.axhline(1,color='black',lw=.7);save('bins')
a,b,c=m.values()
plt.scatter(b.coverage,a.load_ms-b.load_ms,s=9,alpha=.55)
plt.axhline(0,color='black');plt.xlabel('B available fraction');plt.ylabel('A - B load (ms)');save('scatter')
fig,axes=plt.subplots(1,2,figsize=(10,4))
for j,d in enumerate([b,c]):
    q=d.dropna(subset=['end_gap']).sort_values('end_gap')
    if len(q):
        for i,(_,r) in enumerate(q.iloc[np.linspace(0,len(q)-1,6).astype(int)].iterrows()):
            for k,color in [('r',colors[0]),('h',colors[2])]:
                axes[j].barh(i+(.14 if k=='h' else -.14),r[k+'_ms'],left=r[k+'_start'],height=.24,color=color)
    axes[j].set_title('BC'[j]+' by completion gap (ms)')
save('timeline')
steps={}
for k,d in [('B',b),('C',c)]:
    x=np.minimum(d.eligible,d.pages*bh/(bh+br))
    steps[k]=[1+bh/br,(d.pages/br).sum()/np.maximum(x/bh,(d.pages-x)/br).sum()]+[a[t].sum()/d[t].sum() for t in ['move_ms','load_ms','full_ms','ttft_ms']]
z=pd.DataFrame(steps,index=['Ideal','Available','Move','Load','Queue-ready','TTFT'])
z.to_csv(out/'layers.csv');z.plot.bar(rot=20,ylabel='Speedup vs A',color=colors[1:]);plt.axhline(1,color='black',lw=.7);save('layers')
fig,axes=plt.subplots(1,3,figsize=(11,3))
for ax,(k,d) in zip(axes,D.items()):
    s=pd.read_csv(root/k/'segments.csv')
    ax.stackplot(s.second.to_numpy(),s.P_GiB.to_numpy(),s.D_GiB.to_numpy(),colors=colors[:2],alpha=.6)
    ax.set_ylim(0,512);ax.set_title(k+' Store (GiB)')
    ax.twinx().scatter(d.rdma_start_s,d.coverage,color=colors[2],s=2)
save('pool')
cases=pd.DataFrame(dict(A=a.load_ms,B=b.load_ms,C=c.load_ms,coverage=b.coverage,B_h=b.h_ms,B_r=b.r_ms,C_h=c.h_ms,C_r=c.r_ms))
cases.to_csv(out/'cases.csv')
print(len(idx),close.sum())
