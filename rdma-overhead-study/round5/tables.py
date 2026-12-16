from pathlib import Path
import json
import pandas as pd
p=Path(__file__).resolve().parent/'results'
out=[]
def table(title,head,rows):
    out.extend(['## '+title,'','| '+' | '.join(head)+' |','|'+'---|'*len(head)])
    for row in rows:
        out.append('| '+' | '.join(('—' if pd.isna(v) else f'{v:.3f}' if isinstance(v,float) else str(v)) for v in row)+' |')
    out.append('')
d={k:pd.read_csv(p/k/'dual.csv').join(pd.read_csv(p/k/'audit.csv').set_index('source_id'),on='source_id') for k in 'ABC'}
metrics='full_ms load_ms move_ms queue_ms lookup_ms first_ms sync_ms schedule_ms h_bw r_bw aggregate overlap end_gap ttft_ms tpot_ms e2e_ms'.split()
def q(x):
    return [x.count(),x.mean(),*x.quantile([.5,.95,.99])]
table('主要指标分布',['指标','组','n','Mean','P50','P95','P99'],[[m,k,*q(x[m])] for m in metrics for k,x in d.items()])
def speed(x,y):
    return [y/x,100*(1-x/y)]
table('全组均值对比，每格为加速比和改善百分比',['指标','B/A','C/A','C/B'],[[m,*['%.4f× / %+.2f%%'%tuple(speed(d[v][m].mean(),d[u][m].mean())) for v,u in ['BA','CA','CB']]] for m in ['move_ms','load_ms','full_ms','ttft_ms','tpot_ms','e2e_ms']])
table('按投放时间分段',['组','起始秒','n','可用 %','分流 %','加载均值 ms','完整均值 ms'],[[k,int(i*600),len(z),100*z.eligible.sum()/z.pages.sum(),100*z.h.sum()/z.pages.sum(),z.load_ms.mean(),z.full_ms.mean()] for k,x in d.items() for i,z in x.groupby(x.second//600)])
table('分实例吞吐与加载',['组','实例','n','token/s','KV Ready ms 均值'],[[k,i,len(z),z.output_tokens.sum()/json.loads((p/k/'summary.json').read_text())['elapsed_including_drain_s'],z.full_ms.mean()] for k,x in d.items() for i,z in x.groupby('pair')])
cases=pd.read_csv(p/'cases.csv').set_index('source_id')
diff=cases.A-cases.B
examples=[('B 获益',diff.idxmax()),('B 退化',diff.idxmin()),('C 改善 B',(cases.B-cases.C).idxmax()),('双路径接近 A',pd.concat([diff.abs(),(cases.A-cases.C).abs()],axis=1).max(axis=1).idxmin())]
table('配对请求实例，按加载时间选取',['类别','轨迹','A ms','B ms','C ms','B 覆盖率','B 本地 ms','B 远端 ms'],[[title,idx,*cases.loc[idx,['A','B','C','coverage','B_h','B_r']]] for title,idx in examples])
(p/'tables.md').write_text('\n'.join(out),encoding='utf8')
