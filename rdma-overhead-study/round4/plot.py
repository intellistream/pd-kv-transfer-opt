"""Render ten figures from the published R3 and R4 request and resource tables."""
import csv,json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path=Path(__file__).resolve().parent
root=path/"results"
figs=root/"figures"
figs.mkdir(exist_ok=True)
def read(p):
    with p.open(encoding="utf8") as f:return list(csv.DictReader(f))
def requests(p):
    return [r for r in read(p/"requests.csv") if r["phase"]=="measured" and r["status"]=="complete"]
r3=requests(path.parent/"round3"/"results")
r4=requests(root)
s=json.loads((root/"summary.json").read_text())
detail=s["detail"]
n=len(r4)
g=2**30
navy,blue,teal,red,slate,gold="#16304c","#3267a8","#008572","#c34e34","#8093a7","#da9430"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#c0cedb",
    "axes.labelcolor":navy,"text.color":navy,"xtick.color":navy,"ytick.color":navy,
    "axes.axisbelow":True,"axes.titleweight":"bold","legend.frameon":False})
def begin(title,sub,cols=1,rows=1,height=4.7):
    global fig
    fig,ax=plt.subplots(rows,cols,figsize=(10,height),squeeze=False)
    fig.subplots_adjust(left=.12,right=.965,bottom=.145,top=1-.98/height,wspace=.3,hspace=.55)
    fig.text(.05,1-.31/height,title,fontsize=15,weight="bold")
    fig.text(.05,1-.57/height,sub,fontsize=9,color="#486078")
    for a in ax.flat:a.grid(axis='y',color='#e4ebf1',lw=.8)
    return ax.flat
def done(name):
    fig.savefig(figs/(name+".png"),dpi=165,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)
def vals(k,r=r4):return np.array([float(x[k]) for x in r if x.get(k)])
def total(k):return sum(vals(k))
def med(k):return np.median(vals(k))
def bars(ax,x,y,c,fmt=".1f"):
    b=ax.bar(x,y,color=c,width=.63)
    ax.bar_label(b,labels=[format(v,fmt) for v in y],padding=3,fontsize=9)
    ax.set_ylim(0,max(y)*1.23 or 1)
axes=begin("Four rounds of RDMA measurement","Completed requests    R1 976   /   R2 1,519   /   R3 622   /   R4 "+str(n)+"    ·    Different workload and deployment conditions",2,2,6.6)
for a,(label,y) in zip(axes,[("Output incl. drain  ·  tokens/s",[485.657,475.896,258.208,s["observed_output_tokens_per_s_including_drain"]]),
 ("Service TTFT  ·  median s",[3.003,49.823,2.132,med("ttft_ms")/1000]),
 ("RDMA payload  ·  median GiB",[144/1024,8118/1024,8469/1024,med("rdma_bytes")/g]),
 ("Exposed RDMA / TTFT  ·  median %",[.348,.819,21.65,100*med("rdma_exposed_ttft_ratio")])]):
    bars(a,['R1','R2','R3','R4'],y,[slate,slate,blue,teal],'.2f')
    a.set_title(label,loc="left",fontsize=10)
done("rounds")
a,=begin("Service TTFT by stage","Mean milliseconds per completed request    ·    P turnaround includes Store GET and compute    ·    Admission excluded")
parts=[]
for rs in (r3,r4):
    def avg(k):return sum(vals(k,rs))/len(rs)
    p=avg("proxy_prefill_turnaround_ms");w=avg("rdma_wait_ms");t=avg("rdma_api_exposed_ms");d=avg("proxy_decode_to_first_token_ms")
    parts.append([p,t,w-t,d-w,avg("ttft_ms")-d-p])
left=np.zeros(2)
for i,(k,c) in enumerate(zip(["P turnaround","RDMA exposed","Other KV wait","Other D","Proxy + client"],[blue,red,gold,teal,slate])):
    v=np.array(parts)[:,i]
    a.barh(["R3 (622)",f"R4 ({n})"],v,left=left,label=k,color=c,height=.47)
    for j,x in enumerate(v):
        if x>max(map(sum,parts))*.075:a.text(left[j]+x/2,j,f"{x:.0f}",ha="center",va="center",color="white",weight="bold")
    left+=v
a.legend(ncol=5,loc="upper center",bbox_to_anchor=(.5,-.13),fontsize=9)
a.set_xlabel("ms")
done("ttft")
a,=begin("How P supplied prompt tokens",f"Mean tokens per request    ·    n = {n}    ·    GET locations from complete object descriptors")
bars(a,["HBM hit","P DRAM","D DRAM","Unknown GET","Forward"],[total("p_hbm_hit_tokens")/n,total("p_local_get_bytes")/147456/n,total("p_remote_get_bytes")/147456/n,total("get_unknown_bytes")/147456/n,total("prefill_scheduled_tokens")/n],[blue,teal,gold,slate,red],",.0f")
done("prefill")
data=read(root/"segments.csv")
a,=begin("Shared Store occupancy",f"Master per-segment allocation    ·    512 GiB per host    ·    {len(data)} snapshots")
for side,c in zip("PD",[blue,teal]):
    a.plot(vals("second",data),vals(side+"_GiB",data),label=side+" host",color=c,lw=1.7)
a.axhline(512,linestyle=":",color=slate);a.set_ylim(0,550);a.set_xlabel("Formal window (s)");a.set_ylabel("Allocated GiB");a.legend(loc='center right')
done("occupancy")
a,=begin("Payload by physical location and operation",f"Logical GiB for {n} completed requests    ·    Successful Store codes and RDMA receipts    ·    Log scale",height=5.2)
labels=["P DRAM → P HBM","D DRAM → P HBM","P HBM → D HBM","P HBM → P DRAM","D HBM → D DRAM","P HBM → D DRAM","D HBM → P DRAM"]
z=[detail['paths'].get(k,0)/g if k else s['rdma_bytes']/g for k in ['P_get_P','P_get_D',None,'P_put_P','D_put_D','P_put_D','D_put_P']]
b=a.barh(labels,z,color=[teal,gold,red,blue,teal,gold,gold],height=.6)
a.set_xscale("log");a.set_xlim(max(.001,min(x for x in z if x)*.4),max(z)*4)
for j,v in enumerate(z):a.text(max(v,a.get_xlim()[0])*1.08,j,f"{v:,.2f}",va="center")
a.invert_yaxis();a.set_xlabel("GiB")
done("paths")
a,=begin("What crossed P → D",f"{n} completed requests    ·    Logical blocks joined to physical P source blocks    ·    GiB")
bars(a,["History","New","First turn","Unclassified"],[s[k]/g for k in ("same_session_history_rdma_bytes","new_to_session_rdma_bytes","initial_session_rdma_bytes","unclassified_rdma_bytes")],[blue,teal,gold,slate],",.1f")
done("payload")
axes=begin("RDMA exposure on the request path","Empirical cumulative distributions    ·    Completed requests with matched timestamps",2)
for a,k,unit,scale in zip(axes,['rdma_api_exposed_ms','rdma_exposed_ttft_ratio'],['Exposed time (ms)','Exposed time / TTFT (%)'],[1,100]):
    for label,rs,c in [('R3',r3,slate),('R4',r4,red)]:
        x=sorted(vals(k,rs)*scale)
        a.step(x,np.arange(1,len(x)+1)/len(x),color=c,label=f'{label} (n={len(x)})')
    a.set_xlabel(unit);a.set_ylabel("Cumulative fraction");a.legend(loc="lower right")
done("exposure")
series=read(root/"network.csv")
axes=begin("Eight-port physical throughput","TX and RX shown separately    ·    Includes Store and background traffic    ·    Eight ports per host",1,2,6.5)
for a,side,c in zip(axes,"PD",[blue,teal]):
    r=[p for p in series if p['side']==side and p['tx_gbps'] and 0<=(int(p['wall_ns'])-s['formal_start_wall_ns'])/1e9<1800]
    for direction,color in [('tx',c),('rx',gold)]:
        a.plot((vals("wall_ns",r)-s['formal_start_wall_ns'])/1e9,vals(direction+"_gbps",r),color=color,lw=.9,label=side+" "+direction.upper()+f" (n={len(r)})")
    a.set_ylabel("Gbps");a.legend(ncol=2,fontsize=8);a.set_xlabel("Formal window (s)")
done("network")
reuse=json.loads((root/'successor.json').read_text())['reuse']
a,=begin("From generated KV to the next P read",f"Output tokens    ·    {len(vals('prev_computed_output'))} adjacent turns    ·    Full blocks count only their generated portion")
bars(a,['Computed on D','Matched next input','In full blocks','Read by next P'],[total("prev_computed_output"),total("prev_reusable_output"),total("prev_reusable_output")-total("prev_unaligned_output"),reuse['direct_output_tokens']],[blue,teal,gold,red],",.0f")
done("reuse")
a,=begin("Historical RDMA payload by pre-transfer replica evidence",f"GiB    ·    Same-request GET, earlier valid PUT and fresh complete descriptor    ·    n = {n}")
bars(a,['D DRAM observed','P DRAM observed','Undetermined'],[total("history_copy_"+side)/g for side in "DPU"],[teal,blue,slate],",.1f")
done("copies")
