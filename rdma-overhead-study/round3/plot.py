"""Generate scientific figures from the completed round-three measurements."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('analysis',type=Path)
    p.add_argument('--previous',type=Path,nargs=2,required=True)
    a=p.parse_args()
    summary=json.loads((a.analysis/'summary.json').read_text())
    with (a.analysis/'requests.csv').open() as f:rows=list(csv.DictReader(f))
    rows=[r for r in rows if r['phase']=='measured' and r['status']=='complete']
    figures=a.analysis/'figures';figures.mkdir(exist_ok=True)
    def values(key):return np.array([float(r[key]) for r in rows if r.get(key)])
    def save(name):
        plt.tight_layout();plt.savefig(figures/(name+'.png'),dpi=180);plt.close()
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    rounds=[json.loads(x.read_text()) for x in a.previous]+[summary]
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    for ax,key,title,scale in zip(axs,['ttft_ms','rdma_api_exposed_ms','rdma_exposed_ttft_ratio'],
                                    ['Service TTFT P50 (s)','RDMA exposed P50 (ms)','Per-request RDMA/TTFT P50 (%)'],[.001,1,100]):
        ys=[s['metrics'][key]['p50']*scale for s in rounds]
        bars=ax.bar(['R1','R2','R3'],ys,color=['#95a8b8','#de996a','#357a98'])
        ax.bar_label(bars,fmt='%.2f');ax.set_title(title)
        ax.set_ylim(0,max(ys)*1.25)
    fig.suptitle('Different service scenarios; not a single-variable comparison')
    save('three_round_comparison')
    means=[np.mean(values(k))/1000 for k in ['proxy_before_prefill_ms','proxy_prefill_turnaround_ms',
               'proxy_between_stages_ms','proxy_decode_to_first_token_ms','client_outside_proxy_ms']]
    fig,(ax,detail)=plt.subplots(2,1,figsize=(11,8),gridspec_kw={'height_ratios':[1,3]});left=0
    for label,v in zip(['Before P','P turnaround','Between stages','D to first token','Outside proxy'],means):
        ax.barh(['Service TTFT'],[v],left=left,label=label);left+=v
    ax.set_xlabel('Mean seconds; non-overlapping proxy intervals');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.35))
    ax.set_title(f'Completed formal requests n={len(rows)}; interval coverage varies')
    labels=[];durations=[]
    for key,label in [('prefill_queue_ms','P queue'),('p_store_get_ms','P Store GET API'),
        ('prefill_forward_device_ms','P forward device'),('decode_queue_to_remote_wait_ms','D before remote wait'),
        ('rdma_wait_ms','D full remote KV wait'),('rdma_enqueue_to_api_ms','RDMA queued to API'),
        ('rdma_api_exposed_ms','Exposed RDMA API'),('decode_ready_to_first_schedule_ms','D ready to scheduled')]:
        x=values(key);labels.append(f'{label} (n={len(x)})');durations.append(np.mean(x)/1000 if len(x) else 0)
    detail.barh(labels[::-1],durations[::-1],color='#357a98')
    detail.set_xlabel('Mean seconds; overlapping/nested intervals shown separately')
    detail.set_title('Stage observations; do not add these durations',pad=25)
    fig.subplots_adjust(hspace=1.2)
    save('ttft_breakdown')
    plt.figure(figsize=(7,4));bottom=0
    for field,label in [('p_hbm_hit_tokens','HBM hit'),('p_store_restored_tokens','Store restored'),('prefill_scheduled_tokens','Actually scheduled')]:
        v=np.mean(values(field));plt.bar(['P input accounting'],[v],bottom=bottom,label=label);bottom+=v
    plt.axhline(np.mean(values('input_tokens')),color='black',ls='--',label='Input tokens')
    plt.ylabel('Mean tokens/request');plt.legend();plt.title(f'Measured token accounting, n={len(rows)}')
    save('p_token_accounting')
    plt.figure(figsize=(8,4));bottom=0
    for field,label in [('rdma_same_session_history_bytes','Same-session history'),('rdma_new_to_session_bytes','New to observed prefix'),('rdma_initial_session_bytes','First replay round')]:
        v=sum(values(field))/2**30;plt.bar(['RDMA payload'],[v],bottom=bottom,label=label);bottom+=v
    unknown=sum(values('rdma_bytes'))/2**30-bottom
    plt.bar(['RDMA payload'],[unknown],bottom=bottom,label='Unclassified')
    plt.ylabel('GiB, completed formal requests');plt.legend();plt.title(f'n={len(rows)}')
    save('rdma_payload_composition')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,key,scale,label in zip(axs,['rdma_api_exposed_ms','rdma_exposed_ttft_ratio'],[1,100],['RDMA exposed (ms)','RDMA exposed / service TTFT (%)']):
        x=np.sort(values(key)*scale);ax.plot(x,np.arange(1,len(x)+1)/len(x));ax.set_xlabel(label);ax.set_ylabel('ECDF');ax.set_title(f'n={len(x)}')
    save('rdma_exposure_distribution')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,key,label in zip(axs,['rdma_api_window_ms','rdma_gbps'],['RDMA API window (ms)','Active effective bandwidth (Gbps)']):
        rs=[r for r in rows if r.get(key) and r.get('rdma_bytes')]
        ax.scatter([float(r['rdma_bytes'])/2**30 for r in rs],[float(r[key]) for r in rs],s=8,alpha=.4)
        ax.set_xlabel('Payload GiB/request');ax.set_ylabel(label);ax.set_title(f'n={len(rs)}')
    save('rdma_volume_time_bandwidth')
    with (a.analysis/'network_ports.csv').open() as f:network=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
    if network:
        origin=min(float(r['wall_ns']) for r in network)
        for ax,side,field in zip(axs,['P','D'],['tx_gbps','rx_gbps']):
            formal_start=(summary['formal_start_wall_ns']-origin)/1e9
            ax.axvspan(formal_start,formal_start+1800,color='#d8e9d8',alpha=.35,label='formal window')
            for port in sorted({r['physical_port'] for r in network if r['side']==side}):
                points=[r for r in network if r['side']==side and r['physical_port']==port]
                ax.plot([(float(r['wall_ns'])-origin)/1e9 for r in points],[float(r[field]) for r in points],label='port '+port,lw=.7)
            ax.set_ylabel(side+' '+field+' (Gbps)');ax.legend(ncol=5)
    axs[-1].set_xlabel('Seconds since first observed port sample');save('network_ports')
    group=summary['round3_subsets']['all_completed']['sensitivity']
    plt.figure(figsize=(8,4))
    names=['1.53x_all_payload','1.63x_all_payload','infx_all_payload']
    y=[group[k]['fraction_of_mean_ttft']*100 for k in names]
    bars=plt.bar(['1.53x RDMA','1.63x RDMA','Exposed RDMA removed'],y)
    plt.bar_label(bars,fmt='%.3f%%');plt.ylabel('Reduction in mean service TTFT (%)')
    plt.title('Sensitivity with all other phases and queues fixed');save('theoretical_gain')
    print('eight figures written')


if __name__=='__main__':main()
