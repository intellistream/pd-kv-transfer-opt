"""Reuse round-two identity joins, then add admission and shared-Store analysis."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--base-code',type=Path,required=True)
    p.add_argument('--output',default='analysis')
    a=p.parse_args()
    source=(a.base_code/'analyze_rdma.py').read_text().replace('"nodes-r2"','"nodes-v2"')


    source=source.replace("replay/B3/client.jsonl","B3/client.jsonl")
    # Carry block positions from the exact R2 physical-block identity join.
    marker = "historical_bytes += block_bytes"
    assert source.count(marker)==1
    source = source.replace(marker, marker+"\n                        history_positions[sent['request_id']].append(position)")
    base={'history_positions':defaultdict(list),'__name__'  :'round4_base_analysis','__file__':str(a.base_code/'analyze_rdma.py')}
    exec(compile(source,base['__file__'],'exec'),base)
    match=re.compile(r'(rdma-overhead-r4-B3-pair[0-7]-\d+-(?:warmup|measured)-\d+)')
    base['REQUEST']=match
    raw_records=base['records']
    def compact(path):
        if path.parent.name!='trace':
            yield from raw_records(path)
            return
        seen=set()
        for line in path.open():
            if '"event_type":"decode_scheduled"' in line:
                event=json.loads(line)
                if event['request_id'] in seen: continue
                seen.add(event['request_id'])
                yield event
            elif '"event_type":"decode_forward_' not in line or 'decode_forward_device_span' in line:
                if '"event_type":"decode_token_generated"' not in line:
                    yield json.loads(line)
    base['records']=compact
    sys.argv=[sys.argv[0],str(a.root),'--output',a.output]
    base['main']()
    out=a.root/a.output
    summary=json.loads((out/'summary.json').read_text())
    records=base['records']; distribution=base['distribution']
    clients=list(records(a.root/'B3/client.jsonl'))
    sent={e['request_id']:e for e in clients if e['event']=='sent'}
    finished={e['request_id']:e for e in clients if e['event']=='finished'}
    admission={(e['session_id'],e['source_id']):e for e in clients if e['event']=='admission'}
    extras=defaultdict(lambda:defaultdict(list))
    store_events=[];hbm_capacities=defaultdict(set)
    for node in ('112','180'):
        for path in (a.root/'nodes-v2'/node).glob('*/trace/*.jsonl'):
            for line in path.open():
                if not any(x in line for x in ('"event_type":"store_', 'pool_sample"', 'scheduler_blocked"')):continue
                e=json.loads(line)
                kind=e.get('event_type','')
                if kind in {'prefill_pool_sample','decode_pool_sample'} and e.get('capacity_blocks'):
                    hbm_capacities[e['engine_id']].add(e['capacity_blocks'])
                if kind not in {'store_lookup','store_api_start','store_api_complete','store_registered','scheduler_blocked'}:continue
                if kind.startswith('store_'):store_events.append(e)
                found=match.search(str(e.get('request_id','')))
                if found:extras[found[1]][kind].append(e)
    with (out/'requests.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    for row in rows:
        for key,value in list(row.items()):
            if not value:row[key]=None
            else:
                try:row[key]=float(value)
                except ValueError:pass
        rid=row['request_id']; item=sent[rid]; final=finished[rid]
        event=admission[(item['session_id'],item['source_id'])]
        ready=event['ready_monotonic_ns']
        row['client_admission_wait_ms']=(item['monotonic_ns']-ready)/1e6
        row['ready_to_first_token_ms']=((final['first_token_ns']-ready)/1e6
                                         if final.get('first_token_ns') else None)
        row['ready_to_completion_ms']=(final['monotonic_ns']-ready)/1e6
        row['rounds_index']=item['rounds_index']
        lookup=[e for e in extras[rid]['store_lookup'] if e['engine_id'].startswith('P')]
        row['p_store_restored_tokens']=max((e['store_restore_tokens'] for e in lookup),default=0)
        gets=[e for e in extras[rid]['store_api_complete'] if e['kind']=='get']
        row['p_store_get_ms']=sum(e['duration_ms'] for e in gets) if gets else None
        row['p_store_get_bytes']=sum(e['transfer_bytes'] for e in gets)
        row['p_store_get_gbps']=(row['p_store_get_bytes']*8/1e6/row['p_store_get_ms']
                                  if row['p_store_get_ms'] else None)
        row['rdma_exposed_e2e_ratio']=(row['rdma_api_exposed_ms']/row['e2e_ms']
                                       if row['rdma_api_exposed_ms'] is not None and row['e2e_ms'] else None)
        row['scheduler_block_reasons']=json.dumps(dict(Counter(e['reason'] for e in extras[rid]['scheduler_blocked'])))
        hit=row['p_hbm_hit_tokens']; compute=row['prefill_scheduled_tokens']
        row['p_token_accounting_residual']=(row['input_tokens']-hit-row['p_store_restored_tokens']-compute
                                            if hit is not None and compute is not None else None)
    base['write_csv'](out/'requests.csv',rows)
    valid=[r for r in rows if r['phase']=='measured' and r['status']=='complete']
    subsets={'all_completed':valid,
             'successor_rounds':[r for r in valid if r['rounds_index']>0],
             'historical_retransmission':[r for r in valid if (r['rdma_same_session_history_bytes'] or 0)>0],
             'prefill_compute_at_most_2048':[r for r in valid if r['prefill_scheduled_tokens'] is not None
                                             and r['prefill_scheduled_tokens']<=2048]}
    fields=['client_admission_wait_ms','ready_to_first_token_ms','ready_to_completion_ms',
            'p_store_restored_tokens','prefill_scheduled_tokens','p_store_get_ms','p_store_get_bytes',
            'p_store_get_gbps','p_token_accounting_residual','ttft_ms','e2e_ms','rdma_api_exposed_ms',
            'rdma_exposed_ttft_ratio','rdma_exposed_e2e_ratio']
    summary['round4_subsets']={}
    for name,rs in subsets.items():
        group={'requests':len(rs),'metrics':{f:distribution([r.get(f) for r in rs]) for f in fields}}
        paired=[r for r in rs if r['rdma_api_exposed_ms'] is not None and r['ttft_ms'] and r['e2e_ms']]
        group['sum_rdma_exposed_over_sum_ttft']=(sum(r['rdma_api_exposed_ms'] for r in paired)/sum(r['ttft_ms'] for r in paired) if paired else None)
        group['sensitivity']={}
        for speed in (1.53,1.63,float('inf')):
            for history_only in (False,True):
                reductions=[r['rdma_api_exposed_ms']*
                            (min(1-1/speed,r['rdma_same_session_history_bytes']/r['rdma_bytes'])
                             if history_only and r['rdma_bytes'] else 0 if history_only else 1-1/speed)
                            for r in paired]
                label=f'{speed:g}x_'+('history_eligible_volume_bound' if history_only else 'all_payload')
                group['sensitivity'][label]={'n':len(paired),'saved_ms':distribution(reductions),
                    'fraction_of_mean_ttft':sum(reductions)/sum(r['ttft_ms'] for r in paired) if paired else None,
                    'fraction_of_mean_e2e':sum(reductions)/sum(r['e2e_ms'] for r in paired) if paired else None,
                    'fraction_of_mean_ready_to_first_token':sum(reductions)/sum(r['ready_to_first_token_ms'] for r in paired) if paired else None,
                    'fraction_of_mean_ready_to_completion':sum(reductions)/sum(r['ready_to_completion_ms'] for r in paired) if paired else None}
        summary['round4_subsets'][name]=group
    denominator=sum(r['input_tokens']-r['p_hbm_hit_tokens'] for r in valid if r['p_hbm_hit_tokens'] is not None)
    summary['store_restore_coverage_of_hbm_miss_tokens']=(sum(r['p_store_restored_tokens'] for r in valid)/denominator if denominator else None)
    store_eligible=[r for r in valid if r['p_hbm_hit_tokens'] is not None and r['input_tokens']-r['p_hbm_hit_tokens']>=128]
    summary['store_request_prefix_hit']={'eligible_requests_with_at_least_one_block_missing':len(store_eligible),
        'requests_with_nonzero_restore':sum(r['p_store_restored_tokens']>0 for r in store_eligible),
        'fraction':sum(r['p_store_restored_tokens']>0 for r in store_eligible)/len(store_eligible) if store_eligible else None}
    api=[]
    for e in sorted(store_events,key=lambda e:e['timestamp_monotonic_ns']):
        if e['event_type']!='store_api_complete':continue
        if not match.search(str(e['request_id'])):continue
        e=dict(e,request_id=match.search(e['request_id'])[1])
        api.append({k:e.get(k) for k in ('event_type','engine_id','request_id','timestamp_monotonic_ns',
                    'timestamp_wall_ns','kind','transfer_bytes','duration_ms','status')})
    summary['store_registration_events']=[{k:e.get(k) for k in ('engine_id','configured_bytes','contributes_memory')} for e in store_events if e['event_type']=='store_registered']
    planned=next(e for e in clients if e['event']=='planned')
    begin=next(e['wall_ns'] for e in clients if e['event']=='formal_started')
    end=next(e['wall_ns'] for e in clients if e['event']=='submission_stopped')
    offset=base['clock_offset'](a.root,'112') or 0
    metrics_path=a.root/'nodes-v2/112/store-metrics.jsonl'
    master=[];occupancy=[];capacities=[];counters=defaultdict(list);native_series=defaultdict(list)
    if metrics_path.exists():
        for sample in records(metrics_path):
            wall=sample['wall_ns']-offset
            if not begin<=wall<end:continue
            gauges={}
            for line in sample.get('metrics','').splitlines():
                parsed=re.fullmatch(r'([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^\n]*\})?\s+([-+0-9.eE]+)',line)
                if not parsed or parsed[2]:continue
                name,value=parsed[1],float(parsed[3]);gauges[name]=value
                native_series[name].append(value)
                master.append({'wall_ns':wall,'metric':name,'value':value})
                if 'evict' in name.lower():counters[name].append(value)
            capacity=gauges.get('master_total_capacity_bytes')
            allocated=gauges.get('master_allocated_bytes')
            if capacity is not None:capacities.append(capacity)
            if capacity and allocated is not None:occupancy.append(allocated/capacity)
    summary['shared_store_capacity_bytes']=distribution(capacities)
    summary['shared_store_occupancy_fraction']=distribution(occupancy)
    summary['master_eviction_counters_formal_delta']={k:vs[-1]-vs[0] for k,vs in counters.items() if vs}
    summary['master_native_counters_formal_delta']={k:vs[-1]-vs[0] for k,vs in native_series.items()
        if k in {'mem_cache_hit_bytes_total','master_batch_put_start_requests_total','master_batch_put_end_requests_total',
                 'master_batch_put_revoke_requests_total','master_batch_get_replica_list_requests_total',
                 'master_allocated_bytes','master_value_size_bytes_sum'} and vs}
    summary['hbm_capacity_blocks_by_engine']={k:sorted(vs) for k,vs in hbm_capacities.items()}
    summary['master_counter_interval_wall_ns']=[min(r['wall_ns'] for r in master),max(r['wall_ns'] for r in master)] if master else None
    link_rates={}
    for node,side in [('112','P'),('180','D')]:
        offset_node=base['clock_offset'](a.root,node) or 0
        series=defaultdict(list)
        for sample in records(a.root/f'nodes-v2/{node}/ports.jsonl'):
            for port in sample['ports']:
                counts=port.get('counters',{})
                if all(k in counts for k in ['mac_tx_total_oct_num','mac_rx_total_oct_num']):
                    stamp=(port['wall_start_ns']+port['wall_end_ns'])//2-offset_node
                    series[port['port']].append((stamp,counts))
        def interpolate(vs,stamp,key):
            i=bisect_right([v[0] for v in vs],stamp)-1
            if i<0 or i+1>=len(vs):return None
            left,right=vs[i],vs[i+1]
            return left[1][key]+(right[1][key]-left[1][key])*(stamp-left[0])/(right[0]-left[0])
        for direction,key in [('TX','mac_tx_total_oct_num'),('RX','mac_rx_total_oct_num')]:
            deltas=[]
            for vs in series.values():
                vs.sort();first=interpolate(vs,begin,key);last=interpolate(vs,end,key)
                if first is not None and last is not None and last>=first:deltas.append(last-first)
            rate=sum(deltas)*8/((end-begin)/1e9)/1e9 if len(deltas)==8 else None
            link_rates[f'{side}_{direction}']={'ports':len(deltas),'counter_interpolated_mean_gbps':rate,
                'fraction_of_eight_200gbps_ports':rate/1600 if rate is not None else None}
    summary['network_formal_counter_rates']=link_rates
    api_window=[e for e in store_events if e['event_type']=='store_api_complete'
                and begin<=e['timestamp_wall_ns']-offset<end]
    summary['store_api_formal_window']={}
    for kind in ['get','put']:
        es=[e for e in api_window if e['kind']==kind]
        summary['store_api_formal_window'][kind]={
            'calls':len(es),'requested_bytes':sum(e['transfer_bytes'] for e in es),
            'duration_ms':distribution([e['duration_ms'] for e in es]),
            'requested_payload_gbps':distribution([e['transfer_bytes']*8/1e6/e['duration_ms'] for e in es if e['duration_ms']>0]),
            'get_calls_with_negative_results':sum(any(c<0 for c in e.get('result_codes') or []) for e in es)}
    samples=[e for e in clients if e['event']=='client_sample' and begin<=e['wall_ns']<end]
    summary['formal_in_flight_requests']=distribution([e['in_flight'] for e in samples])
    summary['formal_in_flight_requests']['maximum']=max((e['in_flight'] for e in samples),default=None)
    changes=[]
    for rid,e in sent.items():
        if e['phase']=='measured':
            changes.extend([(e['monotonic_ns'],1,e['pair']),
                            (finished[rid]['monotonic_ns'],-1,e['pair'])])
    active=Counter();maxima=Counter();global_active=global_maximum=0
    for _,delta,pair in sorted(changes):
        active[pair]+=delta;global_active+=delta
        maxima[pair]=max(maxima[pair],active[pair]);global_maximum=max(global_maximum,global_active)
    summary['observed_admission_limits']={'global_maximum':global_maximum,'per_pair_maximum':dict(maxima)}
    cutoff=next(e['monotonic_ns'] for e in clients if e['event']=='submission_stopped')
    formal_mono=planned['formal_start_monotonic_ns']
    manifest=json.loads((a.root/'replay_manifest.json').read_text())
    starts={e['session_id']:e for e in clients if e['event']=='session_started' and e['monotonic_ns']<=cutoff}
    ended={e['session_id'] for e in clients if e['event']=='session_ended' and e['monotonic_ns']<=cutoff}
    censored=[]
    for sid,start_event in starts.items():
        if sid in ended:continue
        history=sorted((e for e in sent.values() if e['session_id']==sid and e['monotonic_ns']<=cutoff),key=lambda e:e['monotonic_ns'])
        previous=None
        if history:
            last=history[-1];result=finished[last['request_id']]
            if result['monotonic_ns']>cutoff or result['status']!='complete':continue
            index=last['rounds_index']+1;previous=result['monotonic_ns']
        else:index=0
        rounds=manifest['sessions'][sid]['rounds']
        if index>=len(rounds):continue
        gap=rounds[index]['wait_seconds'] if previous is not None else 0
        ready=max(formal_mono,previous+round(gap*1e9) if previous is not None else start_event['monotonic_ns'])
        if ready>cutoff:continue
        censored.append({'session_id':sid,'source_id':rounds[index]['request_id'],
            'pair':manifest['sessions'][sid]['pair'],'rounds_index':index,
            'previous_finished_monotonic_ns':previous,'tool_gap_seconds':gap,
            'ready_monotonic_ns':ready,'actual_sent_monotonic_ns':None,
            'cutoff_monotonic_ns':cutoff,'wait_lower_bound_ms':(cutoff-ready)/1e6,
            'status':'ready_unsent_at_cutoff'})
    base['write_csv'](out/'client_ready_at_cutoff.csv',censored)
    summary['client_ready_unsent_at_cutoff']={'requests':len(censored),
        'already_waited_ms_lower_bound':distribution([r['wait_lower_bound_ms'] for r in censored])}
    summary['formal_request_throughput_including_drain']=summary['formal_completed']/summary['elapsed_including_drain_s']
    base['write_csv'](out/'master_metrics.csv',master)
    base['write_csv'](out/'store_api.csv',api)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    (out/'history_positions.json').write_text(json.dumps(base['history_positions']))
    print('round4 analysis complete')


if __name__=='__main__':main()
