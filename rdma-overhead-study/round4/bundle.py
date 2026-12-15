"""Build a public measurement bundle without raw prompts, network endpoints or KV identities."""
import sys,csv,json,gzip,tarfile,hashlib,shutil
from pathlib import Path
root=Path(sys.argv[1])
out=root/sys.argv[2]
public=root/'public'
public.mkdir(exist_ok=True)
for name in ('requests.csv','summary.json','network.csv','network_ports.csv','port_stats.csv','segments.csv',
             'client_ready_at_cutoff.csv','store_calls.csv','cache_samples.csv','store_api.csv'):
    shutil.copyfile(out/name,public/name)
shutil.copyfile(root/'source_hashes.json',public/'source_hashes.json')
for mode in ('check','warmup'):
    e=json.loads((root/(mode+'_store_verification.json')).read_text())
    summary=dict(requests=len(e['initial_request_ids']),checked_device_inputs=sum(x['input_tokens_checked'] for x in e['device_checks']),
                 mismatches=sum(x['input_token_mismatches'] for x in e['device_checks']),
                 visible_blocks=sum(map(len,e['objects'].values())),registered=e['registered'],
                 no_new_blocks=len(e['d_store_put_no_full_block']),read_back_blocks=sum(x[1] for x in e['reads']))
    (public/(mode+'.json')).write_text(json.dumps(summary,indent=2))
with gzip.open(public/'client.jsonl.gz','wt') as target:
    for line in (root/'B3/client.jsonl').open():
        e=json.loads(line)
        if e['event']=='engine_sample':continue
        for key in ('target_ids_sha256','reason','usage','path'):e.pop(key,None)
        target.write(json.dumps(e,separators=(',',':'))+'\n')
for p in public.glob('*.csv'):
    if p.stat().st_size>4*1024**2:
        with p.open('rb') as f,gzip.open(str(p)+'.gz','wb') as z:shutil.copyfileobj(f,z)
        if p.name not in ('requests.csv','network.csv','network_ports.csv'):p.unlink()
with tarfile.open(root/'public.tgz','w:gz') as tar:
    tar.add(public,arcname='results')
print((root/'public.tgz').stat().st_size)
