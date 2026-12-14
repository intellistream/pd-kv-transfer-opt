"""Archive actual engine arguments and selected communication settings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['P','D'])
    p.add_argument('root',type=Path)
    a=p.parse_args()
    engines=[]
    for i in range(4):
        d=a.root/f'{a.role}{i}';pid=int((d/'service.pid').read_text())
        raw=(Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0')
        env=dict(x.decode().split('=',1) for x in raw if b'=' in x)
        engines.append({'engine_id':d.name,'pid':pid,'launch':json.loads((d/'launch.json').read_text()),
                        'communication_environment':{k:env.get(k) for k in ['HCCL_INTRA_ROCE_ENABLE',
                            'ASCEND_ENABLE_USE_FABRIC_MEM','ASCEND_RT_VISIBLE_DEVICES',
                            'MOONCAKE_GLOBAL_SEGMENT_SIZE','MOONCAKE_MASTER']}})
    layout={'id':'p-only-shared-512gib-tp1/v1','workers':{'P':4,'D':0},
            'segment_bytes':128*2**30,'capacity_bytes':{'P':512*2**30,'D':0}}
    data={'role':a.role,'wall_ns':time.time_ns(),'layout':layout,'engines':engines,
          'store_config':json.loads((a.root/'store.json').read_text()) if (a.root/'store.json').exists() else None,
          'npu_mapping':(a.root/'npu-mapping.txt').read_text(),
          'port_settings_before':json.loads((a.root/'shaper-before.json').read_text())}
    code=Path(__file__).parent
    data['overlay_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                           for f in [code/'sitecustomize.py',code/'observations.py',code/'start_node.py']}
    (a.root/'state.json').write_text(json.dumps(data,indent=2)+'\n')
    with (a.root/f'{a.role}0/trace/deployment-snapshot.jsonl').open('x') as out:
        out.write(json.dumps({'event_type':'deployment_snapshot','payload':data})+'\n')
    print('actual deployment snapshot archived',a.role)


if __name__=='__main__':main()
