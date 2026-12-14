"""Start this run once pinned model recovery has completed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['P','D'])
    p.add_argument('root',type=Path)
    p.add_argument('--services',type=Path,default=Path('/var/tmp/rdma-overhead-r3-20261214-r1/services'))
    p.add_argument('--wait-stop',type=Path)
    a=p.parse_args()
    if a.wait_stop:
        deadline=time.monotonic()+180
        while not a.wait_stop.exists():
            if time.monotonic()>deadline:raise TimeoutError('previous services did not stop')
            time.sleep(2)
    marker=Path('/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B/.rdma-study-model-ready.json')
    deadline=time.monotonic()+3600
    while not marker.exists():
        if time.monotonic()>deadline:raise TimeoutError('model recovery deadline')
        time.sleep(5)
    if json.loads(marker.read_text())!={'repo':'Qwen/Qwen3-8B','revision':'b968826d9c46dd6066d109eabc6255188de91218'}:
        raise RuntimeError('model identity differs')
    env=os.environ.copy()
    archived=Path('/root/pd-kv-transfer/runs/rdma-overhead-agentperf-20261211-r1/code/environment.json')
    env.update({k:v for k,v in json.loads(archived.read_text()).items() if isinstance(v,str)})
    env['RDMA_ROUND3_OBSERVATIONS']='0'
    python='/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic/bin/python'
    services=a.services
    subprocess.run([python,str(a.root/'code/start_node.py'),a.role,str(a.root/'launch.private.json'),
                    str(archived),str(services),str(a.root/'code'),
                    '--hosts',str(a.root/'hosts.private.json')],env=env,check=True)
    (a.root/'launch.exit').write_text('0\n')
    print('four services launched',a.role,flush=True)


if __name__=='__main__':main()
