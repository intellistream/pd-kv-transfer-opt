"""Start four isolated TP1 engines and a P-host Mooncake Store Master."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess


def start(argv, env, directory, filename='serve'):
    with (directory/f'{filename}.log').open('xb') as stream:
        process=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,
                                  stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    (directory/f'{filename}.pid').write_text(str(process.pid)+'\n')
    return process


def main():
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['P','D'])
    p.add_argument('launch',type=Path)
    p.add_argument('environment',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('code',type=Path)
    p.add_argument('--hosts',type=Path,required=True)
    a=p.parse_args()
    hosts=json.loads(a.hosts.read_text())
    key='prefill' if a.role=='P' else 'decode'
    if socket.gethostname()!=hosts[key+'_hostname']:raise RuntimeError('unexpected experiment host')
    smi=subprocess.check_output(['npu-smi','info'],text=True)
    mapping=subprocess.check_output(['npu-smi','info','-m'],text=True)
    cards=[(int(x),int(y)) for x,y in re.findall(r'^\s*(\d+)\s+0\s+(\d+)\s+Ascend 910B2\s*$',mapping,re.M)]
    if len(cards)!=4 or sorted(logic for _,logic in cards)!=list(range(4)):
        raise RuntimeError('expected four assigned 910B2 cards with logical IDs 0..3')
    for physical,_ in cards:
        if f'No running processes found in NPU {physical} ' not in smi:
            raise RuntimeError('assigned NPU is occupied')
    a.root.mkdir(parents=True,exist_ok=False)
    (a.root/'npu-before.txt').write_text(smi)
    (a.root/'npu-mapping.txt').write_text(mapping)
    ports={}
    for physical,_ in cards:
        text=subprocess.check_output(['npc-hccn-shaper','get','-i',str(physical)],text=True).strip()
        values=re.fullmatch(r'bw_limit\[(\d+) Mbps\], bw_max\[(\d+) Mbps\], bw_cur\[(\d+) Mbps\]',text)
        if not values or set(values.groups())!={'200000'}:raise RuntimeError('physical port is limited or unknown')
        ports[str(physical)]=text
    (a.root/'shaper-before.json').write_text(json.dumps(ports,indent=2))
    base=os.environ.copy()
    base.update({k:v for k,v in json.loads(a.environment.read_text()).items() if isinstance(v,str)})
    for k in tuple(base):
        if k.startswith(('DUAL_PATH_','EXP2C2_','EXP2C3_')) or k in ('ASCEND_RT_VISIBLE_DEVICES','ASCEND_VISIBLE_DEVICES'):
            base.pop(k)
    packages='/var/tmp/exp2-c-20261209-r1/packages'
    inherited=[p for p in base.get('PYTHONPATH','').split(':') if p and '/dev/shm/' not in p]
    base.update(PYTHONPATH=':'.join([str(a.code.resolve()),packages,*inherited]),
                PYTHONDONTWRITEBYTECODE='1',VLLM_HOST_IP=hosts[key+'_host'],
                RDMA_ROUND3_OBSERVATIONS='1',VLLM_SERVER_DEV_MODE='1')
    if a.role=='P':
        limit=Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')
        usage=Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')
        if int(limit.read_text())-int(usage.read_text())<576*2**30:
            raise RuntimeError('insufficient cgroup headroom for 512 GiB plus services')
        store={'metadata_server':'P2PHANDSHAKE','protocol':'ascend','device_name':'',
               'master_server_address':f"{hosts['prefill_host']}:41861",
               'global_segment_size':128*2**30,'local_buffer_size':32*2**20,
               'preferred_segment':True,'prefer_alloc_in_same_node':True}
        (a.root/'store.json').write_text(json.dumps(store,indent=2))
        base.update(MOONCAKE_CONFIG_PATH=str(a.root/'store.json'),
                    MOONCAKE_MASTER=store['master_server_address'],
                    MOONCAKE_GLOBAL_SEGMENT_SIZE=str(128*2**30),ASCEND_ENABLE_USE_FABRIC_MEM='0',
                    HCCL_INTRA_ROCE_ENABLE='1')
        master='/var/tmp/exp2-state-turnover-20261208/runtime/venv-abi-diagnostic/bin/mooncake_master'
        start([master,f"--rpc_address={hosts['prefill_host']}",'--rpc_port=41861',
               '--metrics_port=41862','--enable_metric_reporting=true',
               '--default_kv_lease_ttl=11000','--logtostderr=true'],base,a.root,'master')
    plan=json.loads(a.launch.read_text())
    digest=hashlib.sha256(a.launch.read_bytes()).hexdigest()
    for physical,logic in sorted(cards,key=lambda x:x[1]):
        name=f'{a.role}{logic}'
        d=a.root/name
        d.mkdir()
        for sub in ('trace','ascend','vllm-cache','tmp','triton-cache'):(d/sub).mkdir()
        env=base.copy()
        env.update(ASCEND_RT_VISIBLE_DEVICES=str(logic),EXP2_TRACE_DIR=str(d/'trace'),
                   EXP2_TRACE_INSTANCE=name,EXP2_TRACE_ROLE='prefill' if a.role=='P' else 'decode',
                   EXP2_TRACE_CONFIG_HASH=digest,EXP2_TRACE_DEVICE_FORWARD='1',
                   EXP2_TRACE_PHYSICAL_DEVICES=json.dumps({'0':physical}),
                   VLLM_CACHE_ROOT=str(d/'vllm-cache'),TMPDIR=str(d/'tmp'),
                   TRITON_CACHE_DIR=str(d/'triton-cache'),ASCEND_PROCESS_LOG_PATH=str(d/'ascend'))
        (d/'launch.json').write_text(json.dumps(plan[name],indent=2))
        process=start(plan[name]['argv'],env,d)
        (d/'service.pid').write_text(str(process.pid)+'\n')
        print(name,'started',flush=True)


if __name__=='__main__':main()
