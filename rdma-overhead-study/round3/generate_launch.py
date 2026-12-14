"""Reuse round-two TP1 engine parameters with a shared P-only Store."""
import argparse
import copy
import json
from pathlib import Path


def build(previous):
    result = {}
    for role in ('P', 'D'):
        for rank in range(4):
            name = f'{role}{rank}'
            plan = copy.deepcopy(previous[name])
            argv = plan['argv']
            index = argv.index('--kv-transfer-config') + 1
            transfer = json.loads(argv[index])
            if role == 'P':
                children = transfer['kv_connector_extra_config']['connectors']
                moon, = [c for c in children if c['kv_connector'] == 'MooncakeConnectorV1']
                pool = {'kv_connector':'AscendStoreConnector', 'kv_role':'kv_producer',
                        'kv_connector_extra_config': {'backend':'mooncake',
                           'lookup_rpc_port':str(8100+rank), 'load_async':False}}
                transfer['kv_connector_extra_config']['connectors'] = [pool, moon]
                transfer['kv_load_failure_policy'] = 'fail'
            elif transfer['kv_connector'] != 'MooncakeConnectorV1':
                raise ValueError('D must have only the native P-to-D connector')
            argv[index] = json.dumps(transfer)
            plan.update(dram_bytes_per_rank=(128*2**30 if role=='P' else 0),
                        cache_mechanism=('shared_store' if role=='P' else 'hbm_only'))
            result[name] = plan
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('previous',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    with a.output.open('x') as f:json.dump(build(json.loads(a.previous.read_text())),f,indent=2)


if __name__=='__main__':main()
