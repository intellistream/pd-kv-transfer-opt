"""Reuse the existing field whitelist for round-three public measurements."""
import argparse
from pathlib import Path
import re
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--base-code',type=Path,required=True)
    a=p.parse_args()
    text=(a.base_code/'publish_events.py').read_text().replace('"nodes-r2"','"nodes-v2"')
    text=text.replace('range(8)','range(4)')
    anchor='                            item["engine_id"] = engine\n'
    if text.count(anchor)!=1:raise RuntimeError('unexpected base event exporter')
    text=text.replace(anchor,
        '                            if kind in ("store_api_start", "store_api_complete"):\n'
        '                                item["store_key_count"] = len(event.get("key_sha256") or [])\n'
        '                                item["call_id"] = hashlib.sha256((engine+":"+str(event.get("call_id"))).encode()).hexdigest()[:24]\n'
        +anchor)
    module={'__name__':'round3_event_export','__file__':str(a.base_code/'publish_events.py')}
    exec(compile(text,module['__file__'],'exec'),module)
    module['REQUEST']=re.compile(r'(rdma-overhead-r3-20261214-B3-pair[0-3]-\d+-42-(?:warmup|measured)-\d+)')
    module['KINDS'].update({'store_lookup','store_api_start','store_api_complete',
                            'store_registered','scheduler_blocked'})
    module['FIELDS'].update({'store_restore_tokens','hbm_hit_tokens','input_tokens',
        'configured_bytes','contributes_memory','kind','result_codes',
        'reason','required_prompt_blocks','running_requests','waiting_requests',
        'reserved_blocks','new_tokens','external_tokens','input_budget','limit'})
    sys.argv=[sys.argv[0],str(a.root),str(a.output)]
    module['main']()


if __name__=='__main__':main()
