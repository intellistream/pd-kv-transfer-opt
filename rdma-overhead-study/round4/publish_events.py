"""Reuse the existing field whitelist for round-four public measurements."""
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

    text=text.replace("                            event = json.loads(line)", """                            if not any(k in line for k in ('"event_type":"store_', 'transfer_api_', 'transfer_queue_enter', 'remote_kv_start', 'decode_kv_ready', 'block_lookup', 'prefill_forward_device_span', 'proxy_first_token_forwarded', 'prefill_response_received', 'prefill_request_send', 'decode_request_send', 'queue_enter', 'scheduler_blocked', 'pool_sample', 'pool_delta', 'kv_metadata_ready')):
                                continue
                            event = json.loads(line)""")
    anchor='                            item["engine_id"] = engine\n'
    if text.count(anchor)!=1:raise RuntimeError('unexpected base event exporter')
    text=text.replace(anchor,
        '                            if kind in ("store_api_start", "store_api_complete"):\n'
        '                                item["store_key_count"] = len(event.get("key_sha256") or [])\n'
        '                                item["call_id"] = hashlib.sha256((engine+":"+str(event.get("call_id"))).encode()).hexdigest()[:24]\n'
        +anchor)
    module={'__name__':'round4_event_export','__file__':str(a.base_code/'publish_events.py')}
    exec(compile(text,module['__file__'],'exec'),module)
    module['REQUEST']=re.compile(r'(rdma-overhead-r4-B3-pair[0-7]-\d+-(?:warmup|measured)-\d+)')
    module['KINDS'].update({'store_lookup','store_api_start','store_api_complete',
                            'store_registered','store_put_drain','scheduler_blocked'})
    module['FIELDS'].update({'store_restore_tokens','hbm_hit_tokens','input_tokens',
        'queue_wait_ms','configured_bytes','contributes_memory','kind','result_codes',
        'reason','required_prompt_blocks','running_requests','waiting_requests',
        'reserved_blocks','new_tokens','external_tokens','input_budget','limit'})
    sys.argv=[sys.argv[0],str(a.root),str(a.output)]
    module['main']()


if __name__=='__main__':main()
