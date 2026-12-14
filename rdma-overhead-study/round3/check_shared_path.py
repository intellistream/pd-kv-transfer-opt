"""One small cross-instance Store and P-to-D correctness check before warmup."""
import argparse
import asyncio
import json
from pathlib import Path
import time

import httpx


async def main():
    p=argparse.ArgumentParser()
    p.add_argument('hosts',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    h=json.loads(a.hosts.read_text());results=[]
    prompt=[1200+i%37 for i in range(2048)]
    async with httpx.AsyncClient(trust_env=False,timeout=120) as client:
        deadline=time.monotonic()+600
        urls=[f'http://{host}:{port+i}/health'
              for host,port in [(h['prefill_host'],8100),(h['decode_host'],8200)] for i in range(4)]
        async def ready(url):
            try:return (await client.get(url,timeout=1)).status_code==200
            except httpx.HTTPError:return False
        while not all(await asyncio.gather(*(ready(u) for u in urls))):
            if time.monotonic()>deadline:raise TimeoutError('eight engine readiness deadline')
            await asyncio.sleep(2)
        for rank in (0,1):
            ident=f'round3-correctness-pair{rank}-2048-42-check-{rank}'
            data={'model':'/var/tmp/rdma-overhead-agentperf-20261211-r1/Qwen3-8B',
                  'prompt':prompt,'max_tokens':2,'min_tokens':2,'ignore_eos':True,
                  'temperature':0,'stream':True,'stream_options':{'include_usage':True},
                  'return_token_ids':True}
            start=time.monotonic_ns();tokens=[];done=False
            async with client.stream('POST',f"http://{h['prefill_host']}:{8000+rank}/v1/completions",
                                     json=data,headers={'X-Request-Id':ident}) as response:
                response.raise_for_status()
                if response.headers.get('X-Request-Id')!=ident:raise RuntimeError('proxy request identity differs')
                async for line in response.aiter_lines():
                    if not line.startswith('data:'):continue
                    text=line[5:].strip()
                    if text=='[DONE]':done=True;break
                    event=json.loads(text)
                    if event.get('error'):raise RuntimeError('inference returned an error')
                    for choice in event.get('choices',[]):tokens.extend(choice.get('token_ids') or [])
            if len(tokens)!=2 or not done:raise RuntimeError('correctness response is incomplete')
            results.append({'pair':rank,'request_id':ident,'output_tokens':len(tokens),
                            'duration_ms':(time.monotonic_ns()-start)/1e6})
            if rank==0:await asyncio.sleep(2)
    with a.output.open('x') as f:json.dump(results,f,indent=2)
    print('cross-instance requests completed; verify Store GET events before formal replay')


if __name__=='__main__':asyncio.run(main())
