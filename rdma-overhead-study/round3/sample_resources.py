"""Sample assigned physical ports and P-host Store metrics without mutation."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--store-url')
    a=p.parse_args()
    mapping=(a.root/'npu-mapping.txt').read_text()
    ports=[int(x) for x in re.findall(r'^\s*(\d+)\s+0\s+\d+\s+Ascend 910B2\s*$',mapping,re.M)]
    counters={'mac_tx_total_oct_num','mac_rx_total_oct_num','mac_rx_pfc_pkt_num',
              'mac_tx_pfc_pkt_num','roce_tx_cnp_pkt_num','roce_new_pkt_rty_num'}
    with (a.root/'ports.jsonl').open('x',buffering=1) as out, \
         (a.root/'store-metrics.jsonl').open('x',buffering=1) as store:
        while not (a.root/'stop-ports').exists():
            tick=time.monotonic()
            rows=[]
            for port in ports:
                before=time.time_ns()
                try:
                    r=subprocess.run(['hccn_tool','-i',str(port),'-stat','-g'],
                                     capture_output=True,text=True,timeout=8)
                    values={k:int(v) for k,v in re.findall(r'^\s*([a-z][a-z0-9_]*):\s*(\d+)\s*$',r.stdout,re.M)
                            if k in counters}
                    rows.append({'port':port,'wall_start_ns':before,'wall_end_ns':time.time_ns(),
                                 'returncode':r.returncode,'counters':values})
                except subprocess.TimeoutExpired:
                    rows.append({'port':port,'wall_start_ns':before,'error':'timeout'})
            out.write(json.dumps({'wall_ns':time.time_ns(),'ports':rows})+'\n')
            if a.store_url:
                try:
                    with urllib.request.urlopen(a.store_url,timeout=1) as response:
                        metrics=response.read().decode()
                    record={'wall_ns':time.time_ns(),'metrics':metrics}
                except Exception as error:
                    record={'wall_ns':time.time_ns(),'error':str(error)}
                store.write(json.dumps(record)+'\n')
            time.sleep(max(0,2-(time.monotonic()-tick)))


if __name__=='__main__':main()
