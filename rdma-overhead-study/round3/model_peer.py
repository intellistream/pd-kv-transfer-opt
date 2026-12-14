"""Copy pinned public weights between experiment nodes after source verification."""
import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import urllib.request


def sha(path,kind,size):
    h=hashlib.sha256() if kind=='sha256' else hashlib.sha1()
    if kind=='git-sha1':h.update(f'blob {size}\0'.encode())
    with path.open('rb') as f:
        while b:=f.read(8*2**20):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['serve','pull'])
    p.add_argument('root',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('hosts',type=Path)
    a=p.parse_args()
    meta=json.loads(a.manifest.read_text());hosts=json.loads(a.hosts.read_text())
    identity={'repo':meta['repo'],'revision':meta['revision']}
    marker=a.root/'.rdma-study-model-ready.json'
    if a.mode=='serve':
        if marker.exists() and json.loads(marker.read_text())!=identity:raise RuntimeError('source model identity differs')
        names={r['name']:r for r in meta['files']}
        class Handler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):
                if self.path[1:] not in names:
                    self.send_error(404);return
                spec=names[self.path[1:]];target=a.root/spec['name']
                if not target.exists() or target.stat().st_size!=spec['size']:
                    self.send_error(404);return
                if sha(target,spec['kind'],spec['size'])!=spec['digest']:
                    self.send_error(503);return
                super().do_GET()
            def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(a.root),**kwargs)
        http.server.ThreadingHTTPServer((hosts['decode_host'],38090),Handler).serve_forever()
    else:
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:cmd=(proc/'cmdline').read_bytes().split(b'\0')
            except OSError:continue
            if str(a.root).encode() in cmd and any(x.endswith(b'/recover_model.py') for x in cmd):
                children=subprocess.run(['ps','--ppid',proc.name,'-o','pid='],capture_output=True,text=True).stdout.split()
                for pid in children+[proc.name]:
                    try:os.kill(int(pid),signal.SIGTERM)
                    except ProcessLookupError:pass
        for spec in meta['files']:
            target=a.root/spec['name']
            if target.exists():
                if target.stat().st_size!=spec['size'] or sha(target,spec['kind'],spec['size'])!=spec['digest']:
                    raise RuntimeError('existing destination hash differs')
                continue
            url=f"http://{hosts['decode_host']}:38090/{spec['name']}"
            deadline=time.monotonic()+1800
            while True:
                try:response=urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=60);break
                except OSError:
                    if time.monotonic()>deadline:raise
                    time.sleep(3)
            temporary=a.root/(spec['name']+'.from-peer.partial')
            with response,temporary.open('wb') as stream:shutil.copyfileobj(response,stream,8*2**20)
            if temporary.stat().st_size!=spec['size'] or sha(temporary,spec['kind'],spec['size'])!=spec['digest']:
                raise RuntimeError('peer copy failed pinned digest verification')
            os.replace(temporary,target)
            print('verified peer file',spec['name'],flush=True)
        marker.write_text(json.dumps(identity)+'\n')
        print('peer recovery complete',flush=True)


if __name__=='__main__':main()
