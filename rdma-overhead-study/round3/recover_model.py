"""Recover pinned weights through verified HTTP ranges on the model volume."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess


def digest(path, spec):
    h=hashlib.sha256() if spec['kind']=='sha256' else hashlib.sha1()
    if spec['kind']=='git-sha1':h.update(f"blob {spec['size']}\0".encode())
    with path.open('rb') as f:
        while data:=f.read(8*2**20):h.update(data)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    meta=json.loads(a.manifest.read_text())
    a.destination.mkdir(parents=True,exist_ok=True)
    # Stop only the earlier recovery worker for this exact destination.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:cmd=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError):continue
        if str(a.destination).encode() in cmd and any(x.endswith(b'/download_model.py') for x in cmd):
            children=subprocess.check_output(['ps','--ppid',proc.name,'-o','pid='],text=True).split()
            for pid in children:
                try:os.kill(int(pid),signal.SIGTERM)
                except ProcessLookupError:pass
            try:os.kill(int(proc.name),signal.SIGTERM)
            except ProcessLookupError:pass
    chunk=32*2**20
    for spec in meta['files']:
        dst=a.destination/spec['name']
        if dst.exists():
            if dst.stat().st_size!=spec['size'] or digest(dst,spec)!=spec['digest']:
                raise RuntimeError('existing model file hash differs')
            print('verified existing',dst.name,flush=True)
            continue
        if shutil.disk_usage(a.destination).free<spec['size']+22*2**30:
            raise RuntimeError('insufficient disk headroom for weight recovery')
        parts=a.destination/(spec['name']+'.ranges')
        parts.mkdir(exist_ok=True)
        def get(start):
            count=min(chunk,spec['size']-start)
            out=parts/str(start)
            if out.exists() and out.stat().st_size==count:return out
            # The pinned full-file digest remains authoritative across mirrors.
            url=f"https://modelscope.cn/models/{meta['repo']}/resolve/master/{spec['name']}"
            subprocess.run(['curl','--fail','--location','--silent','--show-error',
                            '--retry','8','--retry-delay','5','--connect-timeout','20','--max-time','120',
                            '--range',f'{start}-{start+count-1}','--output',str(out),url],check=True)
            if out.stat().st_size!=count:raise RuntimeError('HTTP range length differs')
            return out
        offsets=list(range(0,spec['size'],chunk))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            paths=list(pool.map(get,offsets))
        assembled=a.destination/(spec['name']+'.assembled')
        with assembled.open('wb') as f:
            for part in paths:
                with part.open('rb') as src:shutil.copyfileobj(src,f,8*2**20)
        if assembled.stat().st_size!=spec['size'] or digest(assembled,spec)!=spec['digest']:
            raise RuntimeError('assembled model file failed its pinned hash check')
        os.replace(assembled,dst)
        for part in paths:part.unlink()
        parts.rmdir()
        print('verified',dst.name,spec['size'],flush=True)
    identity={'repo':meta['repo'],'revision':meta['revision']}
    (a.destination/'.rdma-study-model-ready.json').write_text(json.dumps(identity)+'\n')
    print('model revision verified',flush=True)


if __name__=='__main__':main()
