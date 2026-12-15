"""Cross-check the append-only CPU mirror with the final server inventory."""
import hashlib,json,sys
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]=="source":
        from trace_mirror import files
        print(json.dumps({str(p.relative_to(root)):digest(p) for p in files(root)},sort_keys=True))
    else:
        hashes={}
        for node in ('112','180'):
            entries=json.loads((root/f"{node}-evidence.json").read_text())
            base=root/'nodes-v2'/node
            for key,value in entries.items():
                p=base/key
                if digest(p)!=value:raise RuntimeError(str(p))
                hashes[str(p.relative_to(root))]=value
            shutdown=json.loads((base/'shutdown.json').read_text())
            assert len(shutdown['idle_devices'])==8
            print(node,len(entries),"verified")
        for key in ['B3/client.jsonl','prompt_ids.jsonl.zst','teacher_forcing_ids.jsonl.zst',
                    'replay_manifest.json','teacher_forcing_manifest.json','warmup_store_verification.json',
                    'check_store_verification.json','teacher_forcing_alignment_summary_enabled.json',
                    'teacher_forcing_alignment_summary_disabled.json']:
            hashes[key]=digest(root/key)
        for p in root.glob("clock-*.jsonl"):hashes[p.name]=digest(p)
        (root/"source_hashes.json").write_text(json.dumps(hashes,indent=2,sort_keys=True))
