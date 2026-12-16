"""Materialize a scoped runtime from frozen round4, leaving that archive untouched."""
from pathlib import Path
import sys, tarfile

here = Path(__file__).resolve().parent
out = Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
for src in (here.parent/"round4").glob("*.py"):
    s = src.read_text(encoding="utf8")
    if src.stem in ("start_node","generate_launch","start_proxies","sample_resources","run_teacher_forced_replay"):
        s = s.replace("range(8)", "range(4)").replace("!= 8 ", "!= 4 ").replace("!= 8:", "!= 4:")
        s = s.replace("576 ", "320 ").replace("eight ", "four ").replace("0..7","0..3")
    if src.stem == "generate_launch":
        s = s.replace("8008","8004").replace("8108","8104").replace("8208","8204").replace("!= 24","!= 12")
        s = s.replace("8 * SEGMENT_BYTES","4 * SEGMENT_BYTES").replace("16 * SEGMENT_BYTES","8 * SEGMENT_BYTES")
    if src.stem == "verify_store":
        s = s.replace("==80","==40").replace("==16","==8").replace('assert eng.startswith("P")','if eng.startswith("D"):continue')
    if src.stem == "verify_turns":
        s = s.replace(":8000/v1",":{8000+i}/v1").replace("B3-pair0-","B3-pair{i}-")
    if src.stem == "run_teacher_forced_replay":
        s = s.replace("!= 80","!= 40").replace("80 independent","40 independent").replace("limit=24","limit=12").replace('"global": 24','"global": 12')
    if src.stem == "sitecustomize":
        s += """
MOON='vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector'
TARGETS.add(MOON)
previous_patch=patch
def patch(name,source):
    if name==MOON:
        anchor='local_full_block_ids = blocks.get_block_ids() if num_external_tokens > 0 else tuple()'
        source=once(source,anchor,anchor+'; from dual_load import capture; capture(request, local_full_block_ids)')
        return once(source,'self._transfer_kv_cache_all_groups(req_meta)',
                    "from dual_load import transfer; transfer(self, req_meta)")
    result=previous_patch(name,source)
    if name.endswith('pool_worker'):
        result+='\\nfrom dual_load import register\\nregister(KVPoolWorker)\\n'
    return result
"""
    if src.stem == "apply_teacher_forcing_patch":
        old = r'"            sampler_output = self._sample(logits, spec_decode_metadata)\n"'
        assert s.count(old)==2
        s=s.replace(old,r'"            from dual_load import check_logits\n            check_logits(self, logits)\n" ' + old)
    compile(s,src.name,"exec")
    (out/src.name).write_text(s,encoding="utf8",newline="\n")
for f in here.glob("*"):
    if f.suffix in (".py",".sh") and f.name!="build.py":
        (out/f.name).write_text(f.read_text(encoding="utf8"),encoding="utf8",newline="\n")
with tarfile.open(out.with_suffix(".tgz"),"w:gz") as t:
    for f in out.glob("*.*"):
        t.add(f,arcname=f.name)
