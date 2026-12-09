#!/usr/bin/env bash
set -eu
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1

section() { printf '\n### %s\n' "$1"; }

section identity
hostname
date -u +%FT%TZ
uname -srmo
grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release
df -hT / /root /models
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
for f in /.dockerenv /run/.containerenv; do [ ! -e "$f" ] || printf 'container_marker=%s\n' "$f"; done
awk -F: '/devices|cpu,cpuacct/{print "cgroup_type=" $2}' /proc/self/cgroup

section allocation
for node in /dev/davinci[0-9]*; do
    if [ -c "$node" ]; then ls -ld -- "$node"; fi
done
if [ -r /sys/fs/cgroup/devices/devices.list ]; then
    awk '$1=="c" && $2 ~ /^(511|231|234|509|510):/' /sys/fs/cgroup/devices/devices.list
fi
npu-smi info -m
npu-smi info
npu-smi info -t topo
for node in /dev/davinci[0-9]*; do
    [ -c "$node" ] || continue
    card="${node#/dev/davinci}"
    printf '### RoCE and firmware physical card %s\n' "$card"
    hccn_tool -i "$card" -ip -g
    hccn_tool -i "$card" -link -g
    npu-smi info -t board -i "$card" -c 0 | grep -E 'Firmware Version|PCIe Bus Info' || true
done

section runtime_candidates
for name in python3 python python3.12 pip uv curl wget docker podman nerdctl ctr msprof skopeo; do
    command -v "$name" || true
done
for item in /usr/local/Ascend /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann-9.1.0 /usr/local/python3.12.13/bin/python /root/.local/bin/python3.12 /var/run/docker.sock /run/containerd/containerd.sock; do
    if [ -e "$item" ]; then printf 'present=%s\n' "$item"; else printf 'absent=%s\n' "$item"; fi
done
grep -E '^(Version|Innerversion|ascendhal_version)=' /usr/local/Ascend/driver/version.info || true
for base in /opt /usr/local/Ascend /data/shared_upload /data/users/myc /root/.pdkv-replay /data/.myc-runtime-1129-staging; do
    [ -d "$base" ] || continue
    find "$base" -maxdepth 4 \( -name .git -o -name runs -o -name node_modules \) -prune -o \( -name pyvenv.cfg -o -name "*cann*.run" -o -name "*mooncake*.whl" -o -name "*vllm*.whl" -o -name '*r11*requirements*' -o -name 'msprof' -o -name 'ascend-toolkit' -o -name 'apptainer' -o -name '*runtime*manifest*' \) -print 2>/dev/null | head -80
done

section python_and_model
python3 - <<'PY'
import collections
import hashlib
import importlib.metadata
import importlib.util
import json
import pathlib
import re
import struct
import sys

print('python', sys.executable, sys.version.split()[0], sys.prefix)
for name in ('torch', 'torch_npu', 'transformers', 'tokenizers', 'vllm', 'vllm_ascend', 'mooncake'):
    spec = importlib.util.find_spec(name)
    print('package', name, spec.origin if spec else None)

path = pathlib.Path('/models/Qwen2.5-14B-Instruct')
config = json.loads((path / 'config.json').read_bytes())
fields = ('architectures', 'model_type', 'torch_dtype', 'dtype', 'num_hidden_layers', 'num_attention_heads',
          'num_key_value_heads', 'head_dim', 'hidden_size', 'max_position_embeddings', 'quantization_config', 'rope_scaling')
print('model_config', json.dumps({k: config.get(k) for k in fields}, sort_keys=True))
print('effective_head_dim', config.get('head_dim', config['hidden_size'] // config['num_attention_heads']))
for file in sorted(path.iterdir()):
    if file.is_file() and re.search(r'(?:\.json|\.jinja|\.txt)$', file.name):
        print('metadata_file', file.name, file.stat().st_size, hashlib.sha256(file.read_bytes()).hexdigest())

idx = json.loads((path / 'model.safetensors.index.json').read_text())
files = collections.defaultdict(set)
for key, fname in idx['weight_map'].items():
    files[fname].add(key)
payload = collections.Counter()
headers = hashlib.sha256()
size_sum = 0
for fname, expected in sorted(files.items()):
    shard = path / fname
    size = shard.stat().st_size
    size_sum += size
    with shard.open('rb') as f:
        head_len = struct.unpack('<Q', f.read(8))[0]
        if not 0 < head_len <= min(size - 8, 25_000_000):
            raise ValueError(f'{shard.name}: invalid header length')
        raw = f.read(head_len)
    headers.update(fname.encode() + b'\0' + str(size).encode() + b'\0' + raw)
    tensors = {k: v for k, v in json.loads(raw).items() if k != '__metadata__'}
    if tensors.keys() != expected:
        raise ValueError(f'{shard.name}: mismatch between index and header')
    offsets = sorted((t['data_offsets'], t['dtype']) for t in tensors.values())
    end = 0
    for (start, stop), dtype in offsets:
        if start != end or stop < start:
            raise ValueError(f'{shard.name}: invalid tensor offsets')
        payload[dtype] += stop - start
        end = stop
    if 8 + head_len + end != size:
        raise ValueError(f'{shard.name}: size mismatch')
    print('weight_shard', fname, size, hashlib.sha256(raw).hexdigest())
print('model_components', json.dumps(dict(shards=len(files), tensor_count=len(idx['weight_map']), size=size_sum,
                                          tensor_payload=payload, headers_sha256=headers.hexdigest()), sort_keys=True))
print('checkpoint_path', path.resolve())

portset = {8000, 8001, 8100, 8101, 8200, 8201, 20000, 20001, 21000, 21001, 22000, 22001, 23000, 23001}
for name in ('tcp', 'tcp6', 'udp', 'udp6'):
    netfile = pathlib.Path('/proc/net') / name
    if netfile.is_file():
        for line in netfile.read_text().splitlines()[1:]:
            cols = line.split()
            port = int(cols[1].rsplit(':', 1)[1], 16)
            if port in portset and (name.startswith('udp') or cols[3] == '0A'):
                print('reserved_port_in_use', name, port)
PY
printf '\nEXP2_PREFLIGHT_END\n'
