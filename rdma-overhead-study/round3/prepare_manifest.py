"""Select 40 existing independent sessions and reuse the frozen token archive."""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def build(source):
    manifest = copy.deepcopy(source)
    candidates = [sid for pair in source['runs']['B3'].values()
                  for sid in pair['initial_sessions']]
    # Retain the previous selection order, selecting half of each old pair.
    selected = []
    for pair in source['runs']['B3'].values():
        selected.extend(pair['initial_sessions'][:5])
    if len(selected) != 40 or len(set(selected)) != 40:
        raise ValueError('expected 40 unique initial sessions')
    peak = lambda sid: source['sessions'][sid]['peak_resident_blocks']
    pairs = {f'pair{i}': [] for i in range(4)}
    for sid in sorted(selected, key=peak, reverse=True):
        pair = min((p for p in pairs if len(pairs[p]) < 10),
                   key=lambda p: (sum(peak(x) for x in pairs[p]), p))
        pairs[pair].append(sid)
    initial_set = set(selected)
    reserves = {p: [] for p in pairs}
    for sid in source['sessions']:
        if sid in initial_set:
            continue
        pair = min(reserves, key=lambda p: (len(reserves[p]), p))
        reserves[pair].append(sid)
    for pair in pairs:
        for sid in pairs[pair] + reserves[pair]:
            manifest['sessions'][sid]['pair'] = pair
    manifest['runs'] = {'B3': {p: {'initial_sessions': ids} for p, ids in pairs.items()}}
    manifest['reserve_sessions'] = reserves
    manifest['workload'].update(initial_sessions=40, reserve_sessions=len(source['sessions'])-40)
    manifest['timing'].update(warmup_policy='one_complete_real_request_per_initial_session',
                              formal_seconds=1800, drain_seconds=120)
    manifest['timing'].pop('warmup_seconds',None)
    manifest['timing'].pop('launch_interval_seconds',None)
    manifest['admission'] = {'per_pair': 3, 'global': 12, 'policy': 'oldest_ready'}
    manifest['selection'] = ('First five initial sessions of each previous pair; '
                             'four-way peak-working-set balancing; all others reserved.')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.source.read_bytes()
    manifest = build(json.loads(source))
    manifest['round2_manifest_sha256'] = hashlib.sha256(source).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest['workload']))


if __name__ == '__main__':
    main()
