"""Compute port peaks and scheduler counts from the public data bundle."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    results = parser.parse_args().results
    summary_path = results / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    start = summary['formal_start_wall_ns']
    end = start + 1800 * 10**9

    with (results / 'network.csv').open(newline='', encoding='utf-8') as stream:
        samples = [row for row in csv.DictReader(stream)
                   if start <= int(row['wall_ns']) < end and int(row['ports_observed']) == 4]
    rates = {}
    for side in ('P', 'D'):
        for direction in ('tx', 'rx'):
            values = [float(row[f'{direction}_gbps']) for row in samples
                      if row['side'] == side and row[f'{direction}_gbps']]
            rates[f'{side}_{direction.upper()}'] = {
                'peak_sample_gbps': max(values, default=None),
                'samples': len(values),
            }

    blocked_events = Counter()
    blocked_requests = set()
    for path in sorted((results / 'events').glob('D*.jsonl.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                event = json.loads(line)
                request_id = event.get('request_id', '')
                if event['event_type'] == 'scheduler_blocked' and '-measured-' in request_id:
                    blocked_events[event['reason']] += 1
                    blocked_requests.add(request_id)

    summary['network_formal_four_port_peak_samples'] = rates
    summary['d_scheduler_block_observation'] = {
        'reason_sample_counts': dict(blocked_events),
        'formal_requests_with_sampled_block': len(blocked_requests),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
