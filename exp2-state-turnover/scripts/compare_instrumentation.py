"""Compare paired EXP2-A.1 requests with the observer enabled and disabled."""

import argparse
import json
from pathlib import Path
import re
from statistics import median

from check_observation import canonical_id, read_jsonl


native_transfer = re.compile(
    r"KV cache transfer for request (\S+) took ([\d.]+) ms\. .*?local_device_id (\d+)"
)


def transfer_elapsed(log_path):
    by_id = {}
    with log_path.open(encoding="utf-8") as log:
        for line in log:
            match = native_transfer.search(line)
            if match:
                identifier, value, rank = match.groups()
                rank_times = by_id.setdefault(canonical_id(identifier), {})
                if rank in rank_times:
                    raise ValueError(f"Multiple rank {rank} reads for {identifier}")
                rank_times[rank] = float(value)
    return by_id


def sample_key(sample):
    return sample["pair"], sample["input_tokens"], sample["seed"], sample["sample"], sample["kind"]


def token_ids(sample):
    return [token for chunk in sample["token_chunks"] for token in chunk["ids"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("off_client", type=Path)
    parser.add_argument("on_client", type=Path)
    parser.add_argument("off_decode_log", type=Path)
    parser.add_argument("on_decode_log", type=Path)
    args = parser.parse_args()
    off_samples = read_jsonl(args.off_client)
    on_samples = read_jsonl(args.on_client)
    assert len(off_samples) == len(on_samples) >= 30, "Both arms require at least 30 requests"
    assert all(sample["valid"] for sample in off_samples + on_samples), "Invalid requests in overhead comparison"
    off_transfer = transfer_elapsed(args.off_decode_log)
    on_transfer = transfer_elapsed(args.on_decode_log)
    paired = {key: [] for key in ("ttft_ms", "tpot_ms", "e2e_ms", "native_read_section_ms")}
    for off, on in zip(off_samples, on_samples, strict=True):
        assert sample_key(off) == sample_key(on), "Different request order"
        assert off["input_sha256"] == on["input_sha256"], "Different input tokens"
        assert token_ids(off) == token_ids(on), "Different output tokens"
        off_ranks = off_transfer[off["request_id"]]
        on_ranks = on_transfer[on["request_id"]]
        assert off_ranks.keys() == on_ranks.keys() == {"0", "1"}, "Missing rank timing"
        if off["kind"] != "measured":
            continue
        for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
            paired[metric].append((off[metric], on[metric]))
        # Native logs cover descriptor construction and the synchronous API call.
        paired["native_read_section_ms"].append((max(off_ranks.values()), max(on_ranks.values())))
    metrics = {}
    for key, pairs in paired.items():
        off, on = zip(*pairs, strict=True)
        metrics[key] = {
            "off_median": median(off),
            "on_median": median(on),
            "paired_median_change_pct": median((right / left - 1) * 100 for left, right in pairs),
        }
    result = {"attempts_per_arm": len(off_samples), "measured_per_arm": len(paired["e2e_ms"]), "metrics": metrics}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
