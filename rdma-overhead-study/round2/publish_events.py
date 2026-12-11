"""Export selected measurement events without prompts, hosts or block hashes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re


REQUEST = re.compile(r"(rdma-overhead-20261211-B3-pair[0-7]-\d+-42-(?:warmup|measured)-\d+)")
KINDS = {
    "dram_capacity", "dram_pool_sample", "dram_blocks_evicted", "dram_job_planned",
    "dram_dma_submitted", "dram_dma_complete", "h2d_dim_exchange_issued",
    "prefill_block_lookup", "decode_block_lookup", "prefill_pool_sample", "decode_pool_sample",
    "prefill_pool_delta", "decode_pool_delta", "prefill_queue_enter", "prefill_scheduled",
    "prefill_kv_ready", "prefill_wait_remote_kv_start", "decode_queue_enter", "decode_scheduled",
    "decode_wait_remote_kv_start", "decode_kv_ready", "prefill_kv_metadata_ready",
    "transfer_queue_enter", "transfer_api_enter", "transfer_api_return",
    "proxy_request_arrival", "prefill_request_send", "prefill_response_received",
    "decode_request_send", "proxy_first_token_forwarded", "prefill_forward_device_span",
}
FIELDS = {
    "event_type", "timestamp_monotonic_ns", "timestamp_wall_ns", "rank_id", "job_id",
    "direction", "transfer_bytes", "duration_ms", "status", "block_count", "descriptor_count",
    "capacity_bytes", "blocks", "capacity_blocks", "occupied_blocks", "active_blocks",
    "idle_valid_blocks", "free_blocks", "evictable_blocks", "pending_write_blocks",
    "scheduled_tokens", "cache_hit_tokens", "remote_cache_tokens", "device_duration_ms",
    "h2d_api_ms", "h2d_begin_ns", "h2d_pack_ms", "h2d_backend",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for node, prefix in (("112", "P"), ("180", "D"), ("112", "pair")):
        for rank in range(8):
            engine = f"{prefix}{rank}"
            source = args.run / "nodes-r2" / node / engine / "trace"
            files = sorted(source.glob("*.jsonl"))
            if not files:
                continue
            written = 0
            with gzip.open(args.output / f"{engine}.jsonl.gz", "wt", encoding="utf-8") as out:
                for path in files:
                    with path.open(encoding="utf-8") as stream:
                        for line in stream:
                            event = json.loads(line)
                            kind = event.get("event_type")
                            if kind not in KINDS:
                                continue
                            item = {k: event[k] for k in FIELDS if event.get(k) is not None}
                            if "status" in item and not (
                                isinstance(item["status"], (int, bool))
                                or item["status"] in ("success", "failed", "complete")
                            ):
                                item.pop("status")
                            if "job_id" in item and not isinstance(item["job_id"], int):
                                item["job_id"] = hashlib.sha256(
                                    (engine + ":" + str(item["job_id"])).encode()).hexdigest()[:24]
                            item["engine_id"] = engine
                            item["clock_domain"] = "P" if node == "112" else "D"
                            match = REQUEST.search(str(event.get("request_id") or ""))
                            if match:
                                item["request_id"] = match.group(1)
                            if event.get("transfer_id") is not None:
                                item["transfer_id"] = hashlib.sha256(
                                    (engine + ":" + str(event["transfer_id"])).encode()).hexdigest()[:24]
                            if event.get("batch_id") is not None:
                                item["batch_id"] = hashlib.sha256(
                                    (engine + ":" + str(event["batch_id"])).encode()).hexdigest()[:24]
                            for key in ("evicted_and_missing", "resident_beyond_contiguous_hit"):
                                if event.get(key) is not None:
                                    item[key + "_count"] = len(event[key])
                            if kind.endswith("_pool_delta"):
                                changes = event.get("changes") or ()
                                item["stored_blocks"] = sum(x[0] == "store" for x in changes)
                                item["capacity_evicted_blocks"] = sum(
                                    x[0] == "evict" and len(x) > 3 and x[-1] == "capacity" for x in changes)
                            out.write(json.dumps(item, separators=(",", ":")) + "\n")
                            written += 1
            counts[engine] = written
    (args.output / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
