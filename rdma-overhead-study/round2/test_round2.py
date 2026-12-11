"""Focused checks for bounded replay storage and conservative RDMA attribution."""
from collections import defaultdict
from array import array
from pathlib import Path
import sys
import tempfile
import unittest

from analyze_rdma import BLOCK_TOKENS, TOKEN_BYTES, request_row
from run_replay import DiskPrompts

def token_bytes(ids):
    values = array("I", ids)
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


class Round2Tests(unittest.TestCase):
    def test_disk_prompts_preserve_exact_token_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            store = DiskPrompts(Path(temp) / "prompts.bin")
            items = {"a": [1, 2, 2**31 + 1], "b": [88, 0, 17]}
            for key, ids in items.items():
                store.add(key, ids, token_bytes(ids))
            self.assertEqual(store["b"], items["b"])
            self.assertEqual(store["a"], items["a"])
            with self.assertRaises(ValueError):
                store.add("a", [], b"")
            store.file.close()

    def test_only_mapped_evicted_history_is_attributed(self):
        block_bytes = BLOCK_TOKENS * TOKEN_BYTES
        sent = dict(request_id="r", source_id="s", session_id="sess", pair="pair0",
                    phase="measured", input_tokens=256, generated_context_lcp_tokens=128, rounds_index=1)
        finished = dict(status="complete", output_count=2, request_start_ns=0,
                        first_token_ns=100_000_000, last_token_ns=200_000_000,
                        monotonic_ns=200_000_000)
        events = defaultdict(list)
        def add(name, ns, **extra):
            events[name].append(dict(event_type=name, timestamp_monotonic_ns=ns,
                                     clock_domain="d", **extra))
        add("prefill_block_lookup", 1, cache_hit_tokens=0, logical_hashes=["aa", "bb"])
        add("prefill_kv_metadata_ready", 10)
        add("decode_block_lookup", 1, cache_hit_tokens=0,
            logical_hashes=["aa", "bb"], resident_beyond_contiguous_hit=[], evicted_and_missing=[0])
        add("decode_wait_remote_kv_start", 10_000_000)
        add("transfer_api_enter", 20_000_000, transfer_id="x")
        add("transfer_api_return", 40_000_000, transfer_id="x", status=0,
            transfer_bytes=2 * block_bytes, decode_block_ids=[[7, 8]], prefill_block_ids=[[11, 12]])
        add("decode_kv_ready", 50_000_000)
        identity = {"P0": {11: [(2, "aa00000000")], 12: [(2, "bb00000000")]}}
        row = request_row(sent, finished, events, identity, {"D0": set()}, set())
        self.assertEqual(row["rdma_position_mapped_bytes"], 2 * block_bytes)
        self.assertEqual(row["rdma_same_session_history_bytes"], block_bytes)
        self.assertEqual(row["rdma_new_to_session_bytes"], block_bytes)
        self.assertEqual(row["rdma_history_previously_capacity_evicted_missing_bytes"], block_bytes)
        self.assertEqual(row["rdma_api_exposed_ms"], 20)
        conservative = request_row(sent, finished, events, identity, {"D0": {"aa"}}, set())
        self.assertEqual(conservative["rdma_history_previously_capacity_evicted_missing_bytes"], 0)
        self.assertIsNone(request_row(sent, finished, events)["rdma_same_session_history_bytes"])
        replayed = request_row(sent, finished, events, identity, {"D0": set()}, {"bb"})
        self.assertEqual(replayed["rdma_same_session_history_bytes"], 2 * block_bytes)
        initial = dict(sent, rounds_index=0, generated_context_lcp_tokens=None)
        cold = request_row(initial, finished, events, identity, {"D0": set()}, set())
        self.assertEqual(cold["rdma_initial_session_bytes"], 2 * block_bytes)
        self.assertEqual(cold["rdma_same_session_history_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
