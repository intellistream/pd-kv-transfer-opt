import unittest

from analyze_rdma import BLOCK_TOKENS, TOKEN_BYTES, clipped_union, request_row


def event(ms, **fields):
    return {"timestamp_monotonic_ns": ms * 1_000_000, "clock_domain": "host", **fields}


class AnalysisTest(unittest.TestCase):
    def test_union_does_not_double_count_overlapping_reads(self):
        self.assertEqual(clipped_union([(0, 10), (5, 15)], 3, 12), 9)

    def test_exposure_cache_and_sensitivity_use_matching_request(self):
        size = 2 * BLOCK_TOKENS * TOKEN_BYTES
        events = {
            "dram_remote_only_lookup": [event(5, hbm_computed_tokens=0, dram_chunk_snapshot={
                "tokens_per_chunk": 128, "first_chunk": 0, "end_chunk": 2,
                "ready_chunk_indices": [0], "pending_chunk_indices": []})],
            "decode_block_lookup": [event(6, cache_hit_tokens=0, resident_beyond_contiguous_hit=[],
                                          evicted_and_missing=[])],
            "decode_wait_remote_kv_start": [event(10)],
            "transfer_queue_enter": [event(20)],
            "transfer_api_enter": [event(30, transfer_id="x")],
            "transfer_api_return": [event(50, transfer_id="x", status=0, transfer_bytes=size,
                                          decode_block_ids=[[7, 8]])],
            "decode_kv_ready": [event(60)],
        }
        sent = {"request_id": "r", "source_id": "s", "session_id": "a", "pair": "pair0",
                "phase": "measured", "input_tokens": 256}
        done = {"request_start_ns": 0, "first_token_ns": 100_000_000,
                "last_token_ns": 200_000_000, "output_count": 11, "status": "complete",
                "monotonic_ns": 200_000_000}
        row = request_row(sent, done, events)
        self.assertEqual(row["rdma_enqueue_to_api_ms"], 10)
        self.assertEqual(row["rdma_api_exposed_ms"], 20)
        self.assertEqual(row["d_dram_available_rdma_bytes"], size // 2)
        self.assertEqual(row["e2e_if_rdma_2x_ms"], 190)


if __name__ == "__main__":
    unittest.main()
