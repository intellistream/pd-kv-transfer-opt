import json
from pathlib import Path
import tempfile
import unittest

from analyze import path_stats, read_verified


class AnalysisTest(unittest.TestCase):
    def test_unverified_rows_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trials.jsonl"
            base = {"layout": "kv-pages", "size_gib_per_rank": 24, "mode": "C",
                    "requested_ratio": .4, "trial": 1}
            records = [{**base, "verification": "pending"},
                       {**base, "event": "verified", "rank_count": 4},
                       {**base, "trial": 2, "verification": "pending"}]
            path.write_text("".join(json.dumps(row) + "\n" for row in records))
            rows, missing = read_verified(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(missing, 1)

    def test_path_time_and_host_overlap(self):
        rank = {"h2d": {"bytes": 100, "start_ns": 20, "end_ns": 120},
                "rdma": {"bytes": 200, "start_ns": 50, "end_ns": 150}}
        row = {"ranks": [rank], "cluster_start_ns": 10}
        result = path_stats([row], "h2d")
        self.assertAlmostEqual(result["path_gbps"]["mean"], 8.0)
        self.assertAlmostEqual(result["same_rank_host_overlap_ms"]["mean"], 70 / 1e6)
        self.assertAlmostEqual(result["same_rank_start_skew_ms"]["mean"], 30 / 1e6)


if __name__ == "__main__":
    unittest.main()
